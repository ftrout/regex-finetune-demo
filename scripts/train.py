"""Fine-tune a LoRA adapter on a training subset."""

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import torch
from peft import LoraConfig, TaskType, get_peft_model
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from regex_demo.jsonl import load_jsonl
from regex_demo.paths import BASE_MODEL, add_dataset_argument, data_dir, models_dir
from regex_demo.training import (
    IGNORE_INDEX,
    accumulation_divisors,
    encode_rows,
    lr_factor,
    optimizer_steps_per_epoch,
)

BASE = BASE_MODEL
DEFAULT_SEED = 13


def collate(batch, pad_id):
    max_len = max(len(item["input_ids"]) for item in batch)
    input_ids = []
    labels = []
    attention = []
    for item in batch:
        pad = max_len - len(item["input_ids"])
        input_ids.append(item["input_ids"] + [pad_id] * pad)
        labels.append(item["labels"] + [IGNORE_INDEX] * pad)
        attention.append([1] * len(item["input_ids"]) + [0] * pad)
    return {
        "input_ids": torch.tensor(input_ids, dtype=torch.long),
        "labels": torch.tensor(labels, dtype=torch.long),
        "attention_mask": torch.tensor(attention, dtype=torch.long),
    }


def dev_loss(model, loader):
    """Mean loss per answer token over the dev split."""
    model.eval()
    total = 0.0
    tokens = 0
    with torch.no_grad():
        for batch in loader:
            batch = {key: value.to(model.device) for key, value in batch.items()}
            output = model(**batch)
            # The model shifts labels by one, so the first position never counts.
            count = int((batch["labels"][:, 1:] != IGNORE_INDEX).sum())
            total += output.loss.item() * count
            tokens += count
    model.train()
    return total / max(tokens, 1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-size", type=int, required=True, choices=[1000, 3000, 6000])
    parser.add_argument("--epochs", type=int, default=3)
    # 16 x 1 keeps the effective batch of the earlier 4 x 4 runs with fewer, fuller steps.
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--schedule", choices=["cosine", "constant"], default="cosine")
    parser.add_argument("--warmup-ratio", type=float, default=0.05)
    parser.add_argument("--max-length", type=int, default=384)
    # Measured on the 24 GB RTX 4090 with --train-size 1000: 16 x 1 peaks at 14.35 GiB with
    # checkpointing and runs out of memory without it, as does 8 x 2. Without
    # checkpointing only 4 x 4 fits (16.24 GiB peak).
    parser.add_argument(
        "--gradient-checkpointing",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="recompute activations to save GPU memory (default: on). "
        "--no-gradient-checkpointing is faster but fits on a 24 GB card only with --batch-size 4 --grad-accum 4",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    add_dataset_argument(parser)
    parser.add_argument("--output", help="adapter folder name under models/ (default: lora-<size>, plus -seed<N> for a non-default seed)")
    args = parser.parse_args()

    name = args.output or (
        f"lora-{args.train_size}" if args.seed == DEFAULT_SEED else f"lora-{args.train_size}-seed{args.seed}"
    )
    out = models_dir(args.dataset) / name

    torch.manual_seed(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(BASE, local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    rows = load_jsonl(data_dir(args.dataset) / f"train_{args.train_size}.jsonl")
    examples, truncated, dropped = encode_rows(tokenizer, rows, args.max_length)
    if not examples:
        raise SystemExit(
            f"no examples fit in --max-length {args.max_length}; "
            f"dropped {dropped} whose answer and EOS did not fit"
        )
    lengths = sorted(len(example["input_ids"]) for example in examples)
    print(
        f"{len(examples)} examples, tokens median {lengths[len(lengths) // 2]} max {lengths[-1]}, "
        f"left-truncated {truncated}, dropped {dropped}",
        flush=True,
    )
    if truncated:
        print(
            f"warning: {truncated} prompts were left-truncated so the answer and EOS fit "
            f"in --max-length {args.max_length}",
            flush=True,
        )
    if dropped:
        print(
            f"warning: {dropped} examples were dropped because the answer and EOS exceed "
            f"--max-length {args.max_length}",
            flush=True,
        )

    loader = DataLoader(
        examples,
        batch_size=args.batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(args.seed),
        collate_fn=lambda batch: collate(batch, tokenizer.pad_token_id),
    )

    dev_path = data_dir(args.dataset) / "dev.jsonl"
    dev_loader = None
    if dev_path.exists():
        dev_examples, _, dev_dropped = encode_rows(tokenizer, load_jsonl(dev_path), args.max_length)
        if dev_examples:
            dev_loader = DataLoader(
                dev_examples,
                batch_size=args.batch_size,
                shuffle=False,
                collate_fn=lambda batch: collate(batch, tokenizer.pad_token_id),
            )
        print(f"dev split: {len(dev_examples)} examples, dropped {dev_dropped}", flush=True)

    model = AutoModelForCausalLM.from_pretrained(
        BASE,
        local_files_only=True,
        dtype=torch.bfloat16,
        device_map="cuda",
        use_kernels=False,
    )
    model.config.use_cache = False
    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()

    lora = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        bias="none",
    )
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()
    model.train()

    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.lr)
    steps_per_epoch = optimizer_steps_per_epoch(len(loader), args.grad_accum)
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = int(round(total_steps * args.warmup_ratio)) if args.schedule == "cosine" else 0
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: lr_factor(step, warmup_steps, total_steps, args.schedule)
    )
    divisors = accumulation_divisors(len(loader), args.grad_accum)
    print(
        f"size {args.train_size}: effective batch {args.batch_size * args.grad_accum}, "
        f"{total_steps} optimizer steps, {warmup_steps} warmup, schedule {args.schedule}",
        flush=True,
    )

    step = 0
    epoch_losses = []
    dev_losses = []
    optimizer.zero_grad(set_to_none=True)
    for epoch in range(args.epochs):
        running = 0.0
        seen = 0
        for batch_index, batch in enumerate(loader):
            batch = {key: value.to(model.device) for key, value in batch.items()}
            output = model(**batch)
            (output.loss / divisors[batch_index]).backward()
            running += output.loss.item()
            seen += 1
            if (batch_index + 1) % args.grad_accum == 0 or (batch_index + 1) == len(loader):
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                step += 1
                if step % 10 == 0:
                    print(
                        f"size {args.train_size} epoch {epoch + 1} step {step}/{total_steps} "
                        f"loss {running / seen:.4f} lr {scheduler.get_last_lr()[0]:.2e}",
                        flush=True,
                    )
        mean_loss = running / max(seen, 1)
        epoch_losses.append(mean_loss)
        message = f"size {args.train_size} epoch {epoch + 1} mean loss {mean_loss:.4f}"
        if dev_loader is not None:
            dev_losses.append(dev_loss(model, dev_loader))
            message += f" dev loss {dev_losses[-1]:.4f}"
        print(message, flush=True)

    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out)
    tokenizer.save_pretrained(out)
    record = {
        "args": vars(args),
        "examples": len(examples),
        "truncated": truncated,
        "dropped": dropped,
        "optimizer_steps": total_steps,
        "warmup_steps": warmup_steps,
        "epoch_mean_loss": epoch_losses,
        "epoch_dev_loss": dev_losses,
    }
    (out / "train_config.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(f"saved adapter to {out}", flush=True)


if __name__ == "__main__":
    main()
