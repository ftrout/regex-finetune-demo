"""Evaluate a model on the held-out test set by match behaviour."""

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from regex_demo.jsonl import load_jsonl, write_jsonl, write_text
from regex_demo.matching import score_strings
from regex_demo.metrics import build_summary
from regex_demo.paths import BASE_MODEL, add_dataset_argument, data_dir, models_dir, results_dir
from regex_demo.prompts import build_messages, extract_regex

BASE = BASE_MODEL


def resolve_model(name, dataset):
    """Return (model_path, adapter_path). adapter_path is None for a full model."""
    if name == "base":
        return BASE, None
    path = models_dir(dataset) / name
    if not path.exists():
        raise SystemExit(f"missing model {path}")
    if (path / "adapter_config.json").exists():
        return BASE, path
    if (path / "config.json").exists():
        # A full model, such as the merged model from merge_model.py.
        return path, None
    raise SystemExit(f"{path} is neither a LoRA adapter nor a Hugging Face model folder")


def load_model(model_path, adapter, merge_adapter):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        local_files_only=True,
        dtype=torch.bfloat16,
        device_map="cuda",
        use_kernels=False,
    )
    if adapter is not None:
        model = PeftModel.from_pretrained(model, adapter, local_files_only=True)
        if merge_adapter:
            # Folding the LoRA weights in removes the extra adapter matmuls from every
            # generated token. It is the same bf16 merge that merge_model.py saves.
            model = model.merge_and_unload()
    model.eval()
    return tokenizer, model


def generate_batch(tokenizer, model, prompts, max_new_tokens):
    import torch

    encoded = tokenizer(prompts, return_tensors="pt", padding=True).to(model.device)
    with torch.no_grad():
        output = model.generate(
            **encoded,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )
    texts = []
    prompt_len = encoded["input_ids"].shape[1]
    for row in output:
        texts.append(tokenizer.decode(row[prompt_len:], skip_special_tokens=True))
    return texts


def generate_all(tokenizer, model, prompts, batch_size, max_new_tokens, label):
    """Generate for every prompt, batching prompts of similar length together.

    Sorting by token length cuts padding. The longest prompts go first, so an
    out-of-memory error shows up at the start of the run rather than the end.
    """
    lengths = [len(tokenizer(prompt, add_special_tokens=False)["input_ids"]) for prompt in prompts]
    order = sorted(range(len(prompts)), key=lambda index: -lengths[index])
    outputs = [None] * len(prompts)
    for start in range(0, len(order), batch_size):
        chunk = order[start : start + batch_size]
        texts = generate_batch(tokenizer, model, [prompts[index] for index in chunk], max_new_tokens)
        for index, text in zip(chunk, texts):
            outputs[index] = text
        done = min(start + batch_size, len(order))
        print(f"{label}: {done}/{len(order)}", flush=True)
    return outputs


def score_rows(test_rows, raw_outputs):
    records = []
    for row, raw in zip(test_rows, raw_outputs):
        predicted = extract_regex(raw)
        scored = score_strings(predicted, row["positives"], row["negatives"])
        records.append(
            {
                "id": row["id"],
                "group_id": row["group_id"],
                "source": row["source"],
                "category": row["category"],
                "description": row["description"],
                "gold": row["regex"],
                "raw": raw,
                "predicted": predicted,
                **scored,
            }
        )
    return records


def missing_split_message(split_path, dataset):
    """Name the command that builds a missing split. build_data.py writes v2 only."""
    command = ".venv/bin/python scripts/build_data.py"
    if dataset == "v2":
        return f"missing {split_path}; run {command}"
    return (
        f"missing {split_path}; {command} writes only data/v2/. "
        "It does not build the v1 split."
    )


def refuse_same_file(dest, source):
    """Stop if dest is the file rescore just read, including via a symlink."""
    if dest == source or (dest.exists() and source.exists() and os.path.samefile(dest, source)):
        raise SystemExit(f"--rescore refuses to overwrite its input {source}")


def load_previous_outputs(path, test_rows):
    """Raw model outputs from an earlier run, in test-set order."""
    if not path.exists():
        raise SystemExit(f"--rescore needs {path}; run the evaluation once first")
    previous = {record["id"]: record["raw"] for record in load_jsonl(path)}
    missing = [row["id"] for row in test_rows if row["id"] not in previous]
    if missing:
        raise SystemExit(
            f"{path} has no output for {len(missing)} test examples (first: {missing[0]}). "
            "It was made from a different test set or --limit; rerun the evaluation instead."
        )
    return [previous[row["id"]] for row in test_rows]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model", default="base", help="base, or an adapter or full model folder in the dataset's models folder"
    )
    parser.add_argument("--mode", choices=["zero-shot", "few-shot", "finetuned"], required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-new-tokens", type=int, default=192)
    parser.add_argument(
        "--merge-adapter",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="merge a LoRA adapter into the base weights before generating (default: on)",
    )
    parser.add_argument(
        "--split",
        choices=["test", "dev"],
        default="test",
        help="dev is for choosing settings; report results on test (v2 only has dev)",
    )
    parser.add_argument("--limit", type=int, default=0, help="score only the first N examples")
    parser.add_argument(
        "--rescore",
        action="store_true",
        help=(
            "skip generation: re-extract and rescore the raw outputs in "
            "<stem>-predictions.jsonl (CPU only). Writes "
            "<stem>-rescored-predictions.jsonl and <stem>-rescored-summary.json "
            "and does not modify the files it reads"
        ),
    )
    add_dataset_argument(parser)
    args = parser.parse_args()

    if args.dataset == "v1" and args.split == "dev":
        raise SystemExit("v1 has no dev split; use --dataset v2 for dev evaluation")
    split_path = data_dir(args.dataset) / f"{args.split}.jsonl"
    if not split_path.exists():
        raise SystemExit(missing_split_message(split_path, args.dataset))
    test_rows = load_jsonl(split_path)
    if args.limit:
        test_rows = test_rows[: args.limit]

    results = results_dir(args.dataset)
    stem = f"{args.model}-{args.mode}"
    if args.split != "test":
        stem += f"-{args.split}"
    if args.limit:
        # Keep quick partial runs away from the full-run files.
        stem += f"-limit{args.limit}"
    source_predictions = results / f"{stem}-predictions.jsonl"
    source_summary = results / f"{stem}-summary.json"

    if args.rescore:
        raw_outputs = load_previous_outputs(source_predictions, test_rows)
        generation = None
        if source_summary.exists():
            generation = json.loads(source_summary.read_text(encoding="utf-8")).get("generation")
        # A different name, and not a symlink to the file just read.
        predictions_path = results / f"{stem}-rescored-predictions.jsonl"
        summary_path = results / f"{stem}-rescored-summary.json"
        refuse_same_file(predictions_path, source_predictions)
        refuse_same_file(summary_path, source_summary)
    else:
        predictions_path = source_predictions
        summary_path = source_summary
        fewshot = None
        if args.mode == "few-shot":
            fewshot = json.loads((data_dir(args.dataset) / "fewshot.json").read_text(encoding="utf-8"))
        model_path, adapter = resolve_model(args.model, args.dataset)
        tokenizer, model = load_model(model_path, adapter, args.merge_adapter)
        prompts = [
            tokenizer.apply_chat_template(
                build_messages(row["description"], fewshot=fewshot), tokenize=False, add_generation_prompt=True
            )
            for row in test_rows
        ]
        raw_outputs = generate_all(
            tokenizer, model, prompts, args.batch_size, args.max_new_tokens, f"{args.model} {args.mode}"
        )
        generation = {
            "batch_size": args.batch_size,
            "max_new_tokens": args.max_new_tokens,
            "merged_adapter": adapter is not None and args.merge_adapter,
        }

    records = score_rows(test_rows, raw_outputs)
    summary = {
        "model": args.model,
        "mode": args.mode,
        "dataset": args.dataset,
        "split": args.split,
        "n": len(records),
        **build_summary(records),
        "generation": generation,
    }
    results.mkdir(parents=True, exist_ok=True)
    summary_text = json.dumps(summary, indent=2) + "\n"
    if args.rescore:
        write_jsonl(predictions_path, records, follow_symlinks=False)
        write_text(summary_path, summary_text, follow_symlinks=False)
    else:
        write_jsonl(predictions_path, records)
        summary_path.write_text(summary_text, encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
