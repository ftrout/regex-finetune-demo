"""Evaluate a model on the held-out test set by match behaviour."""

import argparse
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from regex_demo.matching import score_strings
from regex_demo.prompts import build_messages, extract_regex

BASE = ROOT / "models" / "base"


def load_jsonl(path):
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            rows.append(json.loads(line))
    return rows


def resolve_model(name):
    if name == "base":
        return BASE, None
    adapter = ROOT / "models" / name
    if not adapter.exists():
        raise SystemExit(f"missing model {adapter}")
    return BASE, adapter


def load_model(adapter):
    tokenizer = AutoTokenizer.from_pretrained(BASE, local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        BASE,
        local_files_only=True,
        dtype=torch.bfloat16,
        device_map="cuda",
        use_kernels=False,
    )
    if adapter is not None:
        model = PeftModel.from_pretrained(model, adapter, local_files_only=True)
    model.eval()
    return tokenizer, model


def generate_batch(tokenizer, model, prompts, max_new_tokens=192):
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


def summarize(records, source_filter=None):
    chosen = records if source_filter is None else [r for r in records if r["source"] in source_filter]
    if not chosen:
        return {"n": 0}
    n = len(chosen)
    return {
        "n": n,
        "compile_rate": sum(r["compiles"] for r in chosen) / n,
        "all_correct_rate": sum(r["all_correct"] for r in chosen) / n,
        "mean_string_accuracy": sum(r["string_accuracy"] for r in chosen) / n,
        "timeouts": sum(r["timeouts"] for r in chosen),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="base")
    parser.add_argument("--mode", choices=["zero-shot", "few-shot", "finetuned"], required=True)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    test_rows = load_jsonl(ROOT / "data" / "test.jsonl")
    if args.limit:
        test_rows = test_rows[: args.limit]
    fewshot = None
    if args.mode == "few-shot":
        fewshot = json.loads((ROOT / "data" / "fewshot.json").read_text(encoding="utf-8"))

    base_path, adapter = resolve_model(args.model)
    tokenizer, model = load_model(adapter)

    records = []
    batch_size = args.batch_size
    for start in range(0, len(test_rows), batch_size):
        batch = test_rows[start : start + batch_size]
        prompts = []
        for row in batch:
            messages = build_messages(row["description"], fewshot=fewshot)
            prompts.append(tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True))
        outputs = generate_batch(tokenizer, model, prompts)
        for row, raw in zip(batch, outputs):
            predicted = extract_regex(raw)
            scored = score_strings(predicted, row["positives"], row["negatives"])
            records.append(
                {
                    "id": row["id"],
                    "source": row["source"],
                    "description": row["description"],
                    "gold": row["regex"],
                    "raw": raw,
                    "predicted": predicted,
                    **scored,
                }
            )
        done = min(start + batch_size, len(test_rows))
        print(f"{args.model} {args.mode}: {done}/{len(test_rows)}", flush=True)

    summary = {
        "model": args.model,
        "mode": args.mode,
        "n": len(records),
        "everyday": summarize(records, {"everyday"}),
        "academic": summarize(records, {"structured", "nlrx"}),
        "structured": summarize(records, {"structured"}),
        "nlrx": summarize(records, {"nlrx"}),
        "overall": summarize(records),
    }
    out_dir = ROOT / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{args.model}-{args.mode}"
    with (out_dir / f"{stem}-predictions.jsonl").open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    (out_dir / f"{stem}-summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
