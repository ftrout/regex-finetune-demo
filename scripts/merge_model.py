"""Merge a LoRA adapter into the base model and save Hugging Face files."""

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from regex_demo.paths import BASE_MODEL, add_dataset_argument, models_dir


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter", default="lora-6000", help="adapter folder in the dataset's models folder")
    parser.add_argument("--output", default="regex-merged", help="output folder name in the dataset's models folder")
    add_dataset_argument(parser)
    args = parser.parse_args()

    adapter = models_dir(args.dataset) / args.adapter
    output = models_dir(args.dataset) / args.output
    if not adapter.exists():
        raise SystemExit(f"missing adapter {adapter}")
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        local_files_only=True,
        dtype=torch.bfloat16,
        device_map="cpu",
        use_kernels=False,
    )
    model = PeftModel.from_pretrained(model, adapter, local_files_only=True)
    merged = model.merge_and_unload()
    output.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(output, safe_serialization=True)
    tokenizer.save_pretrained(output)
    print(f"saved merged model to {output}")


if __name__ == "__main__":
    main()
