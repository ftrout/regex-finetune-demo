# AGENTS.md

Project rules for the offline regex fine-tuning demo. A new session should read this file first and continue from the status section.

## Environment

- Project root: the repository root (the folder that contains this file).
- Use the virtual environment at `.venv`. Do not install packages into the system Python.
- Call the interpreter directly. Run from the repository root:

```bash
.venv/bin/python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

- Install or refresh dependencies with these commands, run from the repository root:

```bash
.venv/bin/python -m pip install torch==2.13.0+cu130 --index-url https://download.pytorch.org/whl/cu130
.venv/bin/python -m pip install -r requirements.txt
```

- PyTorch is installed from the CUDA 13.0 wheel index recorded in `requirements.txt`. After any reinstall, confirm CUDA is visible before training or evaluation.
- If PyTorch cannot see the RTX 4090, stop and report that. Do not install or repair NVIDIA system packages.

## GPU jobs

- Run only one GPU job at a time. Training and model evaluation both use the RTX 4090.
- Do not hand training or evaluation runs to parallel subagents. They would compete for the same card.
- Before starting a GPU job, check that no other training or evaluation process from this project is running.
- Long jobs run inside tmux and log to a file so they survive a dropped SSH connection. Example, run from the repository root:

```bash
mkdir -p logs
tmux new-session -d -s regex-eval '.venv/bin/python scripts/evaluate.py --model base --mode zero-shot >> logs/eval-base-zero-shot.log 2>&1'
```

- There is no display. Save every plot as a PNG file. Use the matplotlib Agg backend.

## Data rules

- There are two dataset versions:
  - v2 (`data/v2`, `results/v2`, `models/v2`) is the default for every script.
  - v1 (`data/`, `results/`, `models/`) is the original split, kept so its committed results can be rescored with `--dataset v1`.
- `scripts/build_data.py` writes only v2. Never rebuild or edit the v1 files.
- Everyday examples are generated in this project. Academic examples come from NL-RX-Turk (`nicholaslocascio/deep-regex`) and StructuredRegex (`xiye17/StructuredRegex`).
- Every kept example must compile with Python's `re` module, match all of its positive strings, and reject all of its negative strings. Failures are dropped and counted in `results/v2/data_validation.json`.
- Extra test strings come from small edits of an example's positives. They are labelled only by that source's ground truth: the gold regex for everyday, the DSL matcher for StructuredRegex, the BRICS matcher for NL-RX-Turk. Never label strings with a model's output.
- A description with incompatible answers is dropped from every source.
- Split by pattern group: every description of the same pattern stays on one side of the split. Everyday groups use `pattern_id`. StructuredRegex groups use `problem_id`. NL-RX-Turk groups use the gold pattern. Groups that share a description move together.
- The held-out test set is never used for training, few-shot prompt examples, choosing the training subsets, or choosing settings. Use the dev split (`evaluate.py --split dev`, dev loss in training) for choices, and report results on test.
- The 1,000, 3,000 and 6,000 example training subsets are nested samples of the training split only, taken by pattern group.
- Write `data/v2/train.jsonl`, `dev.jsonl`, `test.jsonl` and `split_manifest.json` before any v2 training. Do not rebuild or reshuffle v2 after v2 evaluation has started; a change to the data after that point needs a new version.
- Keep raw academic downloads under `data/raw`. Do not republish those datasets. License terms are recorded in the README.

## Offline requirement

- After the initial downloads (packages, datasets, base model), the demo must run with the server cut off from the internet.
- Load models from local files only (`local_files_only=True`, `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`).
- The base model lives in `models/base`. v2 adapters and the v2 merged model live under `models/v2/`; the v1 ones stay under `models/`.
- The Gradio app binds to `127.0.0.1` only. Do not use Gradio's share option. Turn Gradio analytics off with `GRADIO_ANALYTICS_ENABLED=False`.
- The merged model is saved in standard Hugging Face format so it can be copied to another machine.

## Commands

Run from the repository root:

Commands use v2 unless `--dataset v1` is given.

```bash
# Data (v2 only)
.venv/bin/python scripts/build_data.py

# Base-model evaluation (one GPU job at a time)
.venv/bin/python scripts/evaluate.py --model base --mode zero-shot
.venv/bin/python scripts/evaluate.py --model base --mode few-shot

# LoRA training, one run at a time
.venv/bin/python scripts/train.py --train-size 1000
.venv/bin/python scripts/train.py --train-size 3000
.venv/bin/python scripts/train.py --train-size 6000

# Fine-tuned evaluation
.venv/bin/python scripts/evaluate.py --model lora-1000 --mode finetuned
.venv/bin/python scripts/evaluate.py --model lora-3000 --mode finetuned
.venv/bin/python scripts/evaluate.py --model lora-6000 --mode finetuned

# Learning curve and merge
.venv/bin/python scripts/plot_curve.py
.venv/bin/python scripts/merge_model.py

# Score the merged model (GPU job)
.venv/bin/python scripts/evaluate.py --model regex-merged --mode finetuned

# Dev-split evaluation for choosing settings (GPU job)
.venv/bin/python scripts/evaluate.py --model lora-1000 --mode finetuned --split dev

# Rescore saved outputs after an extraction or scoring change (CPU only, not a GPU job)
.venv/bin/python scripts/evaluate.py --dataset v1 --model base --mode zero-shot --rescore

# Unit tests (CPU only)
.venv/bin/python -m unittest discover -s tests

# Demo
.venv/bin/python scripts/demo.py
```

## Status

- Virtual environment is at `.venv`. PyTorch is `torch==2.13.0+cu130`, as pinned in `requirements.txt`.
- Base model: `Qwen/Qwen3-4B-Instruct-2507`. `scripts/download_model.py` saves it to `models/base` locally. It is not committed.
- v1 data: the committed manifest `data/split_manifest.json` records 6049 training examples and 602 test examples, and validation counts are in `results/data_validation.json`. The v1 JSONL files exist only on the GPU server.
- Everything below about runs and results is v1 until v2 runs exist.
- Baseline evaluation finished. Zero-shot everyday all-correct rate is 0.336. Few-shot everyday all-correct rate is 0.414.
- Fine-tuning is done for 1,000, 3,000 and 6,000 examples. Aggregate results are committed in `results/lora-1000-finetuned-summary.json`, `results/lora-3000-finetuned-summary.json` and `results/lora-6000-finetuned-summary.json`.
- Evaluation and training code changed after those runs:
  - `extract_regex` removes at most one quote, backtick, or raw-string wrapper and keeps quotes that belong to the pattern. Rescoring the saved v1 base outputs changed 0 predictions, so this did not lower the base scores. `compiles()` no longer crashes on huge repeat counts.
  - Summaries now carry `all_correct_ci95` (group bootstrap) and `everyday_by_category`.
  - Evaluation batches 32 prompts sorted by length and merges the adapter in memory.
  - `--limit` writes `-limitN` files.
  - Training defaults are now batch 16 x 1 with gradient checkpointing, and cosine schedule with 5% warmup. On the 4090, 16 x 1 and 8 x 2 run out of memory without checkpointing; `--no-gradient-checkpointing` fits only with `--batch-size 4 --grad-accum 4`.
- The committed v1 summaries predate the confidence intervals. `--rescore` writes `<stem>-rescored-predictions.jsonl` and `<stem>-rescored-summary.json` and does not overwrite the files it reads. The saved v1 base predictions do not change under wrapper stripping.
- Next steps:
  1. Optional: rescore the five v1 runs to attach intervals (needs the local prediction files and `data/test.jsonl`). Do not expect the base rates to move.
  2. Score `regex-merged` with `--dataset v1` on the GPU.
- Retraining with the new defaults is optional and would replace the adapters. If you retrain, rerun every fine-tuned evaluation and the merge.
- The demo script exists at `scripts/demo.py`. It loads `models/base` and a merged model, which `scripts/merge_model.py` creates from the `lora-6000` adapter. It defaults to `models/v2/regex-merged`; use `--dataset v1` for the existing `models/regex-merged`.
- v2 code is in place. Nothing of v2 has run on real data yet: `build_data.py` was tested only on synthetic raw files, because the raw datasets are not in the repository. Next steps:
  1. Run `scripts/build_data.py` on the server, then read `results/v2/data_validation.json`. Look at the drop counts and at `structured_literal_tokens`, which lists long `<...>` tokens; one that is often dropped may be a DSL class the converter should learn.
  2. Commit `data/v2/split_manifest.json`, `data/v2/fewshot.json` and `results/v2/data_validation.json`.
  3. Run the v2 baselines, the three trainings and their evaluations, `plot_curve.py`, the merge, and the merged-model evaluation, one GPU job at a time.
  4. Replace the README results table with v2.
