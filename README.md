# regex-finetune-demo

An offline demo that fine-tunes a small language model to turn a plain-English description into a Python regular expression. It compares the base model (zero-shot and few-shot) with LoRA fine-tunes trained on 1,000, 3,000 and 6,000 examples, scores them on a held-out test set by match behaviour, and serves a local Gradio page that shows both models side by side.

Base model: `Qwen/Qwen3-4B-Instruct-2507`, stored locally in `models/base`.

## Rules

Read [AGENTS.md](AGENTS.md) first. In short:

- GPU jobs (training and evaluation) run on a GPU workstation only, one at a time.
- Models, data and logs stay local.
- The NL-RX-Turk and StructuredRegex datasets must never be republished. Do not commit raw downloads, derived splits, or per-example results from them.

## Setup

Use the `.venv` virtual environment. Do not install into the system Python.

```bash
.venv/bin/python -m pip install torch==2.13.0+cu130 --index-url https://download.pytorch.org/whl/cu130
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

All packages in `requirements.txt` are pinned. Keep the `+cu130` tag on torch: the file adds `--extra-index-url https://download.pytorch.org/whl/cu130`, and without the tag pip can pick a different CUDA build from PyPI.

If PyTorch cannot see the RTX 4090, stop and report that. Do not install or repair NVIDIA system packages.

### Downloads (once, while online)

- Base model: `.venv/bin/python scripts/download_model.py` saves it to `models/base`.
- Academic data: put the NL-RX-Turk files (`nicholaslocascio/deep-regex`) in `data/raw/nl-rx-turk/` (`src.txt`, `targ.txt`) and the StructuredRegex files (`xiye17/StructuredRegex`) in `data/raw/structured-regex/` (`train.tsv`, `dev.tsv`, `teste.tsv`, `testi.tsv`). There is no download script for these.

After that, the demo is meant to run offline. Training, evaluation, merging and the demo load models with `local_files_only=True` and set `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1`.

## Data

`.venv/bin/python scripts/build_data.py`

- Everyday examples are generated in this project (`regex_demo/everyday.py`).
- Academic examples are converted to Python regexes: NL-RX-Turk by `regex_demo/nlrx.py`, StructuredRegex by `regex_demo/streg.py`.
- Every kept example must compile with `re`, match all its positive strings and reject all its negative strings. Drop counts go to `results/data_validation.json`.
- The split is by pattern group, with seed 13. Everyday groups use `pattern_id`, StructuredRegex groups use `problem_id`, and NL-RX-Turk groups use the gold pattern.
- Outputs: `data/train.jsonl`, `data/test.jsonl`, the nested subsets `data/train_1000.jsonl`, `data/train_3000.jsonl` and `data/train_6000.jsonl`, `data/fewshot.json` (six everyday examples from the training split) and `data/split_manifest.json` (counts only).
- The current manifest has 6,049 training examples and 602 test examples.

## Train and evaluate

Run these on a GPU workstation, one GPU job at a time, inside tmux with output logged to `logs/`.

```bash
# Base-model baselines
.venv/bin/python scripts/evaluate.py --model base --mode zero-shot
.venv/bin/python scripts/evaluate.py --model base --mode few-shot

# LoRA training (r=16, alpha=32, 3 epochs by default)
.venv/bin/python scripts/train.py --train-size 1000
.venv/bin/python scripts/train.py --train-size 3000
.venv/bin/python scripts/train.py --train-size 6000

# Fine-tuned evaluation
.venv/bin/python scripts/evaluate.py --model lora-1000 --mode finetuned
.venv/bin/python scripts/evaluate.py --model lora-3000 --mode finetuned
.venv/bin/python scripts/evaluate.py --model lora-6000 --mode finetuned

# Learning curve
.venv/bin/python scripts/plot_curve.py
```

Training and evaluation share the same prompt (`regex_demo/prompts.py`): a system message asking for only the regex, then `Description: ...`. Few-shot mode adds the six examples from `data/fewshot.json`.

Evaluation scores each predicted regex against the example's positive and negative strings with a full-string match and a 0.25 s timeout per string. It reports the compile rate, the all-correct rate (every string right) and the mean per-string accuracy, split into everyday, academic, StructuredRegex and NL-RX-Turk. Each run writes `results/<model>-<mode>-predictions.jsonl` and `results/<model>-<mode>-summary.json`. `plot_curve.py` reads the summaries and writes `results/learning_curve.png`.

## Merge and demo

```bash
.venv/bin/python scripts/merge_model.py            # merges models/lora-6000 into models/regex-merged
.venv/bin/python scripts/demo.py
```

`merge_model.py --adapter <name>` picks a different adapter. The merged model is saved in standard Hugging Face format (safetensors).

The Gradio demo binds to `127.0.0.1:7860` with sharing and analytics off. Reach it through an SSH tunnel, for example `ssh -L 7860:127.0.0.1:7860 <user>@<host>`.

## Layout

| Path | Contents |
| --- | --- |
| `regex_demo/` | Everyday data generator, dataset converters, prompt and extraction, matching and scoring |
| `scripts/` | Data build, model download, training, evaluation, plotting, merge, demo |
| `data/` | Few-shot set and split manifest (tracked); raw downloads and JSONL splits (ignored) |
| `results/` | Validation counts, evaluation summaries and per-example predictions |
| `models/`, `logs/` | Local only, ignored |

## Dataset licensing

Academic examples come from NL-RX-Turk (`nicholaslocascio/deep-regex`) and StructuredRegex (`xiye17/StructuredRegex`). Check each dataset's own license before use. Neither dataset may be republished from this repo, including raw files, converted or split data, and per-example predictions.

## License

The code in this repository is under the MIT license. See [LICENSE](LICENSE). The academic datasets above keep their own licenses.

## Tests

There are no automated tests yet.
