# regex-finetune-demo

An offline demo that fine-tunes a small language model to turn a plain-English description into a Python regular expression. It compares the base model (zero-shot and few-shot) with LoRA fine-tunes trained on 1,000, 3,000 and 6,000 examples, scores them on a held-out test set by match behaviour, and serves a local Gradio page that shows both models side by side.

Base model: `Qwen/Qwen3-4B-Instruct-2507`, stored locally in `models/base`.

## Quick start

Training and evaluation need an NVIDIA GPU (see [Requirements](#requirements)). Before step 4, the NL-RX-Turk and StructuredRegex datasets must be in place (step 3); evaluating a fine-tune or running the demo also needs training and, for the demo, merging. The datasets are not included.

```bash
# 1. Virtual environment and dependencies
python3 -m venv .venv
.venv/bin/python -m pip install torch==2.13.0+cu130 --index-url https://download.pytorch.org/whl/cu130
.venv/bin/python -m pip install -r requirements.txt

# 2. Base model (once, while online) -> models/base
.venv/bin/python scripts/download_model.py

# 3. Put the academic datasets in place (see "Downloads" below), then build the v2 data
.venv/bin/python scripts/build_data.py

# 4. Evaluate the base model; fine-tuned evaluation needs the matching training run,
#    and the demo needs the 6000-example adapter trained and merged
.venv/bin/python scripts/evaluate.py --model base --mode zero-shot
# .venv/bin/python scripts/train.py --train-size 6000
# .venv/bin/python scripts/merge_model.py
# .venv/bin/python scripts/demo.py
```

The full command list is under [Train and evaluate](#train-and-evaluate) and [Merge and demo](#merge-and-demo).

There are two dataset versions:
- **v2** is the default. It is rebuilt with fixed converters, no synthetic filler and no ambiguous descriptions (see [Data](#data)).
- **v1** is the original split. The results below come from v1.

Every script takes `--dataset v1` or `--dataset v2`. v2 keeps its files in `data/v2/`, `results/v2/` and `models/v2/`; v1 keeps its files where they were.

## Requirements

- An NVIDIA GPU with CUDA support. Training, evaluation and the demo load the model onto the GPU.
- A CUDA 13 compatible NVIDIA driver. PyTorch is installed from the CUDA 13.0 wheel index (`torch==2.13.0+cu130`).
- Python 3.14 in a virtual environment at `.venv`. The project was developed with Python 3.14, but no version is enforced. All packages are pinned in `requirements.txt`.

## Results

These are **v1** results. All runs were scored on the same held-out v1 test set of 602 examples: 411 everyday and 191 academic. About 85% of v1's everyday patterns are synthetic code tokens, and about 1 in 5 everyday descriptions also appear with a different answer. v2 fixes both, so v2 scores are not comparable with these. Each summary file also reports the two academic sources separately (`structured` and `nlrx`); "academic" combines them.

- `compile_rate`: share of predicted regexes that compile with Python's `re`.
- `all_correct_rate`: share of examples where the predicted regex matches every positive string and rejects every negative string.
- `mean_string_accuracy`: average share of an example's strings that the predicted regex classifies correctly.
- `all_correct_ci95`: a 95% bootstrap interval for `all_correct_rate`. It resamples whole pattern groups, because descriptions of the same pattern share their test strings. With 84 NL-RX-Turk examples an interval is about ±10 points wide, so small differences between runs may be noise.

The rates below are the committed v1 summaries. Rescoring the saved v1 base outputs changed 0 predictions, so stripping answer wrappers did not lower the base model's score. Those summaries do not include `all_correct_ci95`. `--rescore` writes `<stem>-rescored-predictions.jsonl` and `<stem>-rescored-summary.json` and does not modify the files it reads.

| Run | Everyday compile | Everyday all-correct | Everyday mean string | Academic compile | Academic all-correct | Academic mean string | Source file |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Base zero-shot | 100.0% | 33.6% | 69.6% | 99.5% | 22.0% | 69.0% | `results/base-zero-shot-summary.json` |
| Base few-shot | 100.0% | 41.4% | 73.3% | 98.4% | 18.8% | 68.0% | `results/base-few-shot-summary.json` |
| LoRA 1k | 99.8% | 62.5% | 81.4% | 91.1% | 45.5% | 74.4% | `results/lora-1000-finetuned-summary.json` |
| LoRA 3k | 100.0% | 69.8% | 85.3% | 83.2% | 49.2% | 70.9% | `results/lora-3000-finetuned-summary.json` |
| LoRA 6k | 100.0% | 71.5% | 85.9% | 91.6% | 64.4% | 82.5% | `results/lora-6000-finetuned-summary.json` |

Figures are the rates in each summary file multiplied by 100 and rounded to one decimal place.

![Everyday all-correct rate against training size for the fine-tuned models, with the base zero-shot and few-shot scores as horizontal lines](results/learning_curve.png)

The chart shows the everyday `all_correct_rate` of the fine-tuned models against training size, with the two base-model scores as reference lines.

## Setup

Use the `.venv` virtual environment. Do not install into the system Python.

Install the dependencies with the commands in step 1 of the [Quick start](#quick-start). Then check that PyTorch sees the GPU:

```bash
.venv/bin/python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

Keep the `+cu130` tag on torch: the file adds `--extra-index-url https://download.pytorch.org/whl/cu130`, and without the tag pip can pick a different CUDA build from PyPI.

### Downloads (once, while online)

- Base model: `.venv/bin/python scripts/download_model.py` saves it to `models/base`.
- Academic data: put the NL-RX-Turk files (`nicholaslocascio/deep-regex`) in `data/raw/nl-rx-turk/` (`src.txt`, `targ.txt`) and the StructuredRegex files (`xiye17/StructuredRegex`) in `data/raw/structured-regex/` (`train.tsv`, `dev.tsv`, `teste.tsv`, `testi.tsv`). There is no download script for these. Get both datasets from their own sources under their own licenses; they are not included in this repository. `scripts/build_data.py` reads these files and stops if they are missing.

After that, the demo is meant to run offline. Training, evaluation, merging and the demo load models with `local_files_only=True` and set `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1`.

## Data

`.venv/bin/python scripts/build_data.py` builds the **v2** dataset. It needs the raw academic files in `data/raw`.

Sources:
- Everyday examples are generated in this project (`regex_demo/everyday.py`). v1 padded them to 1,300 patterns with synthetic `H<n>` hex tokens; v2 adds none (`--everyday-filler N` adds some back).
- Academic examples are converted to Python regexes: NL-RX-Turk by `regex_demo/nlrx.py`, StructuredRegex by `regex_demo/streg.py`. Both converters write compact regexes, such as `[A-Z]{2}[0-9a-z]{3,}` rather than nested `(?:...)` groups.

Checks:
- Every academic conversion is checked against the dataset's own meaning, using a separate matcher (BRICS semantics for NL-RX-Turk, the DSL for StructuredRegex).
- StructuredRegex `and` and `not` are dropped when they are not at the end of the pattern, because Python regexes can't express them exactly there. v1 converted them to regexes that matched the wrong strings.
- Each example gets extra near-miss strings: small edits of its positives, labelled by that ground truth. This takes it to up to 6 positives and 8 negatives (v1 had about 4 and 4), so a wrong regex is less likely to pass.
- Every kept example must compile with `re`, match all its positive strings and reject all its negative strings.
- A description that has incompatible answers (two regexes that disagree on each other's strings) is dropped everywhere it appears. For example, "a VID code" had 18 different answers in v1.
- Drop counts go to `results/v2/data_validation.json`. The same file counts long `<...>` tokens in StructuredRegex that the converter does not know as classes.

Split:
- The split is by pattern group, with seed 13. Everyday groups use `pattern_id`, StructuredRegex groups use `problem_id`, and NL-RX-Turk groups use the gold pattern.
- Groups that share a description move together, so no description appears on both sides.
- Test has 300 everyday and 150 each StructuredRegex and NL-RX-Turk rows. A dev split (100 everyday, 50 + 50 academic) comes from the training side.
- Academic rows fill the rest, so the 6,000-example subset still fits. Everyday is about a sixth of training.

Outputs in `data/v2/`:
- `train.jsonl`, `dev.jsonl` and `test.jsonl`.
- The nested subsets `train_1000.jsonl`, `train_3000.jsonl` and `train_6000.jsonl`.
- `fewshot.json`: six everyday examples from the training split.
- `split_manifest.json`: counts only.

The v1 files (`data/*.jsonl`, `data/split_manifest.json`, `results/data_validation.json`) are left untouched. The v1 manifest has 6,049 training examples and 602 test examples.

## Train and evaluate

Run training and evaluation on an NVIDIA GPU, one GPU job at a time.

```bash
# Base-model baselines
.venv/bin/python scripts/evaluate.py --model base --mode zero-shot
.venv/bin/python scripts/evaluate.py --model base --mode few-shot

# LoRA training (r=16, alpha=32, 3 epochs, batch 16, cosine schedule by default)
.venv/bin/python scripts/train.py --train-size 1000
.venv/bin/python scripts/train.py --train-size 3000
.venv/bin/python scripts/train.py --train-size 6000

# Fine-tuned evaluation
.venv/bin/python scripts/evaluate.py --model lora-1000 --mode finetuned
.venv/bin/python scripts/evaluate.py --model lora-3000 --mode finetuned
.venv/bin/python scripts/evaluate.py --model lora-6000 --mode finetuned

# Learning curve, everyday and academic panels
.venv/bin/python scripts/plot_curve.py

# Score the merged model the demo serves (after merge_model.py)
.venv/bin/python scripts/evaluate.py --model regex-merged --mode finetuned

# Score on the dev split, for choosing settings without touching test
.venv/bin/python scripts/evaluate.py --model lora-1000 --mode finetuned --split dev

# Re-extract and rescore saved model outputs, CPU only, no generation (here for v1)
.venv/bin/python scripts/evaluate.py --dataset v1 --model lora-6000 --mode finetuned --rescore
```

These commands use v2. Add `--dataset v1` to work with the original split and its models.

Training and evaluation share the same prompt (`regex_demo/prompts.py`): a system message asking for only the regex, then `Description: ...`. Few-shot mode adds the six examples from `data/fewshot.json`.

Training:

- Each example is tokenized once. The prompt and the answer are tokenized separately, and only the answer tokens carry a loss.
- The default micro-batch is 16 with no gradient accumulation, which is the same effective batch as the earlier 4 x 4 runs, with gradient checkpointing on.
- Measured peaks on the 24 GB RTX 4090 (`--train-size 1000`):
  - 16 x 1 with checkpointing: 14.35 GiB, the default.
  - 8 x 2 with checkpointing: 11.17 GiB.
  - Without checkpointing (`--no-gradient-checkpointing`), only `--batch-size 4 --grad-accum 4` fits: 16.24 GiB. 16 x 1 and 8 x 2 both run out of memory.
- The learning rate warms up over the first 5% of steps and then follows a cosine decay (`--schedule constant` turns this off).
- `--seed N` trains a repeat run into `models/v2/lora-<size>-seed<N>`.
- With a dev split, the dev loss is printed after each epoch.
- Each adapter folder gets a `train_config.json` with the arguments, step counts and per-epoch training and dev losses.
- The earlier runs used `--batch-size 4 --grad-accum 4 --schedule constant` with checkpointing. Their last accumulation window was also scaled down; that is now fixed.

Evaluation:

- Each predicted regex is scored against the example's positive and negative strings, with a full-string match and a 0.25 s timeout per string.
- It reports the compile rate, the all-correct rate (every string right) with its 95% interval, and the mean per-string accuracy. These are split into everyday, academic, StructuredRegex and NL-RX-Turk, plus the everyday all-correct rate per category.
- Prompts are generated in batches of 32 (`--batch-size`), sorted by length.
- A LoRA adapter is merged into the base weights in memory before generation. `--no-merge-adapter` keeps it separate and adds `-nomerge` to the result file names, because unmerged bf16 generation can give slightly different answers.
- Batched bf16 generation can change a small number of greedy outputs compared with the earlier batch size of 4.
- `--model` takes `base`, or an adapter or full model folder in the dataset's models folder (`models/v2/` or, for v1, `models/`), such as `lora-6000` or `regex-merged`.
- Each run writes `<model>-<mode>-predictions.jsonl` and `<model>-<mode>-summary.json` to the dataset's results folder (`results/v2/` or, for v1, `results/`).
- A `--split dev` run adds `-dev` to those names, and a `--limit N` run adds `-limitN`, so neither overwrites a full test result.
- `--rescore` skips the model: it re-extracts the regex from each saved raw output and scores it again. It writes `<stem>-rescored-predictions.jsonl` and `<stem>-rescored-summary.json`, and does not modify the predictions file or summary it reads. Use it after a change to extraction or scoring.

`plot_curve.py` reads the summaries and writes `learning_curve.png` to the same folder. It has an everyday panel and an academic panel, with interval bars when the summaries have them.

## Merge and demo

```bash
.venv/bin/python scripts/merge_model.py            # merges models/v2/lora-6000 into models/v2/regex-merged
.venv/bin/python scripts/demo.py
```

`merge_model.py --adapter <name>` picks a different adapter. Until v2 is trained, run both commands with `--dataset v1` to use the v1 adapter in `models/`. The merged model is saved in standard Hugging Face format (safetensors).

The Gradio demo binds to `127.0.0.1:7860` with sharing and analytics off. Reach it through an SSH tunnel, for example `ssh -L 7860:127.0.0.1:7860 <user>@<host>`.

## Layout

| Path | Contents |
| --- | --- |
| `regex_demo/` | Everyday data generator, dataset converters, prompt and extraction, matching and scoring, summary statistics, training helpers |
| `scripts/` | Data build, model download, training, evaluation, plotting, merge, demo |
| `tests/` | Unit tests for extraction, scoring, summary statistics, training helpers, both converters, near-miss strings and the split (CPU only) |
| `data/` | v1 few-shot set and split manifest (tracked). v2's few-shot file and split manifest are not committed; `scripts/build_data.py` writes them under `data/v2/`. Raw downloads and JSONL splits are ignored |
| `results/` | v1 results; v2 results in `results/v2/`. Each has data-validation counts, one aggregate summary per evaluation run (`*-summary.json`: compile rate, all-correct rate and mean per-string accuracy by split), and the learning-curve chart. Per-example prediction files (`*-predictions.jsonl`) are written locally by evaluation but are gitignored and not committed. |
| `models/`, `logs/` | Local only, ignored. v2 adapters and merged model go in `models/v2/` |
| `AGENTS.md` | Working notes for coding agents (GPU job rules, data rules, offline requirement) |

## Dataset licensing

Academic examples come from NL-RX-Turk (`nicholaslocascio/deep-regex`) and StructuredRegex (`xiye17/StructuredRegex`). Check each dataset's own license before use. Neither dataset may be republished from this repo, including raw files, converted or split data, and per-example predictions.

## License

The code in this repository is under the MIT license. See [LICENSE](LICENSE). The academic datasets above keep their own licenses.

## Tests

Unit tests cover regex extraction, scoring, the confidence intervals, the training helpers, both dataset converters (checked against their reference matchers on random patterns), the near-miss strings and the split rules. They need no GPU, model or dataset. Run them from the repository root:

```bash
.venv/bin/python -m unittest discover -s tests
```

CI runs a gitleaks secret scan only.
