"""Plot test score against training size, for everyday and academic examples."""

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from regex_demo.paths import add_dataset_argument, results_dir

SIZES = [1000, 3000, 6000]
PANELS = [("everyday", "Everyday"), ("academic", "Academic (StructuredRegex + NL-RX-Turk)")]


def load_split(results, name, split):
    """Return (all-correct rate, 95% interval or None) for one split of a summary."""
    data = json.loads((results / f"{name}-summary.json").read_text(encoding="utf-8"))[split]
    return data["all_correct_rate"], data.get("all_correct_ci95")


def draw_panel(ax, results, split, title):
    tuned = [load_split(results, f"lora-{size}-finetuned", split) for size in SIZES]
    scores = [score for score, _ in tuned]
    if all(ci is not None for _, ci in tuned):
        yerr = [[score - ci[0] for score, ci in tuned], [ci[1] - score for score, ci in tuned]]
        ax.errorbar(SIZES, scores, yerr=yerr, marker="o", capsize=4, color="tab:blue", label="fine-tuned (95% interval)")
    else:
        ax.plot(SIZES, scores, marker="o", color="tab:blue", label="fine-tuned")
    refs = {}
    for name, style, color, label in [
        ("base-zero-shot", "--", "tab:gray", "base zero-shot"),
        ("base-few-shot", ":", "tab:orange", "base few-shot"),
    ]:
        score, ci = load_split(results, name, split)
        ax.axhline(score, linestyle=style, color=color, label=label)
        if ci is not None:
            ax.axhspan(ci[0], ci[1], color=color, alpha=0.08, linewidth=0)
        refs[name] = score
    ax.set_title(title)
    ax.set_xlabel("Training examples")
    ax.set_xticks(SIZES)
    ax.set_ylim(0, 1)
    return {"scores": scores, "intervals": [ci for _, ci in tuned], **refs}


def missing_summaries(results, dataset):
    """Commands for the summaries the plot needs but cannot find."""
    flag = "" if dataset == "v2" else f" --dataset {dataset}"
    needed = [("base-zero-shot", "--model base --mode zero-shot"), ("base-few-shot", "--model base --mode few-shot")]
    needed += [(f"lora-{size}-finetuned", f"--model lora-{size} --mode finetuned") for size in SIZES]
    return [
        f".venv/bin/python scripts/evaluate.py{flag} {args}"
        for name, args in needed
        if not (results / f"{name}-summary.json").exists()
    ]


def main():
    parser = argparse.ArgumentParser()
    add_dataset_argument(parser)
    args = parser.parse_args()
    results = results_dir(args.dataset)
    missing = missing_summaries(results, args.dataset)
    if missing:
        raise SystemExit(
            f"{len(missing)} of the summaries the plot needs are missing from {results}. Run:\n  "
            + "\n  ".join(missing)
        )

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
    printed = {"dataset": args.dataset, "sizes": SIZES}
    for ax, (split, title) in zip(axes, PANELS):
        printed[split] = draw_panel(ax, results, split, title)
    axes[0].set_ylabel("All-correct rate")
    handles, labels = axes[0].get_legend_handles_labels()
    # Below the panels, so it never covers a line or an interval band.
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), frameon=False)
    fig.suptitle("Test score against training size")
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    out = results / "learning_curve.png"
    fig.savefig(out, dpi=140)
    print(f"wrote {out}")
    print(json.dumps(printed))


if __name__ == "__main__":
    main()
