"""Plot everyday test score against training size."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def load_everyday(name):
    """Return (all-correct rate, 95% interval or None) for the everyday split."""
    path = RESULTS / f"{name}-summary.json"
    data = json.loads(path.read_text(encoding="utf-8"))["everyday"]
    return data["all_correct_rate"], data.get("all_correct_ci95")


def main():
    sizes = [1000, 3000, 6000]
    tuned = [load_everyday(f"lora-{size}-finetuned") for size in sizes]
    scores = [score for score, _ in tuned]
    base, base_ci = load_everyday("base-zero-shot")
    few, few_ci = load_everyday("base-few-shot")

    fig, ax = plt.subplots(figsize=(7, 4.5))
    if all(ci is not None for _, ci in tuned):
        yerr = [[score - ci[0] for score, ci in tuned], [ci[1] - score for score, ci in tuned]]
        ax.errorbar(sizes, scores, yerr=yerr, marker="o", capsize=4, color="tab:blue", label="fine-tuned (95% interval)")
    else:
        ax.plot(sizes, scores, marker="o", color="tab:blue", label="fine-tuned")
    base_line = ax.axhline(base, linestyle="--", color="tab:gray", label="base zero-shot")
    few_line = ax.axhline(few, linestyle=":", color="tab:orange", label="base few-shot")
    for ci, line in [(base_ci, base_line), (few_ci, few_line)]:
        if ci is not None:
            ax.axhspan(ci[0], ci[1], color=line.get_color(), alpha=0.08, linewidth=0)
    ax.set_xlabel("Training examples")
    ax.set_ylabel("Everyday all-correct rate")
    ax.set_title("Test score against training size")
    ax.set_xticks(sizes)
    ax.set_ylim(0, 1)
    ax.legend()
    fig.tight_layout()
    out = RESULTS / "learning_curve.png"
    fig.savefig(out, dpi=140)
    print(f"wrote {out}")
    print(
        json.dumps(
            {
                "sizes": sizes,
                "scores": scores,
                "intervals": [ci for _, ci in tuned],
                "zero_shot": base,
                "few_shot": few,
            }
        )
    )


if __name__ == "__main__":
    main()
