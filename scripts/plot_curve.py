"""Plot everyday test score against training size."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def load_score(name):
    path = RESULTS / f"{name}-summary.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    return data["everyday"]["all_correct_rate"]


def main():
    sizes = [1000, 3000, 6000]
    scores = [load_score(f"lora-{size}-finetuned") for size in sizes]
    base = load_score("base-zero-shot")
    few = load_score("base-few-shot")

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(sizes, scores, marker="o", label="fine-tuned")
    ax.axhline(base, linestyle="--", label="base zero-shot")
    ax.axhline(few, linestyle=":", label="base few-shot")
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
    print(json.dumps({"sizes": sizes, "scores": scores, "zero_shot": base, "few_shot": few}))


if __name__ == "__main__":
    main()
