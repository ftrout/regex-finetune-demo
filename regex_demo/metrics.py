"""Summary statistics for evaluation records, with confidence intervals."""

import random
from collections import defaultdict

BOOTSTRAP_SAMPLES = 1000
BOOTSTRAP_SEED = 13

# Name of each summary split and the sources it covers. None means every record.
SPLITS = {
    "everyday": {"everyday"},
    "academic": {"structured", "nlrx"},
    "structured": {"structured"},
    "nlrx": {"nlrx"},
    "overall": None,
}


def group_bootstrap_ci(records, key, samples=BOOTSTRAP_SAMPLES, seed=BOOTSTRAP_SEED, level=0.95):
    """Percentile bootstrap interval for the mean of `key`, resampling whole pattern groups.

    Descriptions of the same pattern share its test strings, so their results are
    correlated. Resampling by group rather than by row keeps the interval honest.
    Returns [low, high], or None when there are fewer than two groups.
    """
    totals = defaultdict(lambda: [0.0, 0])
    for record in records:
        entry = totals[record["group_id"]]
        entry[0] += float(record[key])
        entry[1] += 1
    groups = list(totals.values())
    count = len(groups)
    if count < 2:
        return None
    rng = random.Random(seed)
    stats = []
    for _ in range(samples):
        value_sum = 0.0
        row_count = 0
        for _ in range(count):
            group_sum, group_rows = groups[rng.randrange(count)]
            value_sum += group_sum
            row_count += group_rows
        stats.append(value_sum / row_count)
    stats.sort()
    tail = (1.0 - level) / 2.0
    low = stats[int(round(tail * (samples - 1)))]
    high = stats[int(round((1.0 - tail) * (samples - 1)))]
    return [low, high]


def summarize(records, sources=None):
    chosen = records if sources is None else [r for r in records if r["source"] in sources]
    if not chosen:
        return {"n": 0}
    n = len(chosen)
    summary = {
        "n": n,
        "groups": len({r["group_id"] for r in chosen}),
        "compile_rate": sum(r["compiles"] for r in chosen) / n,
        "all_correct_rate": sum(r["all_correct"] for r in chosen) / n,
        "mean_string_accuracy": sum(r["string_accuracy"] for r in chosen) / n,
        "timeouts": sum(r["timeouts"] for r in chosen),
    }
    summary["all_correct_ci95"] = group_bootstrap_ci(chosen, "all_correct")
    return summary


def by_category(records, source="everyday"):
    """All-correct rate per category for one source. No intervals: most categories are small."""
    buckets = defaultdict(list)
    for record in records:
        if record["source"] == source:
            buckets[record.get("category", "unknown")].append(record)
    result = {}
    for category in sorted(buckets, key=lambda name: (-len(buckets[name]), name)):
        rows = buckets[category]
        result[category] = {
            "n": len(rows),
            "all_correct_rate": sum(r["all_correct"] for r in rows) / len(rows),
        }
    return result


def build_summary(records):
    summary = {name: summarize(records, sources) for name, sources in SPLITS.items()}
    summary["everyday_by_category"] = by_category(records, "everyday")
    return summary
