"""Build, validate, and split the regex dataset."""

import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from regex_demo.everyday import everyday_examples
from regex_demo.matching import fullmatch, validate_example
from regex_demo.nlrx import convert_pattern, fullmatch_brics, parse_pattern
from regex_demo.streg import convert_spec, split_examples

DATA = ROOT / "data"
RAW = DATA / "raw"
RESULTS = ROOT / "results"
SEED = 13


def write_jsonl(path, rows):
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def validate_rows(rows, source, drops):
    kept = []
    for row in rows:
        reason = validate_example(row["regex"], row["positives"], row["negatives"])
        if reason is None:
            kept.append(row)
        else:
            drops[source][reason] += 1
    drops[source]["kept"] = len(kept)
    drops[source]["seen"] = len(rows)
    return kept


def load_structured():
    rows = []
    drops = Counter()
    folder = RAW / "structured-regex"
    for name in ["train.tsv", "dev.tsv", "teste.tsv", "testi.tsv"]:
        lines = (folder / name).read_text(encoding="utf-8").splitlines()[1:]
        for index, line in enumerate(lines):
            parts = line.split("\t")
            if len(parts) < 5:
                drops["bad_row"] += 1
                continue
            problem_id, description, spec, pos_field, neg_field = parts[:5]
            description = description.strip()
            if not description:
                drops["empty_description"] += 1
                continue
            try:
                pattern = convert_spec(spec)
            except Exception:
                drops["convert_failed"] += 1
                continue
            positives = split_examples(pos_field)
            negatives = split_examples(neg_field)
            rows.append(
                {
                    "id": f"streg-{problem_id}-{name}-{index}",
                    "group_id": f"streg-{problem_id}",
                    "source": "structured",
                    "category": "academic",
                    "description": description,
                    "regex": pattern,
                    "positives": positives,
                    "negatives": negatives,
                }
            )
    return rows, drops


def candidate_strings(rng, pattern_text):
    alphabet = list("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789")
    words = ["dog", "truck", "ring", "lake", "cat", "red"]
    candidates = ["", "a", "A", "1", "dog", "truck", "ring", "lake", "dogdog", " "]
    for word in words:
        candidates.append(word)
        candidates.append(word + word)
        candidates.append("x" + word)
        candidates.append(word + "1")
    for _ in range(120):
        length = rng.randint(0, 12)
        candidates.append("".join(rng.choice(alphabet) for _ in range(length)))
    for _ in range(40):
        parts = [rng.choice(words + ["a", "Z", "7", " "]) for _ in range(rng.randint(1, 4))]
        candidates.append("".join(parts))
    # Keep order stable while dropping duplicates.
    seen = set()
    unique = []
    for item in candidates:
        if item not in seen:
            seen.add(item)
            unique.append(item)
    return unique


def make_nlrx_examples(node, pattern_text, rng):
    positives = []
    negatives = []
    labeled = []
    for text in candidate_strings(rng, pattern_text):
        try:
            matched = fullmatch_brics(node, text)
        except TimeoutError:
            return None, "brics_timeout"
        labeled.append((text, matched))
        if matched and len(positives) < 6:
            positives.append(text)
        elif (not matched) and len(negatives) < 6:
            negatives.append(text)
        if len(positives) >= 4 and len(negatives) >= 4:
            break
    if len(positives) < 2 or len(negatives) < 2:
        # One more pass with longer strings if the first pass was thin.
        for text in candidate_strings(rng, pattern_text):
            text = text + rng.choice(["", "dog", "1", "Z"])
            try:
                matched = fullmatch_brics(node, text)
            except TimeoutError:
                return None, "brics_timeout"
            labeled.append((text, matched))
            if matched and text not in positives and len(positives) < 6:
                positives.append(text)
            elif (not matched) and text not in negatives and len(negatives) < 6:
                negatives.append(text)
            if len(positives) >= 2 and len(negatives) >= 2:
                break
    if len(positives) < 2 or len(negatives) < 2:
        return None, "missing_examples"
    return (positives, negatives, labeled), None


def load_nlrx(limit_groups=900):
    src = (RAW / "nl-rx-turk" / "src.txt").read_text(encoding="utf-8").splitlines()
    targ = (RAW / "nl-rx-turk" / "targ.txt").read_text(encoding="utf-8").splitlines()
    groups = defaultdict(list)
    for index, (description, pattern) in enumerate(zip(src, targ)):
        groups[pattern].append((index, description.strip()))

    rng = random.Random(SEED)
    pattern_keys = list(groups)
    rng.shuffle(pattern_keys)

    rows = []
    drops = Counter()
    kept_groups = 0
    for pattern in pattern_keys:
        if kept_groups >= limit_groups:
            break
        try:
            node = parse_pattern(pattern)
            converted = convert_pattern(pattern)
        except Exception:
            drops["convert_failed"] += len(groups[pattern])
            continue
        made, reason = make_nlrx_examples(node, pattern, rng)
        if made is None:
            drops[reason] += len(groups[pattern])
            continue
        positives, negatives, labeled = made
        agree = True
        for text, expected in labeled:
            got = fullmatch(converted, text)
            if got is None or bool(got) != bool(expected):
                agree = False
                break
        if not agree:
            drops["conversion_mismatch"] += len(groups[pattern])
            continue
        group_rows = []
        for index, description in groups[pattern]:
            if not description:
                drops["empty_description"] += 1
                continue
            group_rows.append(
                {
                    "id": f"nlrx-{index}",
                    "group_id": f"nlrx-{pattern}",
                    "source": "nlrx",
                    "category": "academic",
                    "description": description,
                    "regex": converted,
                    "positives": positives,
                    "negatives": negatives,
                }
            )
        if not group_rows:
            continue
        rows.extend(group_rows)
        kept_groups += 1
    drops["groups_kept_before_validation"] = kept_groups
    return rows, drops


def choose_academic(structured, nlrx, target=2100):
    """Keep whole groups, mixing both academic sources, up to about target examples."""
    rng = random.Random(SEED)

    def by_group(rows):
        groups = defaultdict(list)
        for row in rows:
            groups[row["group_id"]].append(row)
        keys = list(groups)
        rng.shuffle(keys)
        return groups, keys

    st_groups, st_keys = by_group(structured)
    nl_groups, nl_keys = by_group(nlrx)
    chosen = []
    # Aim for a mix, filling from the other source if one runs out.
    targets = [("structured", st_groups, st_keys, target // 2), ("nlrx", nl_groups, nl_keys, target - target // 2)]
    leftovers = []
    for _name, groups, keys, want in targets:
        taken = 0
        for key in keys:
            if taken >= want:
                leftovers.append(groups[key])
                continue
            chosen.extend(groups[key])
            taken += len(groups[key])
    if len(chosen) < target:
        for group in leftovers:
            if len(chosen) >= target:
                break
            chosen.extend(group)
    return chosen


def split_rows(rows, test_target=600):
    rng = random.Random(SEED)
    groups = defaultdict(list)
    for row in rows:
        groups[row["group_id"]].append(row)

    by_source = defaultdict(list)
    for key, items in groups.items():
        by_source[items[0]["source"]].append(key)
    for source in by_source:
        rng.shuffle(by_source[source])

    total = len(rows)
    test_keys = set()
    test_count = 0
    # Hold out about the same fraction from each source until the test set is near 600.
    for source, keys in by_source.items():
        source_total = sum(len(groups[key]) for key in keys)
        want = round(test_target * source_total / total) if total else 0
        taken = 0
        for key in keys:
            if taken >= want or test_count >= test_target + 40:
                break
            test_keys.add(key)
            taken += len(groups[key])
            test_count += len(groups[key])

    # If still short, add more groups.
    if test_count < test_target - 40:
        remaining = [key for key in groups if key not in test_keys]
        rng.shuffle(remaining)
        for key in remaining:
            if test_count >= test_target:
                break
            test_keys.add(key)
            test_count += len(groups[key])

    train = []
    test = []
    for row in rows:
        if row["group_id"] in test_keys:
            test.append(row)
        else:
            train.append(row)
    return train, test, sorted(test_keys)


def nested_subsets(train):
    rng = random.Random(SEED + 1)
    groups = defaultdict(list)
    for row in train:
        groups[row["group_id"]].append(row)
    keys = list(groups)
    rng.shuffle(keys)

    ordered = []
    for key in keys:
        ordered.extend(groups[key])

    def take(limit):
        if len(ordered) <= limit:
            return list(ordered)
        # Take whole groups until adding the next group would pass the limit,
        # then stop near the requested size.
        chosen = []
        index = 0
        while index < len(ordered) and len(chosen) < limit:
            key = ordered[index]["group_id"]
            group = []
            while index < len(ordered) and ordered[index]["group_id"] == key:
                group.append(ordered[index])
                index += 1
            if chosen and len(chosen) + len(group) > limit + 20:
                break
            chosen.extend(group)
            if len(chosen) >= limit:
                break
        return chosen

    return {
        1000: take(1000),
        3000: take(3000),
        6000: take(6000),
    }


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)
    DATA.mkdir(parents=True, exist_ok=True)
    drops = defaultdict(Counter)

    everyday_raw = everyday_examples(SEED)
    everyday = validate_rows(everyday_raw, "everyday", drops)
    drops["everyday"]["generated"] = len(everyday_raw)
    drops["everyday"]["patterns"] = len({row["group_id"] for row in everyday_raw})

    structured_raw, structured_prep = load_structured()
    drops["structured"].update(structured_prep)
    structured = validate_rows(structured_raw, "structured", drops)
    drops["structured"]["converted"] = len(structured_raw)

    print("converting NL-RX-Turk...", flush=True)
    nlrx_raw, nlrx_prep = load_nlrx()
    drops["nlrx"].update(nlrx_prep)
    nlrx = validate_rows(nlrx_raw, "nlrx", drops)
    drops["nlrx"]["converted"] = len(nlrx_raw)

    academic = choose_academic(structured, nlrx, target=2100)
    all_rows = everyday + academic
    train, test, test_keys = split_rows(all_rows, test_target=600)
    subsets = nested_subsets(train)

    write_jsonl(DATA / "train.jsonl", train)
    write_jsonl(DATA / "test.jsonl", test)
    for size, rows in subsets.items():
        write_jsonl(DATA / f"train_{size}.jsonl", rows)

    # Few-shot examples come only from the training split, one per everyday category.
    fewshot = []
    seen_categories = set()
    for category in ["postal", "date", "phone", "color", "email", "money"]:
        for row in train:
            if row["source"] != "everyday" or row["category"] != category:
                continue
            if category in seen_categories:
                continue
            fewshot.append({"description": row["description"], "regex": row["regex"]})
            seen_categories.add(category)
            break
    (DATA / "fewshot.json").write_text(json.dumps(fewshot, indent=2), encoding="utf-8")

    manifest = {
        "seed": SEED,
        "train": len(train),
        "test": len(test),
        "everyday_validated": len(everyday),
        "structured_validated": len(structured),
        "nlrx_validated": len(nlrx),
        "academic_selected": len(academic),
        "academic_selected_by_source": dict(Counter(row["source"] for row in academic)),
        "train_by_source": dict(Counter(row["source"] for row in train)),
        "test_by_source": dict(Counter(row["source"] for row in test)),
        "subset_sizes": {str(size): len(rows) for size, rows in subsets.items()},
        "test_groups": len(test_keys),
        "train_groups": len({row["group_id"] for row in train}),
    }
    (DATA / "split_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    report = {
        "drops": {source: dict(counts) for source, counts in drops.items()},
        "manifest": manifest,
    }
    (RESULTS / "data_validation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
