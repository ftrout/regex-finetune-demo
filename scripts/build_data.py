"""Build, validate, and split the v2 regex dataset.

Writes data/v2/{train,dev,test}.jsonl, the nested training subsets, the few-shot
examples and the split manifest, and results/v2/data_validation.json. The v1
files under data/ are left alone.
"""

import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from regex_demo.everyday import everyday_examples
from regex_demo.jsonl import write_jsonl
from regex_demo.matching import compile_timed, fullmatch_compiled, validate_example
from regex_demo.nlrx import convert_pattern, fullmatch_brics, parse_pattern, sample_string
from regex_demo.paths import RAW, data_dir, results_dir
from regex_demo.streg import UnsupportedSpec, fullmatch_spec, literal_tokens, parse_spec, split_examples, to_regex
from regex_demo.strings import augment, mutations

DATASET = "v2"
SEED = 13
SUBSET_SIZES = (1000, 3000, 6000)
# Test and dev rows per source. Everyday gets half of the test set so its score
# has a usable interval even though it is a smaller share of training.
TEST_TARGETS = {"everyday": 300, "structured": 150, "nlrx": 150}
DEV_TARGETS = {"everyday": 100, "structured": 50, "nlrx": 50}
# Extra rows kept beyond what the largest subset, test and dev need.
SIZE_MARGIN = 150
FEWSHOT_CATEGORIES = ["postal", "date", "phone", "color", "email", "money"]


def regex_truth(pattern):
    compiled = compile_timed(pattern)

    def label(text):
        if compiled is None:
            return None
        return fullmatch_compiled(compiled, text)

    return label


def finalize(row, truth, drops):
    """Validate a row on its own strings, then add labelled near misses.

    The added strings are labelled by `truth`, the source's ground truth. The
    regex must still agree with every string afterwards; if it does not, the
    conversion to Python is wrong for this example and the row is dropped.
    Returns the new row, or None.
    """
    reason = validate_example(row["regex"], row["positives"], row["negatives"])
    if reason is not None:
        drops[reason] += 1
        return None
    positives, negatives = augment(row["positives"], row["negatives"], truth, seed=f"{SEED}-{row['id']}")
    if validate_example(row["regex"], positives, negatives) is not None:
        drops["conversion_mismatch"] += 1
        return None
    return dict(row, positives=positives, negatives=negatives)


def load_everyday(drops, filler):
    raw = everyday_examples(SEED, filler=filler)
    drops["generated"] = len(raw)
    drops["patterns"] = len({row["group_id"] for row in raw})
    kept = []
    for row in raw:
        done = finalize(row, regex_truth(row["regex"]), drops)
        if done is not None:
            kept.append(done)
    drops["kept"] = len(kept)
    return kept


def load_structured(drops, token_stats):
    rows = []
    folder = RAW / "structured-regex"
    for name in ["train.tsv", "dev.tsv", "teste.tsv", "testi.tsv"]:
        lines = (folder / name).read_text(encoding="utf-8").splitlines()[1:]
        for index, line in enumerate(lines):
            drops["seen"] += 1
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
                tree = parse_spec(spec)
            except (ValueError, RecursionError):
                drops["parse_failed"] += 1
                continue
            tokens = literal_tokens(tree)
            for token in tokens:
                token_stats[token]["seen"] += 1
            try:
                pattern = to_regex(tree)
            except UnsupportedSpec as error:
                drops[f"unsupported_{error.reason}"] += 1
                continue
            except (ValueError, RecursionError):
                drops["convert_failed"] += 1
                continue
            row = {
                "id": f"streg-{problem_id}-{name}-{index}",
                "group_id": f"streg-{problem_id}",
                "source": "structured",
                "category": "academic",
                "description": description,
                "regex": pattern,
                "positives": split_examples(pos_field),
                "negatives": split_examples(neg_field),
            }
            done = finalize(row, lambda text, tree=tree: fullmatch_spec(tree, text), drops)
            if done is None:
                for token in tokens:
                    token_stats[token]["dropped"] += 1
                continue
            rows.append(done)
    drops["kept"] = len(rows)
    return rows


def candidate_strings(rng, count=60):
    """Random strings and NL-RX-style word mixes, used as negatives."""
    alphabet = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
    words = ["dog", "truck", "ring", "lake", "cat", "red"]
    candidates = ["", "a", "A", "1", " "]
    for word in words:
        candidates.extend([word, word + word, "x" + word, word + "1"])
    for _ in range(count):
        if rng.random() < 0.5:
            candidates.append("".join(rng.choice(alphabet) for _ in range(rng.randint(1, 12))))
        else:
            candidates.append("".join(rng.choice(words + ["a", "Z", "7", " "]) for _ in range(rng.randint(1, 4))))
    return list(dict.fromkeys(candidates))


def make_nlrx_examples(node, rng):
    """Four positives sampled from the pattern and four negatives, mostly near misses.

    Every string is labelled with the BRICS matcher. Returns
    ((positives, negatives, labelled), None) or (None, reason).
    """
    labelled = {}
    timeouts = 0

    def label(text):
        nonlocal timeouts
        if text not in labelled:
            try:
                labelled[text] = fullmatch_brics(node, text)
            except TimeoutError:
                labelled[text] = None
                timeouts += 1
        return labelled[text]

    positives = []
    for _ in range(60):
        text = sample_string(node, rng)
        if text not in positives and label(text) is True:
            positives.append(text)
            if len(positives) >= 4:
                break
    near = [m for p in positives for m in mutations(p, rng, 6)]
    negatives = []
    for text in near + candidate_strings(rng):
        if text not in negatives and label(text) is False:
            negatives.append(text)
            if len(negatives) >= 4:
                break
    if len(positives) < 2 or len(negatives) < 2:
        return None, "brics_timeout" if timeouts else "missing_examples"
    checked = [(text, value) for text, value in labelled.items() if value is not None]
    return (positives, negatives, checked), None


def load_nlrx(drops, target_rows):
    src = (RAW / "nl-rx-turk" / "src.txt").read_text(encoding="utf-8").splitlines()
    targ = (RAW / "nl-rx-turk" / "targ.txt").read_text(encoding="utf-8").splitlines()
    groups = defaultdict(list)
    for index, (description, pattern) in enumerate(zip(src, targ)):
        groups[pattern].append((index, description.strip()))

    rng = random.Random(SEED)
    pattern_keys = list(groups)
    rng.shuffle(pattern_keys)

    rows = []
    kept_groups = 0
    tried = 0
    for pattern in pattern_keys:
        if len(rows) >= target_rows:
            break
        tried += 1
        members = groups[pattern]
        try:
            node = parse_pattern(pattern)
            converted = convert_pattern(pattern)
        except (ValueError, RecursionError):
            drops["convert_failed"] += len(members)
            continue
        made, reason = make_nlrx_examples(node, rng)
        if made is None:
            drops[reason] += len(members)
            continue
        positives, negatives, checked = made
        compiled = compile_timed(converted)
        if compiled is None or any(fullmatch_compiled(compiled, text) is not value for text, value in checked):
            drops["conversion_mismatch"] += len(members)
            continue

        def truth(text, node=node):
            try:
                return fullmatch_brics(node, text)
            except TimeoutError:
                return None

        group_rows = []
        for index, description in members:
            if not description:
                drops["empty_description"] += 1
                continue
            row = {
                "id": f"nlrx-{index}",
                "group_id": f"nlrx-{pattern}",
                "source": "nlrx",
                "category": "academic",
                "description": description,
                "regex": converted,
                "positives": positives,
                "negatives": negatives,
            }
            done = finalize(row, truth, drops)
            if done is not None:
                group_rows.append(done)
        if group_rows:
            rows.extend(group_rows)
            kept_groups += 1
    drops["patterns_available"] = len(pattern_keys)
    drops["patterns_tried"] = tried
    drops["groups_kept"] = kept_groups
    drops["kept"] = len(rows)
    return rows


def normalize_description(text):
    return " ".join(text.lower().split()).rstrip(".")


def drop_ambiguous(rows, drops):
    """Drop every row whose description also belongs to an incompatible regex.

    Two rows with the same description are compatible when each one's regex gets
    every string of the other right. Otherwise the description has more than one
    correct answer and no model can be scored fairly on it.
    """
    clusters = defaultdict(list)
    for row in rows:
        clusters[normalize_description(row["description"])].append(row)
    compiled = {}
    bad = set()
    for key, members in clusters.items():
        regexes = sorted({row["regex"] for row in members})
        if len(regexes) < 2:
            continue
        for pattern in regexes:
            if pattern not in compiled:
                compiled[pattern] = compile_timed(pattern)
            matcher = compiled[pattern]
            for other in members:
                if other["regex"] == pattern:
                    continue
                agrees = matcher is not None and all(
                    fullmatch_compiled(matcher, text) is True for text in other["positives"]
                ) and all(fullmatch_compiled(matcher, text) is False for text in other["negatives"])
                if not agrees:
                    bad.add(key)
                    break
            if key in bad:
                break
    kept = []
    for row in rows:
        if normalize_description(row["description"]) in bad:
            drops[row["source"]]["ambiguous_description"] += 1
        else:
            kept.append(row)
    return kept, len(bad)


def choose_academic(structured, nlrx, target):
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
    targets = [(st_groups, st_keys, target // 2), (nl_groups, nl_keys, target - target // 2)]
    leftovers = []
    for groups, keys, want in targets:
        taken = 0
        for key in keys:
            if taken >= want:
                leftovers.append(groups[key])
                continue
            chosen.extend(groups[key])
            taken += len(groups[key])
    for group in leftovers:
        if len(chosen) >= target:
            break
        chosen.extend(group)
    return chosen


def split_units(rows):
    """Connected sets of rows that share a pattern group or a description.

    Keeping each set on one side of the split means a description never appears
    in both training and test, even when two groups share it.
    """
    parent = {}

    def find(item):
        parent.setdefault(item, item)
        while parent[item] != item:
            parent[item] = parent[parent[item]]
            item = parent[item]
        return item

    def union(a, b):
        root_a, root_b = find(a), find(b)
        if root_a != root_b:
            parent[root_b] = root_a

    for row in rows:
        union(("group", row["group_id"]), ("description", normalize_description(row["description"])))
    units = defaultdict(list)
    for index, row in enumerate(rows):
        units[find(("group", row["group_id"]))].append(index)
    return sorted(units.values())


def split_rows(rows, test_targets, dev_targets, seed=SEED):
    """Assign whole units to test, dev or train until each source reaches its targets."""
    rng = random.Random(seed)
    units = split_units(rows)
    rng.shuffle(units)
    assigned = {}
    taken = defaultdict(Counter)
    for unit in units:
        source = Counter(rows[i]["source"] for i in unit).most_common(1)[0][0]
        if taken[source]["test"] < test_targets.get(source, 0):
            side = "test"
        elif taken[source]["dev"] < dev_targets.get(source, 0):
            side = "dev"
        else:
            side = "train"
        taken[source][side] += len(unit)
        for i in unit:
            assigned[i] = side
    sides = {"train": [], "dev": [], "test": []}
    for index, row in enumerate(rows):
        sides[assigned[index]].append(row)
    return sides["train"], sides["dev"], sides["test"], max(len(unit) for unit in units)


def nested_subsets(train, sizes, seed=SEED + 1):
    """Nested training subsets, each a prefix of one shuffled order of whole groups."""
    rng = random.Random(seed)
    groups = defaultdict(list)
    for row in train:
        groups[row["group_id"]].append(row)
    keys = list(groups)
    rng.shuffle(keys)

    def take(limit):
        chosen = []
        for key in keys:
            group = groups[key]
            if chosen and len(chosen) + len(group) > limit + 20:
                break
            chosen.extend(group)
            if len(chosen) >= limit:
                break
        return chosen

    return {size: take(size) for size in sizes}


def pick_fewshot(train):
    fewshot = []
    for category in FEWSHOT_CATEGORIES:
        for row in train:
            if row["source"] == "everyday" and row["category"] == category:
                fewshot.append({"description": row["description"], "regex": row["regex"]})
                break
    return fewshot


def string_counts(rows):
    if not rows:
        return {}
    return {
        "mean_positives": round(sum(len(r["positives"]) for r in rows) / len(rows), 2),
        "mean_negatives": round(sum(len(r["negatives"]) for r in rows) / len(rows), 2),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--everyday-filler",
        type=int,
        default=0,
        help="number of synthetic H<n> hex patterns to add to the everyday set (v1 used 670)",
    )
    args = parser.parse_args()

    out_data = data_dir(DATASET)
    out_results = results_dir(DATASET)
    out_data.mkdir(parents=True, exist_ok=True)
    out_results.mkdir(parents=True, exist_ok=True)
    drops = defaultdict(Counter)
    token_stats = defaultdict(Counter)

    print("building everyday examples...", flush=True)
    everyday = load_everyday(drops["everyday"], args.everyday_filler)
    print("converting StructuredRegex...", flush=True)
    structured = load_structured(drops["structured"], token_stats)

    needed = SUBSET_SIZES[-1] + sum(TEST_TARGETS.values()) + sum(DEV_TARGETS.values()) + SIZE_MARGIN
    academic_needed = needed - len(everyday)
    # Load enough NL-RX-Turk for its half of the academic rows, or more if
    # StructuredRegex is short, plus room for the ambiguity filter.
    nlrx_target = int(max(academic_needed - len(structured), academic_needed // 2) * 1.2)
    print(f"converting NL-RX-Turk (target {nlrx_target} rows)...", flush=True)
    nlrx = load_nlrx(drops["nlrx"], nlrx_target)

    pool, ambiguous = drop_ambiguous(everyday + structured + nlrx, drops)
    everyday = [r for r in pool if r["source"] == "everyday"]
    structured = [r for r in pool if r["source"] == "structured"]
    nlrx = [r for r in pool if r["source"] == "nlrx"]
    for name, rows in [("everyday", everyday), ("structured", structured), ("nlrx", nlrx)]:
        drops[name]["after_ambiguity_filter"] = len(rows)

    academic = choose_academic(structured, nlrx, target=needed - len(everyday))
    all_rows = everyday + academic
    train, dev, test, largest_unit = split_rows(all_rows, TEST_TARGETS, DEV_TARGETS)
    if len(train) < SUBSET_SIZES[-1]:
        raise SystemExit(
            f"only {len(train)} training rows after the split; the largest subset needs {SUBSET_SIZES[-1]}. "
            f"everyday {len(everyday)}, structured {len(structured)}, nlrx {len(nlrx)}. "
            "See results/v2/data_validation.json for what was dropped."
        )
    subsets = nested_subsets(train, SUBSET_SIZES)

    write_jsonl(out_data / "train.jsonl", train)
    write_jsonl(out_data / "dev.jsonl", dev)
    write_jsonl(out_data / "test.jsonl", test)
    for size, rows in subsets.items():
        write_jsonl(out_data / f"train_{size}.jsonl", rows)

    # Few-shot examples come only from the training split, one per everyday category.
    fewshot = pick_fewshot(train)
    (out_data / "fewshot.json").write_text(json.dumps(fewshot, indent=2) + "\n", encoding="utf-8")

    manifest = {
        "dataset": DATASET,
        "seed": SEED,
        "everyday_filler": args.everyday_filler,
        "train": len(train),
        "dev": len(dev),
        "test": len(test),
        "everyday_validated": len(everyday),
        "structured_validated": len(structured),
        "nlrx_validated": len(nlrx),
        "academic_selected": len(academic),
        "academic_selected_by_source": dict(Counter(row["source"] for row in academic)),
        "train_by_source": dict(Counter(row["source"] for row in train)),
        "dev_by_source": dict(Counter(row["source"] for row in dev)),
        "test_by_source": dict(Counter(row["source"] for row in test)),
        "test_targets": TEST_TARGETS,
        "dev_targets": DEV_TARGETS,
        "subset_sizes": {str(size): len(rows) for size, rows in subsets.items()},
        "train_groups": len({row["group_id"] for row in train}),
        "dev_groups": len({row["group_id"] for row in dev}),
        "test_groups": len({row["group_id"] for row in test}),
        "largest_split_unit": largest_unit,
        "ambiguous_descriptions_dropped": ambiguous,
        "fewshot_examples": len(fewshot),
        "strings_per_example": {
            source: string_counts([row for row in train + dev + test if row["source"] == source])
            for source in ["everyday", "structured", "nlrx"]
        },
    }
    (out_data / "split_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    report = {
        "drops": {source: dict(counts) for source, counts in drops.items()},
        "structured_literal_tokens": {
            token: dict(counts) for token, counts in sorted(token_stats.items(), key=lambda kv: -kv[1]["seen"])
        },
        "manifest": manifest,
    }
    (out_results / "data_validation.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["drops"], indent=2))
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
