import sys
import tempfile
import unittest
from collections import Counter, defaultdict
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import build_data


def row(rid, group, description, pattern, positives, negatives, source="everyday"):
    return {
        "id": rid,
        "group_id": group,
        "source": source,
        "category": "test",
        "description": description,
        "regex": pattern,
        "positives": positives,
        "negatives": negatives,
    }


class AmbiguityTest(unittest.TestCase):
    def test_incompatible_answers_are_dropped(self):
        rows = [
            row("a", "g1", "a VID code", r"VID-\d{5}", ["VID-12345"], ["VID-1234"]),
            row("b", "g2", "A VID  code.", r"VID-\d{4}", ["VID-1234"], ["VID-12345"]),
            row("c", "g3", "five digits", r"\d{5}", ["12345"], ["1234"]),
        ]
        drops = defaultdict(Counter)
        kept, count = build_data.drop_ambiguous(rows, drops)
        self.assertEqual([r["id"] for r in kept], ["c"])
        self.assertEqual(count, 1)
        self.assertEqual(drops["everyday"]["ambiguous_description"], 2)

    def test_equivalent_answers_are_kept(self):
        rows = [
            row("a", "g1", "five digits", r"\d{5}", ["12345"], ["1234"]),
            row("b", "g2", "five digits", r"[0-9]{5}", ["00000"], ["123456"]),
        ]
        kept, count = build_data.drop_ambiguous(rows, defaultdict(Counter))
        self.assertEqual(len(kept), 2)
        self.assertEqual(count, 0)


class SplitTest(unittest.TestCase):
    def make_rows(self):
        rows = []
        for source, groups in [("everyday", 120), ("structured", 60), ("nlrx", 60)]:
            for g in range(groups):
                for d in range(3):
                    rows.append(row(f"{source}-{g}-{d}", f"{source}-{g}", f"{source} {g} wording {d}", "x", ["x"], ["y"], source))
        # Two groups that share a description must land on the same side.
        rows.append(row("shared-1", "everyday-0", "shared wording", "x", ["x"], ["y"]))
        rows.append(row("shared-2", "everyday-1", "shared wording", "x", ["x"], ["y"]))
        return rows

    def test_split_respects_units_and_targets(self):
        rows = self.make_rows()
        test_targets = {"everyday": 60, "structured": 30, "nlrx": 30}
        dev_targets = {"everyday": 15, "structured": 6, "nlrx": 6}
        train, dev, test, largest = build_data.split_rows(rows, test_targets, dev_targets)
        self.assertEqual(len(train) + len(dev) + len(test), len(rows))
        side = {}
        for name, part in [("train", train), ("dev", dev), ("test", test)]:
            for r in part:
                side.setdefault(r["group_id"], set()).add(name)
        self.assertTrue(all(len(sides) == 1 for sides in side.values()))
        self.assertEqual(side["everyday-0"], side["everyday-1"])
        self.assertEqual(largest, 8)
        counts = Counter(r["source"] for r in test)
        for source, want in test_targets.items():
            self.assertGreaterEqual(counts[source], want)
            self.assertLess(counts[source], want + largest)

    def test_split_is_repeatable(self):
        rows = self.make_rows()
        targets = {"everyday": 60}
        first = build_data.split_rows(rows, targets, {})
        second = build_data.split_rows(rows, targets, {})
        self.assertEqual([r["id"] for r in first[2]], [r["id"] for r in second[2]])

    def test_subsets_are_nested_whole_groups(self):
        rows = self.make_rows()
        subsets = build_data.nested_subsets(rows, (60, 300, 600))
        ids = {size: {r["id"] for r in part} for size, part in subsets.items()}
        self.assertTrue(ids[60] <= ids[300] <= ids[600])
        for part in subsets.values():
            groups = {r["group_id"] for r in part}
            self.assertEqual(len(part), sum(1 for r in rows if r["group_id"] in groups))


class ConversionErrorTest(unittest.TestCase):
    def structured_dir(self, root, train_body):
        folder = Path(root) / "structured-regex"
        folder.mkdir(exist_ok=True)
        header = "id\tdescription\tspec\tpos\tneg\n"
        (folder / "train.tsv").write_text(header + train_body, encoding="utf-8")
        for name in ("dev.tsv", "teste.tsv", "testi.tsv"):
            (folder / name).write_text(header, encoding="utf-8")
        return folder

    def test_bad_specs_are_counted_and_other_errors_propagate(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.structured_dir(tmp, "1\thello\tnot a spec\ta\tb\n")
            drops = Counter()
            with patch.object(build_data, "RAW", Path(tmp)):
                rows = build_data.load_structured(drops, defaultdict(Counter))
            self.assertEqual(rows, [])
            self.assertEqual(drops["parse_failed"], 1)

            self.structured_dir(tmp, "1\thello\tnotcc(star(<a>))\ta\tb\n")
            drops = Counter()
            with patch.object(build_data, "RAW", Path(tmp)):
                rows = build_data.load_structured(drops, defaultdict(Counter))
            self.assertEqual(rows, [])
            self.assertEqual(drops["convert_failed"], 1)

            self.structured_dir(tmp, "1\thello\t<num>\ta\tb\n")
            with patch.object(build_data, "RAW", Path(tmp)), patch.object(
                build_data, "parse_spec", side_effect=RuntimeError("bug")
            ):
                with self.assertRaises(RuntimeError):
                    build_data.load_structured(Counter(), defaultdict(Counter))
            with patch.object(build_data, "RAW", Path(tmp)), patch.object(
                build_data, "to_regex", side_effect=RuntimeError("bug")
            ):
                with self.assertRaises(RuntimeError):
                    build_data.load_structured(Counter(), defaultdict(Counter))

    def test_bad_nlrx_patterns_are_counted_and_other_errors_propagate(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "nl-rx-turk"
            folder.mkdir()
            (folder / "src.txt").write_text("say hello\n", encoding="utf-8")
            (folder / "targ.txt").write_text("(\n", encoding="utf-8")
            drops = Counter()
            with patch.object(build_data, "RAW", Path(tmp)):
                rows = build_data.load_nlrx(drops, 10)
            self.assertEqual(rows, [])
            self.assertEqual(drops["convert_failed"], 1)

            with patch.object(build_data, "RAW", Path(tmp)), patch.object(
                build_data, "parse_pattern", side_effect=RuntimeError("bug")
            ):
                with self.assertRaises(RuntimeError):
                    build_data.load_nlrx(Counter(), 10)


if __name__ == "__main__":
    unittest.main()
