import json
import subprocess
import sys
import tempfile
import unittest
from io import StringIO
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import evaluate

from regex_demo.jsonl import load_jsonl, write_jsonl

ROW = {
    "id": "e1",
    "group_id": "g1",
    "source": "everyday",
    "category": "postal",
    "description": "five digits",
    "regex": r"\d{5}",
    "positives": ["12345"],
    "negatives": ["1234"],
}


def prediction(raw):
    return {"id": "e1", "raw": raw, "predicted": "OLD"}


class RescoreTest(unittest.TestCase):
    def run_rescore(self, data, results):
        argv = [
            "evaluate.py",
            "--dataset",
            "v1",
            "--model",
            "base",
            "--mode",
            "zero-shot",
            "--rescore",
        ]
        with (
            patch.object(evaluate, "data_dir", lambda dataset: data),
            patch.object(evaluate, "results_dir", lambda dataset: results),
            patch.object(sys, "argv", argv),
            patch("sys.stdout", StringIO()),
        ):
            evaluate.main()

    def test_rescore_does_not_overwrite_its_input(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = root / "data"
            results = root / "results"
            data.mkdir()
            results.mkdir()
            write_jsonl(data / "test.jsonl", [ROW])
            source = results / "base-zero-shot-predictions.jsonl"
            write_jsonl(source, [prediction(r"'\d{5}'")])
            summary = results / "base-zero-shot-summary.json"
            summary.write_text('{"generation": {"batch_size": 4}}\n', encoding="utf-8")
            original_pred = source.read_bytes()
            original_summary = summary.read_bytes()

            self.run_rescore(data, results)

            self.assertEqual(source.read_bytes(), original_pred)
            self.assertEqual(summary.read_bytes(), original_summary)
            rescored_path = results / "base-zero-shot-rescored-predictions.jsonl"
            rescored = load_jsonl(rescored_path)
            self.assertEqual(rescored[0]["raw"], r"'\d{5}'")
            self.assertEqual(rescored[0]["predicted"], r"\d{5}")
            saved = json.loads((results / "base-zero-shot-rescored-summary.json").read_text(encoding="utf-8"))
            self.assertEqual(saved["generation"], {"batch_size": 4})
            self.assertFalse(rescored_path.samefile(source))

    def test_rescore_does_not_follow_a_symlink_to_its_input(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = root / "data"
            results = root / "results"
            outside = root / "outside"
            data.mkdir()
            results.mkdir()
            outside.mkdir()
            write_jsonl(data / "test.jsonl", [ROW])
            real = outside / "predictions.jsonl"
            write_jsonl(real, [prediction(r"\d{5}")])
            real_summary = outside / "summary.json"
            real_summary.write_text("{}\n", encoding="utf-8")
            (results / "base-zero-shot-predictions.jsonl").symlink_to(real)
            (results / "base-zero-shot-summary.json").symlink_to(real_summary)
            (results / "base-zero-shot-rescored-predictions.jsonl").symlink_to(real)
            (results / "base-zero-shot-rescored-summary.json").symlink_to(real_summary)
            original_pred = real.read_bytes()
            original_summary = real_summary.read_bytes()

            with self.assertRaises((SystemExit, OSError)):
                self.run_rescore(data, results)

            self.assertEqual(real.read_bytes(), original_pred)
            self.assertEqual(real_summary.read_bytes(), original_summary)

    def test_missing_split_names_the_build_command(self):
        with tempfile.TemporaryDirectory() as tmp:
            argv = ["evaluate.py", "--dataset", "v2", "--model", "base", "--mode", "zero-shot"]
            with patch.object(evaluate, "data_dir", lambda dataset: Path(tmp)), patch.object(sys, "argv", argv):
                with self.assertRaises(SystemExit) as caught:
                    evaluate.main()
        message = str(caught.exception)
        self.assertIn(".venv/bin/python scripts/build_data.py", message)
        v1 = evaluate.missing_split_message(Path("data/test.jsonl"), "v1")
        self.assertIn(".venv/bin/python scripts/build_data.py", v1)
        self.assertIn("does not build the v1 split", v1)

    def test_rescore_help_names_the_files_it_writes(self):
        proc = subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "evaluate.py"), "--help"],
            check=True,
            capture_output=True,
            text=True,
        )
        # argparse breaks help text at hyphens, so rejoin those breaks first.
        help_text = " ".join(proc.stdout.split()).replace("- ", "-")
        self.assertIn("<stem>-rescored-predictions.jsonl", help_text)
        self.assertIn("<stem>-rescored-summary.json", help_text)
        self.assertIn("does not modify the files it reads", help_text)


if __name__ == "__main__":
    unittest.main()
