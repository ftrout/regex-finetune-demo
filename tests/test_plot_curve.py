import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

try:
    import plot_curve
except ImportError:  # matplotlib is in requirements.txt; skip only outside the project venv
    plot_curve = None


@unittest.skipIf(plot_curve is None, "matplotlib is not installed")
class PlotCurveTest(unittest.TestCase):
    def test_missing_summaries_name_the_commands(self):
        with tempfile.TemporaryDirectory() as tmp:
            results = Path(tmp)
            (results / "base-zero-shot-summary.json").write_text("{}", encoding="utf-8")
            argv = ["plot_curve.py", "--dataset", "v2"]
            with patch.object(plot_curve, "results_dir", lambda dataset: results), patch.object(sys, "argv", argv):
                with self.assertRaises(SystemExit) as caught:
                    plot_curve.main()
        message = str(caught.exception)
        self.assertIn("4 of the summaries", message)
        self.assertIn("scripts/evaluate.py --model base --mode few-shot", message)
        self.assertIn("scripts/evaluate.py --model lora-6000 --mode finetuned", message)
        self.assertNotIn("--mode zero-shot", message)

    def test_v1_commands_carry_the_dataset_flag(self):
        with tempfile.TemporaryDirectory() as tmp:
            missing = plot_curve.missing_summaries(Path(tmp), "v1")
        self.assertEqual(len(missing), 5)
        self.assertTrue(all("evaluate.py --dataset v1 " in line for line in missing))


if __name__ == "__main__":
    unittest.main()
