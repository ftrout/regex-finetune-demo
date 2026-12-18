import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from regex_demo.metrics import build_summary, group_bootstrap_ci, summarize


def record(group, correct, source="everyday", category="date"):
    return {
        "group_id": group,
        "source": source,
        "category": category,
        "compiles": True,
        "all_correct": correct,
        "string_accuracy": 1.0 if correct else 0.5,
        "timeouts": 0,
    }


class MetricsTest(unittest.TestCase):
    def test_interval_contains_rate_and_is_deterministic(self):
        records = [record(f"g{i}", i % 3 != 0) for i in range(60)]
        low, high = group_bootstrap_ci(records, "all_correct")
        rate = sum(r["all_correct"] for r in records) / len(records)
        self.assertLess(low, rate)
        self.assertGreater(high, rate)
        self.assertEqual([low, high], group_bootstrap_ci(records, "all_correct"))

    def test_constant_result_gives_zero_width(self):
        records = [record(f"g{i}", True) for i in range(10)]
        self.assertEqual(group_bootstrap_ci(records, "all_correct"), [1.0, 1.0])

    def test_one_group_gives_no_interval(self):
        records = [record("g0", True), record("g0", False)]
        self.assertIsNone(group_bootstrap_ci(records, "all_correct"))

    def test_grouping_widens_interval(self):
        # Same per-row results, but clustered into few groups: the interval must widen.
        spread = [record(f"g{i}", i < 20) for i in range(40)]
        clustered = [record(f"g{i // 10}", i < 20) for i in range(40)]
        width = lambda ci: ci[1] - ci[0]
        self.assertGreater(
            width(group_bootstrap_ci(clustered, "all_correct")),
            width(group_bootstrap_ci(spread, "all_correct")),
        )

    def test_summary_shape(self):
        records = [record("a", True), record("b", False), record("c", True, source="nlrx", category="academic")]
        summary = build_summary(records)
        self.assertEqual(summary["everyday"]["n"], 2)
        self.assertEqual(summary["academic"]["n"], 1)
        self.assertEqual(summary["structured"], {"n": 0})
        self.assertEqual(summary["overall"]["groups"], 3)
        self.assertEqual(summary["everyday_by_category"], {"date": {"n": 2, "all_correct_rate": 0.5}})
        self.assertEqual(summarize(records)["all_correct_rate"], 2 / 3)


if __name__ == "__main__":
    unittest.main()
