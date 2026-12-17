import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from regex_demo.matching import compile_timed, fullmatch, score_strings, validate_example


class MatchingTest(unittest.TestCase):
    def test_fullmatch(self):
        self.assertIs(fullmatch(r"\d{5}", "02139"), True)
        self.assertIs(fullmatch(r"\d{5}", "021390"), False)
        self.assertIsNone(fullmatch(r"(", "x"))

    def test_score_all_correct(self):
        scored = score_strings(r"\d{5}", ["02139", "12345"], ["1234", "abcde"])
        self.assertEqual(scored, {"compiles": True, "all_correct": True, "string_accuracy": 1.0, "timeouts": 0})

    def test_score_partly_correct(self):
        scored = score_strings(r"\d+", ["02139"], ["1234", "abc"])
        self.assertFalse(scored["all_correct"])
        self.assertAlmostEqual(scored["string_accuracy"], 2 / 3)

    def test_score_does_not_compile(self):
        scored = score_strings("(", ["a"], ["b"])
        self.assertFalse(scored["compiles"])
        self.assertEqual(scored["string_accuracy"], 0.0)

    def test_compile_timed_rejects_bad_patterns_and_lets_other_errors_out(self):
        self.assertIsNone(compile_timed("("))
        self.assertIsNone(compile_timed("a{1,4294967295}"))
        self.assertIsNone(compile_timed("(" * 2000 + "a" + ")" * 2000))
        # A programming error must not look like a pattern that timed out.
        with self.assertRaises(TypeError):
            compile_timed(None)

    def test_score_huge_repeat_does_not_raise(self):
        # `re` raises OverflowError, not re.error, for this. It must count as not
        # compiling rather than crash a long evaluation run.
        scored = score_strings("a{1,4294967295}", ["a"], ["b"])
        self.assertFalse(scored["compiles"])

    def test_score_deep_nesting_does_not_raise(self):
        scored = score_strings("(" * 2000 + "a" + ")" * 2000, ["a"], ["b"])
        self.assertIn("all_correct", scored)

    def test_validate_example(self):
        self.assertIsNone(validate_example(r"\d{5}", ["12345"], ["1234"]))
        self.assertEqual(validate_example(r"\d{5}", ["1234"], ["x"]), "missed_positive")
        self.assertEqual(validate_example(r"\d+", ["1"], ["12"]), "accepted_negative")
        self.assertEqual(validate_example("(", ["a"], ["b"]), "does_not_compile")


if __name__ == "__main__":
    unittest.main()
