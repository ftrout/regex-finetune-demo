import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from regex_demo.prompts import extract_regex


class ExtractRegexTest(unittest.TestCase):
    def check(self, raw, expected):
        self.assertEqual(extract_regex(raw), expected, msg=f"input {raw!r}")

    def test_plain_answer_unchanged(self):
        self.check(r"\d{5}", r"\d{5}")
        self.check(r"^\d{5}$", r"^\d{5}$")

    def test_code_fence(self):
        self.check("```python\n\\d{5}\n```", r"\d{5}")
        self.check("```\n\\d{5}\n```", r"\d{5}")

    def test_quotes_and_backticks(self):
        self.check(r"`\d{5}`", r"\d{5}")
        self.check(r"'\d{5}'", r"\d{5}")
        self.check(r'"\d{5}"', r"\d{5}")

    def test_raw_string_literal(self):
        self.check(r'r"\d{5}"', r"\d{5}")
        self.check(r"r'\d{5}'", r"\d{5}")
        self.check(r"`r'\d{5}'`", r"\d{5}")

    def test_label_prefix(self):
        self.check(r"Regex: \d{5}", r"\d{5}")
        self.check(r"Regular expression: `\d{5}`", r"\d{5}")
        self.check(r"pattern: r'\d{5}'", r"\d{5}")

    def test_quotes_that_belong_to_the_pattern_are_kept(self):
        self.check(r'"[^"]*"', r'"[^"]*"')
        self.check(r"'[^']+'", r"'[^']+'")

    def test_first_nonempty_line(self):
        self.check("\n\\d{5}\nThis matches five digits.", r"\d{5}")

    def test_empty(self):
        self.check(None, "")
        self.check("", "")


if __name__ == "__main__":
    unittest.main()
