import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import regex

from regex_demo.nlrx import class_body, convert_pattern, fullmatch_brics, parse_pattern, sample_string


class NlrxTest(unittest.TestCase):
    def test_compact_output(self):
        self.assertEqual(convert_pattern("(.*ring.*)"), ".*ring.*")
        self.assertEqual(convert_pattern("([a-z])+"), "[a-z]+")
        self.assertEqual(convert_pattern("((dog)|(truck)){2,}"), "(?:dog|truck){2,}")
        self.assertEqual(class_body(set("abcdx-")), r"\-a-dx")

    def test_samples_match_for_exact_patterns(self):
        rng = random.Random(3)
        for pattern in ["((dog)|(truck)){2,}", "([A-Z])+[0-9]{2}", "(.*ring.*)", "[^a-z]?dog"]:
            node = parse_pattern(pattern)
            for _ in range(20):
                self.assertTrue(fullmatch_brics(node, sample_string(node, rng)), pattern)

    def test_conversion_agrees_with_brics_without_intersections(self):
        rng = random.Random(11)
        atoms = ["dog", "truck", "[0-9]", "[A-Z]", "[a-z]", "[AEIOUaeiou]", "[^a-z]", "."]

        def build(depth):
            if depth == 0:
                return rng.choice(atoms)
            kind = rng.randrange(4)
            if kind == 0:
                return f"({build(depth - 1)})({build(depth - 1)})"
            if kind == 1:
                return f"(({build(depth - 1)})|({build(depth - 1)}))"
            if kind == 2:
                return f"({build(depth - 1)}){rng.choice(['*', '+', '?', '{2}', '{2,}', '{1,3}'])}"
            return f"(.*{build(depth - 1)}.*)"

        for _ in range(200):
            pattern = build(rng.randint(1, 3))
            node = parse_pattern(pattern)
            compiled = regex.compile(convert_pattern(pattern))
            for _ in range(15):
                text = "".join(rng.choice(["dog", "truck", "a", "Z", "7", " "]) for _ in range(rng.randint(0, 4)))
                self.assertEqual(compiled.fullmatch(text) is not None, fullmatch_brics(node, text), (pattern, text))

    def test_complement(self):
        node = parse_pattern("~(.*dog.*)")
        self.assertFalse(fullmatch_brics(node, "a dog"))
        self.assertTrue(fullmatch_brics(node, "a cat"))


if __name__ == "__main__":
    unittest.main()
