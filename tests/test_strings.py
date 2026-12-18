import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import regex

from regex_demo.strings import augment, mutations


def truth(pattern):
    compiled = regex.compile(pattern)
    return lambda text: compiled.fullmatch(text) is not None


class StringsTest(unittest.TestCase):
    def test_mutations_are_distinct_near_misses(self):
        found = mutations("AB-1234", random.Random(0), 10)
        self.assertEqual(len(found), len(set(found)))
        self.assertNotIn("AB-1234", found)
        self.assertTrue(all(abs(len(text) - 7) <= 1 for text in found))

    def test_augment_labels_with_truth_and_keeps_originals(self):
        pattern = r"[A-Z]{2}-\d{4}"
        positives, negatives = augment(["AB-1234", "ZZ-0000"], ["AB1234", "ab-1234"], truth(pattern), seed="x")
        self.assertEqual(positives[:2], ["AB-1234", "ZZ-0000"])
        self.assertEqual(negatives[:2], ["AB1234", "ab-1234"])
        self.assertGreater(len(negatives), 2)
        check = truth(pattern)
        self.assertTrue(all(check(text) for text in positives))
        self.assertFalse(any(check(text) for text in negatives))
        self.assertLessEqual(len(positives), 6)
        self.assertLessEqual(len(negatives), 8)

    def test_augment_is_repeatable_and_skips_unlabelled(self):
        label = lambda text: None if "7" in text else text.isdigit()
        first = augment(["1234"], ["abcd"], label, seed="row-1")
        self.assertEqual(first, augment(["1234"], ["abcd"], label, seed="row-1"))
        self.assertFalse(any("7" in text for text in first[0][1:] + first[1][1:]))


if __name__ == "__main__":
    unittest.main()
