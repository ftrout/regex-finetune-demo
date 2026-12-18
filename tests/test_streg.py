import random
import re
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import regex

from regex_demo.streg import UnsupportedSpec, convert_spec, fullmatch_spec, literal_tokens, parse_spec, to_regex

LEAVES = ["<num>", "<cap>", "<low>", "<let>", "<spec>", "<any>", "<a>", "<,>", "<^>", "<]>", "<x>", "const(<ab>)"]
OPS = ["concat", "or", "and", "not", "optional", "star", "repeat", "repeatatleast", "repeatrange",
       "startwith", "endwith", "contain", "notcc"]


def random_spec(rng, depth):
    if depth == 0 or rng.random() < 0.3:
        return rng.choice(LEAVES)
    op = rng.choice(OPS)
    if op in ("concat", "or", "and"):
        return f"{op}({random_spec(rng, depth - 1)},{random_spec(rng, depth - 1)})"
    if op == "notcc":
        return f"notcc({rng.choice(['<num>', '<low>', '<a>', '<any>', '<^>'])})"
    if op in ("repeat", "repeatatleast"):
        return f"{op}({random_spec(rng, depth - 1)},{rng.randint(0, 3)})"
    if op == "repeatrange":
        low = rng.randint(0, 2)
        return f"repeatrange({random_spec(rng, depth - 1)},{low},{low + rng.randint(0, 2)})"
    return f"{op}({random_spec(rng, depth - 1)})"


class ConvertTest(unittest.TestCase):
    def test_converted_regex_agrees_with_reference_matcher(self):
        rng = random.Random(7)
        converted = 0
        for _ in range(600):
            tree = parse_spec(random_spec(rng, rng.randint(1, 4)))
            try:
                pattern = to_regex(tree)
            except UnsupportedSpec:
                continue
            re.compile(pattern)
            compiled = regex.compile(pattern)
            converted += 1
            for _ in range(25):
                text = "".join(rng.choice("aZx09,-^] ") for _ in range(rng.randint(0, 6)))
                self.assertEqual(
                    compiled.fullmatch(text) is not None,
                    fullmatch_spec(tree, text),
                    msg=f"{tree} -> {pattern!r} on {text!r}",
                )
        self.assertGreater(converted, 500)

    def test_and_inside_concat_is_rejected(self):
        # v1 converted this to a regex that matched nothing.
        with self.assertRaises(UnsupportedSpec) as caught:
            convert_spec("concat(and(repeat(<let>,2),repeat(<low>,2)),<num>)")
        self.assertEqual(caught.exception.reason, "and_not_at_end")

    def test_not_inside_concat_is_rejected(self):
        # v1 converted this to a regex that accepted "11".
        with self.assertRaises(UnsupportedSpec):
            convert_spec("concat(not(<num>),<num>)")

    def test_and_and_not_at_the_end_are_exact(self):
        tree = parse_spec("concat(<a>,and(repeat(<let>,2),repeat(<low>,2)))")
        pattern = to_regex(tree)
        for text in ["abc", "aBc", "ab", "abcd"]:
            self.assertEqual(regex.fullmatch(pattern, text) is not None, fullmatch_spec(tree, text), text)
        tree = parse_spec("concat(<a>,not(<num>))")
        pattern = to_regex(tree)
        for text in ["a1", "ab", "a12", "a"]:
            self.assertEqual(regex.fullmatch(pattern, text) is not None, fullmatch_spec(tree, text), text)

    def test_output_is_compact(self):
        spec = "concat(repeat(<cap>,2),concat(optional(<spec>),repeatatleast(or(<num>,<low>),3)))"
        self.assertEqual(convert_spec(spec), r"[A-Z]{2}[\-,;.+:!@#_$%&*=\^]?[0-9a-z]{3,}")
        self.assertEqual(convert_spec("or(<low>,<let>)"), "[A-Za-z]")
        self.assertEqual(convert_spec("star(or(const(<ab>),<x>))"), "(?:ab|x)*")

    def test_notcc_of_a_non_character_raises(self):
        tree = parse_spec("notcc(star(<a>))")
        with self.assertRaises(ValueError) as caught:
            fullmatch_spec(tree, "x")
        self.assertIn("character", str(caught.exception))
        with self.assertRaises(ValueError):
            to_regex(tree)
        tree = parse_spec("notcc(<ab>)")
        with self.assertRaises(ValueError) as caught:
            fullmatch_spec(tree, "b")
        self.assertIn("one character", str(caught.exception))

    def test_unknown_class_tokens_are_reported(self):
        tree = parse_spec("concat(repeat(<vow>,3),<num>)")
        self.assertEqual(literal_tokens(tree), ["<vow>"])
        self.assertEqual(literal_tokens(parse_spec("concat(<a>,<num>)")), [])


if __name__ == "__main__":
    unittest.main()
