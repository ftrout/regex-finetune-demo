import ast
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from regex_demo.training import (
    IGNORE_INDEX,
    accumulation_divisors,
    encode_example,
    encode_rows,
    lr_factor,
    optimizer_steps_per_epoch,
)


class CharTokenizer:
    """One token per character, plus a single id for the end-of-sequence marker."""

    eos_token = "<eos>"
    EOS_ID = 0

    def apply_chat_template(self, messages, tokenize, add_generation_prompt):
        text = "".join(f"[{m['role']}]{m['content']}\n" for m in messages)
        return text + ("[assistant]" if add_generation_prompt else "")

    def __call__(self, text, add_special_tokens=False):
        ids = []
        while text:
            if text.startswith(self.eos_token):
                ids.append(self.EOS_ID)
                text = text[len(self.eos_token) :]
            else:
                ids.append(ord(text[0]))
                text = text[1:]
        return {"input_ids": ids}


class EncodeTest(unittest.TestCase):
    def test_only_answer_tokens_have_labels(self):
        tokenizer = CharTokenizer()
        example, truncated = encode_example(tokenizer, "five digits", r"\d{5}", max_length=1000)
        self.assertFalse(truncated)
        labelled = [label for label in example["labels"] if label != IGNORE_INDEX]
        self.assertEqual(labelled, [ord(c) for c in r"\d{5}"] + [CharTokenizer.EOS_ID])
        # The labelled tokens are the tail of the input.
        self.assertEqual(example["input_ids"][-len(labelled) :], labelled)
        self.assertEqual(len(example["input_ids"]), len(example["labels"]))

    def test_truncation_is_reported(self):
        example, truncated = encode_example(CharTokenizer(), "five digits", r"\d{5}", max_length=20)
        self.assertTrue(truncated)
        self.assertEqual(len(example["input_ids"]), 20)
        self.assertEqual(len(example["labels"]), 20)

    def test_truncation_keeps_the_answer_and_eos(self):
        tokenizer = CharTokenizer()
        example, truncated = encode_example(tokenizer, "five digits", r"\d{5}", max_length=20)
        self.assertTrue(truncated)
        answer = [ord(c) for c in r"\d{5}"] + [CharTokenizer.EOS_ID]
        labelled = [label for label in example["labels"] if label != IGNORE_INDEX]
        self.assertEqual(labelled, answer)
        self.assertEqual(example["input_ids"][-len(answer) :], answer)
        self.assertEqual(example["input_ids"][-1], CharTokenizer.EOS_ID)
        self.assertEqual(example["labels"][-1], CharTokenizer.EOS_ID)

    def test_answer_that_does_not_fit_is_dropped(self):
        example, truncated = encode_example(CharTokenizer(), "five digits", r"\d{5}", max_length=3)
        self.assertTrue(truncated)
        self.assertIsNone(example)
        rows = [{"description": "five digits", "regex": r"\d{5}"}]
        examples, truncated_count, dropped = encode_rows(CharTokenizer(), rows, max_length=3)
        self.assertEqual(examples, [])
        self.assertEqual(truncated_count, 0)
        self.assertEqual(dropped, 1)


class ScheduleTest(unittest.TestCase):
    def test_divisors(self):
        self.assertEqual(accumulation_divisors(6, 4), [4, 4, 4, 4, 2, 2])
        self.assertEqual(accumulation_divisors(3, 1), [1, 1, 1])
        self.assertEqual(accumulation_divisors(8, 4), [4] * 8)
        self.assertEqual(optimizer_steps_per_epoch(6, 4), 2)

    def test_constant(self):
        self.assertEqual(lr_factor(500, 10, 100, "constant"), 1.0)

    def test_cosine_warmup_then_decay(self):
        factors = [lr_factor(step, 10, 100, "cosine") for step in range(100)]
        self.assertAlmostEqual(factors[0], 0.1)
        self.assertAlmostEqual(factors[9], 1.0)
        self.assertAlmostEqual(factors[10], 1.0)
        self.assertTrue(all(a >= b for a, b in zip(factors[10:], factors[11:])))
        self.assertGreater(factors[-1], 0.0)
        self.assertLess(factors[-1], 0.01)

    def test_cosine_without_warmup(self):
        self.assertAlmostEqual(lr_factor(0, 0, 100, "cosine"), 1.0)

    def test_unknown_schedule(self):
        with self.assertRaises(ValueError):
            lr_factor(0, 0, 10, "linear")


class TrainDefaultsTest(unittest.TestCase):
    """scripts/train.py imports torch, so its defaults are read from the syntax tree."""

    def defaults(self):
        tree = ast.parse((Path(__file__).resolve().parents[1] / "scripts" / "train.py").read_text())
        found = {}
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "add_argument"
                and node.args
                and isinstance(node.args[0], ast.Constant)
            ):
                for keyword in node.keywords:
                    if keyword.arg == "default":
                        found[node.args[0].value] = keyword.value
        return found

    def test_defaults_fit_a_24gb_card_with_effective_batch_16(self):
        defaults = self.defaults()
        batch = ast.literal_eval(defaults["--batch-size"])
        accum = ast.literal_eval(defaults["--grad-accum"])
        self.assertEqual(batch * accum, 16)
        self.assertLessEqual(batch, 4)
        self.assertIs(ast.literal_eval(defaults["--gradient-checkpointing"]), True)


if __name__ == "__main__":
    unittest.main()
