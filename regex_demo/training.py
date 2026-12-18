"""Tokenization and schedule helpers for LoRA training. No torch import, so they test on CPU."""

import math

from regex_demo.prompts import build_messages

IGNORE_INDEX = -100


def encode_example(tokenizer, description, regex, max_length):
    """Token ids and labels for one example. Only the answer tokens carry a loss.

    The prompt and the answer are tokenized separately and joined, so the label mask
    always lines up with the prompt boundary, and the prompt tokens are exactly the
    ones the model sees at generation time.

    Returns (example, truncated). example is None when the answer and its EOS token
    do not fit in max_length; that row must be dropped. A too-long prompt is cut
    from the left so the answer and EOS stay intact.
    """
    messages = build_messages(description)
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    prompt_ids = list(tokenizer(prompt, add_special_tokens=False)["input_ids"])
    answer_ids = list(tokenizer(regex + tokenizer.eos_token, add_special_tokens=False)["input_ids"])
    if len(answer_ids) > max_length:
        return None, True
    input_ids = prompt_ids + answer_ids
    labels = [IGNORE_INDEX] * len(prompt_ids) + answer_ids
    truncated = len(input_ids) > max_length
    if truncated:
        input_ids = input_ids[-max_length:]
        labels = labels[-max_length:]
    return {"input_ids": input_ids, "labels": labels}, truncated


def encode_rows(tokenizer, rows, max_length):
    """Encode every row that fits. Returns (examples, left-truncated count, dropped count)."""
    examples = []
    truncated = 0
    dropped = 0
    for row in rows:
        example, cut = encode_example(tokenizer, row["description"], row["regex"], max_length)
        if example is None:
            dropped += 1
            continue
        examples.append(example)
        truncated += int(cut)
    return examples, truncated, dropped


def accumulation_divisors(num_batches, grad_accum):
    """For each micro-batch, the number of micro-batches in its accumulation window.

    Dividing each loss by its own window size keeps a short final window at full
    weight instead of scaling it down by grad_accum.
    """
    divisors = []
    for index in range(num_batches):
        start = (index // grad_accum) * grad_accum
        divisors.append(min(grad_accum, num_batches - start))
    return divisors


def optimizer_steps_per_epoch(num_batches, grad_accum):
    return math.ceil(num_batches / grad_accum)


def lr_factor(step, warmup_steps, total_steps, schedule):
    """Multiplier on the base learning rate for optimizer step `step` (counted from 0)."""
    if schedule == "constant":
        return 1.0
    if schedule != "cosine":
        raise ValueError(f"unknown schedule {schedule}")
    if warmup_steps > 0 and step < warmup_steps:
        return (step + 1) / warmup_steps
    decay_steps = max(1, total_steps - warmup_steps)
    progress = min(1.0, (step - warmup_steps) / decay_steps)
    return 0.5 * (1.0 + math.cos(math.pi * progress))
