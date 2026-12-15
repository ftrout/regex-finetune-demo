"""Compile checks and timed full-string matching."""

import re

import regex

MATCH_TIMEOUT = 0.25


def compiles(pattern):
    if not isinstance(pattern, str) or pattern == "":
        return False
    try:
        re.compile(pattern)
        return True
    except re.error:
        return False


def fullmatch(pattern, text, timeout=MATCH_TIMEOUT):
    """Return True, False, or None if the match times out or the pattern is invalid."""
    try:
        compiled = regex.compile(pattern)
    except regex.error:
        return None
    try:
        return compiled.fullmatch(text, timeout=timeout) is not None
    except TimeoutError:
        return None
    except regex.error:
        return None


def validate_example(pattern, positives, negatives):
    """Return None if valid, otherwise a short failure reason."""
    if not compiles(pattern):
        return "does_not_compile"
    if not positives or not negatives:
        return "missing_examples"
    for text in positives:
        result = fullmatch(pattern, text)
        if result is None:
            return "timeout_or_invalid"
        if result is False:
            return "missed_positive"
    for text in negatives:
        result = fullmatch(pattern, text)
        if result is None:
            return "timeout_or_invalid"
        if result is True:
            return "accepted_negative"
    return None


def score_strings(pattern, positives, negatives):
    """Score one predicted regex against labeled strings.

    Returns a dict with compile status, all-correct flag, and per-string accuracy.
    A timeout counts as a wrong answer for that string.
    """
    strings = [(text, True) for text in positives] + [(text, False) for text in negatives]
    if not compiles(pattern):
        return {
            "compiles": False,
            "all_correct": False,
            "string_accuracy": 0.0,
            "timeouts": 0,
        }
    correct = 0
    timeouts = 0
    for text, should_match in strings:
        result = fullmatch(pattern, text)
        if result is None:
            timeouts += 1
            continue
        if result is should_match:
            correct += 1
    total = len(strings) if strings else 1
    accuracy = correct / total
    return {
        "compiles": True,
        "all_correct": correct == len(strings) and timeouts == 0,
        "string_accuracy": accuracy,
        "timeouts": timeouts,
    }
