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
    except (re.error, OverflowError, RecursionError, ValueError):
        # Model output can hold repeat counts too large for `re` (OverflowError)
        # or very deep nesting (RecursionError). Both count as not compiling.
        return False


def compile_timed(pattern):
    """Compile with the `regex` module, which supports match timeouts. Return None on failure."""
    try:
        return regex.compile(pattern)
    except (regex.error, OverflowError, RecursionError, ValueError):
        # A pattern that cannot be compiled or run. Anything else is a bug and
        # must not be reported as a timeout.
        return None


def fullmatch_compiled(compiled, text, timeout=MATCH_TIMEOUT):
    """Return True, False, or None if the match times out or fails."""
    try:
        return compiled.fullmatch(text, timeout=timeout) is not None
    except TimeoutError:
        return None
    except regex.error:
        return None


def fullmatch(pattern, text, timeout=MATCH_TIMEOUT):
    """Return True, False, or None if the match times out or the pattern is invalid."""
    compiled = compile_timed(pattern)
    if compiled is None:
        return None
    return fullmatch_compiled(compiled, text, timeout=timeout)


def validate_example(pattern, positives, negatives):
    """Return None if valid, otherwise a short failure reason."""
    if not compiles(pattern):
        return "does_not_compile"
    if not positives or not negatives:
        return "missing_examples"
    compiled = compile_timed(pattern)
    if compiled is None:
        return "timeout_or_invalid"
    for text in positives:
        result = fullmatch_compiled(compiled, text)
        if result is None:
            return "timeout_or_invalid"
        if result is False:
            return "missed_positive"
    for text in negatives:
        result = fullmatch_compiled(compiled, text)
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
    compiled = compile_timed(pattern)
    correct = 0
    timeouts = 0
    for text, should_match in strings:
        result = None if compiled is None else fullmatch_compiled(compiled, text)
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
