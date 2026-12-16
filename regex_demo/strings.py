"""Make more labelled test strings for an example by mutating its positives.

Hand-written examples have about four positive and four negative strings. With so
few, a regex that is wrong can still get every string right. Small edits to a
positive string (drop, repeat, swap or replace one character) give near misses:
strings that differ from a correct one by one step. Each new string is labelled
by the source's ground truth, never by a model's answer.
"""

import random

POSITIVE_TARGET = 6
NEGATIVE_TARGET = 8

# Characters to insert or substitute: one of each common kind.
MUTATION_CHARS = "a", "Z", "0", "7", " ", "-", "_", ".", "@", "x"


def _replacement_for(ch, rng):
    if ch.isdigit():
        return rng.choice("0123456789".replace(ch, "") + "ax")
    if ch.isupper():
        return rng.choice([ch.lower(), "Q", "7"])
    if ch.islower():
        return rng.choice([ch.upper(), "q", "7"])
    return rng.choice(MUTATION_CHARS)


def mutations(text, rng, count):
    """Up to `count` distinct strings one small edit away from text."""
    found = []
    seen = {text}
    for _ in range(count * 4):
        if len(found) >= count:
            break
        op = rng.randrange(7)
        i = rng.randrange(len(text)) if text else 0
        if op == 0 and text:
            candidate = text[:i] + text[i + 1 :]
        elif op == 1 and text:
            candidate = text[:i] + text[i] + text[i:]
        elif op == 2 and text:
            candidate = text[:i] + _replacement_for(text[i], rng) + text[i + 1 :]
        elif op == 3:
            candidate = text[:i] + rng.choice(MUTATION_CHARS) + text[i:]
        elif op == 4 and len(text) > 1:
            j = min(i + 1, len(text) - 1)
            candidate = text[:i] + text[j] + text[i] + text[j + 1 :] if i != j else text
        elif op == 5:
            candidate = text + rng.choice(MUTATION_CHARS)
        else:
            candidate = rng.choice(MUTATION_CHARS) + text
        if candidate not in seen:
            seen.add(candidate)
            found.append(candidate)
    return found


def augment(positives, negatives, label, seed, positive_target=POSITIVE_TARGET, negative_target=NEGATIVE_TARGET):
    """Return (positives, negatives) topped up with labelled near misses.

    `label(text)` returns True, False, or None when the string cannot be labelled
    (for example a match timeout); unlabelled strings are skipped. The original
    strings are kept first and in order. `seed` makes the result repeatable.
    """
    rng = random.Random(seed)
    positives = list(positives)
    negatives = list(negatives)
    known = set(positives) | set(negatives)
    sources = list(positives)
    rng.shuffle(sources)
    for source in sources:
        if len(positives) >= positive_target and len(negatives) >= negative_target:
            break
        for candidate in mutations(source, rng, 6):
            if candidate in known:
                continue
            known.add(candidate)
            result = label(candidate)
            if result is True and len(positives) < positive_target:
                positives.append(candidate)
            elif result is False and len(negatives) < negative_target:
                negatives.append(candidate)
    return positives, negatives
