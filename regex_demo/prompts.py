"""Prompt text and regex extraction shared by evaluation and the demo."""

SYSTEM = (
    "You write Python regular expressions. "
    "Given a description, reply with only the regular expression. "
    "Do not add quotes, backticks, or an explanation."
)

# Labels a chat model sometimes puts before its answer, checked case-insensitively.
LABEL_PREFIXES = ("regular expression:", "regex:", "pattern:", "answer:")
QUOTES = ("'", '"', "`")


def user_text(description):
    return "Description: " + description.strip()


def build_messages(description, fewshot=None):
    messages = [{"role": "system", "content": SYSTEM}]
    if fewshot:
        for example in fewshot:
            messages.append({"role": "user", "content": user_text(example["description"])})
            messages.append({"role": "assistant", "content": example["regex"]})
    messages.append({"role": "user", "content": user_text(description)})
    return messages


def _strip_wrapper(cleaned):
    """Remove one layer of label, raw-string prefix, or quotes. Return None if nothing changed."""
    lowered = cleaned.lower()
    for prefix in LABEL_PREFIXES:
        if lowered.startswith(prefix):
            return cleaned[len(prefix) :].strip()
    # Python raw string literal: r"..." or r'...'.
    if len(cleaned) >= 3 and cleaned[0] in "rR" and cleaned[1] in "'\"" and cleaned[-1] == cleaned[1]:
        inner = cleaned[2:-1]
        if cleaned[1] not in inner:
            return inner
    # Matching quotes or backticks. Keep them when the quote also appears inside,
    # as in "[^"]*", where the quotes are part of the pattern.
    if len(cleaned) >= 2 and cleaned[0] == cleaned[-1] and cleaned[0] in QUOTES:
        inner = cleaned[1:-1]
        if cleaned[0] not in inner:
            return inner
    return None


def extract_regex(text):
    if text is None:
        return ""
    cleaned = text.strip()
    if "```" in cleaned:
        parts = cleaned.split("```")
        if len(parts) >= 2:
            block = parts[1]
            lines = block.splitlines()
            if lines and lines[0].strip().lower() in {"python", "regex", "re"}:
                lines = lines[1:]
            cleaned = "\n".join(lines).strip()
    for line in cleaned.splitlines():
        line = line.strip()
        if line:
            cleaned = line
            break
    # Each pass removes at least one character, so this ends.
    while True:
        stripped = _strip_wrapper(cleaned)
        if stripped is None:
            break
        cleaned = stripped.strip()
    return cleaned
