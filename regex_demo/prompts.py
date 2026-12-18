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


def _strip_label(cleaned):
    """Remove one leading label such as 'Regex:'. Return None if there is none."""
    lowered = cleaned.lower()
    for prefix in LABEL_PREFIXES:
        if lowered.startswith(prefix):
            return cleaned[len(prefix) :].strip()
    return None


def _strip_raw_string(cleaned):
    """Remove one raw-string wrapper, r"..." or r'...', when the quote is not inside.

    Return None if it is not that kind of wrapper. The quotes are part of the pattern
    when the same quote also appears inside, as in r'"[^"]*"'.
    """
    if len(cleaned) >= 3 and cleaned[0] in "rR" and cleaned[1] in "'\"" and cleaned[-1] == cleaned[1]:
        inner = cleaned[2:-1]
        if cleaned[1] not in inner:
            return inner.strip()
    return None


def _strip_quotes(cleaned):
    """Remove one matching quote or backtick wrapper. Return None if it should stay.

    Quotes that also appear inside belong to the pattern, as in "[^"]*".
    """
    if len(cleaned) >= 2 and cleaned[0] == cleaned[-1] and cleaned[0] in QUOTES:
        inner = cleaned[1:-1]
        if cleaned[0] not in inner:
            return inner.strip()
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
    # Labels can stack. A quoting wrapper is removed at most once, so a pattern
    # that is itself quoted keeps those quotes: '"quoted"' stays "quoted".
    while True:
        stripped = _strip_label(cleaned)
        if stripped is None:
            break
        cleaned = stripped
    raw = _strip_raw_string(cleaned)
    if raw is not None:
        return raw
    quoted = _strip_quotes(cleaned)
    if quoted is None:
        return cleaned
    # One backtick or quote layer may still wrap a raw string: `r'\d{5}'`.
    raw = _strip_raw_string(quoted)
    return raw if raw is not None else quoted
