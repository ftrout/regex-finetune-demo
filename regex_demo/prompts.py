"""Prompt text and regex extraction shared by evaluation and the demo."""

SYSTEM = (
    "You write Python regular expressions. "
    "Given a description, reply with only the regular expression. "
    "Do not add quotes, backticks, or an explanation."
)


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
    if len(cleaned) >= 2 and cleaned[0] == cleaned[-1] and cleaned[0] in {"'", '"', "`"}:
        cleaned = cleaned[1:-1]
    if cleaned.startswith("`") and cleaned.endswith("`"):
        cleaned = cleaned[1:-1]
    return cleaned.strip()
