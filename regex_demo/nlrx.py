"""Parse NL-RX-Turk patterns, match them, and convert them to Python regexes."""

# dk.brics precedence, loosest to tightest:
# union, intersection, concatenation, repetition, complement.


class ParseError(ValueError):
    pass


class Parser:
    def __init__(self, text):
        self.text = text
        self.i = 0

    def peek(self):
        if self.i >= len(self.text):
            return ""
        return self.text[self.i]

    def parse(self):
        node = self.parse_union()
        if self.i != len(self.text):
            raise ParseError(f"trailing input at {self.i}: {self.text[self.i:]}")
        return node

    def parse_union(self):
        parts = [self.parse_intersection()]
        while self.peek() == "|":
            self.i += 1
            parts.append(self.parse_intersection())
        if len(parts) == 1:
            return parts[0]
        return ("union", parts)

    def parse_intersection(self):
        parts = [self.parse_concat()]
        while self.peek() == "&":
            self.i += 1
            parts.append(self.parse_concat())
        if len(parts) == 1:
            return parts[0]
        return ("intersect", parts)

    def parse_concat(self):
        parts = []
        while self.i < len(self.text) and self.peek() not in "|&)":
            parts.append(self.parse_repeat())
        if not parts:
            return ("empty",)
        if len(parts) == 1:
            return parts[0]
        return ("concat", parts)

    def parse_repeat(self):
        node = self.parse_complement()
        while True:
            ch = self.peek()
            if ch == "*":
                self.i += 1
                node = ("repeat", node, 0, None)
            elif ch == "+":
                self.i += 1
                node = ("repeat", node, 1, None)
            elif ch == "?":
                self.i += 1
                node = ("repeat", node, 0, 1)
            elif ch == "{":
                node = self.parse_braces(node)
            else:
                break
        return node

    def parse_braces(self, node):
        self.i += 1
        start = self.i
        while self.peek().isdigit():
            self.i += 1
        if self.i == start:
            raise ParseError("bad brace")
        low = int(self.text[start:self.i])
        high = low
        if self.peek() == ",":
            self.i += 1
            start = self.i
            while self.peek().isdigit():
                self.i += 1
            high = int(self.text[start:self.i]) if self.i > start else None
        if self.peek() != "}":
            raise ParseError("unclosed brace")
        self.i += 1
        return ("repeat", node, low, high)

    def parse_complement(self):
        if self.peek() == "~":
            self.i += 1
            return ("complement", self.parse_complement())
        return self.parse_atom()

    def parse_atom(self):
        ch = self.peek()
        if ch == "(":
            self.i += 1
            node = self.parse_union()
            if self.peek() != ")":
                raise ParseError("unclosed group")
            self.i += 1
            return node
        if ch == ".":
            self.i += 1
            return ("any",)
        if ch == "[":
            return self.parse_class()
        if ch == "\\":
            self.i += 1
            nxt = self.peek()
            if nxt == "":
                raise ParseError("trailing escape")
            self.i += 1
            if nxt == "b":
                return ("boundary",)
            return ("lit", nxt)
        if ch in "()|&?*+{}":
            raise ParseError(f"unexpected {ch}")
        if ch == "":
            raise ParseError("unexpected end")
        self.i += 1
        return ("lit", ch)

    def parse_class(self):
        self.i += 1
        chars = []
        negated = False
        if self.peek() == "^":
            negated = True
            self.i += 1
        if self.peek() == "]":
            chars.append("]")
            self.i += 1
        while self.peek() not in ("", "]"):
            if self.peek() == "\\" and self.i + 1 < len(self.text):
                chars.append(self.text[self.i + 1])
                self.i += 2
                continue
            if self.i + 2 < len(self.text) and self.text[self.i + 1] == "-" and self.text[self.i + 2] != "]":
                start = self.peek()
                end = self.text[self.i + 2]
                for code in range(ord(start), ord(end) + 1):
                    chars.append(chr(code))
                self.i += 3
                continue
            chars.append(self.peek())
            self.i += 1
        if self.peek() != "]":
            raise ParseError("unclosed class")
        self.i += 1
        return ("class", frozenset(chars), negated)


def parse_pattern(text):
    return Parser(text).parse()


def is_word(ch):
    return ch.isalnum() or ch == "_"


def at_boundary(text, pos):
    left = pos > 0 and is_word(text[pos - 1])
    right = pos < len(text) and is_word(text[pos])
    return left != right


def match_ends(node, text, pos, budget):
    """Return end positions where node matches starting at pos."""
    budget[0] -= 1
    if budget[0] < 0:
        raise TimeoutError("match budget exhausted")
    kind = node[0]
    if kind == "empty":
        return {pos}
    if kind == "lit":
        if pos < len(text) and text[pos] == node[1]:
            return {pos + 1}
        return set()
    if kind == "any":
        if pos < len(text):
            return {pos + 1}
        return set()
    if kind == "class":
        if pos < len(text):
            inside = text[pos] in node[1]
            if node[2]:
                inside = not inside
            if inside:
                return {pos + 1}
        return set()
    if kind == "boundary":
        if at_boundary(text, pos):
            return {pos}
        return set()
    if kind == "concat":
        positions = {pos}
        for part in node[1]:
            nxt = set()
            for start in positions:
                nxt.update(match_ends(part, text, start, budget))
            positions = nxt
            if not positions:
                break
        return positions
    if kind == "union":
        ends = set()
        for part in node[1]:
            ends.update(match_ends(part, text, pos, budget))
        return ends
    if kind == "intersect":
        ends = None
        for part in node[1]:
            part_ends = match_ends(part, text, pos, budget)
            ends = part_ends if ends is None else ends & part_ends
        return ends or set()
    if kind == "complement":
        ends = set()
        for end in range(pos, len(text) + 1):
            inner = match_ends(node[1], text, pos, budget)
            if end not in inner:
                ends.add(end)
        return ends
    if kind == "repeat":
        return match_repeat(node, text, pos, budget)
    raise ParseError(f"unknown node {kind}")


def match_repeat(node, text, pos, budget):
    _, child, low, high = node
    ends = set()

    def walk(current, count, seen):
        if count >= low:
            ends.add(current)
        if high is not None and count >= high:
            return
        if count > 40:
            return
        for nxt in match_ends(child, text, current, budget):
            if nxt == current:
                if count + 1 >= low:
                    ends.add(nxt)
                continue
            state = (nxt, count + 1)
            if state in seen:
                continue
            seen.add(state)
            walk(nxt, count + 1, seen)

    walk(pos, 0, set())
    return ends


def fullmatch_brics(node, text, budget_limit=200000):
    budget = [budget_limit]
    ends = match_ends(node, text, 0, budget)
    return len(text) in ends


def escape_literal(ch):
    if ch in r".^$*+?{}[]\|()&~":
        return "\\" + ch
    return ch


def to_python(node):
    kind = node[0]
    if kind == "empty":
        return ""
    if kind == "lit":
        return escape_literal(node[1])
    if kind == "any":
        return "."
    if kind == "class":
        body = "".join(escape_class_char(ch) for ch in sorted(node[1]))
        if node[2]:
            return "[^" + body + "]"
        return "[" + body + "]"
    if kind == "boundary":
        return r"\b"
    if kind == "concat":
        return "".join(wrap(part) for part in node[1])
    if kind == "union":
        return "(?:" + "|".join(to_python(part) for part in node[1]) + ")"
    if kind == "intersect":
        # Same-span intersection is checked by requiring every operand to match
        # the span consumed by the last operand. This is exact when the operands
        # match a single character, which is the common case in this corpus.
        # Other cases are kept only if validation against the BRICS matcher agrees.
        parts = [to_python(part) for part in node[1]]
        checks = "".join("(?=(?:" + part + "))" for part in parts[:-1])
        return "(?:" + checks + "(?:" + parts[-1] + "))"
    if kind == "complement":
        inner = to_python(node[1])
        # Language complement cannot be expressed in general by Python re.
        # This form is the whole-string complement and is kept only when the
        # generated examples agree with the BRICS matcher.
        return "(?:(?!(?:" + inner + r")\Z).*)"
    if kind == "repeat":
        inner = wrap(node[1])
        low, high = node[2], node[3]
        if low == 0 and high is None:
            return inner + "*"
        if low == 1 and high is None:
            return inner + "+"
        if low == 0 and high == 1:
            return inner + "?"
        if high is None:
            return inner + "{" + str(low) + ",}"
        if low == high:
            return inner + "{" + str(low) + "}"
        return inner + "{" + str(low) + "," + str(high) + "}"
    raise ParseError(f"unknown node {kind}")


def wrap(node):
    if node[0] in {"lit", "any", "class", "boundary"}:
        return to_python(node)
    return "(?:" + to_python(node) + ")"


def escape_class_char(ch):
    if ch in r"\^-]":
        return "\\" + ch
    return ch


def convert_pattern(text):
    return to_python(parse_pattern(text))


def pattern_alphabet(text):
    chars = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789")
    for ch in text:
        if ch.isalnum():
            chars.add(ch)
    chars.update([" ", "-", "_", ".", "@"])
    return sorted(chars)
