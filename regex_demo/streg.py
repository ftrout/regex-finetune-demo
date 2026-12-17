"""Convert StructuredRegex DSL specifications into Python regular expressions.

The module has two halves:

- `convert_spec` turns a specification into a compact Python regex.
- `fullmatch_spec` matches a string against the specification directly, by its
  own meaning, so that converted regexes can be checked and new example strings
  can be labelled without trusting the conversion.
"""

import string

SPEC_CHARS = "-,;.+:!@#_$%&*=^"

# Character sets of the class tokens. <any> is handled separately.
CLASS_SETS = {
    "<num>": frozenset(string.digits),
    "<cap>": frozenset(string.ascii_uppercase),
    "<low>": frozenset(string.ascii_lowercase),
    "<let>": frozenset(string.ascii_letters),
    "<spec>": frozenset(SPEC_CHARS),
}

# The same sets written as the inside of a Python character class.
CLASS_BODIES = {
    "<num>": "0-9",
    "<cap>": "A-Z",
    "<low>": "a-z",
    "<let>": "A-Za-z",
    "<spec>": r"\-,;.+:!@#_$%&*=\^",
}

KNOWN_CLASS_TOKENS = set(CLASS_SETS) | {"<any>"}

# Precedence of a regex fragment, loosest to tightest. A fragment must be at least
# SEQ to sit in a sequence and must be ATOM to take a quantifier.
ALT, SEQ, QUANT, ATOM = range(4)


class UnsupportedSpec(ValueError):
    """The specification is valid but has no exact Python regex in this converter."""

    def __init__(self, reason):
        super().__init__(reason)
        self.reason = reason


def tokenize(spec):
    tokens = []
    i = 0
    while i < len(spec):
        ch = spec[i]
        if ch in "(),":
            tokens.append(ch)
            i += 1
        elif ch == "<":
            end = spec.index(">", i) + 1
            tokens.append(spec[i:end])
            i = end
        else:
            j = i
            while j < len(spec) and spec[j] not in "(),<>":
                j += 1
            tokens.append(spec[i:j])
            i = j
    return tokens


class Parser:
    def __init__(self, tokens):
        self.tokens = tokens
        self.i = 0

    def peek(self):
        if self.i >= len(self.tokens):
            return None
        return self.tokens[self.i]

    def take(self, expected=None):
        token = self.peek()
        if expected is not None and token != expected:
            raise ValueError(f"expected {expected}, got {token}")
        self.i += 1
        return token

    def parse(self):
        node = self.parse_node()
        if self.i != len(self.tokens):
            raise ValueError("trailing tokens")
        return node

    def parse_node(self):
        token = self.peek()
        if token is None:
            raise ValueError("unexpected end")
        if token.startswith("<") or token.startswith("const"):
            if token == "const":
                self.take("const")
                self.take("(")
                inner = self.parse_node()
                self.take(")")
                return ("const", inner)
            self.take()
            return ("lit", token)
        if token in {"not", "notcc", "star", "optional", "startwith", "endwith", "contain"}:
            op = self.take()
            self.take("(")
            child = self.parse_node()
            self.take(")")
            return (op, child)
        if token in {"and", "or", "concat"}:
            op = self.take()
            self.take("(")
            left = self.parse_node()
            self.take(",")
            right = self.parse_node()
            self.take(")")
            return (op, left, right)
        if token in {"repeat", "repeatatleast"}:
            op = self.take()
            self.take("(")
            child = self.parse_node()
            self.take(",")
            count = int(self.take())
            self.take(")")
            return (op, child, count)
        if token == "repeatrange":
            self.take()
            self.take("(")
            child = self.parse_node()
            self.take(",")
            low = int(self.take())
            self.take(",")
            high = int(self.take())
            self.take(")")
            if high < low:
                raise ValueError(f"repeatrange with {low} > {high}")
            return ("repeatrange", child, low, high)
        raise ValueError(f"unparsed token {token}")


def parse_spec(spec):
    return Parser(tokenize(spec)).parse()


def re_escape(text):
    special = set(r".^$*+?{}[]\|()")
    return "".join("\\" + ch if ch in special else ch for ch in text)


def class_escape(ch):
    """Escape one character for use inside [...]."""
    if ch in "\\]^-":
        return "\\" + ch
    return ch


def literal_text(token):
    if token.startswith("<") and token.endswith(">"):
        return token[1:-1]
    return token


def literal_tokens(node):
    """Multi-character <...> tokens that the converter reads as literal text.

    The DSL writes single literal characters as <x>. A longer token that is not a
    known class, such as <vow>, may be a class this converter does not know; it is
    then matched as literal text and the example usually fails validation.
    """
    found = []
    kind = node[0]
    if kind == "lit":
        token = node[1]
        if token not in KNOWN_CLASS_TOKENS and len(literal_text(token)) > 1:
            found.append(token)
        return found
    for child in node[1:]:
        if isinstance(child, tuple):
            found.extend(literal_tokens(child))
    return found


class Frag:
    """A regex fragment, its precedence, and its character set if it is one character class."""

    def __init__(self, text, prec, chars=None, body=None):
        self.text = text
        self.prec = prec
        self.chars = chars
        self.body = body


def _group(frag, min_prec):
    if frag.prec >= min_prec:
        return frag.text
    return "(?:" + frag.text + ")"


def _quantify(frag, suffix):
    return Frag(_group(frag, ATOM) + suffix, QUANT)


def _char_frag(chars, body):
    return Frag("[" + body + "]", ATOM, chars=chars, body=body)


def _literal_frag(text):
    if len(text) == 1:
        return Frag(re_escape(text), ATOM, chars=frozenset(text), body=class_escape(text))
    if text == "":
        return Frag("", SEQ)
    return Frag(re_escape(text), SEQ)


def _convert(node, at_end):
    """Convert one node. at_end is True when this node's match must end at the end of the string.

    `and` and `not` need to know where their span ends. Python lookarounds can only
    anchor that to the end of the whole string (\\Z), so they are exact only when
    the node sits at the end. Elsewhere the specification is rejected rather than
    converted to a regex that matches the wrong strings.
    """
    kind = node[0]
    if kind == "lit":
        token = node[1]
        if token == "<any>":
            return Frag(".", ATOM)
        if token in CLASS_SETS:
            return _char_frag(CLASS_SETS[token], CLASS_BODIES[token])
        return _literal_frag(literal_text(token))
    if kind == "const":
        inner = node[1]
        if inner[0] != "lit":
            return _convert(inner, at_end)
        return _literal_frag(literal_text(inner[1]))
    if kind == "concat":
        left = _convert(node[1], False)
        right = _convert(node[2], at_end)
        return Frag(_group(left, SEQ) + _group(right, SEQ), SEQ)
    if kind == "or":
        left = _convert(node[1], at_end)
        right = _convert(node[2], at_end)
        if left.chars is not None and right.chars is not None:
            if right.chars <= left.chars:
                return left
            if left.chars <= right.chars:
                return right
            return _char_frag(left.chars | right.chars, left.body + right.body)
        return Frag(left.text + "|" + right.text, ALT)
    if kind == "optional":
        return _quantify(_convert(node[1], at_end), "?")
    if kind == "star":
        return _quantify(_convert(node[1], False), "*")
    if kind == "repeat":
        count = node[2]
        if count == 0:
            return Frag("", SEQ)
        if count == 1:
            return _convert(node[1], at_end)
        return _quantify(_convert(node[1], False), "{" + str(count) + "}")
    if kind == "repeatatleast":
        count = node[2]
        child = _convert(node[1], False)
        if count == 0:
            return _quantify(child, "*")
        if count == 1:
            return _quantify(child, "+")
        return _quantify(child, "{" + str(count) + ",}")
    if kind == "repeatrange":
        low, high = node[2], node[3]
        if high == 0:
            return Frag("", SEQ)
        if low == high == 1:
            return _convert(node[1], at_end)
        child = _convert(node[1], False)
        if low == 0 and high == 1:
            return _quantify(child, "?")
        if low == high:
            return _quantify(child, "{" + str(low) + "}")
        return _quantify(child, "{" + str(low) + "," + str(high) + "}")
    if kind == "startwith":
        return Frag(_group(_convert(node[1], False), SEQ) + ".*", SEQ)
    if kind == "endwith":
        return Frag(".*" + _group(_convert(node[1], at_end), SEQ), SEQ)
    if kind == "contain":
        return Frag(".*" + _group(_convert(node[1], False), SEQ) + ".*", SEQ)
    if kind == "and":
        if not at_end:
            raise UnsupportedSpec("and_not_at_end")
        left = _convert(node[1], True)
        right = _convert(node[2], True)
        return Frag("(?=" + _group(left, SEQ) + r"\Z)" + _group(right, SEQ), SEQ)
    if kind == "not":
        if not at_end:
            raise UnsupportedSpec("not_not_at_end")
        inner = _convert(node[1], True)
        return Frag("(?!" + _group(inner, SEQ) + r"\Z).*", SEQ)
    if kind == "notcc":
        return Frag(negated_class(node[1]), ATOM)
    raise ValueError(f"unknown node {kind}")


def negated_class(node):
    if node[0] == "const":
        node = node[1]
    if node[0] != "lit":
        raise ValueError("notcc expects a character token")
    token = node[1]
    if token == "<any>":
        # Matches no character.
        return r"[^\s\S]"
    if token in CLASS_BODIES:
        return "[^" + CLASS_BODIES[token] + "]"
    text = literal_text(token)
    if len(text) != 1:
        raise ValueError("notcc expects one character")
    return "[^" + class_escape(text) + "]"


def to_regex(node):
    return _convert(node, True).text


def convert_spec(spec):
    return to_regex(parse_spec(spec))


class _SpecMatcher:
    """Set-of-end-positions matcher for one string, memoised by (node, start)."""

    def __init__(self, text):
        self.text = text
        self.memo = {}

    def ends(self, node, pos):
        key = (id(node), pos)
        if key not in self.memo:
            self.memo[key] = frozenset(self._ends(node, pos))
        return self.memo[key]

    def _char(self, pos, test):
        if pos < len(self.text) and test(self.text[pos]):
            return {pos + 1}
        return set()

    def _literal(self, pos, literal):
        if self.text.startswith(literal, pos):
            return {pos + len(literal)}
        return set()

    def _repeat(self, child, pos, low, high):
        limit = len(self.text) + low + 1
        result = {pos} if low == 0 else set()
        current = {pos}
        seen = set()
        count = 0
        while current and (high is None or count < high) and count <= limit:
            count += 1
            nxt = set()
            for start in current:
                nxt.update(self.ends(child, start))
            if count >= low:
                result.update(nxt)
                nxt -= seen
                seen.update(nxt)
            current = nxt
        return result

    def _ends(self, node, pos):
        text = self.text
        kind = node[0]
        if kind == "lit":
            token = node[1]
            if token == "<any>":
                return self._char(pos, lambda ch: True)
            if token in CLASS_SETS:
                return self._char(pos, CLASS_SETS[token].__contains__)
            return self._literal(pos, literal_text(token))
        if kind == "const":
            inner = node[1]
            if inner[0] == "lit":
                return self._literal(pos, literal_text(inner[1]))
            return self.ends(inner, pos)
        if kind == "concat":
            result = set()
            for mid in self.ends(node[1], pos):
                result.update(self.ends(node[2], mid))
            return result
        if kind == "or":
            return self.ends(node[1], pos) | self.ends(node[2], pos)
        if kind == "optional":
            return {pos} | self.ends(node[1], pos)
        if kind == "star":
            return self._repeat(node[1], pos, 0, None)
        if kind == "repeat":
            return self._repeat(node[1], pos, node[2], node[2])
        if kind == "repeatatleast":
            return self._repeat(node[1], pos, node[2], None)
        if kind == "repeatrange":
            return self._repeat(node[1], pos, node[2], node[3])
        if kind == "startwith":
            ends = self.ends(node[1], pos)
            if not ends:
                return set()
            return set(range(min(ends), len(text) + 1))
        if kind == "endwith":
            result = set()
            for start in range(pos, len(text) + 1):
                result.update(self.ends(node[1], start))
            return result
        if kind == "contain":
            first = None
            for start in range(pos, len(text) + 1):
                ends = self.ends(node[1], start)
                if ends:
                    end = min(ends)
                    first = end if first is None else min(first, end)
            if first is None:
                return set()
            return set(range(first, len(text) + 1))
        if kind == "and":
            return self.ends(node[1], pos) & self.ends(node[2], pos)
        if kind == "not":
            return set(range(pos, len(text) + 1)) - self.ends(node[1], pos)
        if kind == "notcc":
            target = node[1][1] if node[1][0] == "const" else node[1]
            if target[0] != "lit":
                raise ValueError("notcc expects a character token")
            token = target[1]
            if token == "<any>":
                return set()
            if token in CLASS_SETS:
                chars = CLASS_SETS[token]
            else:
                text = literal_text(token)
                if len(text) != 1:
                    raise ValueError("notcc expects one character")
                chars = frozenset(text)
            return self._char(pos, lambda ch: ch not in chars)
        raise ValueError(f"unknown node {kind}")


def fullmatch_spec(node, text):
    """True if the whole of text matches the parsed specification."""
    return len(text) in _SpecMatcher(text).ends(node, 0)


def split_examples(field):
    if field is None:
        return []
    text = field.strip()
    if not text:
        return []
    return text.split()
