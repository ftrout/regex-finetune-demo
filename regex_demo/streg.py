"""Convert StructuredRegex DSL specifications into Python regular expressions."""

CLASS_TOKENS = {
    "<num>": "[0-9]",
    "<cap>": "[A-Z]",
    "<low>": "[a-z]",
    "<let>": "[A-Za-z]",
    "<any>": ".",
    "<spec>": r"[-,;.+:!@#_$%&*=^]",
}

NEG_CLASS_TOKENS = {
    "<num>": "[^0-9]",
    "<cap>": "[^A-Z]",
    "<low>": "[^a-z]",
    "<let>": "[^A-Za-z]",
    "<any>": r"(?!)",
    "<spec>": r"[^-,;.+:!@#_$%&*=^]",
}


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
            return ("repeatrange", child, low, high)
        raise ValueError(f"unparsed token {token}")


def escape_literal(text):
    return re_escape(text)


def re_escape(text):
    special = set(r".^$*+?{}[]\|()")
    return "".join("\\" + ch if ch in special else ch for ch in text)


def literal_text(token):
    if token.startswith("<") and token.endswith(">"):
        return token[1:-1]
    return token


def to_regex(node):
    kind = node[0]
    if kind == "lit":
        token = node[1]
        if token in CLASS_TOKENS:
            return CLASS_TOKENS[token]
        return escape_literal(literal_text(token))
    if kind == "const":
        inner = node[1]
        if inner[0] != "lit":
            return to_regex(inner)
        return escape_literal(literal_text(inner[1]))
    if kind == "concat":
        return "(?:" + to_regex(node[1]) + ")(?:" + to_regex(node[2]) + ")"
    if kind == "or":
        return "(?:" + to_regex(node[1]) + "|" + to_regex(node[2]) + ")"
    if kind == "optional":
        return "(?:" + to_regex(node[1]) + ")?"
    if kind == "star":
        return "(?:" + to_regex(node[1]) + ")*"
    if kind == "repeat":
        return "(?:" + to_regex(node[1]) + "){" + str(node[2]) + "}"
    if kind == "repeatatleast":
        return "(?:" + to_regex(node[1]) + "){" + str(node[2]) + ",}"
    if kind == "repeatrange":
        return "(?:" + to_regex(node[1]) + "){" + str(node[2]) + "," + str(node[3]) + "}"
    if kind == "startwith":
        return "(?:" + to_regex(node[1]) + ").*"
    if kind == "endwith":
        return ".*(?:" + to_regex(node[1]) + ")"
    if kind == "contain":
        return ".*(?:" + to_regex(node[1]) + ").*"
    if kind == "and":
        # Full-string intersection: the whole string must match both sides.
        return "(?=(?:" + to_regex(node[1]) + r")\Z)(?:" + to_regex(node[2]) + ")"
    if kind == "not":
        return r"(?!(?:" + to_regex(node[1]) + r")\Z).*"
    if kind == "notcc":
        return negated_class(node[1])
    raise ValueError(f"unknown node {kind}")


def negated_class(node):
    if node[0] == "const":
        node = node[1]
    if node[0] != "lit":
        raise ValueError("notcc expects a character token")
    token = node[1]
    if token in NEG_CLASS_TOKENS:
        return NEG_CLASS_TOKENS[token]
    text = literal_text(token)
    if len(text) != 1:
        raise ValueError("notcc expects one character")
    if text == "]":
        return r"[^\]]"
    if text == "\\":
        return r"[^\\]"
    if text == "^":
        return r"[^\^]"
    if text == "-":
        return r"[^\-]"
    return "[^" + text + "]"


def convert_spec(spec):
    tokens = tokenize(spec)
    tree = Parser(tokens).parse()
    return to_regex(tree)


def split_examples(field):
    if field is None:
        return []
    text = field.strip()
    if not text:
        return []
    return text.split()
