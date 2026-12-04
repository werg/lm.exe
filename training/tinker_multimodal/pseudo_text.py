"""A lossless text rendering of the shared lm.pseudo/1 JSON instruction tree."""

from __future__ import annotations

import json
import re

from .pseudo_notation import FIELDS

_WORD = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_RESERVED = {"null": None, "true": True, "false": False}
_SURROGATE = re.compile(r"[\ud800-\udfff]")
_MODULE = "lm.pseudo/1"


def _string(value):
    if _WORD.fullmatch(value) and value not in _RESERVED:
        return value
    return json.dumps(value, ensure_ascii=bool(_SURROGATE.search(value)))


def _mapping(value):
    return "{" + ",".join(_string(key) + ":" + _render(item) for key, item in value.items()) + "}"


def _render(value):
    if isinstance(value, dict):
        op = value.get("op")
        if isinstance(op, str) and op in FIELDS and set(value) == {"op", *FIELDS[op]}:
            if op == "get" and isinstance(value["name"], str):
                return "$" + _string(value["name"])
            if op == "literal":
                return "@" + _render(value["value"])
            return op + "(" + ",".join(_render(value[field]) for field in FIELDS[op]) + ")"
        if set(value) == {"name"} and isinstance(value["name"], str):
            return "&" + _string(value["name"])
        return _mapping(value)
    if isinstance(value, list):
        return "[" + ",".join(_render(item) for item in value) + "]"
    if isinstance(value, str):
        return _string(value)
    if value is None or type(value) in (bool, int, float):
        return json.dumps(value, allow_nan=False)
    raise TypeError("Expected a JSON-compatible shared IR value")


def render(value):
    """Render a module, instruction or embedded JSON value."""
    if isinstance(value, dict) and set(value) == {"format", "body"} and value["format"] == _MODULE:
        if isinstance(value["body"], list):
            return _MODULE + "\n" + _render(value["body"])
    return _render(value)


class _Reader:
    def __init__(self, source):
        self.source = source
        self.position = 0
        self.decoder = json.JSONDecoder()

    def whitespace(self):
        while self.position < len(self.source) and self.source[self.position].isspace():
            self.position += 1

    def take(self, token):
        if self.source.startswith(token, self.position):
            self.position += len(token)
            return True
        return False

    def require(self, token):
        self.whitespace()
        if not self.take(token):
            raise ValueError(f"Expected {token!r} at position {self.position}")

    def json_atom(self):
        value, self.position = self.decoder.raw_decode(self.source, self.position)
        if isinstance(value, float):
            json.dumps(value, allow_nan=False)
        return value

    def word(self):
        match = _WORD.match(self.source, self.position)
        if not match:
            return None
        self.position = match.end()
        return match[0]

    def string(self):
        self.whitespace()
        if self.source.startswith('"', self.position):
            return self.json_atom()
        word = self.word()
        if word is None or word in _RESERVED:
            raise ValueError(f"Expected a string at position {self.position}")
        return word

    def items(self, closing):
        self.whitespace()
        items = []
        if not self.take(closing):
            while True:
                items.append(self.value())
                self.whitespace()
                if self.take(closing):
                    break
                self.require(",")
        return items

    def mapping(self):
        self.whitespace()
        result = {}
        if not self.take("}"):
            while True:
                key = self.string()
                if key in result:
                    raise ValueError(f"Duplicate mapping key {key!r}")
                self.require(":")
                result[key] = self.value()
                self.whitespace()
                if self.take("}"):
                    break
                self.require(",")
        return result

    def value(self):
        self.whitespace()
        if self.take("$"):
            return {"op": "get", "name": self.string()}
        if self.take("@"):
            return {"op": "literal", "value": self.value()}
        if self.take("&"):
            return {"name": self.string()}
        if self.take("{"):
            return self.mapping()
        if self.take("["):
            return self.items("]")
        name = self.word()
        if name is None:
            value = self.json_atom()
            if isinstance(value, (str, int, float)):
                return value
            raise ValueError(f"Expected a string or number at position {self.position}")
        self.whitespace()
        if not self.take("("):
            return _RESERVED.get(name, name)
        operands = self.items(")")
        if name not in FIELDS or len(operands) != len(FIELDS[name]):
            raise ValueError(f"Unknown opcode or wrong operand count for {name}")
        return {"op": name, **dict(zip(FIELDS[name], operands, strict=True))}


def parse(source):
    """Restore the exact shared JSON tree without interpreting instructions."""
    reader = _Reader(source)
    reader.whitespace()
    if reader.take(_MODULE):
        result = reader.value()
        if not isinstance(result, list):
            raise ValueError("A module body must be an instruction list")
        result = {"format": _MODULE, "body": result}
    else:
        result = reader.value()
    reader.whitespace()
    if reader.position != len(source):
        raise ValueError(f"Trailing data at position {reader.position}")
    return result


def reference(*, compact_data=False):
    forms = " ".join(
        f"{opcode}({','.join(fields)})" for opcode, fields in FIELDS.items()
        if compact_data or opcode != "jsonData"
    )
    return (
        "Text rendering of the shared lm.pseudo/1 JSON tree. A module is lm.pseudo/1 followed by "
        "its instruction list. OPCODE(args) gives fields in the order shown below. "
        "$name is get(name), @VALUE is literal(value), and &name is the binding {name:name}. "
        "Names can be JSON strings. Bare words are strings except true, false and null. "
        "Square brackets are lists; braces are named objects. "
        "Function parameters are bindings. Export assigns the function to member($module,@exports). "
        "Conditional and logical instructions preserve their normal lazy evaluation. "
        "Opcode fields: " + forms
    )
