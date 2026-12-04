"""Lossless compact positional notation for the shared lm.pseudo/1 instruction tree."""
from __future__ import annotations

# The first item names an IR opcode. Ordinary arrays beginning with a reserved
# name use the 'list' escape. Unrecognized or extended objects stay as mappings.
FIELDS = {
    "literal": ("value",), "get": ("name",), "member": ("object", "property"),
    "unary": ("operator", "arg"), "binary": ("operator", "left", "right"),
    "logical": ("operator", "left", "right"), "conditional": ("test", "yes", "no"),
    "call": ("callee", "args"), "new": ("callee", "args"), "return": ("value",),
    "assign": ("operator", "target", "value", "prefix"), "declare": ("kind", "bindings"),
    "block": ("body",), "if": ("test", "yes", "no"), "throw": ("value",),
    "expression": ("value",), "function": ("name", "arrow", "params", "body"),
    "define": ("name", "arrow", "params", "body"), "regex": ("pattern", "flags"),
    "object": ("properties",), "template": ("strings", "values"),
    "for": ("init", "test", "update", "body"), "try": ("body", "handler", "finalizer"),
    "break": (), "continue": (),
}


def pack(value):
    if isinstance(value, dict):
        op = value.get("op")
        if isinstance(op, str) and op in FIELDS and set(value) == {"op", *FIELDS[op]}:
            return [op, *(pack(value[key]) for key in FIELDS[op])]
        return {key: pack(item) for key, item in value.items()}
    if isinstance(value, list):
        items = [pack(item) for item in value]
        if items and isinstance(items[0], str) and (items[0] in FIELDS or items[0] == "list"):
            return ["list", *items]
        return items
    return value


def unpack(value):
    if isinstance(value, dict):
        return {key: unpack(item) for key, item in value.items()}
    if isinstance(value, list):
        if value and isinstance(value[0], str):
            op = value[0]
            if op == "list":
                return [unpack(item) for item in value[1:]]
            if op in FIELDS:
                if len(value) != len(FIELDS[op]) + 1:
                    raise ValueError(f"Incorrect operand count for {op}")
                return {"op":op, **{key:unpack(item) for key, item in zip(FIELDS[op], value[1:])}}
        return [unpack(item) for item in value]
    return value
