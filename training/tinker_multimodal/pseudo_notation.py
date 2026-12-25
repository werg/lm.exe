"""Lossless compact positional notation for the shared lm.pseudo/1 instruction tree."""
from __future__ import annotations

# The first item names an IR opcode. Ordinary arrays beginning with a reserved
# name use the 'list' escape. Unrecognized or extended objects stay as mappings.
FIELDS = {
    "jsonData": ("json",), "literal": ("value",), "get": ("name",), "member": ("object", "property"),
    "unary": ("operator", "arg"), "binary": ("operator", "left", "right"),
    "logical": ("operator", "left", "right"), "conditional": ("test", "yes", "no"),
    "call": ("callee", "args"), "new": ("callee", "args"), "return": ("value",),
    "assign": ("operator", "target", "value", "prefix"), "declare": ("kind", "bindings"),
    "block": ("body",), "if": ("test", "yes", "no"), "throw": ("value",),
    "expression": ("value",), "function": ("name", "arrow", "params", "body"),
    "define": ("name", "arrow", "params", "body"), "regex": ("pattern", "flags"),
    "object": ("properties",), "template": ("strings", "values"),
    "for": ("init", "test", "update", "body"), "try": ("body", "handler", "finalizer"),
    "array": ("elements",), "forOf": ("kind", "binding", "iterable", "body"),
    "while": ("test", "body"), "break": (), "continue": (),
}


NAMED_CONTROL = {
    "switch": (
        '{"op":"switch","discriminant":EXPR,"cases":[{"test":EXPR_OR_NULL,"body":[STATEMENT,...]},...]}. '
        'Evaluate the discriminant once. In the shared switch scope, test clauses in order with strict equality. '
        'If none matches, start at the clause whose test is null, if present. Execute from that clause through '
        'later clauses until break or another abrupt completion. A switch consumes its own break.'
    ),
    "sequence": (
        '{"op":"sequence","values":[EXPR,...]}. Evaluate each expression left to right with its effects '
        'and return the last value.'
    ),
    "doWhile": (
        '{"op":"doWhile","test":EXPR,"body":STATEMENT}. Execute the body before the first test. '
        'Retest after normal completion or continue, finish on break, and propagate return or throw.'
    ),
}


def named_control_reference(modules):
    """Describe only the named control forms present in the supplied module trees."""
    todo = list(modules.values())
    found = set()
    while todo:
        node = todo.pop()
        if isinstance(node, dict):
            op = node.get("op")
            if isinstance(op, str) and op in NAMED_CONTROL:
                found.add(op)
            todo.extend(node.values())
        elif isinstance(node, list):
            todo.extend(node)
    if not found:
        return ""
    return "\nNamed control forms use JSON objects inside either module notation. " + " ".join(
        text for op, text in NAMED_CONTROL.items() if op in found
    )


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

import json


def _hide_data(value):
    if isinstance(value, list):
        return [_hide_data(item) for item in value]
    if isinstance(value, dict):
        if len(value) == 1 and "json" in value:
            return ["jsonData", json.dumps(unpack(_hide_data(value["json"])), separators=(",", ":"))]
        return {key: _hide_data(item) for key, item in value.items()}
    return value


def module_document(ir):
    """Mark compact repository artifacts so literal arrays retain unambiguous semantics."""
    if (
        not isinstance(ir, dict)
        or not ({"format", "body"} <= set(ir) <= {"format", "body", "entry"})
        or ir["format"] != "lm.pseudo/1"
        or not isinstance(ir["body"], list)
        or ("entry" in ir and not isinstance(ir["entry"], str))
    ):
        raise ValueError("expected an lm.pseudo/1 module")
    out = {"format": ir["format"], "notation": "positional", "body": pack(ir["body"])}
    if "entry" in ir:
        out["entry"] = ir["entry"]
    return out


def restore_module(document):
    if (
        not isinstance(document, dict)
        or document.get("format") != "lm.pseudo/1"
        or not isinstance(document.get("body"), list)
        or ("entry" in document and not isinstance(document["entry"], str))
    ):
        raise ValueError("invalid lm.pseudo/1 module envelope")
    if "notation" not in document:
        return document
    notation = document["notation"]
    if notation == "positional":
        if not (set(document) <= {"format", "notation", "body", "entry"}):
            raise ValueError("unknown module notation")
        out = {"format": document["format"], "body": unpack(document["body"])}
        if "entry" in document:
            out["entry"] = document["entry"]
        return out
    if notation == "shared positional":
        if not (set(document) <= {"format", "notation", "body", "table", "entry"}):
            raise ValueError("unknown module notation")
        raw_table = document.get("table")
        if not isinstance(raw_table, list):
            raise ValueError("shared positional requires table array")
        table = []

        def expand(v):
            if isinstance(v, list):
                return [expand(item) for item in v]
            if isinstance(v, dict):
                if len(v) == 1 and "@" in v:
                    idx = v["@"]
                    if type(idx) is not int or idx < 0 or idx >= len(table):
                        raise ValueError("invalid forward or out-of-range shared-node index")
                    return table[idx]
                return {key: expand(val) for key, val in v.items()}
            return v

        for item in raw_table:
            table.append(expand(item))
        body = _hide_data(expand(document["body"]))
        out = {"format": document["format"], "body": unpack(body)}
        if "entry" in document:
            out["entry"] = document["entry"]
        return out
    raise ValueError("unknown module notation")


def module_reference(*, compact_data=False):
    forms = " ".join(
        f"{op}({','.join(args)})" for op, args in FIELDS.items()
        if compact_data or op != "jsonData"
    )
    compact_description = (
        'jsonData(json) evaluates a serialized JSON literal, allocating fresh arrays and objects on every call. '
        if compact_data else ''
    )
    return (
        'IR reference. A module is {"format":"lm.pseudo/1","notation":"positional","body":[STATEMENT,...]}. '
        'In the forms below, op(a,b) means the JSON array ["op",a,b]. Arrays of instructions or arguments '
        'are plain arrays. Escape an ordinary array starting with an opcode or "list" with a leading "list". '
        'Bindings use {"name":"identifier"} and an optional default expression. Declare takes a list of '
        '{"binding":BINDING,"value":EXPR_OR_NULL}. Object properties use {"key":EXPR,"value":EXPR} or {"spread":EXPR}. '
        'Function params are binding objects, arrow is a boolean, name can be null, and body is a block. '
        'Export by assigning to member(get("module"),literal("exports")) in an expression statement, with '
        'operator "=" and prefix false. Assign and return the values specified by the task contract. '
        'Use conditional for lazy branch selection. Numeric comparisons return booleans. '
        + compact_description +
        'Expanded modules omit notation and use {"op":"opcode",...} with the named fields below. '
        'Opcode fields in order: ' + forms
    )
