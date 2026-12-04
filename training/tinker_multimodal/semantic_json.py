"""Strict JSON observations with unordered object keys and exact decimal numbers."""
from decimal import Decimal
import json
import re


def parse(raw):
    def pairs(items):
        if len({k for k,_ in items}) != len(items):
            raise ValueError("duplicate JSON object key")
        return dict(items)

    def invalid(value):
        raise ValueError("invalid JSON number "+value)

    return json.loads(raw.decode("utf-8"), object_pairs_hook=pairs, parse_float=Decimal, parse_int=Decimal,
                      parse_constant=invalid)


def typed(value):
    if isinstance(value, dict):
        return ("object", tuple((key, typed(value[key])) for key in sorted(value)))
    if isinstance(value, list):
        return ("array", tuple(typed(v) for v in value))
    return type(value).__name__, value


def toml_value(value):
    if isinstance(value, list):
        return [toml_value(v) for v in value]
    if not isinstance(value, dict):
        raise ValueError("expected TOML tagged value")
    if set(value) != {"type", "value"} or not isinstance(value["type"], str):
        return {k: toml_value(v) for k, v in value.items()}
    tag, data = value["type"], value["value"]
    if not isinstance(data, str):
        raise ValueError("TOML leaf payload must be a string")
    if tag in {"float", "integer"}:
        if tag == "integer" and not re.fullmatch(r"[+-]?[0-9]+", data):
            raise ValueError("invalid TOML integer result")
        if not re.fullmatch(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?(?:[Ee][+-]?[0-9]+)?|inf(?:inity)?|nan)", data, re.I):
            raise ValueError("invalid TOML numeric result")
        from decimal import InvalidOperation
        try:
            number = Decimal(data)
        except InvalidOperation as exc:
            raise ValueError("invalid TOML numeric result") from exc
        data = "nan" if number.is_nan() else number
    elif tag in {"datetime", "datetime-local", "time-local", "time"}:
        data = re.sub(r"(\.\d*?[1-9])0+(?=[+-]|Z|$)|\.0+(?=[+-]|Z|$)", r"\1", data)
        if data.endswith("Z"):
            data = data[:-1] + "+00:00"
    return {"type": tag, "value": data}


def observation(raw, codec="json"):
    content = parse(raw)
    if codec == "r6rs-reductions":
        if not isinstance(content, dict) or set(content) != {"first_rules", "allowed_values"}:
            raise ValueError("expected enabled rule names and complete terminal value sequences")
        # A reduction relation can produce the same outcome by many paths.
        # The order of values returned from one particular path remains significant.
        if not all(isinstance(items, list) for items in content.values()):
            raise ValueError("expected arrays for both sets")
        return tuple(frozenset(typed(member) for member in content[key]) for key in ("first_rules", "allowed_values"))
    if codec in ("decoder-batch", "toml-test-batch"):
        if not isinstance(content, list):
            raise ValueError("expected decoder result batch")
        normalized = []
        for entry in content:
            if not isinstance(entry, dict) or type(entry.get("ok")) is not bool:
                raise ValueError("decoder status must be boolean")
            if entry["ok"] and set(entry) == {"ok", "value"}:
                result = toml_value(entry["value"]) if codec == "toml-test-batch" else entry["value"]
                normalized.append({"ok": True, "value": result})
            elif not entry["ok"] and (set(entry) == {"ok"} or
                                      (set(entry) == {"ok", "error"} and isinstance(entry["error"], str))):
                normalized.append({"ok": False})
            else:
                raise ValueError("invalid decoder result envelope")
        content = normalized
    return typed(content)


def first_public_difference(actual, expected, codec):
    """Locate a difference after the same canonicalization used to accept a program."""
    wanted = observation(expected, codec)
    try:
        got = observation(actual, codec)
    except (ValueError, RecursionError) as exc:
        return {"error": str(exc)[:160]}
    path = []
    missing = ("missing", None)
    while got != wanted and got[0] == wanted[0] and got[0] in {"array", "object"}:
        if got[0] == "array":
            left, right = got[1], wanted[1]
            index = next((i for i, (a, b) in enumerate(zip(left, right)) if a != b), min(len(left), len(right)))
            path.append(index)
            got = left[index] if index < len(left) else missing
            wanted = right[index] if index < len(right) else missing
        else:
            left, right = dict(got[1]), dict(wanted[1])
            key = next(k for k in sorted(left.keys() | right.keys()) if left.get(k, missing) != right.get(k, missing))
            path.append(key)
            got, wanted = left.get(key, missing), right.get(key, missing)
    def preview(node):
        kind, value = node
        if kind in {"array", "object"}:
            return {"type": kind, "length": len(value)}
        return {"type": kind, "value": str(value)[:160]}
    return {"path": [item[:120] if isinstance(item, str) else item for item in path[:32]],
            "actual": preview(got), "expected": preview(wanted)}


def verify_neural_apply(row, prediction):
    """Score the complete answer returned by a model executing the frozen IR."""
    codec = "r6rs-reductions" if row.get("track") == "operational_rules_apply" else "json"
    expected = observation(row["verifier"]["expected_json"].encode(), codec)
    try:
        actual = observation(prediction.encode(), codec)
    except (ValueError, UnicodeError, RecursionError):
        return {"passed": False, "score": 0.0, "reason": "invalid_json"}
    passed = expected == actual
    return {"passed": passed, "score": float(passed), "reason": "ok" if passed else "semantic_mismatch"}
