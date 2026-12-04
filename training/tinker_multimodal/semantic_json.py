"""Strict JSON observations with unordered object keys and exact decimal numbers."""
from decimal import Decimal
import json


def observation(raw):
    def pairs(items):
        if len({k for k,_ in items}) != len(items):
            raise ValueError("duplicate JSON object key")
        return dict(items)

    def invalid(value):
        raise ValueError("invalid JSON number "+value)

    def typed(value):
        if isinstance(value, dict):
            return ("object",tuple((key,typed(value[key])) for key in sorted(value)))
        if isinstance(value,list):
            return ("array",tuple(typed(v) for v in value))
        return type(value).__name__,value
    parsed = json.loads(raw.decode("utf-8"), object_pairs_hook=pairs, parse_float=Decimal, parse_int=Decimal,
                        parse_constant=invalid)
    return typed(parsed)


def verify_neural_apply(row, prediction):
    """Score the complete answer returned by a model executing the frozen IR."""
    expected = observation(row["verifier"]["expected_json"].encode())
    try:
        actual = observation(prediction.encode())
    except (ValueError, UnicodeError, RecursionError):
        return {"passed": False, "score": 0.0, "reason": "invalid_json"}
    passed = expected == actual
    return {"passed": passed, "score": float(passed), "reason": "ok" if passed else "semantic_mismatch"}
