"""Grade a sparse filesystem observation on the supplied initial tree."""

from .apply_world import apply_delta
from .semantic_json import parse, typed


def verify_filesystem_delta(row, prediction):
    verifier = row["verifier"]
    try:
        submitted = parse(prediction.encode())
        if not isinstance(submitted, dict) or set(submitted) != set(verifier["response_fields"]):
            raise ValueError("unexpected delta response fields")
        delta = submitted.pop("changes")
        if not isinstance(delta, dict):
            raise ValueError("changes must be an object")

        reconstructed = apply_delta(verifier["initial_tree"], delta)
        expected = verifier["final_tree"]
        wanted_fields = parse(verifier["expected_fields"].encode())
        passed = reconstructed == expected and typed(submitted) == typed(wanted_fields)
    except (AttributeError, ArithmeticError, TypeError, ValueError, UnicodeError, RecursionError):
        return {"passed": False, "score": 0.0, "reason": "invalid_filesystem_delta"}
    return {"passed": passed, "score": float(passed), "reason": "ok" if passed else "semantic_mismatch"}
