"""Score a frozen generated package by its downstream executor's observable behavior."""
import json
from .semantic_json import observation


def _normalized(raw):
    # Keep the production JSON verifier's exact numeric and type semantics throughout.
    kind, fields = observation(raw.encode())
    if kind != "object":
        raise ValueError("expected a package observation")
    state = dict(fields)
    if set(state) != {"calls", "world", "root_mode"}:
        raise ValueError("expected call outcomes, final filesystem and root mode")
    if state["calls"][0] != "array" or state["world"][0] != "array":
        raise ValueError("expected ordered calls and filesystem entries")
    files = {}
    for entry in state["world"][1]:
        path = dict(entry[1]).get("path") if entry[0] == "object" else None
        if not path or path[0] != "str" or path[1] in files:
            raise ValueError("missing or duplicate final path")
        files[path[1]] = entry
    state["world"] = files
    return state


def verify_downstream(row, prediction):
    expected = _normalized(row["verifier"]["expected_json"])
    try:
        actual = _normalized(prediction)
    except (AttributeError, ValueError, UnicodeError, RecursionError, OverflowError):
        return {"passed":False,"score":0.0,"reason":"invalid_package_observation"}
    matches = {key: actual[key] == expected[key] for key in expected}
    passed = all(matches.values())
    return {"passed":passed,"score":float(passed),"reason":"ok" if passed else "semantic_mismatch",
            "matched_calls":matches["calls"],"matched_filesystem":matches["world"] and matches["root_mode"]}


def composed_reward(native, machine, prediction):
    """Use native labels for both agents; expose executor fidelity to diagnose accidental agreement."""
    def grade(expected, proposed):
        return verify_downstream({"verifier":{"expected_json":json.dumps(expected,allow_nan=False)}},proposed)
    machine_grade = grade(native, json.dumps(machine,allow_nan=False))
    end_to_end = grade(native, prediction)
    fidelity = grade(machine, prediction)
    return {"score":float(machine_grade["passed"] and end_to_end["passed"]),
            "machine_matches_native":machine_grade["passed"], "executor_matches_native":end_to_end["passed"],
            "executor_matches_ir":fidelity["passed"], "end_to_end":end_to_end}
