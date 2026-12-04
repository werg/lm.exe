"""Structured prompt and admission contract for artifact-conditioned guest execution."""
import hashlib
import json

from .pseudo_text import parse, reference
from .semantic_json import verify_neural_apply


def wire(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(value):
    return hashlib.sha256(wire(value).encode()).hexdigest()


def guest_prompt(spec):
    artifact = spec["artifact"]
    guest = spec["guest"]
    tree = parse(artifact["text"])
    if tree.get("format") != "lm.pseudo/1" or digest(tree) != artifact["sha256"]:
        raise ValueError("Frozen interpreter digest does not match the shared IR")
    if set(guest) != {"program", "input"}:
        raise ValueError("Expected separate guest program and input")
    return (
        "Mentally apply the frozen module's exported function to the guest program and input. "
        "Use the supplied interpreter to determine semantics. Return one JSON value only.\n"
        + reference() + "\nFrozen interpreter:\n" + artifact["text"]
        + "\nGuest arguments:\n" + wire([guest["program"], guest["input"]])
    )


def validate_guest_message(row):
    messages = row["messages"]
    expected = {"role": "user", "content": guest_prompt(row["guest_execution"])}
    if not messages or messages[0] != expected:
        raise ValueError("Guest observation differs from the frozen interpreter and arguments")


def verify_guest_apply(row, prediction):
    try:
        validate_guest_message(row)
    except (ValueError, KeyError, TypeError, AttributeError):
        return {"passed": False, "score": 0.0, "reason": "invalid_guest_artifact_binding"}
    return verify_neural_apply(row, prediction)
