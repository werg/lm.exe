"""Evaluate bounded authored CEL expressions with CEL-Python JSON activations."""
import json
import sys

from celpy import Environment, adapter, celtypes
from celpy.evaluation import CELEvalError


def semantic(value):
    if isinstance(value, celtypes.BoolType):
        return bool(value)
    if isinstance(value, list):
        return [semantic(item) for item in value]
    if isinstance(value, dict):
        return {key: semantic(item) for key, item in value.items()}
    return value


def evaluate(case):
    env = Environment()
    try:
        ast = env.compile(case["program"])
    except Exception:
        return {"error": "compile"}
    try:
        context = {key: adapter.json_to_cel(value) for key, value in case["input"].items()}
        return {"value": semantic(env.program(ast).evaluate(context))}
    except (CELEvalError, TypeError, ValueError):
        return {"error": "eval"}


if __name__ == "__main__":
    print(json.dumps([evaluate(case) for case in json.load(sys.stdin)], allow_nan=False))
