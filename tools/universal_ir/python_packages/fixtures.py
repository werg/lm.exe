"""Recover authored upstream assertions without running the surrounding tests."""

import ast
from datetime import timedelta
import operator


OPERATORS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul}


def value(node, variables):
    if isinstance(node, ast.Name):
        return variables[node.id]
    if isinstance(node, ast.BinOp):
        return OPERATORS[type(node.op)](value(node.left, variables), value(node.right, variables))
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return -value(node.operand, variables)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        args = [value(arg, variables) for arg in node.args]
        kwargs = {arg.arg: value(arg.value, variables) for arg in node.keywords}
        return {"len": len, "sum": sum, "timedelta": timedelta}[node.func.id](*args, **kwargs)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "total_seconds":
        return value(node.func.value, variables).total_seconds()
    if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "timedelta":
        return {"max": timedelta.max, "min": timedelta.min}[node.attr]
    return ast.literal_eval(node)


def width_cases(text):
    for test in ast.parse(text).body:
        if not isinstance(test, ast.FunctionDef):
            continue
        variables = {}
        supported, expected = {}, {}
        for statement in test.body:
            if isinstance(statement, ast.Assign):
                name = statement.targets[0].id
                rhs = statement.value
                if isinstance(rhs, ast.Call) and isinstance(rhs.func, ast.Attribute) and rhs.func.attr == "wcswidth":
                    supported[name] = [{"method": "wcswidth", "args": [value(arg, variables) for arg in rhs.args]}]
                elif name == "length_each":
                    phrase = variables["phrase"]
                    supported[name] = [{"method": "wcwidth", "args": [char]} for char in phrase]
                else:
                    variables[name] = value(rhs, variables)
            elif isinstance(statement, ast.Assert):
                check = statement.test
                if not isinstance(check, ast.Compare) or not isinstance(check.ops[0], ast.Eq):
                    raise ValueError(f"{test.name}: unexpected authored assertion")
                expected[check.left.id] = value(check.comparators[0], variables)
        assertions = []
        calls = []
        for name, result in expected.items():
            selected = supported[name]
            calls.extend(selected)
            assertions.extend(({"equal": item} for item in result) if name == "length_each" else [{"equal": result}])
        if calls:
            yield {"id": test.name, "calls": calls}, assertions, test.lineno


def duration_cases(text):
    variables = {}
    parser, formatter = [], []
    for statement in ast.parse(text).body:
        if not isinstance(statement, ast.Assign):
            continue
        name = statement.targets[0].id
        if name == "cases":
            for case in statement.value.elts:
                literal, valid, expected = (value(item, variables) for item in case.elts)
                parser.append(({"method": "from_str", "args": [literal]},
                               {"milliseconds": expected} if valid else {"duration_error_contains": literal},
                               case.lineno))
        elif name == "format_cases":
            for case in statement.value.elts:
                td, default, extended = (value(item, variables) for item in case.elts)
                delta = {"days": td.days, "seconds": td.seconds, "microseconds": td.microseconds}
                formatter.append(({"method": "to_str", "args": [delta]}, {"equal": default}, case.lineno))
                formatter.append(({"method": "to_str", "args": [delta, True]}, {"equal": extended}, case.lineno))
        else:
            variables[name] = value(statement.value, variables)
    for operation, items in (("parse", parser), ("format", formatter)):
        for offset in range(0, len(items), 6):
            calls, assertions, lines = zip(*items[offset:offset+6], strict=True)
            yield {"id": f"{operation}-{offset//6}", "calls": list(calls)}, list(assertions), list(lines)


def authored_agreement(expected, observed):
    if len(expected) != len(observed):
        return False
    for target, step in zip(expected, observed, strict=True):
        if "equal" in target and step != {"return": target["equal"]}:
            return False
        if "milliseconds" in target:
            if "return" not in step or timedelta(**step["return"]).total_seconds() * 1000 != target["milliseconds"]:
                return False
        if "duration_error_contains" in target:
            error = step.get("error", {})
            if error.get("name") != "DurationError" or target["duration_error_contains"] not in error["message"]:
                return False
    return True
