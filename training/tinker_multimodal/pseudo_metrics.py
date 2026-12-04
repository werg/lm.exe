"""Grade a closed advance(glyphs) module against native public examples and the complete integer domain."""

import hashlib
import json

from .pseudo_notation import restore_module
from .pseudo_runner import apply_arguments
from .transform_cli import VerificationError


def verify_advances(target, root, cases, *, public_feedback):
    if target["build_cmd"]:
        raise VerificationError("expected an executable shared IR module")
    ir = restore_module(json.loads((root / target["entry"]).read_text()))
    for index, case in enumerate(cases):
        if "arguments" in case:
            expected = json.loads(case["expected_json"])
            inputs = [case["arguments"]]
        else:
            count = case["glyph_count"]
            if type(count) is not int or not 1 <= count <= 65536:
                raise VerificationError("invalid font glyph domain")
            # Each independent worker has a bounded stdout buffer.
            inputs = [
                [list(range(i, min(i + 1024, count)))] for i in range(0, count, 1024)
            ]
            expected = None
        values = []
        valid = True
        for args, result in zip(inputs, apply_arguments(ir, inputs), strict=True):
            part = result.get("value")
            if (
                not isinstance(part, list)
                or len(part) != len(args[0])
                or any(type(n) is not int for n in part)
            ):
                valid = False
                break
            values.extend(part)
        if expected is not None:
            valid = valid and values == expected
        elif valid:
            digest = hashlib.sha256(
                json.dumps(values, separators=(",", ":")).encode()
            ).hexdigest()
            valid = digest == case["expected_sha256"]
        if not valid:
            outcome = {
                "passed": False,
                "reason": "advance_mismatch",
                "case_index": index,
            }
            if public_feedback and expected is not None:
                outcome["public_diff"] = {
                    "actual": values[:64],
                    "expected": expected[:64],
                }
            return outcome
    return {"passed": True, "reason": "ok", "verified_cases": len(cases)}
