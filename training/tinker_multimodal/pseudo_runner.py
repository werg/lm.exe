"""Fresh-process Apply for numeric unary lm.pseudo modules and their C backend."""
import json
import subprocess
from pathlib import Path

from .pseudo_notation import restore_module
from .transform_cli import VerificationError, invoke


ROOT = Path(__file__).resolve().parents[2]


def run(action, **payload):
    mounts = ["--ro-bind", "/usr/bin/node", "/bin/node", "--dev", "/dev", "--tmpfs", "/tmp"]
    for directory in ("/lib", "/lib64", "/usr/share/nodejs"):
        if Path(directory).exists():
            mounts += ["--ro-bind", directory, directory]
    for path in ("node_modules/acorn", "tools/lm_pseudo/core.mjs", "tools/universal_ir/plural.mjs"):
        mounts += ["--ro-bind", str(ROOT/path), "/app/"+path]
    code, stdout, stderr, _ = invoke(mounts, ["/bin/node", "--jitless", "--no-global-search-paths",
        "--max-old-space-size=96", "/app/tools/universal_ir/plural.mjs"], cwd="/tmp",
        memory_mb=1792, stdin=json.dumps({"action": action, **payload}).encode())
    if code:
        raise VerificationError(stderr.decode(errors="replace")[-1200:])
    return json.loads(stdout)


def apply_arguments(ir, arguments):
    """Apply a frozen module in a fresh isolated JSON worker per argument vector."""
    request = {"artifact": {"format": "lm.pseudo/1", "ir": ir},
               "programs": [{"mode": "semantic-json", "args": args} for args in arguments]}
    try:
        process = subprocess.run(["node", str(ROOT / "tools/interpreter_encoder/apply.mjs")],
                                 input=json.dumps(request), text=True, capture_output=True, check=True,
                                 timeout=3 * len(arguments) + 10)
    except subprocess.SubprocessError as exc:
        raise VerificationError("isolated interpreter worker failed") from exc
    return json.loads(process.stdout)["results"]


def verify_apply(target, root, cases, *, public_feedback):
    abi = target["run_interface"]["exports"]
    if abi == ["advance(glyphs)"]:
        from .pseudo_metrics import verify_advances
        return verify_advances(target, root, cases, public_feedback=public_feedback)
    if abi == ["commonjs"]:
        from .pseudo_package import verify_package
        return verify_package(target, root, cases, public_feedback=public_feedback)
    if abi == ["apply(filter,inputs)"] and not target["build_cmd"]:
        from .semantic_json import observation
        ir = restore_module(json.loads((root / target["entry"]).read_text()))
        results = apply_arguments(ir,[c["arguments"] for c in cases])
        for i,(case,out) in enumerate(zip(cases,results,strict=True)):
            if "value" not in out or observation(json.dumps(out["value"]).encode()) != observation(case["expected_json"].encode()):
                result = {"passed":False,"reason":"apply_mismatch","case_index":i}
                if public_feedback:
                    result["public_diff"] = {"observed":out,"expected_json":case["expected_json"]}
                return result
        return {"passed":True,"reason":"ok","verified_cases":len(cases)}
    if target["build_cmd"] or abi not in (["index(count)"], ["parse(hex)"]):
        raise VerificationError("unknown pseudo Apply ABI")
    ir = restore_module(json.loads((root / target["entry"]).read_text()))
    for i, case in enumerate(cases):
        if abi == ["index(count)"]:
            outputs = run("apply", ir=ir, counts=case["counts"])
            expected = case["indices"]
            # Python's plain bool/int equality is insufficient for this ABI.
            passed = isinstance(outputs, list) and all(type(v) is int for v in outputs) and outputs == expected
        else:
            from .semantic_json import observation
            outputs = run("apply-one", ir=ir, args=[case["hex"]])
            expected = case["value"]
            passed = observation(json.dumps(outputs).encode()) == observation(json.dumps(expected).encode())
        if not passed:
            result = {"passed": False, "reason": "apply_mismatch", "case_index": i}
            if public_feedback:
                result["public_diff"] = {"actual": outputs, "expected": expected}
            return result
    return {"passed": True, "reason": "ok", "verified_cases": len(cases)}
