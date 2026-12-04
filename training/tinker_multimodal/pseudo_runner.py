"""Fresh-process Apply for numeric unary lm.pseudo modules and their C backend."""
import json
from pathlib import Path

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


def verify_unary(target, root, cases, *, public_feedback):
    if target["build_cmd"] or target["run_interface"]["exports"] != ["index(count)"]:
        raise VerificationError("unknown pseudo Apply ABI")
    ir = json.loads((root / target["entry"]).read_text())
    for i, case in enumerate(cases):
        outputs = run("apply", ir=ir, counts=case["counts"])
        expected = case["indices"]
        # JSON true/false must never pass as integer 1/0.
        if not isinstance(outputs, list) or not all(type(v) is int for v in outputs) or outputs != expected:
            result = {"passed": False, "reason": "apply_mismatch", "case_index": i}
            if public_feedback:
                result["public_diff"] = {"actual": outputs, "expected": expected}
            return result
    return {"passed": True, "reason": "ok", "verified_cases": len(cases)}
