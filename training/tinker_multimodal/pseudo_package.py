"""Execute a restored multi-module pseudo package with an external filesystem observer."""
import base64
import json
from pathlib import Path
import stat
import tempfile

from .pseudo_notation import restore_module
from .pseudo_runner import ROOT
from .semantic_json import observation
from .transform_cli import VerificationError, invoke


def snapshot(root):
    entries = []
    def visit(directory):
        for path in sorted(directory.iterdir(), key=lambda p:p.name):
            mode = path.lstat().st_mode
            item = {"path":path.relative_to(root).as_posix(), "mode":stat.S_IMODE(mode)}
            if stat.S_ISDIR(mode):
                entries.append({**item,"type":"dir"})
                visit(path)
            elif stat.S_ISREG(mode):
                raw = path.read_bytes()
                try:
                    value = {"text":raw.decode()}
                except UnicodeDecodeError:
                    value = {"base64":base64.b64encode(raw).decode()}
                entries.append({**item,"type":"file",**value})
            elif stat.S_ISLNK(mode):
                entries.append({"path":item["path"],"type":"symlink","target":str(path.readlink())})
            else:
                raise VerificationError("unsupported final filesystem node")
    visit(root)
    return entries


def execute(engine, modules, entry, fixture, *, trace=None, dependency_probe=None, initialization=None):
    mounts = ["--ro-bind","/usr/bin/node","/bin/node","--dev","/dev","--proc","/proc","--size","16777216","--tmpfs","/tmp"]
    for directory in ("/lib","/lib64","/usr/share/nodejs"):
        if Path(directory).exists():
            mounts += ["--ro-bind",directory,directory]
    for path in ("node_modules/acorn","tools/lm_pseudo/core.mjs","tools/lm_pseudo/worker.mjs"):
        mounts += ["--ro-bind",str(ROOT/path),"/app/"+path]
    payload = {"engine":engine,"modules":modules,"entry":fixture.get("entry",entry),"fixture":fixture,"specialize":True, "trace":trace is not None}
    if initialization is not None:
        payload["initialization"] = True
    if dependency_probe is not None:
        payload["dependencyProbe"] = dependency_probe[0]
    with tempfile.TemporaryDirectory() as tmp:
        world = Path(tmp)
        mounts += ["--bind",str(world),"/tmp/world"]
        code, stdout, stderr, elapsed = invoke(mounts,["/bin/node","--jitless","--no-global-search-paths",
            "--max-old-space-size=96","/app/tools/lm_pseudo/worker.mjs"],cwd="/tmp",memory_mb=1792,
            stdin=json.dumps(payload).encode())
        if code:
            raise VerificationError("package execution failed: "+stderr.decode(errors="replace")[-800:])
        report = json.loads(stdout)
        if initialization is not None:
            reported = report.get("initialization")
            if not isinstance(reported, dict) or set(reported) != {"modules", "exports"}:
                raise VerificationError("missing package initialization observations")
            initialization.update(reported)
        if trace is not None:
            if engine != "pseudo" or not isinstance(report.get("controlTrace"), list):
                raise VerificationError("missing shared IR control-flow trace")
            trace.extend(report["controlTrace"])
        if dependency_probe is not None:
            calls = report.get("dependencyCalls")
            if engine != "native" or not isinstance(calls, list):
                raise VerificationError("missing native dependency observations")
            dependency_probe[1].extend(calls)
        observed = report.get("observable") if isinstance(report, dict) else None
        if not isinstance(observed, dict) or not isinstance(observed.get("calls"), list):
            raise VerificationError("package worker returned an invalid observation")
        calls = observed["calls"]
        if len(calls) != len(fixture["calls"]) or any(
            not isinstance(call, dict) or set(call) not in ({"return"}, {"error"}) for call in calls
        ):
            raise VerificationError("package worker returned an invalid call sequence")
        observed = {"calls": calls, "world": snapshot(world), "root_mode": stat.S_IMODE(world.stat().st_mode)}
        return observed,elapsed


def verify_package(target,root,cases,*,public_feedback):
    if target["build_cmd"]:
        raise VerificationError("pseudo modules require no build action")
    modules = {}
    for file in sorted(root.rglob("*.ir.json")):
        name = file.relative_to(root).as_posix().removesuffix(".ir.json")
        modules[name] = restore_module(json.loads(file.read_text()))
    entry = target["entry"].removesuffix(".ir.json")
    elapsed = []
    for index, case in enumerate(cases):
        actual, duration = execute("pseudo",modules,entry,case["fixture"])
        expected = case["observable"]
        if observation(json.dumps(actual).encode()) != observation(json.dumps(expected).encode()):
            result = {"passed":False,"reason":"package_semantic_mismatch","case_index":index}
            if public_feedback:
                result["mismatch"] = [k for k in expected if actual.get(k) != expected[k]]
            return result
        elapsed.append(duration)
    return {"passed":True,"reason":"ok","verified_cases":len(cases),"run_seconds":elapsed,
            "module_count":len(modules)}
