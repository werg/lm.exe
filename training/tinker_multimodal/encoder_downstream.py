"""Grade a submitted CommonJS shared-IR artifact with a frozen neural executor."""

from dataclasses import dataclass
import json
import subprocess

from .downstream_package import composed_reward, verify_downstream
from .pseudo_notation import restore_module
from .pseudo_package import execute
from .pseudo_text import reference, render
from .repo_artifact import checkout

_INPUT_FIELDS = ("dirs", "files", "env", "argv")
_STEP_FIELDS = ("method", "args", "callback", "observe", "receiver", "saveAs", "returnType")
_INTERFACE = {"kind": "pseudo_apply", "exports": ["commonjs"]}


@dataclass(frozen=True)
class ExecutorReply:
    text: str
    input_tokens: int = 0
    output_tokens: int = 0
    status: str = "ok"


def package_inputs(fixture):
    inputs = {field: fixture[field] for field in _INPUT_FIELDS if field in fixture}
    inputs["calls"] = [
        {field: call[field] for field in _STEP_FIELDS if field in call}
        for call in fixture["calls"]
    ]
    return inputs


def validate_encoder_row(row):
    verifier = row["verifier"]
    contract = verifier["target_contract"]
    if (row.get("split") != "train" or verifier.get("kind") != "repo_transform_cli"
            or contract.get("language") != "lm.pseudo/1" or contract.get("run_interface") != _INTERFACE
            or contract.get("build_cmd") != []):
        raise ValueError(f"{row.get('id')}: downstream reward requires a train-only CommonJS encoder task")
    public, concealed = verifier["public_cases"], verifier["private_cases"]
    if not public or not concealed:
        raise ValueError(f"{row.get('id')}: downstream reward requires public and concealed native cases")
    def input_key(case):
        fixture = case["fixture"]
        return json.dumps([fixture.get("entry", contract["entry"].removesuffix(".ir.json")), package_inputs(fixture)],
                          sort_keys=True, allow_nan=False)
    if {input_key(case) for case in public} & {input_key(case) for case in concealed}:
        raise ValueError(f"{row.get('id')}: concealed cases overlap public inputs")
    for case in concealed:
        expected = json.dumps(case["observable"], allow_nan=False)
        if not verify_downstream({"verifier": {"expected_json": expected}}, expected)["passed"]:
            raise ValueError(f"{row.get('id')}: invalid concealed native observation")


def date_guide(fixture, inputs):
    if '"$dateUtc"' in inputs or any(step.get("returnType") in {"date", "json-with-dates"} for step in fixture["calls"]):
        return (' {"$dateUtc":n} encodes a Date at n UTC epoch milliseconds, or null for Invalid Date. '
                'returnType=date requires a Date result. json-with-dates preserves Date values inside arrays and objects.')
    return ""


def executor_prompt(modules, entry, fixture, *, files=None):
    if files is None:
        files = {path: render(ir) for path, ir in modules.items()}
    ir = "\n".join(f"{name}\n{text}" for name, text in sorted(files.items()))
    inputs = json.dumps(package_inputs(fixture), ensure_ascii=True, allow_nan=False)
    return (
        "Execute the supplied lm.pseudo/1 CommonJS package on the ordered calls. Begin in a fresh "
        "filesystem with root mode 448 (0700) and umask 022. Await promises and Node-style callbacks. "
        "The package modules are mounted separately from the observed working filesystem. "
        "For world, report only the final state of the working filesystem, including files created by the calls. "
        "A saveAs call returns a slot marker {\"$slot\":\"name\"}, and receiver selects that stored value. "
        "Environment observations request the initial/final environment semantics of the fixture. "
        "Return only a JSON object with calls, world, and root_mode. Each call is "
        "{\"return\":value} or {\"error\":{\"name\":..., \"message\":..., \"code\":... if present}}. "
        "Encode undefined as {\"$undefined\":true}. Include final files and directories even when unchanged. "
        "Use relative paths, types file/dir/symlink, decimal modes where applicable, exact text or base64 bytes, and exact "
        "symlink targets." + date_guide(fixture, inputs) + f"\nEntry: {entry}\n{ir}\nInitial inputs and calls: " + inputs
    )


def evaluate_encoder(row, store, handle, sample):
    """Gate reward on exact native equivalence of both VM and downstream outputs."""
    verifier = row["verifier"]
    panel = verifier["private_cases"]
    try:
        with checkout(store, handle["artifact_id"]) as (metadata, root):
            if (metadata != handle
                    or any(metadata[key] != value for key, value in verifier["target_contract"].items())):
                return {"score": 0.0, "status": "wrong_artifact_contract", "cases": []}
            modules = {
                path.relative_to(root).as_posix().removesuffix(".ir.json"): restore_module(json.loads(path.read_text()))
                for path in sorted(root.rglob("*.ir.json"))
            }
    except (OSError, KeyError, ValueError, TypeError, RecursionError):
        return {"score": 0.0, "status": "invalid_artifact", "cases": []}

    entry = metadata["entry"].removesuffix(".ir.json")
    observations = []
    machine_failed = False
    for case in panel:
        fixture, native = case["fixture"], case["observable"]
        try:
            actual, _ = execute("pseudo", modules, entry, fixture)
            grade = verify_downstream({"verifier": {"expected_json": json.dumps(native, allow_nan=False)}},
                                      json.dumps(actual, allow_nan=False))
        except (OSError, ValueError, RuntimeError, TypeError, RecursionError, subprocess.SubprocessError):
            return {"score": 0.0, "status": "machine_execution_failed",
                    "cases": [result for _, _, _, result in observations]}
        machine_failed |= not grade["passed"]
        result = {
            "machine_matches_native": grade["passed"], "machine_calls_match": grade.get("matched_calls", False),
            "machine_filesystem_matches": grade.get("matched_filesystem", False),
        }
        observations.append((fixture, native, actual, result))
    results = [result for _, _, _, result in observations]
    if machine_failed:
        return {"score": 0.0, "status": "machine_mismatch", "cases": results}

    from .free_pseudo import PagedPackageExecutor, package_text
    reader = PagedPackageExecutor({"executor": ("frozen-episode-sampler", sample)})
    files = {path: render(ir) for path, ir in modules.items()}
    packages = {}
    matches = True
    for fixture, native, machine, result in observations:
        start = fixture.get("entry", entry)
        if start not in packages:
            packages[start] = package_text(files, start)
        reply, meter = reader.apply("executor", packages[start], fixture, "lm.pseudo/1", guide=reference(compact_data=True),
                                    direct_text=executor_prompt(modules, start, fixture, files=files))
        if meter.get("paged"):
            result.update({k: meter[k] for k in ("paged", "turns", "read_pages", "context_resets")})
        result.update(input_tokens=reply.input_tokens, output_tokens=reply.output_tokens, executor_status=reply.status)
        if reply.status == "unavailable":
            return {"score": 0.0, "status": "sampler_unavailable", "cases": results}
        grade = composed_reward(native, machine, reply.text if reply.status == "ok" else "")
        result["executor_matches_native"] = grade["executor_matches_native"]
        result["executor_matches_ir"] = grade["executor_matches_ir"]
        result["executor_calls_match"] = grade["end_to_end"].get("matched_calls", False)
        result["executor_filesystem_matches"] = grade["end_to_end"].get("matched_filesystem", False)
        matches &= bool(grade["score"])
    return {"score": float(matches), "status": "ok" if matches else "executor_mismatch", "cases": results}
