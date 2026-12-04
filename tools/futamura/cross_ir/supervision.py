"""Export train-only residual references and evaluate a separate downstream KMP sampler."""
import argparse
import json
from pathlib import Path
import sys

from lower import ROOT, SCOPES, check_cases, dumps, sha
from tinker_multimodal.pseudo_text import parse, reference
from tinker_multimodal.semantic_json import observation

sys.path.insert(0, str(ROOT / "tools/interpreter_encoder"))
from evaluate import sample_jobs

RUN = ROOT / "runs/futamura-cross-cogen"
OUTPUT = ROOT / "runs/futamura-cross-ir"
CONTRACTS = {
    "kmp": "Return true if the first symbol list occurs contiguously within the second, otherwise false. The empty pattern occurs.",
    "power": "Compute the exact integer power for base followed by a nonnegative exponent.",
    "factor": "Return the Boolean primality judgement for the given positive integer.",
}


def load(path):
    return json.loads(path.read_text())


def store(path, body):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(body)
    temporary.replace(path)


def prompt(family, values, ir=None):
    text = CONTRACTS[family] + " Input is a positional JSON argument vector. Strings stand for Scheme symbols. "
    if ir is not None:
        text += ("Mentally execute this frozen lm.pseudo/1 interpreter on the arguments. "
                 "The module's export takes the positional values and packs them into the compiled residual call. "
                 "Use no tools.\n" + reference() + "\n" + ir + "\n")
    return text + "\nArguments: " + dumps(values) + "\nReturn only the resulting JSON primitive."


def qualified(args, family):
    report = load(args.out / "report.json")
    results = [report["matrix"][f"{family}/{project}"] for project in ("f1", "f2", "f3")]
    if any(v["total"] != v["passed"] for v in results):
        raise ValueError(f"{family} failed original native replay")
    if len({v["ir_sha256"] for v in results}) != 1 or len({v["residual_sha256"] for v in results}) != 1:
        raise ValueError("the projections did not produce identical verified residuals")
    return results[0]


def freeze(args):
    upstream = load(args.input / "report.json")
    examples = []
    for family in ("factor", "power"):
        manifest = qualified(args, family)
        ir = (args.out / f"{family}-f1.ir.txt").read_text().strip()
        cases = check_cases(args.input / family / "cases.json", SCOPES[family])
        residual = (args.input / family / "f1.sim").read_text()
        if sha(ir.encode()) != manifest["compact_text_sha256"] or sha(residual.encode()) != manifest["residual_sha256"]:
            raise ValueError("artifact changed after isolated verification")
        base = {
            "lang": "scheme", "split": "train", "workload": family,
            "upstream_family": "darius/cogen workloads; shared interpreter family",
            "source": "deterministically lowered, native-verified reference",
            "projection_origins": ["F1", "F2", "F3"], "residual_sha256": manifest["residual_sha256"],
            "artifact_sha256": manifest["ir_sha256"],
            "oss_repo": upstream["interpreter"], "oss_commit": upstream["commit"], "oss_license": "GPL-3.0",
            "guest_path": upstream["subjects"][family]["guest_path"],
            "specializer_repo": upstream["specializer"], "specializer_license": "GPL-2.0-or-later", "specializer_commit": upstream["specializer_commit"],
        }
        encoder = ("Translate the closed generated Scheme residual to one executable module in shared lm.pseudo/1 text. "
                   "The module receives positional JSON arguments and packs them into the compiled-entry proper list. "
                   "Only #f is false. Use exact bounded integers and proper lists.\n"
                   + reference() + "\nResidual:\n" + residual)
        examples.append({**base, "id": f"cross-futamura/{family}/encode", "task_mode": "encode_shared_ir",
                         "messages": [{"role": "user", "content": encoder}, {"role": "assistant", "content": ir}]})
        for i, case in enumerate(cases):
            examples.append({
                **base, "id": f"cross-futamura/{family}/apply/{i}", "task_mode": "neural_interpreter_apply",
                "verifier": {"kind": "neural_interpreter_apply", "expected_json": dumps(case["expected"])},
                "messages": [{"role": "user", "content": prompt(family, case["args"], ir)},
                             {"role": "assistant", "content": dumps(case["expected"])}],
            })
    store(args.out / "train.jsonl", "".join(dumps(r) + "\n" for r in examples))
    kmp = qualified(args, "kmp")
    ir = (args.out / "kmp-f1.ir.txt").read_text().strip()
    if sha(ir.encode()) != kmp["compact_text_sha256"] or sha(dumps(parse(ir)).encode()) != kmp["ir_sha256"]:
        raise ValueError("held-out IR artifact drift")
    inputs = [case["args"] for case in check_cases(args.input / "kmp/cases.json", SCOPES["kmp"])]
    store(args.out / "kmp-held-inputs.json", dumps(inputs))
    store(args.out / "kmp-held-manifest.json", dumps({
        "args_sha256": sha(dumps(inputs).encode()), "native_cases_sha256": kmp["native_cases_sha256"],
        "ir_sha256": kmp["ir_sha256"], "compact_text_sha256": kmp["compact_text_sha256"],
        "projections": ["F1", "F2", "F3"], "held_workload": "kmp", "train_workloads": ["factor", "power"],
        "native_panel_reuse": "Original archived native KMP workload; no KMP supervised row; same residual interpreter family.",
    }))
    print(f"{len(examples)} train-only rows, {len(inputs)} KMP held workloads", flush=True)


def sample(args):
    gate = load(args.gate)
    if gate["passed"] is not True:
        raise ValueError("expected gated sampler")
    manifest = load(args.out / "kmp-held-manifest.json")
    held = (args.out / "kmp-held-inputs.json").read_text()
    ir = (args.out / "kmp-f1.ir.txt").read_text().strip()
    if sha(held.encode()) != manifest["args_sha256"] or sha(ir.encode()) != manifest["compact_text_sha256"]:
        raise ValueError("held inputs or instructions changed")
    jobs = [(f"{mode}/{i}", prompt("kmp", values, ir if mode == "shared-ir" else None), 1024)
            for i, values in enumerate(json.loads(held)) for mode in ("direct", "shared-ir")]
    marker = args.out / "neural-protocol.json"
    frozen = {"prompt_jobs_sha256": sha(dumps(jobs).encode()), "seed_manifest_sha256": sha(dumps(manifest).encode()),
              "checkpoint": gate["checkpoint"], "model": gate["model"], "effort": 0.1, "temperature": 0,
              "per_answer_max_generated_tokens": 1024}
    if marker.exists() and load(marker) != frozen:
        raise ValueError("downstream sampling protocol changed")
    store(marker, dumps(frozen))
    path = args.out / "neural.private.jsonl"
    partial = args.out / "partial.private.jsonl"
    records = {r["job"]: r for file in (path, partial) if file.exists()
               for r in map(json.loads, file.read_text().splitlines()) if "text" in r}
    missing = [job for job in jobs if job[0] not in records]
    if missing:
        store(path, "".join(dumps(row) + "\n" for row in records.values()))
        records.update(sample_jobs(gate, missing, partial, 0.1, visible_channel=True))
    for job, prompt_text, cap in jobs:
        r = records[job]
        if r["prompt_sha256"] != sha(prompt_text.encode()) or r["max_tokens"] != cap:
            raise ValueError("downstream sample was from a different prompt")
    store(path, "".join(dumps(row) + "\n" for row in records.values()))


def grade(args):
    manifest = load(args.out / "kmp-held-manifest.json")
    native = args.input / "kmp/cases.json"
    if sha(native.read_bytes()) != manifest["native_cases_sha256"]:
        raise ValueError("native outcome source drift")
    cases = check_cases(native, 2)
    records = {r["job"]: r for r in map(json.loads, (args.out / "neural.private.jsonl").read_text().splitlines())}
    matrix = {}
    for mode in ("direct", "shared-ir"):
        flags, valid = [], 0
        prompts, generated = 0, 0
        for i, case in enumerate(cases):
            row = records[f"{mode}/{i}"]
            predicted = None
            if row.get("stop_reason") == "stop":
                try:
                    predicted = observation(row["text"].encode())
                except ValueError:
                    pass
            valid += predicted is not None
            flags.append(predicted == observation(dumps(case["expected"]).encode()))
            prompts += row["prompt_tokens"]
            generated += row.get("tokens", 0)
        matrix[mode] = {"passed": sum(flags), "total": len(flags), "valid_json": valid,
                        "prompt_tokens": prompts, "generated_tokens": generated}
    report = {"held": manifest, "protocol": load(args.out / "neural-protocol.json"), "matrix": matrix}
    store(args.out / "neural-report.json", json.dumps(report, indent=2) + "\n")
    print(json.dumps(matrix, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("freeze", "sample", "grade"))
    parser.add_argument("--input", type=Path, default=RUN)
    parser.add_argument("--out", type=Path, default=OUTPUT)
    parser.add_argument("--gate", type=Path, default=ROOT / "runs/eval-v17-tier3c-final-canary-gate/canary_gate.json")
    args = parser.parse_args()
    {"freeze": freeze, "sample": sample, "grade": grade}[args.phase](args)


if __name__ == "__main__":
    main()
