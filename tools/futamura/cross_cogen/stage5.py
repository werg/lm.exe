"""Export direct Similix projection supervision for the pinned cogen interpreter."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

from build import (
    COGEN, GUESTS, HERE, ROOT, SIM, ensure_pin, extra_declarations, invoke,
    object_at, sha, write,
)
from tinker_multimodal.semantic_json import observation

MODEL = "thinkingmachines/Inkling-2-Mini:peft:65536:free"
OUT = ROOT / "runs/inkling-v17-stage5-projection-diversity"
ENTRIES = {"power": "power", "factor": "prime?", "kmp": "search"}
FORMAT = "Return only the complete Similix Scheme source file. Do not use Markdown fences."
SPLIT = {"power": "train", "factor": "train", "kmp": "eval"}


def verify_hash(path, expected):
    content = path.read_bytes()
    if sha(content) != expected:
        raise ValueError(f"Native artifact hash mismatch for {path}")
    return content


def dump(path, obj):
    write(path, (json.dumps(obj, indent=2, ensure_ascii=False) + "\n").encode())


def jsonl(path, rows):
    write(path, "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows).encode())


def section(name, raw):
    return f"--- {name} ---\n{raw.decode()}"


def row(projection, workload, split, instructions, sources, reference):
    identifier = f"similix-cross-cogen-{projection.lower()}-{workload}"
    prompt = "\n\n".join([instructions, FORMAT, *(section(*source) for source in sources.items())])
    messages = [{"role": "user", "content": prompt}]
    if split == "train":
        messages.append({"role": "assistant", "content": reference.decode(), "train": True})
    return {
        "id": identifier, "task": f"futamura-{projection.lower()}", "split": split,
        "language": "racket", "track": "futamura", "passed": True, "messages": messages,
        "metadata": {
            "projection": projection, "workload": workload,
            "sources": {name: sha(raw) for name, raw in sources.items()},
            "oss_url": "https://github.com/darius/cogen", "oss_commit": COGEN,
            "oss_license": "GPL-3.0", "specializer_license": "GPL-2.0-or-later",
            "specializer_url": "https://github.com/shih-liang/Similix",
            "specializer_commit": SIM,
            "artifact_sha256": sha(reference), "artifact_bytes": len(reference),
        },
    }


def run_kmp_controls(native, extras, tests, reference, expected_case_count):
    binary = Path(shutil.which("racket")).resolve(strict=True)
    mounts = ["--ro-bind", str(binary.parents[1]), str(binary.parents[1]),
              "--tmpfs", "/tmp", "--dev", "/dev", "--proc", "/proc"]
    for path in [Path("/lib"), Path("/lib64"), Path.home() / ".local/share/racket"]:
        if path.exists():
            mounts += ["--ro-bind", str(path), str(path)]
    runtime = native / "runtime/residual"
    if any((runtime / f).exists() for f in ("spec.sim", "cogen.sim")):
        raise ValueError("Held residual must run without generic specializer and compiler generator")

    def execute(folder, *command):
        code, stdout, stderr, _ = invoke(
            [*mounts, "--bind", str(folder), "/work", "--ro-bind", str(runtime), "/runtime"],
            [str(binary), *command], cwd="/work", env={"HOME": str(Path.home())},
            seconds=90, memory_mb=2048,
        )
        if code:
            raise ValueError((stdout + stderr).decode(errors="replace")[-1400:])
        return stdout

    with TemporaryDirectory() as temporary:
        temp = Path(temporary)
        parse = temp / "parse"
        write(parse / "read.rkt", (HERE / "read_cases.rkt").read_bytes())
        write(parse / "tests.scm", tests)
        cases = json.loads(execute(parse, "read.rkt", "tests.scm", "programs/kmp.scm"))
        expected = [case["expected"] for case in cases]
        if len(cases) != expected_case_count or (parse / "entry.scm").read_text() != ENTRIES["kmp"]:
            raise ValueError("Held replay differs from the native receipt")
        if reference.count(b"(define (compiled-entry ") != 1:
            raise ValueError("Expected one generated entry procedure to wrap for the control")
        inverse = reference.replace(b"(define (compiled-entry ", b"(define (control-entry ", 1)
        inverse += b"\n(define (compiled-entry args) (not (control-entry args)))\n"
        comparisons = {}
        for label, artifact in {"reference": reference, "inverted-result": inverse}.items():
            work = temp / label
            for name, content in {
                "f1.sim": artifact, "extra.adt": extras, "inputs.scm": (parse / "inputs.scm").read_bytes(),
                "similix.scm": (HERE.parent / "similix.scm").read_bytes(),
                "stages.scm": (HERE / "stages.scm").read_bytes(),
            }.items():
                write(work / name, content)
            execute(work, "-I", "r5rs", "-f", "similix.scm", "--", "/runtime/", "run-f1", "stages.scm")
            tokens = (work / "answers.scm").read_text().split()
            actual = [json.loads({"#t": "true", "#f": "false"}[token]) for token in tokens]
            matches = [
                observation(json.dumps(a).encode()) == observation(json.dumps(b).encode())
                for a, b in zip(actual, expected, strict=True)
            ]
            if (label == "reference" and not all(matches)) or (label != "reference" and any(matches)):
                raise ValueError(f"Native held semantic check failed for {label}")
            comparisons[label] = {"artifact_sha256": sha(artifact), "actual": actual, "matched": sum(matches)}
    return {"cases": cases, "controls": comparisons}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--native", type=Path, default=ROOT / "runs/futamura-cross-cogen")
    parser.add_argument("--cogen", type=Path, default=ROOT / "runs/transform-sources/cogen")
    parser.add_argument("--similix", type=Path, default=ROOT / "runs/futamura-similix-verified/upstream")
    args = parser.parse_args()
    ensure_pin(args.cogen, "darius/cogen", COGEN)
    ensure_pin(args.similix, "shih-liang/Similix", SIM)
    native = args.native.resolve()
    report_bytes = (native / "report.json").read_bytes()
    report = json.loads(report_bytes)
    if (report["commit"], report["specializer_commit"]) != (COGEN, SIM):
        raise ValueError("Unexpected upstream revisions in native receipt")
    interpreter = object_at(args.cogen, COGEN, "terp.scm")
    libraries = {
        file: object_at(args.similix, SIM, "system/" + file)
        for file in ("spec.sim", "spec.adt", "scheme.adt")
    }
    extras = extra_declarations(interpreter.decode(), libraries["scheme.adt"].decode())
    annotated_source = {"terp.sim": b'(loadt "extra.adt")\n' + interpreter, "extra.adt": extras}
    compiler, derived, cogen = (
        verify_hash(native / name, report["shared_generators"][name])
        for name in ("f2-compiler.sim", "f3-compiler.sim", "cogen-derived.sim")
    )
    if compiler != derived:
        raise ValueError("Expected the two independent compiler routes to emit the same artifact")
    tests = object_at(args.cogen, COGEN, "test.scm")
    items, residuals = [], {}
    for guest in GUESTS:
        evidence = report["subjects"][guest]
        program = object_at(args.cogen, COGEN, evidence["guest_path"])
        if (evidence["status"], evidence["source"], evidence["tests_sha256"]) != ("verified", sha(program), sha(tests)):
            raise ValueError(f"Unverified workload {guest}")
        gold = [
            verify_hash(native / guest / (route + ".sim"), evidence["residuals"][route]["sha256"])
            for route in ("f1", "f2", "f3")
        ]
        if len(set(gold)) != 1:
            raise ValueError(f"Inconsistent projection artifacts for {guest}")
        residuals[guest] = gold[0]
        instructions = (
            "Perform the first Futamura projection using Similix. Specialize the supplied "
            f"interpreter's run procedure with program.scm and entry symbol {ENTRIES[guest]} fixed "
            "and its list of arguments dynamic. Emit compiled-entry with one list argument. "
            "It must execute with the original interpreter and guest absent. "
            "It may load the supplied extra.adt using loadt."
        )
        items.append(row("F1", guest, SPLIT[guest], instructions,
                         {**annotated_source, "program.scm": program}, gold[0]))
    items.append(row("F2", "interpreter", "train",
                     "Perform the second Futamura projection by specializing the supplied "
                     "Similix specializer to the supplied interpreter. Preprocess terp.sim "
                     "for entry run with binding times (s s d). Emit "
                     "generated-compiler (arg-pattern residual-goal). Its arg-pattern list "
                     "contains the guest Scheme definitions, the guest entry symbol, and ***. "
                     "The returned residual Scheme definitions must run without the guest or "
                     "interpreter. Use the Similix runtime interface without calling the generic specializer.",
                     {**annotated_source, **libraries}, compiler))

    from tinker_cookbook import model_info
    from tinker_cookbook.renderers import TrainOnWhat, get_renderer
    from tinker_cookbook.tokenizer_utils import get_tokenizer

    renderer = get_renderer(model_info.get_recommended_renderer_name(MODEL), get_tokenizer(MODEL))
    for item in items:
        messages = item["messages"]
        prompt = [msg for msg in messages if msg["role"] == "user"]
        reference = compiler if item["metadata"]["projection"] == "F2" else residuals[item["metadata"]["workload"]]
        full = [{**prompt[0], "trainable": False},
                {"role": "assistant", "content": reference.decode(), "trainable": True}]
        windows = renderer.build_supervised_examples(full, train_on_what=TrainOnWhat.CUSTOMIZED, effort=0.0)
        length = max(int(model_input.length) for model_input, _ in windows)
        supervised = sum(sum(bool(weight) for weight in weights) for _, weights in windows)
        if length > 65536 or not supervised:
            raise ValueError(f"{item['id']} exceeded context or had no loss coverage")
        item["metadata"].update(
            context_tokens=length, supervised_tokens=supervised,
            prompt_tokens=int(renderer.build_generation_prompt(prompt, effort=0.0).length),
        )

    held = run_kmp_controls(native, extras, tests, residuals["kmp"], report["subjects"]["kmp"]["cases"])
    for split in ("train", "eval"):
        jsonl(args.out / f"{split}.jsonl", [record for record in items if record["split"] == split])
    notice_entries = []
    notice_sources = (
        (args.cogen, "https://github.com/darius/cogen", COGEN, "GPL-3.0", "LICENSE", "cogen-LICENSE"),
        (args.similix, "https://github.com/shih-liang/Similix", SIM, "GPL-2.0-or-later", "COPYING", "similix-COPYING"),
    )
    base = args.out.name
    for repo, url, revision, license_, name, destination in notice_sources:
        raw = object_at(repo, revision, name)
        relative = f"notices/{destination}"
        write(args.out / relative, raw)
        notice_entries.append({
            "repo": url, "revision": revision, "license": license_, "path": name,
            "checkout_copies": [{"path": name, "runs_copy": f"{base}/{relative}", "sha256": sha(raw)}],
        })
    exports = {split: sha((args.out / f"{split}.jsonl").read_bytes()) for split in ("train", "eval")}
    dump(args.out / "receipt.json", {
        "exports": exports, "supporting_notices": notice_entries,
        "native_report_sha256": sha(report_bytes), "native_report": report,
        "compiler_generator": {"sha256": sha(cogen), "supervision": "omitted; shares the existing Similix F3 target"},
        "tokenizer_model": MODEL,
        "rows": {item["id"]: item["metadata"] for item in items},
        "held_kmp_replay": held,
    })
    train_path = f"{base}/train.jsonl"
    inventory_id = "native-similix-cross-cogen-projections"
    dump(args.out / "registry-entries.json", {
        "inventory_entry": {
            "id": inventory_id, "operator": "specialize", "evidence": "native_reference",
            "path": f"{base}/receipt.json", "rows": [train_path], "row_sha256": {train_path: ["exports", "train"]},
            "select": ["exports", "native_report", "rows", "held_kmp_replay", "compiler_generator"],
            "workload": "cross_project_first_order_scheme_projections", "effect": "pure_scalar",
            "supporting_notices": notice_entries,
        },
        "source": {"path": train_path, "inventory": inventory_id, "pool": "likelihood_rl_sources"},
    })
    dump(args.out / "fragment.json", {
        "lane": "similix-cross-cogen", "train": "train.jsonl", "eval": "eval.jsonl",
        "receipt": "receipt.json", "train_rows": 3, "eval_rows": 1,
        "eval_scope": "KMP workload held out within the shared interpreter and specializer lineage",
        "projection_routes": ["F1", "F2", "F3"], "supervised_projections": ["F1", "F2"],
    })


if __name__ == "__main__":
    main()
