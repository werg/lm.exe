#!/usr/bin/env python3
"""Build a native-verified next-observation operator for Similix MP."""
from __future__ import annotations

import argparse
from copy import deepcopy
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "training"))

from tinker_multimodal.transform_cli import invoke

PIN = "44ac2d70fbb1367bb6029d1267a7adc282b5415a"
UPSTREAM = "https://github.com/shih-liang/Similix"
LICENSE = "GPL-2.0-or-later"
VARIANTS = {"interpret": None, "f1": "direct-target", "f2": "compile-f2", "f3": "compile-f3"}
TOKEN = re.compile(r'\s+|;[^\n]*|"(?:(?:\\.)|[^"\\])*"|[()]|\'|[^\s()\'";]+')
CHANGE = {
    "(defprim (is-true? value) (not (null? value)))":
        "(defprim (is-true? value) (let ((truth (not (null? value)))) (trace-event (list 'guard value truth store)) truth))",
    """(defprim-opaque (init-store! input-V1* length-V2*)
  (set! store
	(append
	 input-V1*
	 (let f ((n length-V2*))
	   (if (= n 0) '() (cons '() (f (- n 1))))))))""":
        """(defprim-opaque (init-store! input-V1* length-V2*)
  (set! store
	(append
	 input-V1*
	 (let f ((n length-V2*))
	   (if (= n 0) '() (cons '() (f (- n 1)))))))
  (trace-event (list 'initialize store)))""",
    """(defprim-opaque (update-store! location value)
  (set-car! (list-tail store location) value))""":
        """(defprim-opaque (update-store! location value)
  (set-car! (list-tail store location) value)
  (trace-event (list 'write location value store)))""",
}


@dataclass(frozen=True)
class Symbol:
    name: str


def symbols(*names):
    return [Symbol(name) for name in names]


DYNAMIC_INPUTS = {
    "train": [
        ("one-x-one-y", [symbols("delta"), symbols("beta")]),
        ("one-x-nil-y", [symbols("gamma"), []]),
        ("two-x-one-y", [symbols("a", "m"), symbols("p")]),
        ("one-x-two-y", [symbols("g"), symbols("s", "t")]),
        ("two-x-two-y", [symbols("a", "r"), symbols("c", "u")]),
        ("nested-x-one-y", [[symbols("inner"), Symbol("outer")], symbols("tail")]),
    ],
    "dev": [
        ("three-x-two-y", [symbols("d", "h", "k"), symbols("left", "right")]),
        ("two-x-three-y", [symbols("zero", "succ"), symbols("red", "green", "blue")]),
        ("three-x-nil-y", [symbols("arg1", "arg2", "arg3"), []]),
        ("typed-x-one-y", [[0, "string", Symbol("name")], symbols("control")]),
    ],
}


def sexprs(source):
    tokens = [match[0] for match in TOKEN.finditer(source)
              if not match[0].isspace() and not match[0].startswith(";")]
    index = 0

    def read():
        nonlocal index
        if index >= len(tokens):
            raise ValueError("Unexpected end of Scheme data")
        token = tokens[index]
        index += 1
        if token == "(":
            result = []
            while index < len(tokens) and tokens[index] != ")":
                result.append(read())
            if index >= len(tokens):
                raise ValueError("Unclosed list")
            index += 1
            return result
        if token == "'":
            return [Symbol("quote"), read()]
        if token == "#t":
            return True
        if token == "#f":
            return False
        if token.startswith('"'):
            return json.loads(token)
        if re.fullmatch(r"[+-]?\d+", token):
            return int(token)
        if token in {")", "."} or token.startswith("#"):
            raise ValueError(f"Unqualified Scheme datum {token}")
        return Symbol(token)

    results = []
    while index < len(tokens):
        results.append(read())
    return results


def scheme(value):
    if isinstance(value, Symbol):
        if not re.fullmatch(r"[a-zA-Z0-9_-]+", value.name):
            raise ValueError("Unqualified symbol in dynamic input")
        return value.name
    if isinstance(value, list):
        return "(" + " ".join(map(scheme, value)) + ")"
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False)
    if type(value) is bool:
        return "#t" if value else "#f"
    if type(value) is int:
        return str(value)
    raise ValueError("Unqualified dynamic input datum")


def flat(value):
    if isinstance(value, Symbol):
        return {"symbol": value.name}
    if isinstance(value, list):
        return [flat(item) for item in value]
    return value


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def write(path, value):
    path.write_text(canonical(value) + "\n")


def equal(a, b, where):
    if canonical(flat(a)) != canonical(flat(b)):
        raise ValueError(f"Different Scheme observations at {where}")


def instrument(text):
    for before, after in CHANGE.items():
        if text.count(before) != 1:
            raise ValueError("Pinned ADT trace hook did not match exactly once")
        text = text.replace(before, after)
    return text


def collect(bundle, racket, addon, variant, tapped, queries):
    with TemporaryDirectory(prefix="similix-mp-events-") as work:
        root = Path(work)
        harness = root / "harness"
        harness.mkdir()
        shutil.copy2(ROOT / "tools/futamura/similix.scm", harness)
        shutil.copy2(HERE / "observe.scm", harness)
        shutil.copytree(bundle / "upstream/system", harness / "system", ignore=shutil.ignore_patterns("spec.sim", "cogen.sim"))
        trial = root / "trial"
        trial.mkdir()
        mp = bundle / "mp"
        primitive_text = (mp / "MP-int.adt").read_text()
        (trial / "MP-int.adt").write_text(instrument(primitive_text) if tapped else primitive_text)
        (trial / "queries.scm").write_text(scheme(queries) + "\n")
        filenames = ("power.MP", "MP-int.sim") if variant == "interpret" else (f"{variant}-target.sim",)
        for file in filenames:
            shutil.copy2(mp / file, trial)
        mounts = ["--ro-bind", "/usr", "/usr", "--dev", "/dev", "--tmpfs", "/tmp",
                  "--ro-bind", str(racket.parent.parent), str(racket.parent.parent),
                  "--ro-bind", str(addon), str(addon), "--ro-bind", str(harness), "/harness",
                  "--bind", str(trial), "/trial"]
        for name in ("/bin", "/lib", "/lib64"):
            path = Path(name)
            if path.is_symlink():
                mounts += ["--symlink", os.readlink(path), name]
            elif path.exists():
                mounts += ["--ro-bind", name, name]
        status, _, stderr, _ = invoke(mounts, [str(racket), "-I", "r5rs", "-f", "/harness/similix.scm", "--",
             "/harness/system/", "observe-mp", "/harness/observe.scm", variant],
             cwd="/trial", env={"PLTADDONDIR": str(addon)}, seconds=30, memory_mb=1792)
        if status:
            raise ValueError(stderr.decode(errors="replace")[-2000:])
        raw = trial / "events.scm"
        if raw.stat().st_size > 1024 * 1024:
            raise ValueError("Oversized Scheme observer output")
        records = {}
        active = None
        for line in raw.read_text().splitlines():
            record, = sexprs(line)
            if record[0] == Symbol("begin-case"):
                active = record[1]
                if active in records:
                    raise ValueError("Duplicate Scheme observation ID")
                records[active] = []
            else:
                records[active].append(record)
        return records


def independently_evaluate(program, inputs):
    tag, parameters, locals_, commands = program
    if tag != Symbol("program") or parameters[0] != Symbol("pars") or locals_[0] != Symbol("vars"):
        raise ValueError("Expected the pinned MP program interface")
    names = parameters[1:] + locals_[1:]
    if len(inputs) != len(parameters) - 1:
        raise ValueError("Wrong MP dynamic arity")
    store = inputs + [[] for _ in locals_[1:]]
    events = [[Symbol("initialize"), store.copy()]]
    fuel = 20_000

    def emit(tag, *data):
        nonlocal fuel
        fuel -= 1
        if fuel < 0:
            raise ValueError("MP observer fuel exceeded")
        events.append([Symbol(tag), *data, store.copy()])

    def expression(expr):
        if isinstance(expr, Symbol):
            return store[names.index(expr)]
        if not isinstance(expr, list) or not expr:
            raise ValueError("Unqualified MP expression")
        operator = expr[0].name
        if operator == "quote":
            return expr[1]
        a = expression(expr[1])
        if operator == "car" and isinstance(a, list) and a:
            return a[0]
        if operator == "cdr" and isinstance(a, list) and a:
            return a[1:]
        if operator == "atom":
            return [] if isinstance(a, list) and a else True
        if operator == "equal":
            return True if canonical(flat(a)) == canonical(flat(expression(expr[2]))) else []
        if operator == "cons":
            b = expression(expr[2])
            if isinstance(b, list):
                return [a, *b]
        raise ValueError(f"Unqualified MP expression: {operator}")

    def condition(expr):
        value = expression(expr)
        passed = value != []
        emit("guard", value, passed)
        return passed

    def block(body):
        last = "Finished block"
        for command in body:
            op = command[0].name
            if op == ":=":
                location = names.index(command[1])
                store[location] = expression(command[2])
                emit("write", location, store[location])
                last = None
            elif op == "if":
                last = block(command[2] if condition(command[1]) else command[3])
            elif op == "while":
                while condition(command[1]):
                    block(command[2])
                last = "Finished loop"
            else:
                raise ValueError(f"Unqualified MP command: {op}")
        return last

    result = block(commands)
    emit("finish", result)
    return events


def observed_event(record):
    tag = record[0].name
    if tag == "initialize":
        return {"event": tag, "store": flat(record[1])}
    if tag == "guard":
        return {"event": tag, "tested": flat(record[1]), "truth": record[2], "store": flat(record[3])}
    if tag == "write":
        return {"event": tag, "location": record[1], "value": flat(record[2]), "store": flat(record[3])}
    if tag == "finish":
        return {"event": tag, "return": flat(record[1]), "store": flat(record[2])}
    raise ValueError(f"Unknown observation {tag}")


def prompts(source, rules, traces):
    rows = []
    gold = {}
    for split, cases in DYNAMIC_INPUTS.items():
        for case, values in cases:
            trace = traces[case]
            writes = [i for i, record in enumerate(trace) if record["event"] == "write"]
            later = writes[min(4, len(writes) - 1)]
            for index in sorted({1, 2, later, len(trace) - 1}):
                id_ = f"mp-power:{case}:event-{index}"
                prompt = (
                    "Predict the next operational observation of the upstream MP interpreter. "
                    "Return one JSON object. Symbols are represented as {\"symbol\":\"name\"}, "
                    "proper lists as JSON arrays, strings and booleans as their JSON forms. "
                    "The store order is x, y, out, next, kn, using zero-based locations. "
                    "Initialize returns {event:'initialize',store}. "
                    "Each executed condition, including the last false loop guard, logs {event:'guard',tested,truth,store}. "
                    "Each assignment logs {event:'write',location,value,store} after the write. "
                    "Completion logs {event:'finish',return,store}. Keep every store slot. "
                    f"Predict event {index}, with zero-based numbering.\n\n"
                    f"Original power.MP source\n{source}\n"
                    f"Pinned interpreter operational clauses\n{rules}\n"
                    f"Dynamic inputs\n{canonical(flat(values))}\n"
                    f"Observed prefix\n{canonical(trace[:index])}"
                )
                messages = [{"role": "user", "content": prompt}]
                if split == "train":
                    messages.append({"role": "assistant", "content": canonical(trace[index])})
                else:
                    gold[id_] = trace[index]
                rows.append({"id": id_, "split": split, "task": "scheme-mp-next-observation", "messages": messages})
    return rows, gold


def build(bundle, output):
    output.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((bundle / "manifest.json").read_text())
    mp = bundle / "mp"
    if (manifest["upstream"], manifest["commit"], manifest["license"]) != (UPSTREAM, PIN, LICENSE):
        raise ValueError("Unexpected verified Similix bundle")
    for filename in ("MP-int.adt", "MP-int.sim", "power.MP"):
        if (mp / filename).read_bytes() != (bundle / "upstream/examples" / filename).read_bytes():
            raise ValueError(f"Unpinned input {filename}")
    for variant, stage in VARIANTS.items():
        if stage and sha((mp / f"{variant}-target.sim").read_bytes()) != manifest["subjects"]["mp"]["stages"][stage]["sha256"]:
            raise ValueError(f"Changed projection artifact {variant}")
    executable = shutil.which("racket")
    if executable is None:
        raise ValueError("Racket with r5rs-lib is required")
    racket = Path(executable).resolve()
    addon = Path(subprocess.check_output([racket, "-e", "(display (find-system-path 'addon-dir))"], text=True).strip())
    inputs = [list(case) for split in DYNAMIC_INPUTS.values() for case in split]
    source = (mp / "power.MP").read_text()
    program, = sexprs(source)
    raw = collect(bundle, racket, addon, "interpret", True, inputs)
    plain = collect(bundle, racket, addon, "interpret", False, inputs)
    for variant in ("f1", "f2", "f3"):
        tapped = collect(bundle, racket, addon, variant, True, inputs)
        alternate = collect(bundle, racket, addon, variant, False, inputs)
        for case, _ in inputs:
            equal(tapped[case], raw[case], f"{variant}/{case} full trace")
            equal(alternate[case], plain[case], f"{variant}/{case} uninstrumented outcome")
    for case, values in inputs:
        equal(raw[case], independently_evaluate(program, values), f"{case} independent intermediate states")
        equal(raw[case][-1:], plain[case], f"{case} tracing did not affect native outcome")

    try:
        collect(bundle, racket, addon, "interpret", False, [["nil-x-one-y", [[], symbols("beta")]]])
    except ValueError as error:
        if "mcdr: contract violation" not in str(error):
            raise
        declined = {"input_id": "nil-x-one-y", "reason": "native MP applies cdr to the empty list"}
    else:
        raise ValueError("Expected the pinned program to reject an empty x with nonempty y")

    traces = {case: [observed_event(event) for event in records] for case, records in raw.items()}
    mutated = deepcopy(traces["two-x-one-y"])
    mutated[1]["store"][0] = []
    if canonical(mutated) == canonical(traces["two-x-one-y"]):
        raise ValueError("Intermediate store mutation failed to discriminate")
    if canonical(mutated[-1]) != canonical(traces["two-x-one-y"][-1]):
        raise ValueError("Mutation must preserve final output")
    rules = (mp / "MP-int.sim").read_text().split("(define (evalBlock", 1)[1]
    rules = "(define (evalBlock" + rules.split(";-----------------------------------------------------------------------------")[0]
    rows, gold = prompts(source, rules, traces)
    for split in DYNAMIC_INPUTS:
        (output / f"{split}.jsonl").write_text("".join(canonical(row) + "\n" for row in rows if row["split"] == split))
    write(output / "dev-gold.private.json", gold)
    write(output / "trace.private.json", traces)
    receipt = {
        "upstream": UPSTREAM, "revision": PIN, "license": LICENSE,
        "license_sha256": sha((bundle / "upstream/COPYING").read_bytes()),
        "static_source": "examples/power.MP", "source_sha256": sha(source.encode()),
        "interpreter_sha256": sha((mp / "MP-int.sim").read_bytes()), "adt_sha256": sha((mp / "MP-int.adt").read_bytes()),
        "projected_target_sha256": {stage: sha((mp / f"{stage}-target.sim").read_bytes()) for stage in ("f1", "f2", "f3")},
        "observations": {case: {"events": len(observations), "trace_sha256": sha(canonical(observations).encode())}
                         for case, observations in traces.items()},
        "rejected_dynamic_input": declined,
        "split_queries": {split: len(cases) for split, cases in DYNAMIC_INPUTS.items()},
        "split_rows": {split: sum(row["split"] == split for row in rows) for split in DYNAMIC_INPUTS},
        "native_uninstrumented_agreement": True,
        "f1_f2_f3_full_trace_agreement": True,
        "independent_step_agreement": True,
        "final_only_control_cannot_detect_changed_intermediate_store": True,
        "intermediate_store_mutation_rejected": True,
    }
    write(output / "verification.json", receipt)
    shutil.copy2(bundle / "upstream/COPYING", output / "SIMILIX-COPYING")
    print(canonical(receipt["split_rows"]), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, default=ROOT / "runs/futamura-similix-verified")
    parser.add_argument("--output", type=Path, default=ROOT / "runs/operational-scheme-mp")
    parser.add_argument("--grade", type=Path, help="Candidate object keyed by sealed development row ID")
    args = parser.parse_args()
    if args.grade is None:
        build(args.bundle, args.output)
        return 0
    with TemporaryDirectory(prefix="mp-grade-") as temp:
        expected = Path(temp)
        build(args.bundle, expected)
        gold = json.loads((expected / "dev-gold.private.json").read_text())
        actual = json.loads(args.grade.read_text())
        correct = [id_ for id_, answer in gold.items() if isinstance(actual, dict) and id_ in actual and canonical(actual[id_]) == canonical(answer)]
        extras = sorted(set(actual) - set(gold)) if isinstance(actual, dict) else ["non-object"]
        passed = len(correct) == len(gold) and not extras
        print(canonical({"passed": passed, "correct": correct, "expected": len(gold), "extras": extras}))
        return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
