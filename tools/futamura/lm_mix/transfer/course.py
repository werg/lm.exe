"""Export executable F2/F3 supervision and grade submitted projection modules."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
DEST = ROOT / "runs/lm-mix-transfer"
BASE = "lm-mix-transfer/"
ID = "native-lm-mix-compiler-and-generator"
sys.path.insert(0, str(ROOT / "training"))
from tinker_multimodal.pseudo_notation import module_reference
from notation import decode, encode, REFERENCE


def wire(value):
    return json.dumps(value, separators=(",", ":"), ensure_ascii=False)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def load(directory, report, name):
    raw = (directory / (name + ".ir.json")).read_bytes().rstrip()
    if sha(raw) != report["stages"][name]["sha256"]:
        raise ValueError(f"{name}: staged artifact changed")
    return json.loads(raw)


def grade(directory, requests):
    child = subprocess.run(
        ["node", str(HERE / "grade.mjs"), str(directory.resolve())], input=wire(requests),
        capture_output=True, check=True, text=True, timeout=160,
    )
    return json.loads(child.stdout)


class Course:
    def __init__(self, directory):
        self.directory = directory
        self.report = read(directory / "report.json")
        raw = (directory / "cases.private.json").read_bytes().rstrip()
        if sha(raw) != self.report["private_case_sha256"]:
            raise ValueError("the private native case file changed")
        self.cases = json.loads(raw)
        self.tasks = {}
        self.rows = []
        self.lineage = {
            "jed": [self.report["jed"]],
            "jsonlogic": [self.report["jsonlogic"]["native"], self.report["jsonlogic"]["corpus"]],
        }

    def module(self, name):
        return load(self.directory, self.report, name)

    def put(self, task, projection, stage, prompt, answer, wrong, provenance, **params):
        gold = self.module(answer)
        completion = encode(gold)
        if decode(completion) != gold:
            raise ValueError("model-visible notation changed the executable module")
        key = "lm-mix-transfer/" + task
        pin = provenance[0]
        self.rows.append({
            "id": key, "task_id": key, "split": "train", "language": "lm.pseudo/1", "passed": True,
            "track": "futamura", "projection": projection, "stage": stage,
            "oss_repo": pin["repo"], "oss_commit": pin["revision"], "oss_license": pin["license"],
            "provenance": provenance,
            "messages": [
                {"role": "user", "content": prompt + "\n\n" + module_reference(compact_data=True) + '\n' + REFERENCE
                 + ' Include an entry string naming the exported top-level definition in the module envelope. '
                   'Return complete JSON without Markdown.'},
                {"role": "assistant", "content": wire(completion)},
            ],
            "metadata": {"artifact_sha256": self.report["stages"][answer]["sha256"],
                         "source_artifacts": params.pop("source_artifacts")},
        })
        self.tasks[key] = {"stage": stage, **params, "reference": answer, "substituted": wrong}

    def prepare(self):
        mixer = self.module("mixer")
        mixer_text = wire(encode(mixer))
        generator_text = wire(encode(self.module("generator")))
        self.put("generate-f3", "F3", "generator",
                 "Self-apply the supplied mixer M to itself to produce compiler generator G. "
                 "The fixed program is M and its binding named program is also M. "
                 "G exports a one-argument procedure accepting bindings. Given {program: I}, it must emit "
                 "a compiler for interpreter I. That compiler must specialize I from its own bindings to "
                 "a standalone target. Run every emitted stage without a preinstalled mixer or compiler.\n\n"
                 "Mixer M:\n" + mixer_text, "generator", "jsonlogic-f2-compiler",
                 self.lineage["jed"] + self.lineage["jsonlogic"], source_artifacts=["mixer"])
        for name, subjects in self.cases.items():
            other = "jed" if name == "jsonlogic" else "jsonlogic"
            interp = name + "-interpreter"
            int_text = wire(encode(self.module(interp)))
            compiler = name + "-f2-compiler"
            self.put(name + "/generate-f2", "F2", "compiler",
                     "Specialize the supplied mixer M to produce a compiler for interpreter I. "
                     "Apply self-specialization with M as the fixed program and {program: I} as the inner "
                     "binding. The resulting module must export one procedure accepting bindings, from "
                     "which it emits a standalone residual interpreter specialized to the supplied guest. "
                     "The compiler must work for different guest bindings and run with M and I absent.\n\n"
                     "Mixer M:\n" + mixer_text + "\n\nInterpreter I:\n" + int_text,
                     compiler, other + "-f2-compiler", self.lineage[name], lineage=name,
                     source_artifacts=["mixer", interp])
            self.put(name + "/apply-f3-generator", "F3", "compiler",
                     "Apply the supplied frozen compiler generator G to {program: I} and emit the resulting "
                     "compiler. Export a one-argument bindings procedure that emits standalone residuals "
                     "for different guest programs.\n\nCompiler generator G:\n" + generator_text
                     + "\n\nInterpreter I:\n" + int_text,
                     name + "-f3-compiler", other + "-f2-compiler", self.lineage[name], lineage=name,
                     source_artifacts=["generator", interp])
            candidates = ([item for item in subjects if item.get("split", "train") == "train"]
                          if name == "jsonlogic" else [item for item in subjects if item.get("split") == "train"][:2])
            compiler_text = wire(encode(self.module(compiler)))
            for index, item in enumerate(candidates):
                observed = self.report["cases"][name][item["key"]]
                if observed["distinct_dynamic_outputs"] < 2:
                    raise ValueError("a training application did not preserve dynamic dependence")
                provenance = self.lineage[name] + ([item["provenance"]] if "provenance" in item else [])
                self.put(name + "/apply-f2-" + str(index), "F2", "target",
                         "Apply the supplied frozen compiler C to the static bindings below. Output the "
                         "resulting executable residual. Preserve the interpreter's dynamic argument as the "
                         "sole exported parameter and keep the residual independent of C.\n\nCompiler C:\n"
                         + compiler_text + "\n\nUpstream guest:\n" + wire(item["guest"])
                         + "\n\nStatic bindings:\n" + wire(item["bindings"]),
                         observed["filename"], observed["wrong_specialization"]["filename"], provenance,
                         lineage=name, subject=item["key"], source_artifacts=[compiler])

    def qualify(self):
        from tinker_cookbook import model_info, renderers, tokenizer_utils
        from tinker_js.multimodal_stage17 import build_multimodal_sft_datums

        model = json.loads((ROOT / "training/configs/inkling-v17-stage4-joint-opsd-consolidate.json").read_bytes())["model"]
        renderer = renderers.get_renderer(model_info.get_recommended_renderer_name(model), tokenizer_utils.get_tokenizer(model))
        kept = []
        rejects = {}
        tokens = {}
        for row in self.rows:
            name = row["id"]
            try:
                datums, length = build_multimodal_sft_datums(
                    renderer, renderers.TrainOnWhat.CUSTOMIZED, row, max_ctx=65536,
                )
            except ValueError as error:
                if "exceeds max_ctx" not in str(error):
                    raise
                rejects[name] = str(error)
                continue
            if not datums or any(not any(weight > 0 for weight in item.loss_fn_inputs["weights"].data) for item in datums):
                raise ValueError(f"{name}: missing supervised answer")
            kept.append(row)
            tokens[name] = length
        if not any(row["stage"] == "generator" for row in kept):
            raise ValueError(f"direct F3 generation did not fit the trainer: {rejects}")
        qualified = {row["id"]: self.tasks[row["id"]] for row in kept}
        # F2 generation and F3 application emit the same compiler, so a replay for
        # the matching executable and grader boundary can serve both prompt variants.
        work = {}
        keys = {}
        for row in kept:
            name = row["id"]
            task = qualified[name]
            expected = decode(json.loads(row["messages"][-1]["content"]))
            wrong = self.module(task["substituted"])
            params = {key: value for key, value in task.items() if key not in ("reference", "substituted")}
            ids = []
            for artifact in (expected, wrong):
                request = {**params, "artifact": artifact}
                key = sha(wire(request).encode())
                work.setdefault(key, request)
                ids.append(key)
            keys[name] = ids
        verdicts = dict(zip(work, grade(self.directory, list(work.values())), strict=True))
        controls = {}
        for name, (positive, negative) in keys.items():
            reference, substituted = verdicts[positive], verdicts[negative]
            if not reference["passed"] or substituted["passed"]:
                raise ValueError(f"{name}: native candidate or substitution check failed")
            controls[name] = {"native_observations": reference["total"], "substituted": substituted}
        return kept, qualified, tokens, rejects, controls


def export(directory):
    course = Course(directory)
    course.prepare()
    rows, tasks, lengths, rejects, controls = course.qualify()
    data = b"".join(wire(row).encode() + b"\n" for row in rows)
    report = {
        "rows": len(rows), "train_sha256": sha(data),
        "native_receipt_sha256": sha((directory / "report.json").read_bytes()),
        "projection_tasks": tasks, "rendered_tokens": lengths, "rejected": rejects, "controls": controls,
    }
    notices = []
    for pin in course.report["notices"]:
        if sha((directory / pin["file"]).read_bytes()) != pin["sha256"]:
            raise ValueError(f"notice digest changed: {pin['path']}")
        notices.append({key: pin[key] for key in ("repo", "revision", "license", "path", "sha256")}
                       | {"runs_copy": BASE + pin["file"]})
    target = BASE + "train.jsonl"
    registry = {
        "inventory_entry": {
            "id": ID, "operator": "specialize", "evidence": "native_reference",
            "path": BASE + "course.json", "rows": [target], "select": list(report),
            "row_sha256": {target: ["train_sha256"]}, "supporting_notices": notices,
        },
        "sources": [{"path": target, "inventory": ID, "pool": "likelihood_rl_sources"}],
    }
    (directory / "train.jsonl").write_bytes(data)
    for name, value in (("course.json", report), ("registry.json", registry)):
        (directory / name).write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    print(wire({"rows": len(rows), "max_context": max(lengths.values()), "rejected": rejects, "sha256": sha(data)}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEST)
    sub = parser.add_subparsers(dest="command")
    custom = sub.add_parser("grade")
    custom.add_argument("task")
    custom.add_argument("candidate", type=Path)
    args = parser.parse_args()
    if args.command == "grade":
        task = read(args.out / "course.json")["projection_tasks"][args.task]
        params = {key: value for key, value in task.items() if key not in ("reference", "substituted")}
        result, = grade(args.out, [{**params, "artifact": decode(read(args.candidate))}])
        print(wire(result))
        sys.exit(not result["passed"])
    export(args.out)
