"""Export and grade executable compiler and generator projection tasks."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path[:0] = [str(HERE.parent / "transfer"), str(ROOT / "training")]
from notation import REFERENCE, decode, encode
from tinker_multimodal.pseudo_notation import module_reference
from windows import assemble, audit, mixer_source, plan


def wire(value):
    return json.dumps(value, separators=(",", ":"), ensure_ascii=False)


def sha(raw):
    return sha256(raw).hexdigest()


def grade(out, requests):
    process = subprocess.run(["node", str(HERE / "grade.mjs"), str(out)], input=wire(requests),
                             text=True, capture_output=True, check=True, timeout=160)
    return json.loads(process.stdout)


def main():
    from tinker_cookbook import model_info, renderers, tokenizer_utils

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "runs/futamura-property-projections")
    parser.add_argument("--grade", nargs=2, metavar=("TASK", "CANDIDATE"))
    parser.add_argument("--assemble", nargs=2, metavar=("RESPONSES", "OUTPUT"))
    args = parser.parse_args()
    out = args.out.resolve()
    if args.assemble:
        responses, output = map(Path, args.assemble)
        layout = json.loads((out / "compiler-layout.json").read_bytes())
        artifact = assemble(layout, json.loads(responses.read_bytes()))
        verdict, = grade(out, [{"stage": "compiler", "lineage": "expr", "artifact": artifact}])
        if not verdict["passed"]:
            raise ValueError(f"Assembled compiler failed dependent execution: {verdict}")
        output.write_text(wire(encode(artifact)) + "\n")
        print(json.dumps(verdict))
        return 0
    if args.grade:
        name, candidate = args.grade
        task = json.loads((out / "dependent.json").read_bytes())["tasks"][name]
        artifact = decode(json.loads(Path(candidate).read_bytes()))
        verdict, = grade(out, [{**task["grade"], "artifact": artifact}])
        print(json.dumps(verdict))
        return int(not verdict["passed"])
    report_raw = (out / "report.json").read_bytes()
    report = json.loads(report_raw)
    if report["failures"] or report["stages"]["rebuilt-generator"] != report["stages"]["generator"]:
        raise ValueError("Missing native stage receipt")
    base = out.relative_to(ROOT / "runs").as_posix()

    def module(name):
        raw = (out / (name + ".ir.json")).read_bytes().strip()
        if sha(raw) != report["stages"][name]["sha256"]:
            raise ValueError(f"Artifact changed for {name}")
        return json.loads(raw)

    def section(name, label):
        return "\n\n" + label + "\n" + wire(encode(module(name)))

    rows = {"train": [], "dev": [], "windows": []}
    tasks = {}
    requests = []

    def add(task, projection, stage, prompt, answer, wrong, lineage, subject=None, split="train"):
        identifier = "property-projections/" + task
        pin = report["projects"][lineage]
        answer_module = module(answer)
        answer_document = encode(answer_module)
        if decode(answer_document) != answer_module:
            raise ValueError("Compact notation changed the native target")
        messages = [{"role": "user", "content": prompt + "\n\n" + module_reference(compact_data=True)
                     + "\n" + REFERENCE + "\nReturn the complete JSON artifact without Markdown."}]
        if split == "train":
            messages.append({"role": "assistant", "content": wire(answer_document)})
        rows[split].append({"id": identifier, "task_id": identifier, "split": split, "passed": True,
                            "track": "futamura", "projection": projection, "stage": stage,
                            "language": "lm.pseudo/1", "oss_repo": pin["repo"], "oss_commit": pin["revision"],
                            "oss_license": pin["license"], "messages": messages,
                            "metadata": {"artifact_sha256": report["stages"][answer]["sha256"]}})
        params = {"stage": stage, "lineage": lineage, "subject": subject}
        tasks[identifier] = {"grade": params, "reference": answer, "negative": wrong}
        requests.extend({**params, "artifact": artifact} for artifact in (answer_module, module(wrong)))

    for lineage, split in (("expr", "train"), ("dlv", "dev")):
        interpreter = section(lineage + "-interpreter", "Interpreter I")
        f1 = lineage + "-scriptsTest-f1"
        add(lineage + "/generate-f2", "F2", "compiler",
            "Self-specialize mixer M. Use M as the fixed program and fix its program binding to interpreter I. "
            "Emit the compiler accepting one argument named bindings. The compiler must emit standalone "
            "property-path targets from different static parts arrays."
            + section("mixer", "Mixer M") + interpreter,
            lineage + "-f2-compiler", f1, lineage, split=split)
        add(lineage + "/apply-f3-generator", "F3", "compiler",
            "Apply compiler generator G to the binding {program: I}. Emit the resulting compiler accepting "
            "one argument named bindings. That compiler must generate standalone targets from different "
            "static parts arrays."
            + section("generator", "Compiler generator G") + interpreter,
            lineage + "-f3-compiler", f1, lineage, split=split)
    add("expr/apply-f2", "F2", "target",
        "Apply compiler C to the static binding {parts: [\"scripts\", \"test\"]}. Emit the residual CommonJS "
        "module accepting one dynamic argument named data. The module must return the original lookup result."
        + section("expr-f2-compiler", "Compiler C"),
        "expr-scriptsTest-f2", "expr-scriptsBuild-f2", "expr", subject="scriptsTest")
    add("regenerate-f3", "F3", "generator",
        "Self-specialize mixer M with M as the fixed program and M as its static program binding. "
        "Emit the compiler generator accepting one argument named bindings. Applied to {program: I} for a "
        "new interpreter I, it must emit a compiler that can specialize multiple guest paths."
        + section("mixer", "Mixer M"),
        "rebuilt-generator", "expr-f2-compiler", "expr", split="dev")

    config = json.loads((ROOT / "training/configs/inkling-v17-stage4-joint-opsd-consolidate.json").read_bytes())
    model = config["model"]
    tokenizer = tokenizer_utils.get_tokenizer(model)
    renderer = renderers.get_renderer(model_info.get_recommended_renderer_name(model), tokenizer)
    rendered = {row["id"]: audit(renderer, tokenizer, row, config["max_ctx"], config.get("effort", 0.5),
                                 config["likelihood_rl_max_thought_tokens"]) for row in rows["train"]}
    compiler = module("expr-f2-compiler")
    layout, answers = plan(compiler, byte_limit=4800)
    if assemble(layout, answers) != compiler:
        raise ValueError("Compiler construction windows changed the executable artifact")
    try:
        assemble(layout, answers[:-1])
    except ValueError:
        pass
    else:
        raise ValueError("Compiler assembly accepted a missing window")
    source = mixer_source(report["stages"]["mixer"]["sha256"])
    skeleton = wire({key: layout[key] for key in ("format", "entry", "body")})
    for index, (window, answer) in enumerate(zip(layout["windows"], answers, strict=True)):
        parent = rows["train"][0]
        id_ = parent["id"] + f"/window-{index:02}"
        prompt = (
            "Construct the specified compiler fragment for the second Futamura projection. Compile JavaScript M "
            "as lm.pseudo/1, set entry to mix and mark formals named unfold dynamic. Self-specialize M with M as "
            "the fixed program and {program: I} as the inner binding. Return a JSON array containing only the "
            "requested values in order. A value of the form {\"json\":VALUE} represents the positional instruction "
            "[\"jsonData\",STRING], with VALUE expanded from positional notation and serialized as compact JSON.\n\n"
            "Mixer M\n" + source + section("expr-interpreter", "Interpreter I")
            + "\n\nCompiler skeleton\n" + skeleton + "\n\nRequested slots\n" + wire(window)
            + "\n\n" + module_reference(compact_data=True)
        )
        row = {**parent, "id": id_, "task_id": id_, "parent_task_id": parent["id"],
               "stage": "compiler-construction", "window": index,
               "mechanistic_trace": "The fixed interpreter determines the compiler. Normalize each requested "
                                    "instruction fragment in its assigned position. The assembled artifact "
                                    "must compile held selectors that return correct native observations.",
               "messages": [{"role": "user", "content": prompt}, {"role": "assistant", "content": wire(answer)}]}
        result = audit(renderer, tokenizer, row, 24576, config.get("effort", 0.5),
                       config["likelihood_rl_max_thought_tokens"])
        if result["action_tokens"] > config["max_tokens"]:
            raise ValueError(f"Compiler window exceeds the response cap: {id_}")
        rendered[id_] = result
        rows["windows"].append(row)
    verdicts = grade(out, requests)
    controls = {}
    for key, positive, negative in zip(tasks, verdicts[::2], verdicts[1::2], strict=True):
        if not positive["passed"] or negative["passed"]:
            raise ValueError(f"{key}: executable positive or substitution control failed: {positive} {negative}")
        controls[key] = {"positive": positive, "substituted": negative}
    exports = {}
    for split, records in rows.items():
        blob = b"".join(wire(row).encode() + b"\n" for row in records)
        (out / ("dependent-" + split + ".jsonl")).write_bytes(blob)
        exports[split] = {"rows": len(records), "sha256": sha(blob)}
    receipt = {"exports": exports, "native_receipt_sha256": sha(report_raw), "renderer": rendered,
               "controls": controls, "tasks": tasks, "generator_sha256": report["generator"],
               "compiler_assembly": {"windows": len(answers), "complete": True, "missing_window_rejected": True,
                                     "held_observations": controls[rows["train"][0]["id"]]["positive"]["total"]}}
    (out / "compiler-layout.json").write_text(json.dumps(layout, indent=2) + "\n")
    (out / "dependent.json").write_text(json.dumps(receipt, indent=2) + "\n")
    notice = report["projects"]["expr"]
    registry = json.loads((out / "registry.json").read_bytes())
    notices = [item for item in registry["inventory_entry"]["supporting_notices"] if item["repo"] == notice["repo"]]
    train = f"{base}/dependent-train.jsonl"
    windows = f"{base}/dependent-windows.jsonl"
    identifier = "native-property-path-dependent-projections"
    registry = {"inventory_entry": {"id": identifier, "operator": "specialize", "evidence": "native_reference",
                                    "path": f"{base}/dependent.json", "select": list(receipt), "rows": [train, windows],
                                    "row_sha256": {train: ["exports", "train", "sha256"],
                                                   windows: ["exports", "windows", "sha256"]},
                                    "supporting_notices": notices},
                "sources": [{"path": train, "inventory": identifier, "pool": "likelihood_rl_sources"},
                            {"path": windows, "inventory": identifier, "pool": "likelihood_rl_portfolio_sources",
                             "privileged_trace": True}]}
    (out / "dependent-registry.json").write_text(json.dumps(registry, indent=2) + "\n")
    print(wire({"exports": exports, "renderer": rendered, "controls": controls}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
