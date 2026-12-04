"""Audit canonical F3 supervision and export bounded module construction windows."""
import argparse
import copy
import json
from pathlib import Path
import re
import subprocess

from course import BASE, DEST, HERE, ROOT, grade, load, read, sha, wire
from notation import expose_data, hide_data
from tinker_multimodal.pseudo_notation import module_document, module_reference, restore_module


TASK = "lm-mix-transfer/generate-f3"
INVENTORY = "native-lm-mix-generator-windows"
MIXER_REVISION = "ad7b15dae99d8109b724062c0ded35ad5fdd99f1"
MIXER_PATH = "tools/futamura/lm_mix/mix.js"
PILOT = "training/configs/inkling-v17-operator-projection.json"
UNIFIED = "training/configs/inkling-v17-stage4-joint-opsd-consolidate.json"


def mixer_source(expected):
    source = subprocess.check_output(["git", "show", f"{MIXER_REVISION}:{MIXER_PATH}"], cwd=ROOT, timeout=15)
    code = """
import fs from 'node:fs';
import {compile} from './tools/lm_pseudo/core.mjs';
const m = {...compile(fs.readFileSync(0,'utf8')), entry:'mix'};
for (const node of m.body) {
  if (node.op === 'define') {
    for (const param of node.params) if (param.name === 'unfold') param.dynamic = true;
  }
}
process.stdout.write(JSON.stringify(m));
"""
    module = subprocess.check_output(["node", "--input-type=module", "-e", code],
                                     cwd=ROOT, input=source, timeout=15)
    if sha(module) != expected:
        raise ValueError("the prompt's mixer source does not reproduce the archived input IR")
    return source.decode()


def plan(generator, byte_limit=6400):
    positional = module_document({key: generator[key] for key in ("format", "body")})
    body = expose_data(positional["body"])
    parts = []

    def cut(node, path):
        if not isinstance(node, (list, dict)):
            return node
        if len(wire(node).encode()) <= byte_limit:
            parts.append((path, node))
            return {"slot": len(parts) - 1}
        if isinstance(node, list):
            return [cut(value, path + [index]) for index, value in enumerate(node)]
        return {key: cut(value, path + [key]) for key, value in node.items()}

    skeleton = cut(body, ["body"])
    windows = []
    for path, value in parts:
        part = {"slot": sum(len(window) for window in windows), "path": path, "value": value}
        if not windows or len(wire(windows[-1] + [part]).encode()) > byte_limit:
            windows.append([])
        windows[-1].append(part)
    layout = {
        "format": generator["format"], "entry": generator["entry"], "body": skeleton,
        "windows": [[{key: part[key] for key in ("slot", "path")} for part in window] for window in windows],
    }
    answers = [[part["value"] for part in window] for window in windows]
    return layout, answers


def assemble(layout, answers):
    if len(answers) != len(layout["windows"]):
        raise ValueError("missing or extra construction window")
    body = copy.deepcopy(layout["body"])
    tree = {"body": body}
    for expected, supplied in zip(layout["windows"], answers, strict=True):
        if not isinstance(supplied, list) or len(supplied) != len(expected):
            raise ValueError("construction window has the wrong number of values")
        for slot, value in zip(expected, supplied, strict=True):
            target = tree
            for key in slot["path"][:-1]:
                target = target[key]
            key = slot["path"][-1]
            if target[key] != {"slot": slot["slot"]}:
                raise ValueError("construction slot changed or was supplied twice")
            target[key] = value
    module = restore_module({"format": layout["format"], "notation": "positional", "body": hide_data(body)})
    return {"format": module["format"], "entry": layout["entry"], "body": module["body"]}


def training_row(parent, source, layout, index, answer):
    key = f"{TASK}/window-{index:02}"
    part = layout["windows"][index]
    names = sorted({str(item["path"][1]) for item in part})
    prompt = (
        "Construct the designated part of compiler generator G by self-applying mixer M. "
        "Compile the supplied JavaScript source as lm.pseudo/1, set entry to mix, and mark formal "
        "parameters named unfold dynamic. Then specialize M with M as the fixed program and {program: M} "
        "as its inner binding. G must accept bindings and emit an interpreter-specific compiler. "
        "The layout below gives the generator's fixed structure and empty slots. Other slots are produced "
        "by separate construction windows. Fill only the requested slots, using their listed order. "
        "Return a JSON array with one complete value per requested slot. "
        'Within the positional fragments, {"json":VALUE} means ["jsonData",STRING], where STRING is VALUE '
        "decoded from positional notation and then serialized as compact JSON.\n\n"
        "Complete mixer M source:\n```javascript\n" + source + "```\n\n"
        "Generator layout (values at slots are omitted):\n"
        + wire({key: layout[key] for key in ("format", "entry", "body")})
        + "\n\nRequested slots:\n" + wire(part)
        + "\n\n" + module_reference(compact_data=True)
    )
    return {key_: parent[key_] for key_ in ("split", "language", "passed", "track", "projection", "oss_repo",
                                           "oss_commit", "oss_license", "provenance")} | {
        "id": key, "task_id": key, "parent_task_id": TASK, "stage": "generator-construction",
        "window": index, "mechanistic_trace": (
            "The exact mixer IR is the static program during self-application. The bindings argument of G "
            "survives specialization. The requested slots occur in generated top-level body indices "
            + ", ".join(names) + ". Each slot is assembled once in the fixed order and the full emitted "
            "module is graded by generating compilers for two independent interpreters."
        ),
        "messages": [{"role": "user", "content": prompt}, {"role": "assistant", "content": wire(answer)}],
    }


def audit(renderer, tokenizer, row, context, effort, thought):
    from tinker_cookbook.renderers import TrainOnWhat
    from tinker_js.likelihood_opsd_rl import extract_turn_targets_from_row, resolve_thinking_token_ids
    from tinker_js.multimodal_stage17 import build_multimodal_sft_datums

    datums, length = build_multimodal_sft_datums(
        renderer, TrainOnWhat.CUSTOMIZED, row, effort=effort, max_ctx=context,
    )
    datum, = datums
    weights = datum.loss_fn_inputs["weights"].data
    targets = datum.loss_fn_inputs["target_tokens"].data
    supervised = [int(token) for token, weight in zip(targets, weights, strict=True) if weight > 0]
    turns = extract_turn_targets_from_row(
        renderer, row, resolve_thinking_token_ids(renderer, tokenizer), effort=effort, max_ctx=context,
    )
    turn, = turns
    action = list(turn["target_action_tokens"])
    expected = row["messages"][-1]["content"]
    def content(tokens):
        rendered = tokenizer.decode(tokens, skip_special_tokens=True)
        return re.sub(r"^(?:<\|[a-z_]+\|>)+|(?:<\|[a-z_]+\|>)+$", "", rendered)

    if content(supervised) != expected or weights[-1] <= 0:
        raise ValueError(f"{row['id']}: SFT clipped or masked the artifact tail")
    if action != supervised or content(action) != expected:
        raise ValueError(f"{row['id']}: OPSD action extraction changed the artifact")
    teacher = turn["teacher_thinking_prompt_mi"]
    prompt = turn["thinking_prompt_mi"]
    if teacher is None:
        raise ValueError(f"{row['id']}: missing teacher prompt")
    budget = min(thought, context - prompt.length - len(action) - 64)
    if budget < 64 or teacher.length + budget > context:
        raise ValueError(f"{row['id']}: insufficient OPSD thought budget")
    return {"context": length, "supervised_tokens": len(supervised), "action_tokens": len(action),
            "last_token_weight": weights[-1], "action_sha256": sha(expected.encode()),
            "teacher_context": teacher.length, "thought_budget": budget}


def finish(directory):
    from tinker_cookbook import model_info, renderers, tokenizer_utils
    from tinker_js.multimodal_stage17 import load_weighted_sft_pool

    pilot, unified = (read(ROOT / name) for name in (PILOT, UNIFIED))
    full_report = read(directory / "course.json")
    rows = load_weighted_sft_pool([{"path": str((directory / "train.jsonl").resolve()),
                                   "sha256": full_report["train_sha256"], "required": True}], seed=31)
    direct = next(row for row in rows if row["id"] == TASK)
    model = unified["model"]
    tokenizer = tokenizer_utils.get_tokenizer(model)
    renderer = renderers.get_renderer(model_info.get_recommended_renderer_name(model), tokenizer)
    full = audit(renderer, tokenizer, direct, unified["max_ctx"], unified.get("effort", 0.5),
                 unified["likelihood_rl_max_thought_tokens"])
    full["unified_sample_response_cap"] = unified["max_tokens"]
    full["pilot_context_fits"] = full["context"] <= pilot["max_context"]
    full["pilot_response_fits"] = full["action_tokens"] <= pilot["completion_cap"]
    report = read(directory / "report.json")
    generator = load(directory, report, "generator")
    source = mixer_source(report["stages"]["mixer"]["sha256"])
    layout, answers = plan(generator)
    construction = [training_row(direct, source, layout, i, answer) for i, answer in enumerate(answers)]
    data = b"".join(wire(row).encode() + b"\n" for row in construction)
    train = directory / "generator-windows-train.jsonl"
    train.write_bytes(data)
    loaded = load_weighted_sft_pool([{"path": str(train.resolve()), "sha256": sha(data), "required": True}], seed=31)
    checks = {}
    loaded.sort(key=lambda row: row["window"])
    for row in loaded:
        check = audit(renderer, tokenizer, row, pilot["max_context"], unified.get("effort", 0.5),
                      unified["likelihood_rl_max_thought_tokens"])
        if check["action_tokens"] > pilot["completion_cap"]:
            raise ValueError(f"{row['id']}: window exceeds the pilot response limit")
        checks[row["id"]] = check
    reconstructed = assemble(layout, [json.loads(row["messages"][-1]["content"]) for row in loaded])
    if wire(reconstructed) != wire(generator):
        raise ValueError("the full emitted generator was not reconstructed byte for byte")
    try:
        assemble(layout, answers[:-1])
    except ValueError:
        pass
    else:
        raise ValueError("an incomplete construction passed")
    verdict, = grade(directory, [{"stage": "generator", "artifact": reconstructed}])
    if not verdict["passed"]:
        raise ValueError("the assembled generator failed native dependent grading")
    receipt = {
        "pilot": {"path": PILOT, "context": pilot["max_context"], "response": pilot["completion_cap"]},
        "unified": {"path": UNIFIED, "context": unified["max_ctx"], "free_response": unified["max_tokens"]},
        "direct": full, "rows": len(checks), "train_sha256": sha(data),
        "layout_sha256": sha(wire(layout).encode()), "mixer_source_revision": MIXER_REVISION,
        "mixer_source_sha256": sha(source.encode()), "generator_sha256": sha(wire(reconstructed).encode()),
        "native_observations": verdict["total"], "incomplete_rejected": True, "windows": checks,
    }
    for name, value in (("generator-layout.json", layout), ("generator-window-observed.json", receipt)):
        (directory / name).write_text(wire(value) + "\n")
    target = BASE + train.name
    registry = {
        "inventory_entry": {
            "id": INVENTORY, "operator": "specialize", "evidence": "native_reference",
            "path": BASE + "generator-window-observed.json", "rows": [target],
            "select": list(receipt), "row_sha256": {target: ["train_sha256"]},
        },
        "sources": [{"path": target, "inventory": INVENTORY, "pool": "likelihood_rl_sources",
                     "privileged_trace": True}],
    }
    (directory / "generator-window-registry.json").write_text(wire(registry) + "\n")
    print(wire({"direct": full, "windows": len(checks), "sha256": sha(data),
                "maximum_context": max(row["context"] for row in checks.values()),
                "maximum_response": max(row["action_tokens"] for row in checks.values())}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEST)
    sub = parser.add_subparsers(dest="command")
    assemble_command = sub.add_parser("assemble")
    assemble_command.add_argument("responses", type=Path, help="JSON array with one answer array per construction window")
    assemble_command.add_argument("destination", type=Path)
    args = parser.parse_args()
    if args.command == "assemble":
        layout = args.out / "generator-layout.json"
        result = assemble(read(layout if layout.exists() else HERE / layout.name), read(args.responses))
        args.destination.write_text(wire(result) + "\n")
    else:
        finish(args.out)
