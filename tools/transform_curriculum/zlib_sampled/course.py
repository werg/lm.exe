"""Publish the sampled zlib starter and one verified offline repair trajectory."""
import argparse
import base64
import gzip
import json
from pathlib import Path
import subprocess
import sys
import tempfile

from replay import CAPTURE_PINS, DEST, HERE, ROOT, SESSION, compile_tree, digest

sys.path.insert(0, str(HERE.parent / "shell_teacher"))
from project import checked_call
from record import episode
from tinker_multimodal import repo_snapshot
from tinker_multimodal.repo_artifact import checkout


TASK = "w53-zlib-0/sampled-repair"
BASE = "sampled-zlib-repair/"
INVENTORY = "native-sampled-zlib-repair"


def dump(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=True).encode() + b"\n"


def public(env):
    observation = checked_call(env, "repo.run_test", {})
    if "run_seconds" in observation:
        env.messages[-1]["content"] = json.dumps(
            {key: value for key, value in observation.items() if key != "run_seconds"}, sort_keys=True
        )
    return observation


def render(row):
    from tinker_cookbook import model_info, renderers, tokenizer_utils
    from tinker_js.likelihood_opsd_rl import extract_turn_targets_from_row, resolve_thinking_token_ids
    from tinker_js.multimodal_stage17 import build_multimodal_sft_datums

    model = json.loads((ROOT / "training/configs/inkling-v17-stage4-joint-opsd-consolidate.json").read_bytes())["model"]
    tokenizer = tokenizer_utils.get_tokenizer(model)
    renderer = renderers.get_renderer(model_info.get_recommended_renderer_name(model), tokenizer)
    datums, length = build_multimodal_sft_datums(renderer, renderers.TrainOnWhat.CUSTOMIZED, row, max_ctx=24576)
    if not datums or any(not any(weight > 0 for weight in item.loss_fn_inputs["weights"].data) for item in datums):
        raise ValueError("the incremental replay did not yield supervised actions")
    turns = extract_turn_targets_from_row(renderer, row, resolve_thinking_token_ids(renderer, tokenizer))
    if not turns or any(turn["teacher_thinking_prompt_mi"] is None for turn in turns):
        raise ValueError("the incremental replay did not yield privileged action targets")
    return {"context_tokens": length, "privileged_turns": len(turns)}


def export(session, dest):
    raw = (HERE / "observed.json").read_bytes()
    receipt = json.loads(raw)
    if not receipt["passed"] or receipt["original"]["passed"] or receipt["sample_session"] != session.name:
        raise ValueError("the assisted qualification and original result differ")
    starter = {name: base64.b64decode(value, validate=True) for name, value in
               json.loads(gzip.decompress((HERE / "capture.json.gz").read_bytes())).items()}
    if {name: digest(body) for name, body in starter.items()} != CAPTURE_PINS:
        raise ValueError("the archived starter differs from the original capture")
    row = json.loads((session / "row.private.json").read_bytes())
    original_task = row["id"]
    verifier = row["verifier"]
    contract = verifier["target_contract"]
    binary, repaired = compile_tree(starter, contract, gzip.decompress((HERE / "repair.patch.gz").read_bytes()))
    if (digest(binary) != receipt["repaired_binary_sha256"]
            or {name: digest(body) for name, body in repaired.items()} != receipt["repaired_files"]):
        raise ValueError("the patched output differs from the qualified repair")
    row.update(id=TASK, task_id=TASK, parent_task_id=original_task, source_language="c",
               track="whole_workload_translation_repair")
    row["prompt"] = (
        "Repair the supplied two-file Go translation of the pinned madler/zlib pufftest CLI. "
        "The starter is in dst:// and the original C is in src://. Use the existing Go decoder and CLI files. "
        "Match the native executable's raw DEFLATE handling, byte counts, stdout, stderr, exit status, "
        "and final working files. The generated static executable runs alone."
    )
    row["provenance"] = [{
        "repo": row["oss_repo"], "revision": row["oss_commit"], "license": row["oss_license"],
        "paths": row["source_files"],
    }]
    row["starter_provenance"] = {**receipt["original"], "session": session.name, "files": CAPTURE_PINS,
                                 "native_receipt_sha256": digest(raw)}
    verifier.update(target_starter_files={name: body.decode() for name, body in starter.items()},
                    target_edit_files=sorted(starter))
    with tempfile.TemporaryDirectory() as work:
        with episode(row, Path(work)) as env:
            target = env._require_ws() / "dst"
            for name, body in starter.items():
                if (target / name).read_bytes() != body:
                    raise ValueError("student workspace did not start from the complete sampled capture")
            initial = repo_snapshot.snapshot(target)
            failure = public(env)
            if failure["passed"] or "unexpected keyword type" not in failure["reason"]:
                raise ValueError("the starter no longer reproduces the captured public failure")
            for path, first, last in (
                ("src://contrib/puff/puff.c", 797, 845),
                ("dst://puff.go", 303, 348),
                ("src://contrib/puff/pufftest.c", 102, 171),
                ("dst://main.go", 74, 133),
            ):
                checked_call(env, "repo.read", {"path": path, "mode": "range", "start_line": first,
                                                "end_line": last, "maxBytes": 3200})
            for name in ("puff.go", "main.go"):
                checked_call(env, "repo.edit", {"edits": [{"file": "dst://" + name, "content": repaired[name].decode()}]})
            success = public(env)
            if not success["passed"]:
                raise ValueError("repaired workspace failed the public cases")
            final = env.step("Submit the verified two-file Go repair.")
            if not final.passed or not final.metrics.get("submitted_final"):
                raise ValueError("repaired workspace failed concealed verification")
            artifact = final.metrics["artifact"]
            with checkout(env.store, artifact["artifact_id"]) as (_, restored):
                if {path.name: path.read_bytes() for path in restored.iterdir()} != repaired:
                    raise ValueError("submitted repair differs from the qualified tree")
            messages = env.messages

    teacher = {key: row[key] for key in ("split", "language", "source_language", "oss_repo",
                                        "oss_commit", "oss_license", "provenance", "starter_provenance")}
    teacher.update(id=TASK + "/offline-incremental", task_id=TASK, passed=True, artifact=artifact,
                   artifact_id=artifact["artifact_id"], source="offline_native_verified_repair",
                   view="incremental", messages=messages,
                   mechanistic_trace=(
                       "The public build of the exact sampled starter failed on the reserved word type. "
                       "A go.mod did not alter this result. The offline repair preserved the sampled decoder, "
                       "fixed its Go names and scopes, and wired the caller to its return status, byte counts and "
                       "optional output. It reproduced the C caller's ordinary file and option errors. "
                       "The verified two-file tree passed two public and three concealed cases. Its independent "
                       "native receipt includes ten further observations and a failed build after removing either file."
                   ))
    renderer_checks = render(teacher)
    rows = {"train": dump(row), "teacher": dump(teacher)}
    report = {
        "training": {kind: 1 for kind in rows}, "exports": {kind: digest(data) for kind, data in rows.items()},
        "artifact": artifact, "starter_tree_sha256": initial, "native_receipt_sha256": digest(raw),
        "public_cases": len(verifier["public_cases"]), "private_cases": len(verifier["private_cases"]),
        "renderer": renderer_checks, "assistance": teacher["source"],
    }
    copies = []
    dest.mkdir(parents=True, exist_ok=True)
    for path in ("LICENSE", "contrib/puff/puff.h"):
        repo = ROOT / "runs/transform-sources/zlib"
        raw_notice = subprocess.check_output(["git", "-C", str(repo), "show", f"{row['oss_commit']}:{path}"], timeout=15)
        name = "notices/" + digest(raw_notice)
        (dest / "notices").mkdir(exist_ok=True)
        (dest / name).write_bytes(raw_notice)
        copies.append({"path": path, "sha256": digest(raw_notice), "runs_copy": BASE + name})
    paths = {BASE + kind + ".jsonl": ["exports", kind] for kind in rows}
    registry = {
        "inventory_entry": {
            "id": INVENTORY, "operator": "transpile", "evidence": "native_reference",
            "path": BASE + "course.json", "select": list(report), "row_sha256": paths, "rows": list(paths),
            "supporting_notices": [{"repo": row["oss_repo"], "revision": row["oss_commit"],
                                    "license": row["oss_license"], "path": "contrib/puff/puff.h",
                                    "checkout_copies": copies}],
        },
        "sources": [
            {"path": BASE + "train.jsonl", "inventory": INVENTORY, "pool": "visual_loop_sources"},
            {"path": BASE + "teacher.jsonl", "inventory": INVENTORY, "pool": "likelihood_rl_sources",
             "privileged_trace": True},
        ],
    }
    for kind, data in rows.items():
        (dest / (kind + ".jsonl")).write_bytes(data)
    (dest / "course.json").write_bytes(dump(report))
    (dest / "registry.json").write_bytes(dump(registry))
    print(dump(report).decode(), end="")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", default=SESSION, type=Path)
    parser.add_argument("--out", default=DEST, type=Path)
    args = parser.parse_args()
    export(args.session, args.out)
