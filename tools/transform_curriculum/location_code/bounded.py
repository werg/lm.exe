"""Replay the oversized Open Location Code writes through bounded repo actions."""
import argparse
import json
from pathlib import Path
import tempfile

from course import HERE, OUT, ROOT, SOURCE, checked_call, episode, json_bytes, key, save, sha256
from tinker_multimodal.large_repo_env import format_tool_call


BASE = "location-code-ports/bounded/"
INVENTORY = "native-open-location-code-bounded-ports"
DEST = OUT / "bounded"
AUDIT = ROOT / "runs/operator-multifile-follow-on/location-one-shot.json"
ACTION_LIMIT = 4096
WINDOW_LIMIT = 24576


def read(path):
    return json.loads(path.read_bytes())


def actions(edits):
    for edit in edits:
        body = edit.get("content", "")
        if len(body.encode()) <= 5000:
            yield edit, None
            continue
        file = edit["file"]
        sentinel = "\n__OLC_APPEND_" + sha256(file.encode()).hexdigest()[:16] + "__\n"
        if sentinel in body:
            raise ValueError(f"{file}: append sentinel occurs in the reference")
        clipped = []
        while body:
            if len(body) <= 4600:
                clipped.append(body)
                break
            boundary = body.rfind("\n", 2300, 4600)
            end = boundary + 1 if boundary >= 0 else 4600
            clipped.append(body[:end])
            body = body[end:]
        first, *rest = clipped
        if not rest:
            yield edit, None
            continue
        yield {**edit, "content": first + sentinel}, None
        lines = first.count("\n")
        for index, chunk in enumerate(rest):
            args = {"file": file, "old": sentinel, "new": chunk + (sentinel if index < len(rest) - 1 else "")}
            yield args, lines + 2
            lines += chunk.count("\n")


class Renderer:
    def __init__(self):
        from tinker_cookbook import model_info, renderers, tokenizer_utils
        from tinker_js.likelihood_opsd_rl import resolve_thinking_token_ids

        self.config = read(ROOT / "training/configs/inkling-v17-stage4-joint-opsd-consolidate.json")
        model = self.config["model"]
        self.tokenizer = tokenizer_utils.get_tokenizer(model)
        self.renderer = renderers.get_renderer(model_info.get_recommended_renderer_name(model), self.tokenizer)
        self.train_on_what = renderers.TrainOnWhat.CUSTOMIZED
        self.thinking = resolve_thinking_token_ids(self.renderer, self.tokenizer)

    def estimate(self, messages, action):
        prompt = self.renderer.build_generation_prompt(messages, effort=self.config["effort"])
        return prompt.length + len(self.tokenizer.encode(action, add_special_tokens=False))

    def verify(self, row):
        from tinker_js.likelihood_opsd_rl import extract_turn_targets_from_row
        from tinker_js.multimodal_stage17 import build_multimodal_sft_datums

        datums, length = build_multimodal_sft_datums(
            self.renderer, self.train_on_what, row, max_ctx=WINDOW_LIMIT, effort=self.config["effort"],
        )
        turns = extract_turn_targets_from_row(self.renderer, row, self.thinking,
                                             max_ctx=WINDOW_LIMIT, effort=self.config["effort"])
        count = sum(msg["role"] == "assistant" and msg.get("trainable") is not False for msg in row["messages"])
        if (len(turns) != count or not turns or not datums
                or any(not any(weight > 0 for weight in item.loss_fn_inputs["weights"].data) for item in datums)):
            raise ValueError(f"{row['id']}: formatter skipped a supervised action")
        longest = max(len(turn["target_action_tokens"]) for turn in turns)
        if longest > ACTION_LIMIT or any(turn["teacher_thinking_prompt_mi"] is None for turn in turns):
            raise ValueError(f"{row['id']}: action or privilege context did not fit")
        return {"context": length, "actions": count, "max_action": longest}


def replay(row, source_view, expected, renderer):
    original_answer = json.loads(source_view["messages"][-1]["content"])
    files = {edit["file"].removeprefix("dst://"):
             (row["verifier"]["workspace_files"][edit["copy_from"].removeprefix("src://")]
              if "copy_from" in edit else edit["content"])
             for edit in original_answer["edits"]}
    with tempfile.TemporaryDirectory() as work, episode(row, Path(work)) as env:
        env.messages[0]["content"] += (
            "\nUse small file writes and replacements. For a large new file, write its first section "
            "followed by a unique temporary marker line, replace that marker with subsequent sections, "
            "and remove the marker in the final replacement. Finish the file before running native tests."
        )
        env._initial_messages = [dict(env.messages[0])]
        target = env._require_ws() / "dst"

        def maybe_compact(action):
            if renderer.estimate(env.messages, action) > WINDOW_LIMIT - 4000:
                if not env.compact_for_budget():
                    raise ValueError("the workspace state could not be handed over")
                return True
            return False

        def invoke(name, args):
            action = format_tool_call(name, args)
            if len(renderer.tokenizer.encode(action, add_special_tokens=False)) > ACTION_LIMIT - 32:
                raise ValueError(f"{name}: edit action estimate is too large")
            maybe_compact(action)
            return checked_call(env, name, args)

        def bounded_read(path, first=1, last=55):
            return invoke("repo.read", {"path": path, "mode": "range", "start_line": first,
                                         "end_line": last, "maxBytes": 2400})

        source_reads = [row["source_entry"], *[p for p in row["source_files"]
                                              if p != row["source_entry"] and p != "LICENSE"]]
        for name in source_reads:
            bounded_read("src://" + name)
        edits = list(actions(original_answer["edits"]))
        for edit, marker_line in edits:
            file = edit["file"]
            if marker_line is not None:
                p = target / file.removeprefix("dst://")
                if p.read_bytes().decode().count(edit["old"]) != 1:
                    raise ValueError(f"{file}: append marker lost uniqueness")
                action = format_tool_call("repo.edit", {"edits": [edit]})
                # Read the active target marker after a budget handover. The
                # checkpoint supplies paths and interfaces, not the marker text.
                if maybe_compact(action):
                    bounded_read(file, max(1, marker_line - 5), marker_line + 2)
            invoke("repo.edit", {"edits": [edit]})
        actual = {p.relative_to(target).as_posix(): p.read_bytes().decode() for p in target.rglob("*") if p.is_file()}
        if actual != files:
            raise ValueError("bounded writes changed final file bytes")
        public = invoke("repo.run_test", {})
        if not public["passed"]:
            raise ValueError(f"prior native public grading did not replay: {public}")
        env.messages[-1]["content"] = json.dumps({k: v for k, v in public.items() if k != "run_seconds"}, sort_keys=True)
        finish = "Submit the verified location-code application."
        maybe_compact(finish)
        verdict = env.step(finish)
        if not verdict.passed or not verdict.metrics.get("submitted_final") or verdict.metrics.get("artifact") != expected:
            raise ValueError(f"native submission differs from the original artifact: {verdict.metrics}")
        windows = [event["pre_handover_messages"] for event in env.handover_events] + [env.messages]

    common = {field: source_view[field] for field in ("split", "language", "oss_repo", "oss_commit",
                                                     "oss_license", "source_language", "provenance")}
    examples = []
    figures = {}
    for index, messages in enumerate(windows):
        name = f"{row['id']}/bounded-incremental/{index}"
        example = {
            **common, "id": name, "task_id": row["id"], "parent_view_id": source_view["id"],
            "view": "bounded_incremental", "source": "native_verified_upstream_port_reconstruction",
            "source_context": "paged", "passed": True, "artifact": expected, "artifact_id": expected["artifact_id"],
            "messages": messages, "mechanistic_trace": source_view["mechanistic_trace"] +
            " The same target file bytes are reconstructed through bounded writes and replacements. "
            "Each temporary marker is removed before the native public and concealed panels run.",
        }
        figures[name] = renderer.verify(example)
        examples.append(example)
    return {"rows": examples, "metrics": figures, "native_artifact": expected["artifact_id"],
            "handover_count": len(windows) - 1, "edit_actions": len(edits), "source_reads": len(source_reads)}


def export(dest, audit_path):
    audit = read(audit_path)
    teacher_sha = sha256((OUT / "release/teacher.jsonl").read_bytes()).hexdigest()
    if teacher_sha != audit["teacher_sha256"] or len(audit["checks"]) != 30:
        raise ValueError("one-shot audit and reference teacher shard disagree")
    chosen = {name: data for name, data in audit["checks"].items() if data["action_tokens"] > 8192}
    if len(chosen) != 20:
        raise ValueError("the verified selection no longer has 20 oversized directions")
    renderer = Renderer()
    checkpoints = dest / "routes"
    checkpoints.mkdir(parents=True, exist_ok=True)
    rows = []
    summary = {}
    failures = {}
    for name, observation in chosen.items():
        route = name.split("/")[1]
        try:
            cached = read(OUT / "routes" / (route + ".json"))
            data = cached["data"]
            if key(data) != cached["data_sha256"]:
                raise ValueError("native route cache changed")
            row, *_ = data["rows"]
            original = next(view for view in data["views"] if view["id"] == name)
            expected = data["receipt"]["artifact"]
            if expected != original["artifact"]:
                raise ValueError("the route receipt and original teacher artifact differ")
            stamp = key([cached["data_sha256"], observation, teacher_sha, key(renderer.config),
                         sha256(Path(__file__).read_bytes()).hexdigest()])
            checkpoint = checkpoints / (route + ".json")
            result = read(checkpoint) if checkpoint.is_file() else {}
            if result.get("stamp") != stamp or result.get("result_sha256") != key(result.get("result")):
                recorded = replay(row, original, expected, renderer)
                result = {"stamp": stamp, "result_sha256": key(recorded), "result": recorded}
                save(checkpoint, json_bytes(result))
            recorded = result["result"]
            rows.extend(recorded["rows"])
            summary[route] = {field: value for field, value in recorded.items() if field != "rows"}
            summary[route]["one_shot_action_tokens"] = observation["action_tokens"]
            print(route, len(recorded["rows"]), recorded["native_artifact"], flush=True)
        except (OSError, RuntimeError, ValueError, KeyError) as error:
            failures[route] = str(error)[:1000]
            print(route, failures[route], flush=True)
    save(dest / "attempts.json", json_bytes({"passed": len(summary), "failed": failures}))
    if failures:
        raise ValueError(f"bounded route verification incomplete: {failures}")
    artifact = b"".join(json_bytes(row) for row in rows)
    receipt = {
        "rows": len(rows), "qualified_routes": len(summary), "upstream_projects": 1,
        "teacher_sha256": sha256(artifact).hexdigest(),
        "one_shot_audit_sha256": sha256(audit_path.read_bytes()).hexdigest(),
        "reference_teacher_sha256": teacher_sha, "max_action_tokens": max(
            metric["max_action"] for route in summary.values() for metric in route["metrics"].values()),
        "max_context_tokens": max(metric["context"] for route in summary.values() for metric in route["metrics"].values()),
        "routes": summary,
    }
    source = BASE + "teacher.jsonl"
    registry = {
        "inventory_entry": {
            "id": INVENTORY, "operator": "transpile", "evidence": "native_reference",
            "path": BASE + "report.json", "rows": [source], "row_sha256": {source: ["teacher_sha256"]},
            "select": [field for field in receipt if field != "routes"],
        },
        "sources": [{"path": source, "inventory": INVENTORY, "pool": "likelihood_rl_sources",
                     "privileged_trace": True}],
    }
    save(dest / "teacher.jsonl", artifact)
    save(dest / "report.json", json_bytes(receipt))
    save(dest / "registry.json", json_bytes(registry))
    print({k: v for k, v in receipt.items() if k != "routes"}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=DEST, type=Path)
    parser.add_argument("--audit", default=AUDIT, type=Path)
    args = parser.parse_args()
    export(args.out, args.audit)
