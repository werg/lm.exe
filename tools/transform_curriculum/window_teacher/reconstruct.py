"""Replay a complete OSS target through bounded, recoverable reference windows."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import tempfile

from tinker_cookbook import model_info, renderers, tokenizer_utils
from tinker_cookbook.renderers import TrainOnWhat
from tinker_js.likelihood_opsd_rl import extract_turn_targets_from_row, resolve_thinking_token_ids
from tinker_js.multimodal_stage17 import build_multimodal_sft_datums, hydrate_multimodal_messages
from tinker_multimodal import repo_atlas, repo_snapshot
from tinker_multimodal.large_repo_env import format_tool_call
from tinker_multimodal.multi_env import create_interactive_env
from tinker_multimodal.repo_artifact import checkout, publish
from tinker_multimodal.transform_cli import VerificationError, verify

from directions import cases, files_for, load, task, write_files
from collect import DEFAULT, ROOT, dump, save, sha, store_rows

MAX_CONTEXT = 16384
WINDOW_BYTES = 20500
CLOSURE = "yaml"
SOURCE = "yaml-python"
TARGET = "yaml-js"


def path_components(root, files, entry):
    index = repo_atlas.build([(path, root / path) for path in sorted(files)])
    components = index["components"]
    if any(c["status"] != "static" for f, c in index["cards"].items() if f.endswith((".js", ".cjs"))):
        raise ValueError("Incomplete target dependency atlas")
    for group in components:
        if any(dependency >= group["id"] for dependency in group["requires"]):
            raise ValueError("Dependency atlas is not dependency-first")
    covered = {f for c in components for f in c["files"]}
    entry_component = index["cards"][entry]["component"]
    if any(entry_component in c["requires"] for c in components):
        raise ValueError("The workload entry must not be a library dependency")
    # Keep the CLI wrapper after the closure, including branch-local imports.
    components = [c for c in components if c["id"] != entry_component] + [components[entry_component]]
    return index, [sorted(set(files) - covered), *[g["files"] for g in components]]


def batches(components, files, budget):
    names, size = [], 0
    for component in components:
        whole = len(dump({f: files[f] for f in component}).encode())
        groups = [component] if whole <= budget else [[f] for f in component]
        for group in groups:
            length = len(dump({f: files[f] for f in group}).encode())
            if names and size + length > budget:
                yield names
                names, size = [], 0
            names.extend(group)
            size += length
    if names:
        yield names


def tool(env, name, args):
    result = env.step(format_tool_call(name, args))
    if result.done or not result.tool_result or not result.tool_result["ok"]:
        raise ValueError(f"{name} did not complete successfully")
    return result.tool_result


def episode(row, session, store):
    return create_interactive_env(row, artifact_dir=session, repo_store=store,
                                  max_turns=256, repo_context="stored", obs_role="tool")


def require_byte_exact(root, expected):
    actual = {p.relative_to(root).as_posix(): p.read_bytes() for p in root.rglob("*") if p.is_file()}
    if actual != {path: body.encode() for path, body in expected.items()}:
        raise ValueError("Reconstructed target differs from the upstream reference bytes")


def selection(args):
    if args.profile == "fastq":
        source = ROOT / "runs/universal-ir-package-expansion"
        rows = [json.loads(line) for line in (source / "train.jsonl").read_text().splitlines()]
        row, = [r for r in rows if r["id"] == "package-to-ir-expansion-fastq"]
        references = [json.loads(line) for line in (source / "reference-train.jsonl").read_text().splitlines()]
        reference, = [r for r in references if r["task_id"] == row["id"]]
        row["source_language"] = "javascript"
        row["oracle_evidence_sha256"] = sha((source / "report.json").read_bytes())
        artifact = reference["artifact"]
        with checkout(source / "artifacts", artifact["artifact_id"]) as (_, target):
            files = {p.relative_to(target).as_posix(): p.read_bytes().decode()
                     for p in target.rglob("*") if p.is_file()}
        return row, files, artifact

    basis = args.out / CLOSURE
    report_path = basis / "report.json"
    native = load(report_path)
    panel = {r["id"]: r for r in map(json.loads, (basis / "panel.jsonl").read_text().splitlines())}
    pair = native["pairs"]["/".join(sorted((SOURCE, TARGET)))]["case_ids"]
    src = files_for(args, CLOSURE, SOURCE)
    dst = files_for(args, CLOSURE, TARGET)
    public, private = cases(CLOSURE, panel, pair, TARGET)
    row = task(CLOSURE, SOURCE, TARGET, src, public, private, sha(report_path.read_bytes()))
    solution = {
        **dst,
        **{"source-notices/" + p: b for p, b in src.items()
           if Path(p).name.upper().startswith(("LICENSE", "NOTICE", "COPYING"))},
    }
    directed = ROOT / "runs/directed-native-ports/verified"
    matches = [r for p in sorted(directed.glob("*.json")) if (r := load(p))["id"] == row["id"]]
    handles = {r["artifact"]["artifact_id"]: r["artifact"] for r in matches}
    if len(handles) != 1:
        raise ValueError("Missing or divergent native route artifact")
    return row, solution, next(iter(handles.values()))


def stable_observations(messages):
    # Public verification timings vary across machines and are irrelevant to replay.
    prepared = []
    for message in messages:
        if message["role"] == "tool" and message.get("name") == "repo.run_test":
            result = json.loads(message["content"])
            result.pop("run_seconds", None)
            message = {**message, "content": dump(result)}
        prepared.append(message)
    return prepared


def qualify(rows):
    model = load(ROOT / "runs/eval-v17-tier3c-final-canary-gate/canary_gate.json")["model"]
    tokenizer = tokenizer_utils.get_tokenizer(model)
    renderer = renderers.get_renderer(model_info.get_recommended_renderer_name(model), tokenizer)
    thinking_ids = resolve_thinking_token_ids(renderer, tokenizer)
    metrics = []
    for row in rows:
        hydrated = hydrate_multimodal_messages(row["messages"], training=True)
        actions = sum(m["role"] == "assistant" for m in hydrated)
        if not actions or [m["trainable"] for m in hydrated] != [m["role"] == "assistant" for m in hydrated]:
            raise ValueError("Reference actions and observation masks differ")
        datums, length = build_multimodal_sft_datums(renderer, TrainOnWhat.CUSTOMIZED,
                                                       row, max_ctx=MAX_CONTEXT, repo_root=ROOT)
        positive = sum(sum(w > 0 for w in d.loss_fn_inputs["weights"].data) for d in datums)
        if len(datums) != 1 or positive < actions or positive >= length:
            raise ValueError("Unexpected Stage17 reference window loss weights")
        turns = extract_turn_targets_from_row(renderer, row, thinking_ids, max_ctx=MAX_CONTEXT)
        if len(turns) != actions:
            raise ValueError(f"{row['id']} lost an assistant action in normal likelihood rendering")
        metrics.append({"actions": actions, "tokens": length, "trainable_tokens": positive,
                        "likelihood_turns": len(turns)})
    return {"model": model, "max_context": MAX_CONTEXT, "windows": metrics}


def collect(args):
    dest = args.release
    dest.mkdir(parents=True, exist_ok=True)
    artifact_store = dest / "artifacts"
    row, solution, reference = selection(args)
    ver = row["verifier"]
    with tempfile.TemporaryDirectory() as temporary, ExitStack() as stack:
        work = Path(temporary)
        expected = work / "reference"
        write_files(expected, solution)
        atlas, components = path_components(expected, solution, ver["target_contract"]["entry"])
        groups = list(batches(components, solution, WINDOW_BYTES if args.profile == "yaml" else 1))
        if len(groups) < 3 or {p for group in groups for p in group} != set(solution):
            raise ValueError("Expected complete multi-window reconstruction")
        env = stack.enter_context(episode(row, work / "episode", artifact_store))
        task_guidance = (
            "\nStage the target in dependency-first groups and use context.handover to continue when "
            "the window fills. Start by inspecting the source entry. The first target group contains "
            + ", ".join(groups[0]) + "."
        )
        env.messages[0]["content"] += task_guidance
        env._initial_messages[0]["content"] += task_guidance
        source_card = tool(env, "repo.read", {"path": "src://" + row["source_entry"], "mode": "file",
                                            "maxBytes": 2400})
        if not source_card:
            raise ValueError("Missing real source entry observation")
        windows = []
        checkpoint_receipt = None
        for index, files in enumerate(groups):
            # Preserve SCC order; large cycles are staged across bounded windows.
            edits = [{"file": "dst://" + f, "content": solution[f]} for f in files]
            for offset in range(0, len(edits), 12):
                tool(env, "repo.edit", {"edits": edits[offset:offset + 12]})
            if index < len(groups) - 1:
                result = tool(env, "context.handover", {"state":
                    f"Completed window {index + 1} of {len(groups)}. "
                    f"Restored {sum(map(len, groups[:index+1]))} target files. "
                    "Next target group: " + ", ".join(groups[index + 1])
                    + ". Continue before running public verification and publishing."})
                if not result.get("checkpoint"):
                    raise ValueError("Context handover lacked a real workspace checkpoint")
                if index == (len(groups) - 1) // 2:
                    before = env._workspace_digest()
                    carried = {k: v for k, v in json.loads(env.messages[-1]["content"]).items() if k != "checkpoint"}
                    resumed = stack.enter_context(episode(row, work / "episode", artifact_store))
                    resumed._initial_messages[0]["content"] += task_guidance
                    resumed.restore_checkpoint(result["checkpoint"])
                    after = resumed._workspace_digest()
                    if (before != after or resumed.messages[:-1] != env.messages[:-1]
                            or json.loads(resumed.messages[-1]["content"]) != carried):
                        raise ValueError("Fresh episode lost workspace or observations")
                    checkpoint_receipt = {"window": index + 1, "digest": before, "restored_exactly": True}
                    env = resumed
            windows.append({"files": files, "target_tree_sha256": repo_snapshot.snapshot(env._require_ws() / "dst")})
        if checkpoint_receipt is None:
            raise ValueError("No reconstructed checkpoint was tested")
        require_byte_exact(env._require_ws() / "dst", solution)
        public = tool(env, "repo.run_test", {})
        if not public["passed"]:
            raise ValueError("Complete target failed native public cases")
        final = env.step("Publish the complete target implementation.")
        if not final.passed or not final.metrics.get("submitted_final"):
            raise ValueError("Complete target failed concealed native cases")
        handle = final.metrics["artifact"]
        if handle != reference:
            raise ValueError("Normal final submission differs from the already certified full artifact")
        with checkout(artifact_store, handle["artifact_id"]) as (_, restored):
            require_byte_exact(restored, solution)
            if repo_snapshot.snapshot(restored) != repo_snapshot.snapshot(expected):
                raise ValueError("Published artifact tree differs from the complete native baseline")
            # Remove a non-entry dependency that the entry imports. This stays out of learner messages.
            dependencies = atlas["cards"][ver["target_contract"]["entry"]]["imports"]
            missing = "yaml/index.js" if args.profile == "yaml" else dependencies[0]
            (restored / missing).unlink()
            broken = publish(restored, artifact_store, **ver["target_contract"])
            try:
                negative = verify(artifact_store, broken, ver["public_cases"])
            except VerificationError as exc:
                if args.profile != "fastq" or "unknown module reusify" not in str(exc):
                    raise
                negative = {"passed": False, "reason": "unresolved package dependency"}
            if negative["passed"]:
                raise ValueError("Native verifier accepted a missing entry dependency")
        segments = [e["pre_handover_messages"] for e in env.handover_events] + [env.messages]
        if len(segments) != len(windows):
            raise ValueError("Unexpected real handover segment count")
        lineage = {k: row[k] for k in (
            "oss_repo", "oss_commit", "oss_license", "target_oss_repo", "target_oss_commit",
            "target_oss_license", "provenance", "language", "source_language", "oracle_evidence_sha256",
        ) if k in row}
        rows = [{"id": f'{row["id"]}/reference-window-{i+1:02}', "task_id": row["id"], "split": "train",
                 "passed": True, "source": "qualified_upstream_reference_window",
                 "artifact": handle, "window": i + 1, **lineage, "messages": stable_observations(messages)}
                for i, messages in enumerate(segments)]
        trainer = qualify(rows)
        path = dest / "train.jsonl"
        store_rows(path, rows)
        report = {"task": row["id"], "train_rows": len(rows), "origin": "pinned upstream target replay",
                  "artifact": handle, "target_files": len(solution),
                  "source_files": len(row["source_files"]), "entry": ver["target_contract"]["entry"],
                  "static_components": len(atlas["components"]),
                  "large_components_split": sum(len(g) > 1 and len(dump({f: solution[f] for f in g}).encode()) > WINDOW_BYTES
                                                for g in components) if args.profile == "yaml" else 0,
                  "static_edges": sum(len(c.get("imports", [])) for c in atlas["cards"].values()),
                  "windows": windows, "checkpoint": checkpoint_receipt, "trainer": trainer,
                  "native_public_batches": public["verified_cases"],
                  "native_total_batches": final.metrics["verified_cases"],
                  "native_public_fixtures": sum(len(c.get("lineage", [None])) for c in ver["public_cases"]),
                  "native_private_fixtures": sum(len(c.get("lineage", [None])) for c in ver["private_cases"]),
                  "stateful_calls": sum(len(c.get("fixture", {}).get("calls", []))
                                        for c in [*ver["public_cases"], *ver["private_cases"]]),
                  "removed_dependency_control": {"path": missing, "reason": negative["reason"]},
                  "exports": {"train": sha(path.read_bytes())}}
        save(dest / "report.json", report)
        return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--profile", choices=["yaml", "fastq"], default="yaml")
    cli.add_argument("--out", type=Path, default=DEFAULT)
    cli.add_argument("--release", type=Path, default=ROOT / "runs/multifile-window-teacher")
    args = cli.parse_args()
    print(json.dumps(collect(args), indent=2))
