"""Translate observed mutations into canonical edits and qualify the resulting artifact."""
from __future__ import annotations

import base64
import hashlib
import json
from pathlib import Path

from record import episode, save
from source_traversal import plan_next, traversal_feedback
from tinker_multimodal import repo_snapshot
from tinker_multimodal.large_repo_env import format_tool_call
from tinker_multimodal.repo_artifact import checkout, publish
from tinker_multimodal.transform_cli import verify
from tinker_multimodal.transform_env import STRUCTURAL_FIELDS, STRUCTURAL_GUIDE, missing_source_copy

PAGED_WINDOW_LIMIT = 52000


def edits(s, sources, before, after):
    store = s / "trees"
    old = {item[0]: item[1:] for item in repo_snapshot.load_json(store, before)}
    new = {item[0]: item[1:] for item in repo_snapshot.load_json(store, after)}
    changed = {path for path in new if new[path] != old.get(path)}
    # Writing a primary replaces its inode; recreate every affected hardlink.
    changed.update(path for path, (_, kind, origin) in new.items() if kind == "hardlink" and origin in changed)
    removed = (old.keys() - new.keys()) | {
        path for path in changed & old.keys()
        if old[path][1] != new[path][1] or new[path][1] in {"symlink", "hardlink"}
    }
    result = [{"file": "dst://" + path, "remove": True}
              for path in sorted(removed, key=lambda p: (-p.count("/"), p))]
    directories = []
    hardlinks = []
    for path, (mode, kind, value) in new.items():
        if path not in changed:
            continue
        if mode & 0o7000:
            raise ValueError(f"unrepresentable privilege or sticky mode: {path}")
        edit = {"file": "dst://" + path, "file_mode": mode & 0o777}
        if kind == "directory":
            # Plain parents are implicit when a changed child is written.
            if path in old or mode & 0o777 != 0o755 or not any(
                other.startswith(path + "/") for other in changed
            ):
                if mode & 0o500 != 0o500:
                    raise ValueError(f"directory inaccessible to checkpoints: {path}")
                directories.append({**edit, "directory": True})
        elif kind == "symlink":
            result.append({"file": edit["file"], "symlink": value})
        elif kind == "hardlink":
            hardlinks.append({"file": edit["file"], "hardlink": "dst://" + value})
        elif kind == "file":
            if value in sources:
                edit["copy_from"] = "src://" + sources[value]
            else:
                body = (store / value).read_bytes()
                if hashlib.sha256(body).hexdigest() != value:
                    raise ValueError("recorded blob digest mismatch")
                try:
                    edit["content"] = body.decode("utf8")
                except UnicodeDecodeError:
                    edit["content_base64"] = base64.b64encode(body).decode("ascii")
            result.append(edit)
        else:
            raise ValueError(f"unrepresentable file type: {path}")
    # Apply directory modes only after children and hardlinks have been installed.
    return result + hardlinks + sorted(directories, key=lambda item: -item["file"].count("/"))


def checked_call(env, name, args):
    reply = env.step(format_tool_call(name, args))
    if not reply.tool_result or not reply.tool_result["ok"] or reply.done:
        raise ValueError(f"{name} failed during replay: {reply.tool_result}")
    return reply.tool_result


def navigation_call(env, request):
    if not isinstance(request, dict):
        raise ValueError("navigation must be a JSON object")
    tool = request.get("tool", "read")
    args = {key: value for key, value in request.items() if key != "tool"}
    if tool == "read":
        path, start, end = (args.get(key) for key in ("path", "start_line", "end_line"))
        if (args.keys() - {"path", "start_line", "end_line", "cursor"} or not isinstance(path, str)
                or not path.startswith(("src://", "public://")) or type(start) is not int
                or type(end) is not int or not 1 <= start <= end < start + 80):
            raise ValueError("expected a src:// or public:// page with 1 to 80 lines")
        cursor = args.get("cursor")
        if cursor is not None and (
            not isinstance(cursor, dict) or set(cursor) != {"revision", "offset"}
            or not isinstance(cursor["revision"], str) or len(cursor["revision"]) > 80
            or type(cursor["offset"]) is not int or cursor["offset"] < 0
        ):
            raise ValueError("expected the nextCursor from the preceding source page")
        args.update(mode="range", maxBytes=3200)
    elif tool in ("list", "search"):
        glob = args.get("glob")
        if not isinstance(glob, str) or not glob.startswith(("src://", "public://")) or len(glob) > 512:
            raise ValueError("expected a bounded src:// or public:// glob")
        if tool == "list":
            offset = args.get("offset", 0)
            if args.keys() - {"glob", "offset"} or type(offset) is not int or offset < 0:
                raise ValueError("expected a glob and optional nonnegative offset")
            args["max_results"] = 20
        else:
            pattern = args.get("pattern")
            if set(args) != {"glob", "pattern"} or not isinstance(pattern, str) or not 1 <= len(pattern) <= 256:
                raise ValueError("expected a glob and a 1 to 256 character search pattern")
            args["max_matches"] = 12
    else:
        raise ValueError("expected navigation tool list, search or read")
    reply = env.step(format_tool_call("repo." + tool, args))
    if reply.done or reply.tool_result is None:
        raise ValueError("public navigation exhausted the replay turn budget")
    return {key: value for key, value in reply.tool_result.items() if key != "remaining_turns"}


def record_page(session, state, current, request):
    if not state.get("paged_writing_context"):
        raise ValueError("PAGE is only available in paged writing mode")
    row = json.loads((session / "row.private.json").read_bytes())
    traversal = None
    if request == {"tool": "next"}:
        request, traversal = plan_next(session, state, row["source_entry"])
        if request is None:
            return traversal_feedback({"ok": True, "done": True}, traversal)
    with episode(row, session) as env:
        page = navigation_call(env, request)
    event = {"kind": "page", "before": current, "after": current, "request": request, "page": page}
    if traversal is not None:
        event["traversal"] = traversal
    state["events"].append(event)
    save(session / "state.json", state)
    return next_page_feedback(event) if traversal is not None else page


def next_page_feedback(event):
    if event["kind"] != "page" or "traversal" not in event:
        raise ValueError("recorded navigation differs from the NEXT command")
    return traversal_feedback({**event["page"], "request": event["request"]}, event["traversal"])


def is_source_page(event):
    return (event["kind"] == "page" and event["request"].get("tool", "read") == "read"
            and event["request"]["path"].startswith("src://") and event["page"]["ok"])


def public_view(result):
    return {k: result[k] for k in ("passed", "reason", "case_index", "mismatch", "public_diff")
            if k in result}


def has_current_public_pass(state, tree):
    return any(event["after"] == tree and event.get("public", {}).get("passed")
               for event in state["events"])


def validate_public_history(state):
    for event in state["events"]:
        automatic = (bool(state.get("public_after_write")) and event["kind"] == "shell"
                     and event["before"] != event["after"])
        if automatic:
            if event.get("public_trigger") != "after_write" or "public" not in event:
                raise ValueError("changed shell event lacks its automatic public observation")
            if public_view(event["public"]) != event["public"] or type(event["public"].get("passed")) is not bool:
                raise ValueError("invalid automatic public observation")
        elif "public_trigger" in event or ("public" in event and event["kind"] != "public"):
            raise ValueError("unexpected automatic public observation")


def one_shot_prompt(public_prompt, instruction, source, *, structural=False):
    task, separator, _ = public_prompt.partition("\nUse <tool_call>")
    if not separator:
        raise ValueError("missing public transformation packet boundary")
    return (task + "\n" + instruction + "\nSource entry view: " + json.dumps(source, ensure_ascii=False)
            + '\nReturn a single final JSON object {"edits":[...]} containing every changed file. '
            + 'Each edit has "file":"dst://path" and either "content" with complete text or '
            + '"copy_from":"src://path" for an existing source file. Optional file_mode takes integer POSIX permission bits.'
            + (STRUCTURAL_GUIDE if structural else ""))


def qualification(s, row, state):
    validate_public_history(state)
    src_records = repo_snapshot.load_json(s / "trees", repo_snapshot.snapshot(s / "src", s / "trees"))
    sources = {digest: path for path, _, kind, digest in src_records if kind == "file"}
    baseline = state["initial"]
    final = state["sealed"]
    ver = row["verifier"]
    trace = []
    changed_steps = 0
    transitions = {}
    for event in state["events"]:
        if event["kind"] != "public" and event["before"] != event["after"]:
            key = event["before"], event["after"]
            transitions[key] = edits(s, sources, *key)
    prefix_file = s / "student-prefix.json"
    prefix = json.loads(prefix_file.read_bytes()) if prefix_file.exists() else None
    structural = any(STRUCTURAL_FIELDS & edit.keys() for group in transitions.values() for edit in group)
    paged = state.get("paged_writing_context", False)
    page_count = sum(is_source_page(event) for event in state["events"])
    if paged and not page_count:
        return {"passed": False, "reason": "paged projection requires a recorded public source page",
                "tree_sha256": final}, []
    if paged:
        for event in state["events"]:
            if is_source_page(event):
                break
            if event["before"] != event["after"]:
                return {"passed": False, "reason": "paged projection requires a source page before the first write",
                        "tree_sha256": final}, []
    elif any(event["kind"] == "page" for event in state["events"]):
        raise ValueError("source page outside a paged episode")
    windows = []

    def window_for(env, argument_bytes=0):
        if not paged:
            return
        size = len(json.dumps(env.messages, ensure_ascii=False).encode())
        if size + argument_bytes > 48000 and env.compact_for_budget():
            windows.append(env.handover_events[-1]["pre_handover_messages"])
        if len(json.dumps(env.messages, ensure_ascii=False).encode()) + argument_bytes > PAGED_WINDOW_LIMIT:
            raise ValueError("one paged projection action exceeds the bounded window")
    with episode(row, s) as env:
        if prefix:
            if state["instruction"] or structural:
                env.messages.append({"role": "user", "content": state["instruction"] + (STRUCTURAL_GUIDE if structural else "")})
        else:
            if state.get("complete_writing_context"):
                from tinker_multimodal.writing_packet import install_prompt
                install_prompt(env, row, "incremental")
            env.messages[0]["content"] += "\n" + state["instruction"] + (STRUCTURAL_GUIDE if structural else "")
            if paged:
                env.messages[0]["content"] += "\nRead bounded source ranges before writing. Continue from the workspace checkpoint when a window changes."
                env._initial_messages = [dict(env.messages[0])]
            elif not state.get("complete_writing_context"):
                checked_call(env, "repo.read", {"path": "src://" + row["source_entry"], "mode": "file"})
        if repo_snapshot.snapshot(env._require_ws() / "dst") != baseline:
            raise ValueError("different initial target")
        current = baseline
        for event in state["events"]:
            if event["before"] != current:
                raise ValueError("discontinuous teacher history")
            window_for(env, 6000)
            if event["kind"] == "page":
                if navigation_call(env, event["request"]) != event["page"]:
                    raise ValueError(f'public navigation changed during replay: {event["request"]}')
                if is_source_page(event):
                    trace.append(f'Read a verified source page from {event["request"]["path"]}.')
            elif event["kind"] == "shell" and event["after"] != current:
                operations = transitions[current, event["after"]]
                if operations and paged:
                    for operation in operations:
                        window_for(env, len(json.dumps(operation, ensure_ascii=False).encode()) + 6000)
                        checked_call(env, "repo.edit", {"edits": [operation]})
                elif operations:
                    checked_call(env, "repo.edit", {"edits": operations})
                paths = ", ".join(edit["file"][6:] for edit in operations)
                trace.append(f'Process exit {event["exit"]}. Changed paths: {paths}.')
                changed_steps += 1
            current = repo_snapshot.snapshot(env._require_ws() / "dst")
            if current != event["after"]:
                raise ValueError("student tree differs from teacher snapshot")
            if "public" in event:
                if event["kind"] == "shell":
                    window_for(env, 6000)
                public = checked_call(env, "repo.run_test", {})
                if public_view(public) != event["public"]:
                    raise ValueError("native public observation changed on replay")
                # Shared-host wall times vary across replays of the same workspace.
                if "run_seconds" in public:
                    feedback = dict(public)
                    del feedback["run_seconds"]
                    env.messages[-1]["content"] = json.dumps(feedback, sort_keys=True)
                action = "Automatic public verification after shell write" if event["kind"] == "shell" else "Public build and verification"
                trace.append(f'{action} passed={public["passed"]}.')
        if current != final:
            raise ValueError("frozen teacher tree changed")
        result = env.step("Submit the verified target workspace.")
        if not result.passed or not result.metrics.get("submitted_final"):
            return {"passed": False, "reason": "concealed verification failed", "tree_sha256": final}, []
        handle = result.metrics["artifact"]
        with checkout(env.store, handle["artifact_id"]) as (_, restored):
            if repo_snapshot.snapshot(restored) != final:
                raise ValueError("published tree differs from shell submission")
        messages = env.messages
        if paged and any(len(json.dumps(window, ensure_ascii=False).encode()) > PAGED_WINDOW_LIMIT
                         for window in [*windows, messages]):
            raise ValueError("paged projection produced an oversized training window")

    common = {key: row[key] for key in ("split", "language", "oss_repo", "oss_commit", "oss_license")}
    for key in ("source_language", "target_oss_repo", "target_oss_commit", "target_oss_license", "provenance"):
        if key in row:
            common[key] = row[key]
    if pin := state.get("teacher_dependency"):
        previous = common.get("provenance", {})
        common["provenance"] = [*previous, pin] if isinstance(previous, list) else {**previous, "teacher_dependency": pin}
        if not set(pin["notices"].values()) <= {v for _, _, kind, v in repo_snapshot.load_json(s / "trees", final) if kind == "file"}:
            raise ValueError("vendored library notices are missing from the sealed target")
    common.update(passed=True, task_id=row["id"], artifact=handle, artifact_id=handle["artifact_id"], source="verified_shell_effect_projection",
                  mechanistic_trace="Observed ordinary-shell workspace transitions:\n" + "\n".join(trace))
    examples = [{**common, "id": row["id"] + "/shell-incremental", "view": "incremental", "messages": messages}]
    if paged:
        examples = [
            {**common, "id": row["id"] + f"/shell-incremental-paged/{index}", "view": "incremental",
             "source_context": "paged", "messages": view}
            for index, view in enumerate([*windows, messages])
        ]
    elif prefix:
        variant = "dependency_supplied_student_suffix" if state.get("teacher_dependency") else "student_suffix"
        suffix = "/" + state["teacher_dependency"]["tree"] if state.get("teacher_dependency") else ""
        examples[0].update(view=variant, student_prefix=prefix,
                           id=row["id"] + "/shell-continuation/" + prefix["checkpoint"] + suffix)
    else:
        with episode(row, s) as env:
            # The one-shot view includes the same bounded entry read as input, before the sole student action.
            env.messages[0]["content"] += "\n" + state["instruction"] + (STRUCTURAL_GUIDE if structural else "")
            if state.get("complete_writing_context"):
                from tinker_multimodal.writing_packet import install_prompt
                install_prompt(env, row, "one_shot")
                prompt = env.messages[0]["content"] + "\n" + state["instruction"] + (STRUCTURAL_GUIDE if structural else "")
            else:
                source = checked_call(env, "repo.read", {"path": "src://" + row["source_entry"], "mode": "file"})
                prompt = one_shot_prompt(env.messages[0]["content"], state["instruction"], source, structural=structural)
            answer = json.dumps({"edits": edits(s, sources, baseline, final)}, ensure_ascii=False)
            env.messages[:] = [{"role": "user", "content": prompt}]
            one_shot = env.step(answer)
            if not one_shot.passed or one_shot.metrics["artifact"] != handle:
                raise ValueError("one-shot student action differs from verified teacher tree")
            examples.append({**common, "id": row["id"] + "/shell-one-shot", "view": "one_shot",
                             "messages": [{"role": "user", "content": prompt}, {"role": "assistant", "content": answer}]})
    summary = {"passed": True, "task": row["id"], "source": row["oss_repo"], "revision": row["oss_commit"],
               "tree_sha256": final, "artifact": handle, "changed_shell_steps": changed_steps,
               "shell_steps": sum(e["kind"] == "shell" for e in state["events"]),
               "files": [p for p, _, k, _ in repo_snapshot.load_json(s / "trees", final) if k == "file"],
               "public_batches": len(ver["public_cases"]), "private_batches": len(ver["private_cases"]),
               "public_fixture_count": sum(len(c["lineage"]) if "lineage" in c else 1 for c in ver["public_cases"]),
               "private_fixture_count": sum(len(c["lineage"]) if "lineage" in c else 1 for c in ver["private_cases"]),
               "views": len(examples)}
    if paged:
        summary["source_context"] = "paged"
        summary["projected_source_pages"] = page_count
    return summary, examples


def native_public(s, row):
    ver = row["verifier"]
    try:
        if reason := missing_source_copy(s / "src", s / "work", ver.get("required_source_copies", {})):
            return {"passed": False, "reason": reason}
        handle = publish(s / "work", s / "artifacts", **ver["target_contract"])
        return public_view(verify(s / "artifacts", handle, ver["public_cases"], public_feedback=True))
    except (OSError, ValueError, RuntimeError) as exc:
        return {"passed": False, "reason": str(exc)[:2400]}


def grade(s, state, action, before):
    if action == "public":
        view = native_public(s, json.loads((s / "row.private.json").read_text()))
        state["events"].append({"kind": "public", "before": before, "after": before, "public": view})
        save(s / "state.json", state)
        return view
    if (s / "result.json").exists():
        return json.loads((s / "result.json").read_text())
    if not has_current_public_pass(state, before):
        raise ValueError("frozen target needs a recorded successful public verification")
    row = json.loads((s / "row.private.json").read_text())
    state["sealed"] = before
    save(s / "state.json", state)
    result, rows = qualification(s, row, state)
    output = "".join(json.dumps(r, sort_keys=True, ensure_ascii=True) + "\n" for r in rows).encode()
    tmp = s / "train.jsonl.tmp"
    tmp.write_bytes(output)
    tmp.replace(s / "train.jsonl")
    result["train_sha256"] = hashlib.sha256(output).hexdigest()
    result["exports"] = {"train": result["train_sha256"]}
    save(s / "result.json", result)
    return result
