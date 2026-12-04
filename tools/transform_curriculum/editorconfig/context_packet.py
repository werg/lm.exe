"""Generate matched, source-complete one-shot and incremental teaching views."""
import json
from pathlib import Path
import tempfile
from tinker_multimodal.writing_packet import install_prompt

from tinker_multimodal.large_repo_env import format_tool_call
from tinker_multimodal.multi_env import create_interactive_env


def ordered_edits(edits, entry):
    # Package modules precede adapters which import them. Notices can be copied together.
    key = lambda edit: (edit["file"] == "dst://" + entry, edit["file"])
    return sorted(edits, key=key)


def paired_views(task, edits, expected, out):
    common = {k: task[k] for k in ("task_id", "oss_repo", "oss_commit", "oss_license", "target_oss_repo",
                                    "target_oss_commit", "target_oss_license", "language", "source_language", "provenance")}
    outputs = []
    for mode in ("one_shot", "incremental"):
        with tempfile.TemporaryDirectory() as tmp, create_interactive_env(
                task, artifact_dir=Path(tmp), repo_store=out / "artifacts", max_turns=32) as env:
            install_prompt(env, task, mode)
            if mode == "incremental":
                ordered = ordered_edits(edits, task["verifier"]["target_contract"]["entry"])
                for start in range(0, len(ordered), 3):
                    result = env.step(format_tool_call("repo.edit", {"edits": ordered[start:start + 3]}))
                    if not result.tool_result["ok"]:
                        raise ValueError(f"{task['id']}: reference repository write failed")
                checked = env.step(format_tool_call("repo.run_test", {}))
                if not checked.tool_result["passed"]:
                    raise ValueError("public build failed")
                result = env.step("Publish the complete target implementation.")
            else:
                result = env.step(json.dumps({"edits": edits}, ensure_ascii=False))
            if not result.passed or result.metrics["artifact"] != expected:
                raise ValueError(f"{mode} did not reproduce the native artifact")
            messages = [dict(m) for m in env.messages]
            for m in messages:
                if m.get("role") == "tool" and m.get("name") == "repo.run_test":
                    obs = json.loads(m["content"])
                    obs.pop("run_seconds", None)
                    m["content"] = json.dumps(obs, sort_keys=True)
            outputs.append({**common, "id": task["id"] + "/" + mode, "view": mode, "split": "train",
                            "passed": True, "artifact": expected, "artifact_id": expected["artifact_id"],
                            "source": "native_reference_reconstruction",
                            "mechanistic_trace": f"Published {expected['tree_sha256']} after restoring {len(edits)} edits. "
                                                 f"All {result.metrics['verified_cases']} fresh native worlds matched.",
                            "messages": messages})
    return outputs
