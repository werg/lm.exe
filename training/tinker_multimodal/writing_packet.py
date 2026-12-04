"""Matched source-complete prompts for text-only repository transformation episodes."""
import json


def source_packet(env, task):
    public, marker, _ = env.messages[0]["content"].partition("\nUse <tool_call>")
    if not marker:
        raise ValueError("unrecognized transformation task packet")
    v = task["verifier"]
    if not isinstance(v.get("workspace_files"), dict) or v.get("workspace_tar_gz") or v.get("target_starter_tar_gz"):
        raise ValueError("complete-source writing requires an inline text closure; use paged navigation for archives")
    if v.get("target_edit_files"):
        public += "\nEditable target files: " + json.dumps(v["target_edit_files"])
    if v.get("expose_public_cli_worlds"):
        public += "\nPublic CLI cases (stream and file bytes in base64): " + json.dumps(
            [{k: c[k] for k in ("argv", "env", "directories", "stdin", "files", "expected") if k in c}
             for c in v["public_cases"]], ensure_ascii=True)
    contents = {}
    for prefix, files in (("src", v["workspace_files"]), ("dst", v.get("target_starter_files", {}))):
        for path, body in sorted(files.items()):
            if not isinstance(body, str):
                raise ValueError("binary workspace needs paged navigation")
            contents[f"{prefix}://{path}"] = body
    # Keep path boundaries unambiguous when comments and strings contain markup.
    return public + "\nComplete initial source and target files (JSON path to text):\n" + json.dumps(contents, ensure_ascii=False)


def install_prompt(env, task, mode):
    if mode not in {"one_shot", "incremental"}:
        raise ValueError("unknown writing mode")
    packet = source_packet(env, task)
    guide = env.messages[0]["content"].partition("\nUse <tool_call>")[2]
    action = ('Return one final JSON object {"edits":[...]} covering all required changes. Each edit has '
              '"file":"dst://path" and either "content" containing the full text or "copy_from":"src://path".')
    if mode == "incremental":
        action = "Use <tool_call>" + guide
    env.messages[:] = [{"role": "user", "content": packet + "\n" + action}]
    env._initial_messages = [dict(env.messages[0])]
    return packet
