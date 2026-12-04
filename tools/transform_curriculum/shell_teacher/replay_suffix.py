"""Replay a recorded normal-shell continuation from the exact state reached by a frozen student."""
import argparse
import base64
import gzip
import hashlib
import json
from pathlib import Path
import subprocess
import sys

from record import ROOT, initialize
from tinker_multimodal import repo_snapshot


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--rows", type=Path, default=ROOT / "runs/shell-teacher-csv/matched-row.private.jsonl")
    cli.add_argument("--student-run", type=Path, default=ROOT / "runs/multifile-austere-checkpoint")
    cli.add_argument("--session", type=Path, required=True)
    opt = cli.parse_args()
    here = Path(__file__).resolve().parent
    original = json.loads((here / "observed.json").read_bytes())
    raw = (here / "csv-shell.json.gz").read_bytes()
    if hashlib.sha256(raw).hexdigest() != original["history_sha256"]:
        raise ValueError("shell demonstration digest mismatch")
    history = json.loads(gzip.decompress(raw))
    s = opt.session.resolve()
    s.mkdir(parents=True, exist_ok=True)
    opt.task = original["task"]
    opt.instruction = ""
    if not (s / "state.json").exists():
        initialize(opt, s, teacher_context=False)
    prefix = json.loads((s / "student-prefix.json").read_bytes())
    if prefix["sampler"] != original["incremental_checkpoint"]["sampler"]:
        raise ValueError("unexpected frozen student sampler")
    state = json.loads((s / "state.json").read_bytes())
    if state["initial"] != history["state"]["initial"] or state["task"] != original["task"]:
        raise ValueError("archived shell trajectory cannot continue from this target state")
    runner = [sys.executable, str(here / "record.py")]
    events = history["state"]["events"]
    for index, event in enumerate(events):
        if index < len(state["events"]):
            if state["events"][index]["after"] != event["after"]:
                raise ValueError("saved suffix diverges from original")
            continue
        command = [*runner, "exec" if event["kind"] == "shell" else "public", "--session", str(s)]
        stdin = b""
        if event["kind"] == "shell":
            log = base64.b64decode(history["logs"][event["transcript"]], validate=True)
            if hashlib.sha256(log).hexdigest() != event["transcript"]:
                raise ValueError("corrupt original shell log")
            stdin = base64.b64decode(json.loads(log)["script"], validate=True)
        ran = subprocess.run(command, input=stdin, capture_output=True, timeout=150)
        if ran.returncode != event.get("exit", 0):
            raise ValueError(f"shell/public exit differs at event {index}")
        state = json.loads((s / "state.json").read_bytes())
        if state["events"][-1]["after"] != event["after"]:
            raise ValueError(f"shell target differs at event {index}")
    subprocess.run([*runner, "finish", "--session", str(s)], check=True, stdout=subprocess.DEVNULL, timeout=180)
    report = json.loads((s / "result.json").read_bytes())
    row, = map(json.loads, (s / "train.jsonl").read_bytes().splitlines())
    supervised = [m for m in row["messages"] if m["role"] == "assistant" and m.get("trainable") is not False]
    masked = [m for m in row["messages"] if m["role"] == "assistant" and m.get("trainable") is False]
    if (report["artifact"] != original["artifact"] or row["view"] != "student_suffix"
            or len(masked) != prefix["student_turns"] or not supervised):
        raise ValueError("continuation changed the artifact or taught the stalled student actions")
    from tinker_cookbook import model_info, renderers, tokenizer_utils
    from tinker_js.likelihood_opsd_rl import extract_turn_targets_from_row, resolve_thinking_token_ids
    model = json.loads((opt.student_run / "protocol.json").read_bytes())["model"]
    tokenizer = tokenizer_utils.get_tokenizer(model)
    renderer = renderers.get_renderer(model_info.get_recommended_renderer_name(model), tokenizer)
    turns = extract_turn_targets_from_row(renderer, row, thinking_ids=resolve_thinking_token_ids(renderer, tokenizer),
                                          effort=0.0, max_ctx=65536)
    if {t["message_index"] for t in turns} != {i for i, m in enumerate(row["messages"])
                                               if m["role"] == "assistant" and m.get("trainable") is not False}:
        raise ValueError("normal OPSD targets differ from the verified teacher suffix")
    receipt = {"student": prefix, "initial_target": state["initial"], "shell_history_sha256": original["history_sha256"],
               "artifact": report["artifact"], "masked_student_actions": len(masked), "supervised_suffix_actions": len(turns),
               "native_public_fixtures": report["public_fixture_count"], "native_private_fixtures": report["private_fixture_count"],
               "source_workspace_sha256": repo_snapshot.snapshot(s / "src"), "exports": report["exports"],
               "scope": "Archived normal-shell teacher replay on a frozen sampled prefix. No fresh model call."}
    (s / "continuation.json").write_text(json.dumps(receipt, sort_keys=True, indent=2) + "\n")
    print(json.dumps(receipt))


if __name__ == "__main__":
    main()
