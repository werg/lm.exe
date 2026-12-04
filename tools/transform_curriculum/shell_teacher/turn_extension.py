"""Continue only completed, turn-limited shell sessions, preserving every observed action and token."""
import json
from pathlib import Path

from record import save


def read(path):
    return json.loads(path.read_bytes())


def bind_protocol(session: Path, protocol, *, allow):
    meta = session / "teacher-protocol.json"
    ledger = session / "extensions.json"
    history = read(ledger) if ledger.exists() else {}
    if meta.exists() and (old := read(meta)) != protocol:
        if not allow or {**old, "turns": protocol["turns"]} != protocol or old["turns"] >= protocol["turns"]:
            raise ValueError("sampler inputs, model and token cap are frozen")
        summary = read(session / "teacher-result.json")
        used = summary["tokens_used"]
        if (summary["submitted"] or used >= protocol["tokens"] or summary["turns"] != old["turns"]
                or len(summary["actions"]) != old["turns"] or (session / "result.json").exists()):
            raise ValueError("only a completed turn-limited episode with tokens remaining can be extended")
        samples = [read(session / f"model-{i:02d}.private.json") for i in range(old["turns"])]
        if sum(s["tokens"] for s in samples) != used or not all(
                (session / f"action-{i:02d}.json").exists() for i in range(old["turns"])):
            raise ValueError("cannot reconcile saved observations and original token spend")
        save(session / f"result-at-{old['turns']}-turns.json", summary)
        history[str(old["turns"])] = (
            f"Continue in the same workspace. You have {protocol['tokens'] - used} generated tokens left. "
            'You may issue Bash as {"raw":"your script"} or a fenced bash block with actual newlines. '
            "Combine source inspection into one command and write a runnable target in small file edits. "
            "Use PUBLIC to check it, then SUBMIT."
        )
        save(ledger, history)
    save(meta, protocol)
    return {int(i): text for i, text in history.items()}


def continuation_caps(session, boundary, total):
    path = session / "continuation-caps.json"
    caps = {int(i): n for i, n in read(path).items()} if path.exists() else {}
    if set(caps) - set(boundary) or any(type(n) is not int or not 0 < n <= total for n in caps.values()):
        raise ValueError("per-response caps must start at a recorded continuation and fit the task budget")
    return caps
