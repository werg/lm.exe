"""Import a frozen student's actual saved workspace into the shell teacher recorder."""
import hashlib
import json
from pathlib import Path
import tempfile

from tinker_multimodal import repo_snapshot


def import_checkpoint(run, session, row):
    protocol = json.loads((run / "protocol.json").read_bytes())
    state = json.loads((run / "state.json").read_bytes())
    store = run / "session/repo-checkpoints"
    key = state["checkpoint"]
    saved = repo_snapshot.load_json(store, key)
    row_sha = hashlib.sha256(json.dumps(row, sort_keys=True).encode()).hexdigest()
    protocol_sha = hashlib.sha256(json.dumps(row, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
    if (row["split"] != "train" or protocol["id"] != row["id"] or protocol["row_sha256"] != protocol_sha
            or saved["identity"][0] != row_sha or saved["state"]["_anti_cheat_violated"]):
        raise ValueError("student checkpoint does not match the authorized training row")
    copied = session / "episode/repo-checkpoints"
    with tempfile.TemporaryDirectory() as tmp:
        tree = Path(tmp) / "tree"
        repo_snapshot.restore(tree, store, saved["tree"])
        if repo_snapshot.snapshot(tree, copied) != saved["tree"] or repo_snapshot.store_json(copied, saved) != key:
            raise ValueError("student checkpoint tree or metadata differs after transfer")
    return {"checkpoint": key, "sampler": protocol["sampler"], "task": row["id"], "student_turns": saved["state"]["turn"],
            "student_max_turns": saved["identity"][2], "observation_role": saved["identity"][3], "context": saved["identity"][4]}


def mask_prefix(messages):
    for message in messages:
        if message["role"] == "assistant":
            message["trainable"] = False
            if isinstance(message["content"], list):
                message["content"] = [part for part in message["content"] if part.get("type") != "thinking"]
