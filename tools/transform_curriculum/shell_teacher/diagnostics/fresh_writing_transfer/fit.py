"""Fit isolated updates on native-verified repairs and their final-artifact projections."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import tempfile

from panel import ROOT, PINS, digest, dump
from collect import write
from tinker_multimodal.multi_env import create_interactive_env
from tinker_multimodal.repo_artifact import checkout

ARMS = ("repair", "completion")
RATE = 1.5e-5
TOKEN_CAP = 1024


def gate_checkpoint():
    return json.loads((ROOT / "runs/eval-v17-tier3c-final-canary-gate/canary_gate.json").read_bytes())


def rows_from(directory):
    raw = (directory / "train.jsonl").read_bytes()
    tasks = {r["task_id"]: r for r in map(json.loads, (directory / "tasks.private.jsonl").read_text().splitlines())}
    repairs = list(map(json.loads, raw.splitlines()))
    if len(repairs) != 2 or set(tasks) != {r["task_id"] for r in repairs}:
        raise ValueError("Expected both fresh trained repair artifacts and fixtures")
    completions = []
    held = {pin["repo"].casefold() for pin in PINS.values()}
    for repair in repairs:
        task = tasks[repair["task_id"]]
        if repair["split"] != "train" or not repair["passed"] or repair["oss_repo"].casefold() in held:
            raise ValueError("Unqualified repair or held-project overlap")
        with checkout(directory / "artifacts", repair["artifact_id"]) as (artifact, _):
            if artifact != repair["artifact"]:
                raise ValueError("Published artifact differs from original repair demonstration")
        edits = []
        for message in repair["messages"]:
            content = message["content"]
            if message["role"] == "assistant" and content.startswith("<tool_call>\n"):
                action = json.loads(content.split("\n", 2)[1])
                if action["name"] == "repo.edit":
                    edits.extend(action["arguments"]["edits"])
        if not edits:
            raise ValueError("No direct edits to project from repaired artifact")
        completion = dump({"edits": edits})
        with tempfile.TemporaryDirectory() as work, create_interactive_env(
                task, artifact_dir=Path(work), repo_store=Path(work) / "artifacts", max_turns=32, obs_role="tool",
        ) as env:
            result = env.step(completion)
            if not result.passed or result.metrics.get("artifact") != artifact:
                raise ValueError("Completion-only projection differs from original repaired artifact")
        completions.append({**repair, "messages": [
            repair["messages"][0], {"role": "assistant", "content": completion, "trainable": True},
        ]})
    return digest(raw), {"repair": repairs, "completion": completions}


def fit(arm, directory, source, *, dry_run=False):
    import tinker
    from tinker_cookbook import model_info, renderers, tokenizer_utils
    from tinker_js.multimodal_stage17 import build_multimodal_sft_datums
    from tinker_js.spec_to_exec import _read_tinker_api_key

    gate = gate_checkpoint()
    parent = json.loads((ROOT / "tools/operator_portfolio/pilot-checkpoints.json").read_bytes())
    parent = parent["pilots"]["translation-rl"]["parent_training_checkpoint"]
    if parent.replace("/weights/", "/sampler_weights/") != gate["checkpoint"]:
        raise ValueError("Sampler baseline is not the training parent")
    shard, arms = rows_from(source)
    chosen = arms[arm]
    renderer = renderers.get_renderer(model_info.get_recommended_renderer_name(gate["model"]),
                                      tokenizer_utils.get_tokenizer(gate["model"]))
    datums = []
    for row in chosen:
        rendered, _ = build_multimodal_sft_datums(renderer, renderers.TrainOnWhat.CUSTOMIZED, row, effort=0)
        datums.extend(rendered)
    config = {"arm": arm, "parent": parent, "model": gate["model"], "steps": 1, "lr": RATE,
              "shard_sha256": shard, "task_ids": [r["task_id"] for r in chosen],
              "sources": [r["provenance"][0] for r in chosen], "artifacts": [r["artifact_id"] for r in chosen],
              "prompts": [digest(r["messages"][0]["content"].encode()) for r in chosen],
              "messages_sha256": [digest(dump(r["messages"]).encode()) for r in chosen],
              "datum_count": len(datums), "token_cap": TOKEN_CAP,
              "supervised_tokens": sum(sum(w > 0 for w in d.loss_fn_inputs["weights"].data) for d in datums),
              "supervised_weight": sum(sum(d.loss_fn_inputs["weights"].data) for d in datums)}
    if not 0 < config["supervised_tokens"] <= TOKEN_CAP or len(datums) != len(chosen):
        raise ValueError(f"Unmatched supervised budget: {config}")
    protocol = directory / "fit-protocol.json"
    if protocol.exists() and json.loads(protocol.read_bytes()) != config:
        raise ValueError("Fit protocol input changed")
    write(protocol, dump(config).encode())
    if dry_run:
        return config
    receipt = directory / "fit-result.json"
    if receipt.exists():
        return json.loads(receipt.read_bytes())["checkpoint"]
    if (directory / "update-issued.json").exists():
        raise ValueError("Pilot update already issued without a recoverable sampler receipt")
    key = _read_tinker_api_key()
    if not key:
        raise ValueError("No current Tinker credential")
    os.environ["TINKER_API_KEY"] = key
    pending = tinker.ServiceClient().create_training_client_from_state(
        parent, user_metadata={"pilot": "held-api-default-repair", "arm": arm}
    )
    tc = pending.result(timeout=360)
    tc.forward_backward(datums, loss_fn="cross_entropy").result(timeout=300)
    write(directory / "update-issued.json", dump(config).encode())
    tc.optim_step(tinker.types.AdamParams(learning_rate=RATE, grad_clip_norm=1.0)).result(timeout=120)
    checkpoint = tc.save_weights_for_sampler(name="held-writing-" + arm + "-one-step").result(timeout=180).path
    write(receipt, (json.dumps({**config, "checkpoint": checkpoint}, indent=2) + "\n").encode())
    return checkpoint


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=ARMS)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--source", type=Path, default=ROOT / "runs/api-default-repair-authored")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    with (args.out / "fit.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        print(fit(args.arm, args.out, args.source, dry_run=args.dry_run), flush=True)
