"""One isolated matched SFT update on two qualified writing demonstrations."""
import argparse
import fcntl
import json
import os
from pathlib import Path

from panel import ROOT, digest, dump
from collect import write

TASKS = ("mustache/hogan.js-to-chevron/shared/train/public-fixtures",
         "bulk-ports/patch/ruby-hana-to-go-json-patch/public-fixtures")
ARMS = {"original": ("qualified-sol", "incremental"), "bounded": ("bounded-sol", "bounded_incremental")}


def fit(arm, directory):
    import tinker
    from tinker_cookbook import model_info, renderers, tokenizer_utils
    from tinker_js.multimodal_stage17 import build_multimodal_sft_datums
    from tinker_js.spec_to_exec import _read_tinker_api_key
    gate = json.loads((ROOT / "runs/eval-v17-tier3c-final-canary-gate/canary_gate.json").read_bytes())
    parent = json.loads((ROOT / "tools/operator_portfolio/pilot-checkpoints.json").read_bytes())
    parent = parent["pilots"]["translation-rl"]["parent_training_checkpoint"]
    if parent.replace("/weights/", "/sampler_weights/") != gate["checkpoint"]:
        raise ValueError("Sampler baseline is not the training parent")
    shard, view = ARMS[arm]
    path = ROOT / f"runs/shell-write-feedback-check/{shard}/train.jsonl"
    with path.open() as stream:
        chosen = [r for r in map(json.loads, stream) if r["task_id"] in TASKS and r["view"] == view]
    chosen.sort(key=lambda r: TASKS.index(r["task_id"]))
    if tuple(r["task_id"] for r in chosen) != TASKS or any(r["split"] != "train" or not r["passed"] for r in chosen):
        raise ValueError("Missing or repeated qualified training demonstration")
    renderer = renderers.get_renderer(model_info.get_recommended_renderer_name(gate["model"]),
                                      tokenizer_utils.get_tokenizer(gate["model"]))
    datums = []
    for row in chosen:
        rendered, _ = build_multimodal_sft_datums(renderer, renderers.TrainOnWhat.CUSTOMIZED, row)
        datums.extend(rendered)
    config = {"arm": arm, "parent": parent, "model": gate["model"], "steps": 1, "lr": 1.5e-5,
              "shard_sha256": digest(path.read_bytes()), "tasks": list(TASKS),
              "artifacts": [r["artifact_id"] for r in chosen], "datum_count": len(datums),
              "supervised_tokens": sum(sum(w > 0 for w in d.loss_fn_inputs["weights"].data) for d in datums)}
    protocol = directory / "fit-protocol.json"
    if protocol.exists() and json.loads(protocol.read_bytes()) != config:
        raise ValueError("Fit protocol input changed")
    write(protocol, dump(config).encode())
    receipt = directory / "fit-result.json"
    if receipt.exists():
        return json.loads(receipt.read_bytes())["checkpoint"]
    if (directory / "update-issued.json").exists():
        raise ValueError("Pilot update already issued without a recoverable sampler receipt")
    os.environ["TINKER_API_KEY"] = _read_tinker_api_key()
    service = tinker.ServiceClient()
    tc = service.create_training_client_from_state(parent).result(timeout=120)
    tc.forward_backward(datums, loss_fn="cross_entropy").result(timeout=300)
    write(directory / "update-issued.json", dump(config).encode())
    tc.optim_step(tinker.types.AdamParams(learning_rate=config["lr"], grad_clip_norm=1.0)).result(timeout=120)
    checkpoint = tc.save_weights_for_sampler(name="writing-transfer-" + arm + "-one-step").result(timeout=180).path
    write(receipt, (json.dumps({**config, "checkpoint": checkpoint}, indent=2) + "\n").encode())
    return checkpoint


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=ARMS)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    with (args.out / "fit.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        print(fit(args.arm, args.out))
