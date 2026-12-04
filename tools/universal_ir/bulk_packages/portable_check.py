"""Load, render and republish every split-isolated portable package artifact."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import tempfile

from collect import ROOT, save
from merge import snapshot
from tinker_js.multimodal_stage17 import hydrate_multimodal_messages, load_weighted_sft_pool
from tinker_multimodal.multi_env import classify_interactive_env, create_interactive_env
from tinker_multimodal.repo_artifact import checkout


def check(source, workers):
    from tinker_cookbook import model_info, renderers, tokenizer_utils

    evidence, partitions = snapshot(source)
    model = json.loads((ROOT / "runs/eval-v17-tier3c-final-canary-gate/canary_gate.json").read_text())["model"]
    renderer = renderers.get_renderer(model_info.get_recommended_renderer_name(model), tokenizer_utils.get_tokenizer(model))
    train = load_weighted_sft_pool([
        {"path": str((source / key).resolve()), "sha256": value, "required": key == "train.jsonl" and bool(partitions["train"])}
        for key, value in evidence["exports"].items()
    ])
    if {r["id"] for r in train} != {r["id"] for r in partitions["train"]}:
        raise ValueError("Trainer loaded a different train lineage slice")

    def verify(item):
        split, row = item
        if classify_interactive_env(row) != "large_repo_loop":
            raise ValueError("Expected normal whole-repository episode")
        certified = evidence["qualified"][row["id"]]["artifact"]
        store = source / f"{split}-artifacts"
        with checkout(store, certified["artifact_id"]) as (_, root):
            edits = [{"file": "dst://" + f.relative_to(root).as_posix(), "content": f.read_bytes().decode()}
                     for f in sorted(root.rglob("*")) if f.is_file()]
        with tempfile.TemporaryDirectory() as work, create_interactive_env(
            row, repo_store=Path(work) / "artifacts", obs_role="tool",
        ) as env:
            prompt = renderer.build_generation_prompt(hydrate_multimodal_messages(env.messages), effort=0.0)
            result = env.step(json.dumps({"edits": edits}))
            if not result.passed or result.metrics.get("artifact") != certified:
                raise ValueError(f"{row['id']}: ordinary submission failed to reproduce the certified artifact")
        return {"id": row["id"], "split": split, "prompt_tokens": int(prompt.length),
                "verified_cases": result.metrics["verified_cases"], "artifact_exactly_republished": True}

    inputs = [(split, row) for split, rows in partitions.items() for row in rows]
    if not inputs:
        raise ValueError("No frozen artifact to replay")
    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(verify, inputs))
    return {"model": model, "train_rows": len(train), "dev_rows_excluded_from_training": len(partitions["dev"]),
            "max_prompt_tokens": max(row["prompt_tokens"] for row in results),
            "cases_verified": sum(row["verified_cases"] for row in results),
            "exports": evidence["exports"], "rows": results}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("--workers", type=int, default=5)
    args = cli.parse_args()
    result = check(args.source, args.workers)
    save(args.source / "stage17.json", json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "rows"}, indent=2))
