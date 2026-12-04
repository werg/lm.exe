"""Audit qualified package shards through the Stage17 loader and renderer."""
import argparse
import json
from pathlib import Path
import sys
import tempfile

from collect import FAMILIES, ROOT, sha

sys.path.insert(0, str(ROOT / "tools/operator_portfolio"))
from course import privileged_turn_lengths
from ledger import admitted_pool, require_reported_digest
from tinker_cookbook import model_info, renderers, tokenizer_utils
from tinker_cookbook.renderers import TrainOnWhat
from tinker_js.likelihood_opsd_rl import resolve_thinking_token_ids
from tinker_js.multimodal_stage17 import build_multimodal_sft_datums, load_weighted_sft_pool
from tinker_multimodal.multi_env import create_interactive_env


def preflight(root, families):
    runs = ROOT / "runs"
    recipe = ROOT / "training/configs/inkling-v17-stage4-joint-opsd-consolidate.json"
    model = json.loads(recipe.read_bytes())["model"]
    tokenizer = tokenizer_utils.get_tokenizer(model)
    renderer = renderers.get_renderer(model_info.get_recommended_renderer_name(model), tokenizer)
    thinking = resolve_thinking_token_ids(renderer, tokenizer)
    output = {"model": model, "families": {}}
    for family in families:
        home = root / family
        registry = json.loads((home / "registry.json").read_bytes())
        report = json.loads((home / "report.json").read_bytes())
        family_rows = []
        for source in registry["sources"]:
            relative = source["path"]
            path = runs / relative
            checksum = sha(path.read_bytes())
            require_reported_digest(registry["inventory_entry"], report, relative, checksum)
            admission = admitted_pool({"path": relative, "sha256": checksum}, runs, {}, verified=False)
            pool = load_weighted_sft_pool([{"path": str(path), "sha256": checksum, "required": True}])
            if not pool or len(pool) != admission["rows"]:
                raise ValueError(f"{family}: native admission does not match the trainer loader")
            for row in pool:
                item = {"id": row["id"], "pool": source["pool"]}
                if source.get("privileged_trace"):
                    datums, length = build_multimodal_sft_datums(
                        renderer, TrainOnWhat.CUSTOMIZED, row, max_ctx=65536, repo_root=ROOT,
                    )
                    turns, largest = privileged_turn_lengths(renderer, thinking, row)
                    if not turns or not datums or any(
                        not any(weight > 0 for weight in datum.loss_fn_inputs["weights"].data) for datum in datums
                    ):
                        raise ValueError(f"{row['id']}: no supervised or privileged target")
                    item.update(rendered_tokens=length, privileged_turns=turns, max_privileged_tokens=largest)
                else:
                    with tempfile.TemporaryDirectory() as work, create_interactive_env(
                        row, artifact_dir=Path(work),
                    ) as env:
                        target = env._require_ws() / "dst"
                        if next(target.iterdir(), None) is not None:
                            raise ValueError(f"{row['id']}: target must start empty")
                        prompt = renderer.build_generation_prompt(env.messages, effort=0)
                    if prompt.length >= 65536:
                        raise ValueError(f"{row['id']}: learner prompt exceeds context")
                    item["prompt_tokens"] = int(prompt.length)
                family_rows.append(item)
        output["families"][family] = family_rows
    return output


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=ROOT / "runs/whole-package-ports")
    cli.add_argument("--family", choices=(*FAMILIES, "jmespath"), action="append")
    args = cli.parse_args()
    print(json.dumps(preflight(args.out, args.family or FAMILIES), indent=2, sort_keys=True))
