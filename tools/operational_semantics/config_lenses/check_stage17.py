"""Audit normal Stage17 datums and complete-state grading on both local partitions."""

import argparse
import hashlib
import json
from pathlib import Path

from tinker_cookbook import model_info, renderers, tokenizer_utils
from tinker_cookbook.renderers import TrainOnWhat
from tinker_js.multimodal_stage17 import build_multimodal_sft_datums, dispatch_unified_verifier


ROOT = Path(__file__).resolve().parents[3]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT / "runs/augeas-workloads")
    args = parser.parse_args()
    model = json.loads((ROOT / "training/configs/inkling-v17-stage4-joint-opsd-consolidate.json").read_text())["model"]
    renderer = renderers.get_renderer(model_info.get_recommended_renderer_name(model), tokenizer_utils.get_tokenizer(model))
    report = json.loads((args.root / "report.json").read_text())
    out = {}
    lineage = {}
    for split in ("train", "dev"):
        raw = (args.root / f"{split}.jsonl").read_bytes()
        if hashlib.sha256(raw).hexdigest() != report["exports"][split]:
            raise ValueError(f"{split} digest drifted")
        rows = [json.loads(line) for line in raw.splitlines()]
        maximum, checks = 0, 0
        lineage[split] = {row["oss_repo"] for row in rows}
        for row in rows:
            expected = row["verifier"]["expected_json"]
            result = json.loads(expected)
            payload = json.loads(row["messages"][0]["content"].rsplit("\n", 1)[1])
            unchanged = {**result, "unit_text": payload["unit_text"]}
            wrong_return = {**result, "read_after": result["read_before"]}
            wrong_consumer = {**result, "systemd_after": result["systemd_before"]}
            wrong_world = {**result, "saved_files": []}
            if not dispatch_unified_verifier(row, expected)["passed"] or any(
                dispatch_unified_verifier(row, json.dumps(control))["passed"]
                for control in (unchanged, wrong_return, wrong_consumer, wrong_world)
            ):
                raise ValueError(f"{row['id']}: complete result verifier controls failed")
            checks += 5
            datums, tokens = build_multimodal_sft_datums(renderer, TrainOnWhat.CUSTOMIZED, row,
                                                        max_ctx=65536, repo_root=ROOT)
            if not datums or any(not any(weight > 0 for weight in datum.loss_fn_inputs["weights"].data) for datum in datums):
                raise ValueError(f"{row['id']}: missing Stage17 likelihood targets")
            maximum = max(maximum, tokens)
        out[split] = {"rows": len(rows), "grader_controls": checks, "max_tokens": maximum}
    if not lineage["train"] or not lineage["dev"] or lineage["train"] & lineage["dev"]:
        raise ValueError("configuration lineage split is empty or overlapping")
    print(json.dumps({"renderer": model, "partitions": out}, sort_keys=True))


if __name__ == "__main__":
    main()
