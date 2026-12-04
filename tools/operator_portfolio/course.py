"""Audit the registered Stage 5 task pools through the ordinary trainer and environment entry points."""

import argparse
from collections import Counter
import json
from pathlib import Path
import tempfile

from ledger import POLICY, ROOT, admitted_pool, lineages, read, sha, write
from tinker_js.multimodal_stage17 import (
    build_multimodal_sft_datums,
    dispatch_unified_verifier,
    load_weighted_sft_pool,
)
from tinker_multimodal.multi_env import create_interactive_env


def selections(spec):
    yield {key: spec[key] for key in ("inventory", "pool")} | {"path": spec["source"]}
    for aux in spec.get("auxiliary_sources", []):
        yield {"pool": spec["pool"], **aux}


def audit(args):
    from tinker_cookbook import model_info, renderers, tokenizer_utils
    from tinker_cookbook.renderers import TrainOnWhat

    model = json.loads(
        (
            ROOT / "training/configs/inkling-v17-stage4-joint-opsd-consolidate.json"
        ).read_bytes()
    )["model"]
    renderer = renderers.get_renderer(
        model_info.get_recommended_renderer_name(model),
        tokenizer_utils.get_tokenizer(model),
    )
    policy, policy_hash = read(POLICY)
    sources, counts, failures = {}, Counter(), []
    ids = {}
    seen_pins = set()
    for name, spec in policy["specialists"].items():
        for source in selections(spec):
            key = source["path"]
            entry = {
                "specialist": name,
                "pool": source["pool"],
                "inventory": source["inventory"],
            }
            sources[key] = entry
            try:
                path = args.runs / key
                fingerprint = sha(path.read_bytes())
                native = admitted_pool(
                    {"path": key, "sha256": fingerprint}, args.runs, {}, verified=False
                )
                rows = load_weighted_sft_pool(
                    [{"path": str(path.resolve()), "required": True}]
                )
                if len(rows) != native["rows"]:
                    raise ValueError(
                        "the normal trainer filtered rows from this registered training source"
                    )
                refs, loaded, largest = set(), 0, 0
                for row in rows:
                    identity = (name, row["id"])
                    if identity in ids:
                        raise ValueError(
                            f"{row['id']} also supplied by {ids[identity]}"
                        )
                    ids[identity] = key
                    refs.update(lineages(row))
                    if source["pool"] == "visual_loop_sources":
                        with (
                            tempfile.TemporaryDirectory() as tmp,
                            create_interactive_env(
                                row, artifact_dir=Path(tmp), max_turns=8
                            ) as env,
                        ):
                            if env.turn != 0 or not env.messages:
                                raise ValueError("episode has no fresh objective")
                            prompt = renderer.build_generation_prompt(env.messages)
                            largest = max(largest, prompt.length)
                            if prompt.length >= 65536:
                                raise ValueError("initial model window is full")
                    else:
                        if source["pool"] == "single_turn_sources":
                            expected = row["verifier"]["expected_json"]
                            if (
                                not dispatch_unified_verifier(row, expected)["passed"]
                                or dispatch_unified_verifier(row, "invalid-json:")[
                                    "passed"
                                ]
                            ):
                                raise ValueError(
                                    "single turn positive or negative control failed"
                                )
                        datums, length = build_multimodal_sft_datums(
                            renderer,
                            TrainOnWhat.CUSTOMIZED,
                            row,
                            max_ctx=65536,
                            repo_root=ROOT,
                        )
                        if not datums or any(
                            not any(w > 0 for w in d.loss_fn_inputs["weights"].data)
                            for d in datums
                        ):
                            raise ValueError("rendered example has no assistant target")
                        largest = max(largest, length)
                    loaded += 1
                entry.update(
                    rows=loaded,
                    sha256=fingerprint,
                    upstream=sorted({r for r, _, _ in refs}),
                    maximum_rendered_tokens=largest or None,
                )
                counts[name] += loaded
                seen_pins.update(refs)
                print(name, key, loaded, flush=True)
            except Exception as exc:
                failures.append({"source": key, "reason": str(exc)})
                print("SOURCE FAILED", key, str(exc), flush=True)
    return {
        "policy_sha256": policy_hash,
        "model_renderer": model,
        "sources": sources,
        "rows_per_specialist": dict(counts),
        "total_rows": sum(counts.values()),
        "distinct_upstream_repositories": len({r for r, _, _ in seen_pins}),
        "failures": failures,
        "scope": "Training data admission and local loader checks. Does not assess promotion or learning.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--pool-output",
        type=Path,
        help="Write source lists for each Stage 5 specialist",
    )
    parser.add_argument("--runs", type=Path, default=ROOT / "runs")
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "runs/operator-portfolio/course-inputs.json",
    )
    args = parser.parse_args()
    report = audit(args)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    write(args.output, report)
    if args.pool_output and not report["failures"]:
        policy, _ = read(POLICY)
        by_specialist = {}
        for name, spec in policy["specialists"].items():
            pools = by_specialist[name] = {}
            for entry in selections(spec):
                src = report["sources"][entry["path"]]
                pools.setdefault(entry["pool"], []).append(
                    {
                        "path": str(Path("runs") / entry["path"]),
                        "sha256": src["sha256"],
                        "required": True,
                        "name": spec["selector"].removeprefix("source:"),
                    }
                )
        write(
            args.pool_output,
            {"policy_sha256": report["policy_sha256"], "specialists": by_specialist},
        )
    return int(bool(report["failures"]))


if __name__ == "__main__":
    raise SystemExit(main())
