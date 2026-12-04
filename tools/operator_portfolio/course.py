"""Audit the registered Stage 5 task pools through the ordinary trainer and environment entry points."""

import argparse
from collections import Counter
import json
from pathlib import Path
import tempfile

from data_bundle import restored_dependency_paths
from ledger import POLICY, ROOT, admitted_pool, lineages, read, require_reported_digest, sha, write
from tinker_js.course_mix import axes_for_row, dedup_identity, source_options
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


def composition(policy, runs, audited):
    seeds = {"single_turn_sources": 17, "visual_loop_sources": 23, "likelihood_rl_sources": 31}
    result = {}
    for specialist, spec in policy["specialists"].items():
        by_pool = {}
        for source in selections(spec):
            key = source["path"]
            if "sha256" not in audited[key]:
                continue
            by_pool.setdefault(source["pool"], []).append({
                "path": str((runs / key).resolve()), "name": key, "sha256": audited[key]["sha256"],
                "required": True, **source_options(source),
            })
        result[specialist] = {}
        for pool, sources in by_pool.items():
            selected = load_weighted_sft_pool(sources, seed=seeds[pool])
            options = {source["name"]: source for source in sources}
            histograms = {}
            identities = []
            groups = {}
            for row in selected:
                key = row["_source_name"]
                identities.append((key, row["id"]))
                counts = histograms.setdefault(key, {})
                counts.setdefault("pinned_repo", Counter()).update({repo for repo, _, _ in lineages(row)})
                for axis, value in axes_for_row(row).items():
                    counts.setdefault(axis, Counter())[value] += 1
                source = options[key]
                if group := source.get("dedup_group"):
                    identity = dedup_identity(row, source["dedup_fields"])
                    seen = groups.setdefault(group, set())
                    if identity in seen:
                        raise ValueError(f"{group}: selected multiple renderings of {identity}")
                    seen.add(identity)
            observed = Counter(key for key, _ in identities)
            for key in options:
                audited[key]["sampled_rows"] = observed[key]
            result[specialist][pool] = {
                "seed": seeds[pool], "rows": len(selected), "source_rows": dict(observed),
                "source_composition": histograms, "distinct_dedup_identities": {key: len(rows) for key, rows in groups.items()},
                "selection_sha256": sha(json.dumps(identities, separators=(",", ":"), ensure_ascii=True).encode()),
            }
    return result


def privileged_turn_lengths(renderer, thinking_ids, row):
    from tinker_js.likelihood_opsd_rl import build_privileged_hint_text, extract_turn_targets_from_row

    trace = row.get("mechanistic_trace")
    if not isinstance(trace, str) or not trace.strip():
        raise ValueError(f"{row['id']}: native privileged trace is absent")
    if any(trace in str(msg["content"]) for msg in row["messages"] if msg["role"] == "user"):
        raise ValueError(f"{row['id']}: native trace is visible in the student prompt")
    turns = extract_turn_targets_from_row(renderer, row, thinking_ids, effort=0.5, max_ctx=65536)
    if not turns:
        raise ValueError(f"{row['id']}: no likelihood targets fit the model window")
    largest = 0
    for turn in turns:
        teacher = turn["teacher_thinking_prompt_mi"]
        hint = build_privileged_hint_text(row["messages"], turn_msg_index=turn["message_index"], row=row)
        if teacher is None or "<mechanistic_trace>" not in hint:
            raise ValueError(f"{row['id']}: no model-ready native trace in the privileged prompt")
        total = teacher.length + len(turn["target_action_tokens"])
        if total + 128 > 65536:
            raise ValueError(f"{row['id']}: the privileged prompt and action exceed the likelihood context")
        largest = max(largest, total)
    return len(turns), largest


def audit(args, policy, policy_hash):
    from tinker_cookbook import model_info, renderers, tokenizer_utils
    from tinker_cookbook.renderers import TrainOnWhat

    model = json.loads(
        (
            ROOT / "training/configs/inkling-v17-stage4-joint-opsd-consolidate.json"
        ).read_bytes()
    )["model"]
    tokenizer = tokenizer_utils.get_tokenizer(model)
    renderer = renderers.get_renderer(model_info.get_recommended_renderer_name(model), tokenizer)
    thinking_ids = None
    projection = args.runs / ".stage5-bundle/portfolio.train.json"
    evidence_policy = read(projection)[0] if projection.is_file() else policy
    inventories = {entry["id"]: entry for entry in evidence_policy["inventory"]}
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
                evidence = inventories[source["inventory"]]
                if key in evidence.get("row_sha256", {}):
                    evidence_path = (ROOT if evidence.get("repository_relative") else args.runs) / evidence["path"]
                    require_reported_digest(evidence, read(evidence_path)[0], key, fingerprint)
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
                max_rows = source.get("max_rows")
                selected = len(rows)
                if max_rows is not None:
                    if type(max_rows) is not int or max_rows <= 0:
                        raise ValueError("max_rows must be a positive integer")
                    selector = {"path": str(path.resolve()), "required": True, "sha256": fingerprint, **source_options(source)}
                    selected = len(load_weighted_sft_pool([selector]))
                    if selected != min(max_rows, len(rows)):
                        raise ValueError("the normal trainer did not enforce the registered sampling cap")
                refs, loaded, largest = set(), 0, 0
                privileged_turns = privileged_largest = 0
                for row in rows:
                    identity = (name, row["id"])
                    if identity in ids:
                        raise ValueError(
                            f"{row['id']} also supplied by {ids[identity]}"
                        )
                    ids[identity] = key
                    refs.update(lineages(row))
                    if args.runs.resolve() != ROOT / "runs":
                        row = restored_dependency_paths(row, args.runs)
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
                        delta = (row.get("verifier") or {}).get("kind") == "neural_filesystem_delta"
                        if delta or source["pool"] == "single_turn_sources" or (
                            source.get("privileged_trace") and (row.get("verifier") or {}).get("kind") == "neural_package_apply"
                        ):
                            if delta:
                                answer = row["messages"][-1]
                                if answer["role"] != "assistant":
                                    raise ValueError("missing supervised filesystem delta")
                                expected = answer["content"]
                            else:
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
                        if source.get("privileged_trace"):
                            if thinking_ids is None:
                                from tinker_js.likelihood_opsd_rl import resolve_thinking_token_ids

                                thinking_ids = resolve_thinking_token_ids(renderer, tokenizer)
                            count, maximum = privileged_turn_lengths(renderer, thinking_ids, row)
                            privileged_turns += count
                            privileged_largest = max(privileged_largest, maximum)
                    loaded += 1
                entry.update(
                    rows=loaded,
                    sampled_rows=selected,
                    sha256=fingerprint,
                    upstream=sorted({r for r, _, _ in refs}),
                    maximum_rendered_tokens=largest or None,
                )
                if source.get("privileged_trace"):
                    entry.update(privileged_likelihood_turns=privileged_turns, maximum_privileged_tokens=privileged_largest)
                counts[name] += loaded
                seen_pins.update(refs)
                print(name, key, loaded, flush=True)
            except Exception as exc:
                failures.append({"source": key, "reason": str(exc)})
                print("SOURCE FAILED", key, str(exc), flush=True)
    effective_composition = composition(policy, args.runs, sources)
    return {
        "composition": effective_composition,
        "policy_sha256": policy_hash,
        "model_renderer": model,
        "sources": sources,
        "rows_per_specialist": dict(counts),
        "total_rows": sum(counts.values()),
        "sampled_rows": sum(entry.get("sampled_rows", 0) for entry in sources.values()),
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
    policy, policy_hash = read(POLICY)
    report = audit(args, policy, policy_hash)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    write(args.output, report)
    if args.pool_output and not report["failures"]:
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
                        **source_options(entry),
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
