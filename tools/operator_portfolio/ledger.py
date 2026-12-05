#!/usr/bin/env python3
"""Build a checkpoint-bound Stage 5 promotion verdict and OSS operator ledger."""

import argparse
from collections import Counter, defaultdict
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import re
from statistics import mean, median
import sys
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT / "training"))
from tinker_js.course_mix import source_options

from tinker_js.canary_gate import evaluate_gate_verdict, require_passing_canary
from hyperpolyglot.registry import PROJECT_REGISTRY, declared_repositories, panel_languages, require_family_training

POLICY = Path(__file__).with_name("portfolio.json")
TEMPLATE = ROOT / "training/configs/inkling-v17-stage4-joint-opsd-consolidate.json"
PARTITIONS = {"train", "dev", "promotion", "sealed"}
REVISION = re.compile(r"[0-9a-f]{40}")
SHA256 = re.compile(r"[0-9a-f]{64}")
ARCHIVE_REVISION = re.compile(r"sha256:[0-9a-f]{64}")
SAMPLER = re.compile(r"tinker://[^/]+/sampler_weights/[^/]+")
REDUCERS = {"mean": mean, "median": median, "min": min, "max": max}


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def read(path):
    raw = path.read_bytes()
    return json.loads(raw), sha(raw)


def write(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def read_rows(path):
    raw = path.read_bytes()
    rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
    return rows, sha(raw)


def numeric(value):
    return type(value) in (int, float) and math.isfinite(value)


def at(data, path):
    for name in path:
        data = data[name]
    return data


def repo_slug(repo):
    value = repo.strip().lower().removesuffix("/").removesuffix(".git")
    if "://" in value:
        url = urlparse(value)
        parts = url.path.strip("/").split("/")
        if url.hostname == "github.com" and len(parts) >= 2:
            return "/".join(parts[:2]).removesuffix(".git")
        return url.netloc + url.path.rstrip("/")
    return value


def pinned_revision(value):
    return isinstance(value, str) and bool(REVISION.fullmatch(value) or ARCHIVE_REVISION.fullmatch(value))


def lineages(row):
    metadata = row.get("metadata") or {}
    task = row["task"] if isinstance(row.get("task"), dict) else {}
    related = [row, metadata, task, task.get("metadata") or {}]
    for owner in (row, metadata, task):
        value = owner.get("provenance") or []
        related.extend(value if isinstance(value, list) else [value])
        if isinstance(value, dict):
            related.extend(item for item in value.values() if isinstance(item, dict))
    identities = set()
    for data in related:
        if not isinstance(data, dict):
            continue
        repo = (data.get("oss_repo") or data.get("oss_url") or data.get("repo")
                or data.get("source") or data.get("repository"))
        revision = data.get("oss_commit") or data.get("revision") or data.get("commit") or data.get("rev")
        license_id = data.get("oss_license") or data.get("license") or data.get("notice")
        pins = [(repo, revision, license_id),
                (data.get("target_oss_repo"), data.get("target_oss_commit"), data.get("target_oss_license")),
                (data.get("specializer_repo"), data.get("specializer_commit"), data.get("specializer_license"))]
        for repo, revision, license_id in pins:
            if isinstance(repo, str) and pinned_revision(revision):
                identities.add((repo_slug(repo), revision, license_id if isinstance(license_id, str) else None))
    return identities


def parent_tasks(runs, paths, qualified):
    child_tasks = {(row["id"], row["split"]): row for row in qualified}
    parents = {}
    manifests = {}
    for path in paths:
        rows, fingerprint = read_rows(runs / path)
        manifests[path] = {"sha256": fingerprint, "rows": len(rows)}
        parents.update({(row["id"], row["split"]): row for row in rows})
    matched = [task for task in child_tasks.keys() & parents.keys() if lineages(child_tasks[task]) == lineages(parents[task])]
    if len(matched) != len(child_tasks) or len(matched) != len(parents):
        raise ValueError("Compact and expanded tasks drifted in split or upstream identity")
    return {"manifests": manifests, "matched_tasks": len(matched),
            "matched_by_split": dict(Counter(split for _, split in matched))}


def require_reported_digest(spec, manifest, name, actual):
    locator = spec.get("row_sha256", {}).get(name)
    if locator and actual != at(manifest, locator):
        raise ValueError(f"{name}: training bytes differ from the producer's verified export")


def inventory(policy, runs):
    sources, cells = {}, {}
    for spec in policy["inventory"]:
        path = (ROOT if spec.get("repository_relative") else runs) / spec["path"]
        result = {key: spec[key] for key in ("operator", "evidence", "path")}
        result["path_root"] = "repository" if spec.get("repository_relative") else "runs"
        result["row_sources"] = {}
        try:
            manifest, manifest_sha = read(path)
            result.update(status="observed", manifest_sha256=manifest_sha,
                          reported={key: manifest[key] for key in spec["select"] if key in manifest})
            actual_rows = []
            for name in spec.get("rows", []):
                rows, fingerprint = read_rows(runs / name)
                require_reported_digest(spec, manifest, name, fingerprint)
                result["row_sources"][name] = {"sha256": fingerprint, "rows": len(rows),
                                                "split_counts": dict(Counter(row.get("split") or "unassigned" for row in rows))}
                actual_rows.extend(rows)
            if "parent_rows" in spec:
                result["matched_parent"] = parent_tasks(runs, spec["parent_rows"], actual_rows)
            if "records" in spec:
                records = at(manifest, spec["records"])
                records = list(records.values()) if isinstance(records, dict) else records
                for row in records:
                    if spec.get("require_status") and row.get("status") != spec["require_status"]:
                        continue
                    provenance = row.get("provenance") or {}
                    if "engine" in provenance:
                        row = {**row, "provenance": provenance["engine"]}
                    actual_rows.append(row)

            known_lineages = set()
            unpinned = 0
            for row in actual_rows:
                identities = lineages(row)
                if not identities:
                    unpinned += 1
                for repo, revision, license_id in identities:
                    known_lineages.add(repo)
                    dims = {
                        "upstream_lineage": repo, "operator": spec["operator"],
                        "source_language": spec.get("source_language") or row.get("source_language") or row.get("language") or row.get("lang"),
                        "host_runtime": spec.get("runtime") or row.get("runtime"),
                        "guest_language": row.get("guest_language"),
                        "workload": spec.get("workload") or row.get("track"),
                        "effect_boundary": spec.get("effect") or row.get("effect_boundary"),
                        "size_band": row.get("size_band"),
                        "information_regime": row.get("information_regime"),
                        "meta_task": row.get("task_mode") or row.get("track") or row.get("operator"),
                        "partition": row.get("split"),
                        "evidence": spec["evidence"],
                    }
                    key = json.dumps(dims, sort_keys=True)
                    cell = cells.setdefault(key, {**dims, "revisions": set(), "licenses": set(),
                                                   "sources": set(), "observations": 0})
                    cell["revisions"].add(revision)
                    if license_id:
                        cell["licenses"].add(license_id)
                    cell["sources"].add(spec["id"])
                    cell["observations"] += 1
            result["unique_upstream_lineages"] = sorted(known_lineages)
            result["rows_without_pinned_lineage"] = unpinned
        except (OSError, ValueError, KeyError, TypeError) as error:
            result.update(status="unscored", reason=str(error))
        sources[spec["id"]] = result

    complete = [{**cell, **{key: sorted(cell[key]) for key in ("revisions", "licenses", "sources")}}
                for _, cell in sorted(cells.items())]
    partitions = defaultdict(set)
    for cell in complete:
        if cell["partition"]:
            partitions[cell["upstream_lineage"]].add(cell["partition"])
    return {
        "sources": sources, "coverage_cells": complete,
        "distinct_lineages_by_evidence": {
            kind: len({cell["upstream_lineage"] for cell in complete if cell["evidence"] == kind})
            for kind in sorted({cell["evidence"] for cell in complete})
        },
        "cross_partition_lineages": {repo: sorted(splits) for repo, splits in partitions.items() if len(splits) > 1},
    }


def check(value, comparator, threshold):
    if not numeric(value):
        return {"status": "unscored", "actual": None, "op": comparator, "threshold": threshold}
    passed = value >= threshold if comparator == ">=" else value <= threshold
    return {"status": "pass" if passed else "fail", "actual": value, "op": comparator, "threshold": threshold}


def core_gate(path, policy):
    try:
        report, fingerprint = read(path)
    except (OSError, ValueError) as error:
        return {}, {"status": "unscored", "reason": str(error), "path": str(path),
                    "stage5_core_passed": False, "checks": {}}
    metrics = report.get("metrics") or {}
    passed, legacy_checks = evaluate_gate_verdict(metrics, phase="rl")
    outcomes = {value["check"]: {**check(value["actual"], value["op"], value["threshold"]),
                                 "diagnostic": value["diagnostic"]} for value in legacy_checks}
    outcomes["pillar2_base_retention_acc"] = check(
        outcomes["pillar2_base_retention_acc"]["actual"], ">=", policy["core"]["base_retention_min_acc"],
    )
    outcomes["pillar4_wave31_frontier_acc"] = check(
        outcomes["pillar4_wave31_frontier_acc"]["actual"], ">=", policy["core"]["wave31_min_acc"],
    )
    outcomes["pillar5_tinker_num_beat_zero"] = check(
        outcomes["pillar5_tinker_num_beat_zero"]["actual"], ">=", policy["core"]["num_min_subtracks_beat_zero"],
    )
    try:
        require_passing_canary(path, model=report["model"], initial_checkpoint=None)
        if report["phase"] != "rl" or not passed:
            raise ValueError("Expected complete RL canary evidence")
        status = "pass"
    except (ValueError, KeyError):
        status = "unscored" if any(item["status"] == "unscored" and not item.get("diagnostic")
                                  for item in outcomes.values()) else "fail"
    num_path = path.parent / "pillar5_tinker_num" / "summary.json"
    try:
        numerical, num_sha = read(num_path)
        if (
            numerical.get("checkpoint") != report.get("checkpoint") or numerical.get("model") != report.get("model")
            or numerical.get("subtracks_beating_zero") != metrics.get("num_subtracks_beat_zero")
        ):
            raise ValueError("Numerical summary is not tied to the same checkpoint and observations")
        tasks = numerical.get("evaluated_ok") if numerical.get("total_tasks") == 92 else None
        outcomes["pillar5_tinker_num_92_tasks"] = {**check(tasks, ">=", 92), "evidence_sha256": num_sha}
        if tasks != 92:
            outcomes["pillar5_tinker_num_92_tasks"]["status"] = "fail" if numeric(tasks) else "unscored"
    except (ValueError, OSError):
        outcomes["pillar5_tinker_num_92_tasks"] = {"status": "unscored", "actual": None, "threshold": 92}
    return report, {
        "status": status, "path": str(path), "sha256": fingerprint, "checks": outcomes,
        "stage5_core_passed": status == "pass" and all(
            item["status"] == "pass" for item in outcomes.values() if not item.get("diagnostic")
        ),
    }


def index_frozen(plan, source_ledger):
    if plan.get("schema") != "lm.exe/operator-frozen-plan/1":
        raise ValueError("Unknown frozen plan schema")
    frozen = datetime.fromisoformat(plan["frozen_at"])
    if not frozen.tzinfo:
        raise ValueError("Frozen plan timestamp must have a timezone")
    lineages = plan["lineages"]
    partitions, revisions, families = defaultdict(set), defaultdict(set), defaultdict(set)
    for key, entry in lineages.items():
        repo = repo_slug(entry["repo"])
        if (not repo or entry["partition"] not in PARTITIONS or not pinned_revision(entry["revision"])
                or not entry.get("lineage_group")):
            raise ValueError(f"Unpinned frozen lineage {key}")
        partitions[repo].add(entry["partition"])
        revisions[entry["revision"]].add(entry["partition"])
        families[entry["lineage_group"]].add(entry["partition"])
    for cell in source_ledger["coverage_cells"]:
        if cell["partition"] in ("train", "dev"):
            partitions[cell["upstream_lineage"]].add(cell["partition"])
            for revision in cell["revisions"]:
                revisions[revision].add(cell["partition"])
    errors = sorted(identity for groups in (partitions, revisions, families) for identity, splits in groups.items()
                    if splits & {"promotion", "sealed"} and len(splits) > 1)
    if errors:
        raise ValueError(f"Frozen evaluation lineage overlap: {errors}")
    hyper_names = ("p8_hyperpolyglot_dev", "p8_hyperpolyglot_promotion", "p8_hyperpolyglot_sealed")
    if any(name in plan["panels"] for name in hyper_names):
        language_sets = []
        for name, partition in zip(hyper_names, ("dev", "promotion", "sealed"), strict=True):
            cases = plan["panels"][name]["cases"]
            declared = [lineages[case["lineage"]] for case in cases.values()]
            if not declared or any(item["partition"] != partition or not item.get("guest_language") for item in declared):
                raise ValueError("HyperPolyglot-50 requires a named language in every frozen partition")
            language_sets.append(panel_languages(lineages, cases, partition))
        if sum(map(len, language_sets)) != 50 or len(set.union(*language_sets)) != 50:
            raise ValueError("HyperPolyglot-50 requires 50 distinct languages across disjoint panels")
    return lineages, frozen


def panel_results(name, frozen, specification, report, checkpoint, model, lineages, frozen_at, plan_hash, report_root):
    cases = frozen["cases"]
    rules = frozen["checks"]
    partition = specification["partition"]
    if frozen["partition"] != partition or any(metric not in rules for metric in specification["metrics"]):
        raise ValueError("Missing or incompatible frozen panel and thresholds")
    if "dataset" in specification and frozen.get("dataset") != specification["dataset"]:
        raise ValueError("Frozen panel dataset does not match the Stage 5 policy")
    if not isinstance(cases, dict) or len(cases) < specification.get("minimum_cases", 1):
        raise ValueError("Frozen case manifest is incomplete")
    if name == "p1_full" and len(cases) != specification["minimum_cases"]:
        raise ValueError("Full polyglot panel must use the exact 50-task manifest")
    for item in cases.values():
        if lineages[item["lineage"]]["partition"] != partition:
            raise ValueError("Panel case is assigned to another partition")
    if specification.get("bands") and {case.get("band") for case in cases.values()} != set(specification["bands"]):
        raise ValueError("Missing coverage of frozen repository size bands")
    if specification.get("family_held_out"):
        seen = defaultdict(set)
        for lineage in lineages.values():
            if lineage.get("language_family"):
                seen[lineage["language_family"]].add(lineage["partition"])
        for case in cases.values():
            family = lineages[case["lineage"]].get("language_family")
            if not family or seen[family] != {partition}:
                raise ValueError("Language-family holdout is missing or overlaps another partition")
    if (report.get("checkpoint"), report.get("model"), report.get("panel"), report.get("partition"),
        report.get("plan_sha256"), report.get("evidence")) != (
        checkpoint, model, name, partition, plan_hash, "native_model",
    ):
        raise ValueError("Panel report does not match checkpoint, frozen plan, partition or native evidence")
    if datetime.fromisoformat(report["evaluated_at"]) < frozen_at:
        raise ValueError("Panel was evaluated before its cases and thresholds were frozen")
    measured = report["cases"]
    if not isinstance(measured, dict) or measured.keys() != cases.keys():
        raise ValueError("Panel report omits or adds frozen cases")
    for case_id, report_case in measured.items():
        frozen_case = cases[case_id]
        if (report_case.get("lineage") != frozen_case["lineage"] or report_case.get("status") != "graded"
                or any(not SHA256.fullmatch(frozen_case.get(key, "")) or report_case.get(key) != frozen_case[key]
                       for key in ("input_sha256", "verifier_sha256"))):
            raise ValueError("Missing lineage-bound native validation receipt")
        root = report_root.resolve()
        receipt_path = (root / report_case["native_receipt"]).resolve()
        if not receipt_path.is_relative_to(root):
            raise ValueError("Native validation receipt is outside the report directory")
        receipt, digest = read(receipt_path)
        if digest != report_case["native_receipt_sha256"] or any(
            json.dumps(receipt.get(key), sort_keys=True) != json.dumps(value, sort_keys=True)
            for key, value in {
                "status": "graded", "evidence": "native_execution", "case": case_id, "checkpoint": checkpoint,
                "input_sha256": frozen_case["input_sha256"], "verifier_sha256": frozen_case["verifier_sha256"],
                "metrics": report_case["metrics"],
            }.items()
        ):
            raise ValueError(f"Native validation receipt did not reproduce report metadata for {case_id}")
    results = {}
    for metric, rule in rules.items():
        reducer, comparator, threshold = rule["reduce"], rule["op"], rule["threshold"]
        if reducer not in REDUCERS or comparator not in (">=", "<=") or not numeric(threshold):
            raise ValueError(f"Invalid frozen threshold for {metric}")
        if "pillar" in specification and metric in specification["metrics"] and comparator != ">=":
            raise ValueError(f"Expected a lower acceptance floor for {metric}")
        values = [case["metrics"].get(metric) for case in measured.values()]
        if any(not numeric(value) for value in values):
            raise ValueError(f"Incomplete numeric observations for {metric}")
        if metric.endswith(("_rate", "_accuracy")) or metric in ("accuracy", "execution_fidelity"):
            if not 0 <= threshold <= 1 or any(not 0 <= value <= 1 for value in values):
                raise ValueError(f"Rate outside [0,1] for {metric}")
        results[metric] = check(REDUCERS[reducer](values), comparator, threshold)
    return {
        "status": "pass" if all(item["status"] == "pass" for item in results.values()) else "fail",
        "partition": partition, "cases": len(cases), "checks": results,
    }


def promotion(policy, core, checkpoint, model, ledger, args):
    panels = {}
    errors = []
    plan = plan_hash = frozen = lineages = None
    if args.frozen_plan:
        try:
            plan, plan_hash = read(args.frozen_plan)
            lineages, frozen = index_frozen(plan, ledger)
        except (OSError, ValueError, KeyError, TypeError) as error:
            errors.append(str(error))
            plan = None
    for name, spec in policy["panels"].items():
        result = {"pillar": spec["pillar"], "partition": spec["partition"]}
        try:
            if plan is None or name not in plan["panels"]:
                raise ValueError("No frozen panel and threshold assignment")
            if not args.panel_results:
                raise ValueError("No checkpoint-matched native panel report")
            path = args.panel_results / f"{name}.json"
            report, report_hash = read(path)
            result.update(panel_results(name, plan["panels"][name], spec, report, checkpoint, model,
                                       lineages, frozen, plan_hash, path.parent))
            result.update(path=str(path), sha256=report_hash)
        except (OSError, ValueError, KeyError, TypeError) as error:
            result.update(status="unscored", reason=str(error))
        panels[name] = result

    readiness = {}
    for phase in ("promotion", "sealed"):
        enabled = [panel for panel in panels.values() if phase == "sealed" or panel["partition"] == "promotion"]
        readiness[phase] = bool(
            core["stage5_core_passed"] and isinstance(checkpoint, str) and SAMPLER.fullmatch(checkpoint)
            and all(panel["status"] == "pass" for panel in enabled)
        )
    return {"checkpoint": checkpoint, "model": model, "frozen_plan_sha256": plan_hash,
            "plan_errors": errors, "panels": panels, "ready": readiness}


def qualified_teacher(name, directory, stage4, plan, plan_sha, lineages, frozen_at):
    a, a_sha = read(directory / "phase-a.json")
    b, b_sha = read(directory / "phase-b.json")
    for phase, initial, low, high in ((a, stage4["training"], 12, 20), (b, a["training_checkpoint"], 20, 30)):
        sampler = phase.get("sampler_checkpoint")
        if (
            not isinstance(sampler, str) or not SAMPLER.fullmatch(sampler)
            or sampler.replace("/sampler_weights/", "/weights/") != phase.get("training_checkpoint")
            or phase.get("model") != stage4["model"] or phase.get("initial_checkpoint") != initial
            or type(phase.get("rl_steps")) is not int or not low <= phase["rl_steps"] <= high
        ):
            raise ValueError(f"{name} has no qualifying isolated Phase A/Phase B lineage")
    conf_a, config_a_sha = read(directory / "phase-a-config.json")
    conf_b, config_b_sha = read(directory / "phase-b-config.json")
    if not conf_a.get("failure_opsd_enabled") or conf_a.get("opsd_coef", 0) <= 0 or any(
        conf_b.get(key) != value for key, value in {
            "opsd_coef": 0.0, "likelihood_rl_tasks_per_step": 0, "group_size": 6,
            "temperature": 0.90, "concise_bonus": 0.02,
        }.items()
    ):
        raise ValueError(f"{name} Phase A/B configuration differs from the specialist curriculum")
    if a["sampler_checkpoint"] in (stage4["sampler"], b["sampler_checkpoint"]) or b["sampler_checkpoint"] == stage4["sampler"]:
        raise ValueError("Specialist phases must produce distinct checkpoints")

    panel_name = f"specialist_{name}"
    panel = plan["panels"][panel_name]
    metric, gain = panel["comparison_metric"], panel["minimum_gain"]
    if not numeric(gain) or gain <= 0:
        raise ValueError("Missing or invalid frozen specialist gain threshold")
    compared = {}
    hashes = {}
    for role, checkpoint in (("base", None), ("stage4", stage4["sampler"]), ("specialist", b["sampler_checkpoint"])):
        report, hashes[role] = read(directory / f"{role}.json")
        checked = panel_results(panel_name, panel, {"partition": "promotion", "metrics": [metric]},
                                report, checkpoint, stage4["model"], lineages, frozen_at, plan_sha, directory)
        if role == "specialist" and checked["status"] != "pass":
            raise ValueError(f"{name} specialist failed its frozen performance threshold")
        compared[role] = checked["checks"][metric]["actual"]
    direction = 1 if panel["checks"][metric]["op"] == ">=" else -1
    if any((compared["specialist"] - compared[baseline]) * direction < gain for baseline in ("base", "stage4")):
        raise ValueError(f"{name} has insufficient matched gains over Base and Stage 4")
    return {"teacher_checkpoint": b["sampler_checkpoint"], "specialist_qualification": "pass",
            "matched_scores": compared, "frozen_minimum_gain": gain, "report_sha256": hashes,
            "phase_summary_sha256": [a_sha, b_sha], "phase_config_sha256": [config_a_sha, config_b_sha]}


QUARANTINED_LANGUAGES = frozenset({"uxntal", "uiua", "icon", "rexx", "snobol4"})
TEMPORAL_HOLDOUT = json.loads((Path(__file__).parent / "temporal/pins.json").read_bytes())["repository"]


PROJECT_POLICY = json.loads(PROJECT_REGISTRY.read_bytes())
SHARED_VOCABULARY_HOLDOUT = PROJECT_POLICY["shared_vocabulary"]
PROJECT_HOLDOUTS = {
    TEMPORAL_HOLDOUT: "release-change evaluation",
    **{slug: "whole-package development panel" for slug in PROJECT_POLICY["whole_package_development"]},
    **{slug: "paired execution development panel" for slug in PROJECT_POLICY["execution_pair_development"]},
    **{slug: "writing transfer development panel" for slug in PROJECT_POLICY["writing_development"]},
    **{slug: "shared-vocabulary project holdout"
       for group in ("roots", "dependencies") for slug in SHARED_VOCABULARY_HOLDOUT[group]},
}


def require_training_lineages(pins, row=None):
    repos = declared_repositories(row, pins, repo_slug)
    for repo in sorted(repos):
        if repo in PROJECT_HOLDOUTS:
            raise ValueError(f"{repo} is reserved for the {PROJECT_HOLDOUTS[repo]}")
    if row is not None:
        require_family_training(row, repos)


def require_train_language(row):
    task = row.get("task")
    objects = [row, row.get("metadata"), task]
    if isinstance(task, dict):
        objects.append(task.get("metadata"))
    for obj in objects:
        if not isinstance(obj, dict):
            continue
        for field in ("language", "lang", "guest", "guest_language", "source_language", "target_language"):
            name = obj.get(field)
            if isinstance(name, str) and name.strip().casefold() in QUARANTINED_LANGUAGES:
                raise ValueError(f"{row['id']}: AlienLangBench language is reserved")


def admitted_pool(spec, manifest_root, frozen_lineages, *, verified):
    path = (manifest_root / spec["path"]).resolve()
    rows, evidence_hash = read_rows(path)
    if evidence_hash != spec["sha256"] or not rows:
        raise ValueError(f"Corpus manifest digest mismatch or missing rows for {path}")
    restricted = {repo_slug(item["repo"]) for item in frozen_lineages.values() if item["partition"] != "train"}
    restricted_revisions = {item["revision"] for item in frozen_lineages.values() if item["partition"] != "train"}
    for row in rows:
        require_train_language(row)
        pins = lineages(row)
        require_training_lineages(pins, row)
        if (row.get("split") != "train" or (verified and row.get("passed") is not True)
                or not pins or any(repo in restricted or revision in restricted_revisions or not license_id
                                   for repo, revision, license_id in pins)):
            raise ValueError(f"Unverified or overlapping training lineage in {path}")
    return {"path": str(path), "sha256": evidence_hash, "rows": len(rows)}


def verified_consolidation(policy, operators, stage4, ledger, args, template):
    plan, plan_sha = read(args.frozen_plan)
    frozen_lineages, frozen_at = index_frozen(plan, ledger)
    manifest, manifest_sha = read(args.curriculum_inputs)
    if manifest.get("schema") != "lm.exe/operator-consolidation-inputs/1" or manifest["plan_sha256"] != plan_sha:
        raise ValueError("Consolidation input proof does not match the frozen panel plan")
    for name in operators:
        teachers = qualified_teacher(name, args.specialist_results / name, stage4, plan,
                                     plan_sha, frozen_lineages, frozen_at)
        operators[name].update(teachers)
    checkpoints = {name: operator["teacher_checkpoint"] for name, operator in operators.items()}
    if len(set(checkpoints.values())) != len(operators):
        raise ValueError("Specialists must use distinct sampler checkpoints")

    declared = manifest["pools"]
    expected = {"bridge", "visual", "base_agentic", *policy["specialists"]}
    if set(declared) != expected or declared["base_agentic"].get("teacher") != "base":
        raise ValueError("Missing bridge, visual, Base-agentic or specialist optimal-trajectory replay")
    pools = {name: admitted_pool(spec, args.curriculum_inputs.parent, frozen_lineages,
                                 verified=name not in {"bridge", "visual"}) for name, spec in declared.items()}
    for name in policy["specialists"]:
        if declared[name].get("teacher") != checkpoints[name] or declared[name].get("selection") != "filter-best-optimality-distill":
            raise ValueError(f"{name} replay is not a declared best-of-run export from its qualified checkpoint")
    config = {
        **template, "model": stage4["model"], "initial_checkpoint": stage4["training"],
        "canary_gate": stage4["gate"], "reference_checkpoint": stage4["sampler"],
        "output_dir": str(args.output.resolve() / "stage5-run"), "rl_steps": args.consolidation_steps,
        "require_specialist_teachers": True,
        "specialist_teacher_checkpoints": {spec["selector"]: checkpoints[name]
                                           for name, spec in policy["specialists"].items()},
        "bridge_sources": [{"path": pools["bridge"]["path"], "name": "stage5_bridge"}],
        "visual_loop_sources": [{"path": pools["visual"]["path"], "name": "stage5_visual"}],
        "likelihood_rl_sources": [], "single_turn_sources": [],
        "replay_sources": [{"path": pool["path"], "name": f"stage5_{name}"}
                           for name, pool in pools.items() if name not in ("bridge", "visual")],
    }
    for name, spec in policy["specialists"].items():
        selected = [{"path": spec["source"], "inventory": spec["inventory"]}, *spec.get("auxiliary_sources", [])]
        for selection in selected:
            inventory_source = ledger["sources"][selection["inventory"]]
            if inventory_source["status"] != "observed":
                raise ValueError(f"{name} has no audited task source for {selection['path']}")
            provenance = inventory_source["row_sources"][selection["path"]]
            source = admitted_pool({"path": selection["path"], "sha256": provenance["sha256"]},
                                   args.runs, frozen_lineages, verified=False)
            pool = selection.get("pool",spec["pool"])
            if pool not in {"visual_loop_sources","likelihood_rl_sources","single_turn_sources"}:
                raise ValueError(f"{name} has an unknown operator training pool")
            config[pool].append({"path": source["path"], "name": spec["selector"].split(":", 1)[1],
                                 "required": True, "sha256": source["sha256"],
                                 **source_options(selection)})
    return config, pools, manifest_sha


def curriculum(policy, ledger, args):
    operators = {}
    stage4 = None
    blocked = []
    if args.stage4_gate:
        try:
            candidate, _ = read(args.stage4_gate)
            trainer, sampler = require_passing_canary(args.stage4_gate, model=candidate["model"], initial_checkpoint=None)
            stage4 = {"model": candidate["model"], "training": trainer, "sampler": sampler,
                      "gate": str(args.stage4_gate.resolve())}
        except (OSError, ValueError, KeyError) as error:
            blocked.append(str(error))
    for name, spec in policy["specialists"].items():
        inventory_source = ledger["sources"][spec["inventory"]]
        source_evidence = inventory_source["row_sources"].get(spec["source"], {})
        valid = source_evidence.get("split_counts", {}).keys() == {"train"}
        pilot = args.runs / spec["pilot"]
        status = "unscored"
        if (pilot / "comparison.json").exists() or (pilot / "summary.json").exists():
            status = "local_result_available"
        elif (pilot / "pilot.log").exists() or (pilot / "train.log").exists():
            log = next(path for path in (pilot / "pilot.log", pilot / "train.log") if path.exists())
            status = "provider_rate_limited" if "concurrent training clients rate limit hit" in log.read_text()[-12000:] else "running_or_incomplete"
        operators[name] = {
            "typed_teacher_selector": spec["selector"], "pilot_status": status,
            "reference_source": str(args.runs / spec["source"]), "source_evidence": source_evidence,
            "verified_train_split_available": inventory_source["status"] == "observed" and valid,
            "teacher_checkpoint": None, "specialist_qualification": "unscored",
            "auxiliary_reference_sources": spec.get("auxiliary_sources", []),
        }
    # The current corpus contains specialist pilots, native references and
    # development comparisons. A pilot summary alone cannot vote for a teacher.
    template, fingerprint = read(TEMPLATE)
    if template.get("require_specialist_teachers") is not True:
        raise ValueError("Consolidation template permits missing specialist teachers")
    result = {"stage4_start": stage4, "operators": operators, "ready": False,
            "template": str(TEMPLATE.relative_to(ROOT)), "template_sha256": fingerprint,
            "blocked_on": blocked,
            "required_typed_config_field": "specialist_teacher_checkpoints",
            "required_consolidation_steps": [40, 60], "trainer_config": None}
    if not stage4:
        blocked.append("explicit verified Stage 4 starting gate")
    if not args.frozen_plan:
        blocked.append("frozen held-out specialist plan and thresholds")
    if not args.specialist_results:
        blocked.append("qualified Phase A and B plus matched evaluation receipts for all four specialists")
    if not args.curriculum_inputs:
        blocked.append("pinned best-of-run, Base-agentic, Bridge and visual training pools")
    if not blocked:
        try:
            config, pools, input_sha = verified_consolidation(policy, operators, stage4, ledger, args, template)
            result.update(ready=True, trainer_config=config, admitted_pools=pools, inputs_sha256=input_sha)
        except (OSError, ValueError, KeyError, TypeError) as error:
            blocked.append(str(error))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=ROOT / "runs")
    parser.add_argument("--candidate-gate", type=Path)
    parser.add_argument("--stage4-gate", type=Path)
    parser.add_argument("--frozen-plan", type=Path)
    parser.add_argument("--panel-results", type=Path)
    parser.add_argument("--specialist-results", type=Path)
    parser.add_argument("--curriculum-inputs", type=Path)
    parser.add_argument("--consolidation-steps", type=int, choices=range(40, 61), default=50)
    parser.add_argument("--emit-config", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--require", choices=("promotion", "sealed"))
    args = parser.parse_args()
    args.runs = args.runs.resolve()
    gate_path = args.candidate_gate or args.runs / "eval-v17-tier3c-final-canary-gate" / "canary_gate.json"
    policy, policy_hash = read(POLICY)
    ledger = inventory(policy, args.runs)
    candidate, core = core_gate(gate_path, policy)
    verdict = promotion(policy, core, candidate.get("checkpoint"), candidate.get("model"), ledger, args)
    plan = curriculum(policy, ledger, args)
    args.output.mkdir(parents=True, exist_ok=True)
    write(args.output / "coverage.json", {"policy_sha256": policy_hash, **ledger})
    write(args.output / "promotion.json", {"policy_sha256": policy_hash, "core_canary": core, **verdict})
    if args.emit_config and plan["ready"]:
        config_sha = sha(json.dumps(plan["trainer_config"], sort_keys=True).encode())
        artifact = args.output / f"stage5-training-{config_sha[:12]}.json"
        write(artifact, plan["trainer_config"])
        plan["trainer_config_artifact"] = {"path": str(artifact), "sha256": sha(artifact.read_bytes())}
    write(args.output / "curriculum.json", {"policy_sha256": policy_hash, **plan})
    print(json.dumps({"promotion_ready": verdict["ready"], "consolidation_ready": plan["ready"],
                      "coverage_cells": len(ledger["coverage_cells"]),
                      "observed_sources": sum(source["status"] == "observed" for source in ledger["sources"].values())}))
    return int(bool((args.require and not verdict["ready"][args.require]) or (args.emit_config and not plan["ready"])))


if __name__ == "__main__":
    raise SystemExit(main())
