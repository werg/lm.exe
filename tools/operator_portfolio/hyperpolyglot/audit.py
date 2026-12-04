"""Audit current training attribution against the prospective HyperPolyglot-50 reservations."""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys


HERE = Path(__file__).resolve().parent
PORTFOLIO = HERE.parent
sys.path.insert(0, str(PORTFOLIO))

from data_bundle import selection
from hyperpolyglot.registry import LANGUAGE_FIELDS, PROJECT_REGISTRY, REGISTRY, attributed_metadata, catalogue
from ledger import POLICY, ROOT, lineages, read_rows, repo_slug, require_training_lineages, sha


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=ROOT / "runs")
    parser.add_argument("--witness", type=Path, default=HERE / "native-observed.json")
    parser.add_argument("--check-held-cases", type=Path)
    opt = parser.parse_args()
    policy_bytes = POLICY.read_bytes()
    selected, _ = selection(json.loads(policy_bytes))
    project_policy = json.loads(PROJECT_REGISTRY.read_bytes())
    declarations, _, _, _, _, _ = catalogue()
    registry_sha = sha(REGISTRY.read_bytes())
    native_bytes = opt.witness.read_bytes()
    native = json.loads(native_bytes)
    if native["registry_sha256"] != registry_sha:
        raise ValueError("native witness belongs to a different reservation registry")
    acquired, qualified = [], []
    for key, declaration in declarations["reservations"].items():
        if sha((HERE / "notices" / f"{key}.txt").read_bytes()) != declaration["notice_sha256"]:
            raise ValueError(f"{key}: upstream notice drifted")
        cases = native["public_qualification"][key]["qualified"]
        if not cases.keys() <= declaration["fixtures"].keys() or any(
            case["guest_sha256"] != declaration["fixtures"][path] or case["fresh_worlds"] < 2
            for path, case in cases.items()
        ):
            raise ValueError(f"{key}: unbound witness")
        acquired.append(key)
        if cases:
            qualified.append(key)
    shared = project_policy["shared_vocabulary"]
    if opt.check_held_cases:
        held, fingerprint = read_rows(opt.check_held_cases)
        roots = {repo_slug(r["oss_repo"]) for r in held}
        dependencies = {repo for r in held for repo, _, _ in lineages(r)} - roots
        if fingerprint != shared["case_manifest_sha256"] or roots != set(shared["roots"]) or dependencies != set(shared["dependencies"]):
            raise ValueError("project reservations do not reproduce the original held manifest")
    audit, collisions = {}, []
    attributed = untagged = 0
    for name in sorted(selected):
        rows, fingerprint = read_rows(opt.runs / name)
        audit[name] = {"sha256": fingerprint, "rows": len(rows)}
        for row in rows:
            pins = lineages(row)
            try:
                require_training_lineages(pins, row)
            except ValueError as exc:
                collisions.append({"source": name, "id": row["id"], "reason": str(exc)})
            if pins:
                attributed += 1
            if not any(isinstance(record.get(key), str) for record in attributed_metadata(row) for key in LANGUAGE_FIELDS):
                untagged += 1
    reserved_families = {item["family"] for item in declarations["reservations"].values()}
    report = {
        "target_languages": declarations["target_languages"],
        "selectable_languages": len(declarations["reservations"]),
        "acquired_licensed_languages": len(acquired),
        "native_verified_languages": len(qualified),
        "public_native_witness_programs": sum(
            len(native["public_qualification"][key]["qualified"]) for key in qualified
        ),
        "prospectively_reserved_families_with_no_attributed_course_overlap": len(reserved_families)
        if not collisions else None,
        "historically_unseen_families_established": 0,
        "scored_holdout_panel_cases_frozen": 0,
        "partition_reservations": dict(Counter(item["partition"] for item in declarations["reservations"].values())),
        "training_scope": {
            "selected_stage5_sources": len(audit),
            "rows_with_pinned_repository_attribution": attributed,
            "rows_without_declared_language_field": untagged,
            "rows_checked": sum(x["rows"] for x in audit.values()),
            "policy_sha256": sha(policy_bytes),
            "source_records": audit,
            "collisions": collisions,
        },
        "project_holdout": {
            "shared_vocabulary_manifest_sha256": shared["case_manifest_sha256"],
            "shared_vocabulary_roots": len(shared["roots"]),
            "shared_vocabulary_dependencies": len(shared["dependencies"]),
            "whole_package_development": project_policy["whole_package_development"],
            "execution_pair_development": project_policy["execution_pair_development"],
            "writing_development": project_policy["writing_development"],
        },
        "registry_sha256": registry_sha,
        "project_registry_sha256": sha(PROJECT_REGISTRY.read_bytes()),
        "native_receipt_sha256": sha(native_bytes),
    }
    print(json.dumps(report, indent=2, sort_keys=True))
    return int(bool(collisions))


if __name__ == "__main__":
    raise SystemExit(main())
