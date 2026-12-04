#!/usr/bin/env python3
"""Verify a frozen encoder/executor cross-play matrix entirely offline."""

import argparse
from collections import Counter
import itertools
import json
from pathlib import Path
import tempfile

from alternating import REV, ROLES, digest, file_digest, lineage, row_lineages, rows, sampler, validate_public, write
from tinker_multimodal.downstream_package import composed_reward, verify_downstream
from tinker_multimodal.encoder_downstream import executor_prompt, package_inputs
from tinker_multimodal.pseudo_package import execute

ARMS = ("previous", "current", "anchor")
WRONG = "wrong"


def read(path):
    return json.loads(path.read_bytes())


def observation_verdict(expected, answer):
    return verify_downstream({"verifier": {"expected_json": json.dumps(expected, allow_nan=False)}}, answer)


def freeze_cases(cases, public, public_lineages=()):
    seen_ids, seen_inputs = set(), set()
    public_cases = {case for case, _ in public}
    public_repos = {repo for repo, _, _, _ in public.values()} | set(public_lineages)
    observed = {}
    for case in cases:
        repo, revision, ident = lineage(case["oss_repo"]), case["oss_commit"], case["id"]
        package = case["package_id"]
        fixture = case["fixture"]
        fingerprint = digest([repo, revision, fixture.get("entry", case["entry"]), package_inputs(fixture)])
        if (case["split"] != "heldout" or not REV.fullmatch(revision) or not case["oss_license"]
                or not isinstance(package, str) or not package or ident in seen_ids or fingerprint in seen_inputs
                or row_lineages(case) & public_repos or ident in public_cases):
            raise ValueError(f"{ident}: not an independent held-out lineage and input")
        actual, _ = execute("native", case["sources"], case["entry"], fixture)
        repeated, _ = execute("native", case["sources"], case["entry"], fixture)
        if not (observation_verdict(case["native"], json.dumps(actual))["passed"]
                and observation_verdict(case["native"], json.dumps(repeated))["passed"]):
            raise ValueError(f"{ident}: supplied native observation did not reproduce")
        seen_ids.add(ident)
        seen_inputs.add(fingerprint)
        observed[ident] = {**case, "project": repo, "native_sha256": digest(actual)}
    if not observed:
        raise ValueError("Expected at least one held-out native case")
    return observed


def frozen_sampler(value):
    if value.startswith("base:") and len(value) > len("base:"):
        return value
    if value == "base":
        raise ValueError("Base sampler must name its model")
    return sampler(value)


def frozen_artifacts(bundle, cases):
    encoders, executors = bundle["encoders"], bundle["executors"]
    if set(encoders) != set(ARMS) or set(executors) != set(ARMS):
        raise ValueError("Expected previous/current/anchor identities for both roles")
    for labels in (encoders, executors):
        identities = [frozen_sampler(value) for value in labels.values()]
        if len(set(identities)) != len(ARMS):
            raise ValueError("Cross-play roles need distinct immutable previous/current/anchor identities")
    artifacts = bundle["artifacts"]
    packages = {case["package_id"] for case in cases.values()}
    if set(artifacts) != packages or set(bundle["wrong_artifacts"]) != cases.keys():
        raise ValueError("Artifact bundle does not cover exactly this native panel")
    requests, runtime = {}, {}
    public_checkpoint = {}
    for ident, case in cases.items():
        versions = artifacts[case["package_id"]]
        if set(versions) != set(ARMS):
            raise ValueError(f"{ident}: missing frozen encoder artifacts")
        capture = {**versions, WRONG: bundle["wrong_artifacts"][ident]}
        local_digests = {}
        for arm, package in capture.items():
            entry = case["entry"]
            if package["entry"] != entry or entry not in package["modules"]:
                raise ValueError(f"{ident}/{arm}: artifact entry does not match the panel contract")
            modules = package["modules"]
            local_digests[arm] = digest(package)
            machine, _ = execute("pseudo", modules, entry, case["fixture"])
            vm = observation_verdict(case["native"], json.dumps(machine))
            runtime[ident, arm] = (machine, vm)
            prompt = executor_prompt(modules, case["fixture"].get("entry", entry), case["fixture"])
            for executor in ARMS:
                requests[ident, arm, executor] = {
                    "case_id": ident, "native_sha256": case["native_sha256"],
                    "encoder": arm, "executor": executor, "executor_checkpoint": executors[executor],
                    "encoder_checkpoint": encoders[arm] if arm != WRONG else None,
                    "artifact_sha256": local_digests[arm], "prompt_sha256": digest(prompt),
                    "prompt": prompt,
                }
        if local_digests[WRONG] in {local_digests[arm] for arm in ARMS} or runtime[ident, WRONG][1]["passed"]:
            raise ValueError(f"{ident}: wrong-artifact control does not change native observations")
        public_checkpoint[ident] = local_digests
    return requests, runtime, public_checkpoint


def evaluate(cases, requests, runtime, evidence, *, min_cases=12, min_repos=3):
    receipts, cells = {}, {(encoder, executor): {} for encoder, executor in itertools.product(ARMS, repeat=2)}
    controls = {executor: {} for executor in ARMS}
    for result in evidence:
        lookup = (result["case_id"], result["encoder"], result["executor"])
        expected = requests.get(lookup)
        if expected is None or lookup in receipts:
            raise ValueError("Unexpected or duplicate cross-play receipt")
        public_keys = set(expected) - {"prompt"}
        if any(result.get(key) != expected[key] for key in public_keys):
            raise ValueError("Cross-play receipt revisions, artifact, native case or prompt do not match")
        receipts[lookup] = result
        ident, arm, executor = lookup
        case = cases[ident]
        machine, vm_grade = runtime[ident, arm]
        # An unavailable request is missing evidence, while any actual malformed
        # model response is scored as an incorrect answer.
        if result.get("status", "ok") == "unavailable":
            continue
        answer = result["prediction"]
        final = composed_reward(case["native"], machine, answer)
        if arm == WRONG:
            controls[executor][ident] = {
                "executor_guessed_native": final["executor_matches_native"],
                "executor_follows_wrong_artifact": final["executor_matches_ir"] and not final["executor_matches_native"],
            }
        else:
            cells[arm, executor][ident] = {
                "score": bool(final["score"]), "vm_matches_native": vm_grade["passed"],
                "calls": final["end_to_end"].get("matched_calls", False),
                "filesystem": final["end_to_end"].get("matched_filesystem", False),
            }

    def tally(per_case):
        return {"scored": len(per_case), **dict(Counter(name for values in per_case.values()
                                                         for name, value in values.items() if value))}
    projects = {case["project"] for case in cases.values()}
    complete = all(len(data) == len(cases) for data in (*cells.values(), *controls.values()))
    current_control = controls["current"]
    follows = sum(item["executor_follows_wrong_artifact"] for item in current_control.values())
    guesses = sum(item["executor_guessed_native"] for item in current_control.values())
    control_pass = len(current_control) == len(cases) and not guesses and 4 * follows >= 3 * len(cases)
    previous = cells["previous", "previous"]
    current = cells["current", "current"]
    paired = previous.keys() & current.keys()
    gained = {case for case in paired if current[case]["score"] and not previous[case]["score"]}
    lost = {case for case in paired if previous[case]["score"] and not current[case]["score"]}
    ready = complete and control_pass and len(cases) >= min_cases and len(projects) >= min_repos
    directional = ready and len(gained) >= 3 and not lost and len({cases[case]["project"] for case in gained}) >= 2

    def paired_switch(baseline):
        available = baseline.keys() & current.keys()
        return {
            "matched_cases": len(available),
            "gains": sum(current[case]["score"] and not baseline[case]["score"] for case in available),
            "losses": sum(baseline[case]["score"] and not current[case]["score"] for case in available),
        }

    return {
        "cases": len(cases), "independent_projects": sorted(projects),
        "matrix_complete": complete, "measurement_ready": ready,
        "advance_candidate": directional,
        "minimum_cases": min_cases, "minimum_projects": min_repos,
        "cells": {f"{encoder}/{executor}": tally(data)
                  for (encoder, executor), data in cells.items()},
        "wrong_artifact_controls": {executor: tally(data) for executor, data in controls.items()},
        "current_wrong_artifact_gate_passed": control_pass,
        "controlled_switches": {
            "current_encoder_vs_previous_with_current_executor": paired_switch(cells["previous", "current"]),
            "current_executor_vs_previous_with_current_encoder": paired_switch(cells["current", "previous"]),
            "current_pair_vs_independent_anchor_pair": paired_switch(cells["anchor", "anchor"]),
        },
        "previous_to_current_paired": {"matched_cases": len(paired), "gains": sorted(gained), "losses": sorted(lost)},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--public", type=Path, required=True)
    parser.add_argument("--panel", type=Path, required=True)
    parser.add_argument("--bundle", type=Path)
    parser.add_argument("--evidence", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--min-cases", type=int, default=12)
    parser.add_argument("--min-projects", type=int, default=3)
    args = parser.parse_args()
    if args.min_cases < 12 or args.min_projects < 3:
        parser.error("The held-lineage gate requires at least 12 cases across at least 3 repositories")
    public_paths = {role: args.public / f"{role}.jsonl" for role in ROLES}
    public_hashes = {role: file_digest(path) for role, path in public_paths.items()}
    raw_public = {role: rows(path) for role, path in public_paths.items()}
    public = {role: validate_public(raw_public[role], role) for role in ROLES}
    if public["encoder"] != public["executor"]:
        raise ValueError("Public role corpora disagree")
    public_lineages = {repo for data in raw_public.values() for row in data for repo in row_lineages(row)}
    cases = freeze_cases(read(args.panel)["cases"], public["encoder"], public_lineages)
    if args.bundle is None:
        if args.evidence:
            parser.error("--evidence requires a frozen artifact bundle")
        result = {
            "cases": len(cases), "independent_projects": sorted({case["project"] for case in cases.values()}),
            "panel_sha256": file_digest(args.panel), "native_reproduced": len(cases),
            "public_sha256": public_hashes,
            "matrix_complete": False, "measurement_ready": False, "advance_candidate": False,
            "reason": "missing_frozen_matrix_artifacts_and_predictions",
        }
        write(args.out / "panel-readiness.json", result)
        print(json.dumps(result, indent=2))
        return
    requests, runtime, artifacts = frozen_artifacts(read(args.bundle), cases)
    args.out.mkdir(parents=True, exist_ok=True)
    prompt_file = args.out / "requests.private.jsonl"
    raw = "".join(json.dumps(row, ensure_ascii=True) + "\n" for row in requests.values())
    if prompt_file.exists() and prompt_file.read_text() != raw:
        raise ValueError("Existing frozen prompts differ")
    if not prompt_file.exists():
        with tempfile.NamedTemporaryFile(mode="w", dir=args.out, delete=False) as pending:
            pending.write(raw)
        Path(pending.name).replace(prompt_file)
    result = evaluate(cases, requests, runtime, rows(args.evidence) if args.evidence else [],
                      min_cases=args.min_cases, min_repos=args.min_projects)
    filename = "crossplay-evidence.json" if args.evidence else "crossplay-readiness.json"
    write(args.out / filename, {
        **result, "public_sha256": public_hashes, "panel_sha256": file_digest(args.panel),
        "bundle_sha256": file_digest(args.bundle),
        "requests_sha256": file_digest(prompt_file), "artifact_identities": artifacts,
        "evidence_sha256": file_digest(args.evidence) if args.evidence else None,
    })
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
