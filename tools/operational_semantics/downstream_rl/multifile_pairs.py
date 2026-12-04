"""Expand shared-IR teaching with verified package closures and natural contrasts."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess

from alternating import lineage, row_lineages, validate_public
from shared_vocabulary import (
    HERE, ROOT, file_sha, fixture_inputs, frozen_write, package_rows, prepare, read_rows, sha, wire,
)
from tinker_multimodal.downstream_package import verify_downstream
from tinker_multimodal.encoder_downstream import package_inputs
from tinker_multimodal.pseudo_package import execute
from tinker_multimodal.pseudo_runner import run

PARENT_PATHS = (
    "ir-npm-example-expansion/frozen-final",
    "ir-npm-example-expansion/deep-frozen-final",
    "ir-bulk-packages/consumer-expansion-v2",
)
PAIRED_PATHS = ("ir-cross-file-course", "ir-medium-dispatch-course", "ir-deep-cross-file-course")
OUT = ROOT / "runs/shared-vocabulary-multifile"
INVENTORY = "shared-vocabulary-multifile-package-roles"
GLOB_TEST_SHA = "52da47c6c5627a162adb23654ff6ace8cdb0fa7aba977c6f0d5763396883e639"
GLOB_PATTERNS = ("abc/(a|b).js", "abc/[1-3].js")


def encoded(sources):
    return {path: run("compile", source=code, compactData=True) for path, code in sources.items()}


def digest_json(value):
    """Match the compact receipt identity used by the sibling Apply exporter."""
    data = json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(data.encode()).hexdigest()


def verified_pair(out, parent, sources, projection, entry, case, ir):
    marker = sha([parent, ir, file_sha(Path(__file__)), file_sha(HERE / "shared_vocabulary.py"),
                  file_sha(ROOT / "tools/lm_pseudo/core.mjs"), file_sha(ROOT / "tools/lm_pseudo/worker.mjs"),
                  file_sha(ROOT / "training/tinker_multimodal/pseudo_package.py")])
    path = out / "checkpoints" / f"{marker}.json"
    if path.is_file():
        cached = json.loads(path.read_bytes())
        if sha(cached["rows"]) != cached["rows_sha256"]:
            raise ValueError(f"{parent['id']}: pairing checkpoint digest mismatch")
        return cached["rows"]
    rows = prepare((parent, sources, projection, entry, case), qualify_hidden=True, compiled=ir)
    path.parent.mkdir(exist_ok=True)
    frozen_write(path, (wire({"rows": rows, "rows_sha256": sha(rows)}) + "\n").encode())
    return rows


def notices(parent, out):
    copies = []
    for name, pin in parent["provenance"].items():
        raw = parent["verifier"]["workspace_files"][f"{name}/LICENSE"].encode()
        digest = pin["notice_sha256"]
        path = out / "notices" / digest
        path.parent.mkdir(exist_ok=True)
        frozen_write(path, raw)
        if file_sha(path) != digest:
            raise ValueError(f"{name}: original notice hash differs")
        copies.append({"repo": pin["repository"], "revision": pin["revision"], "license": pin["license"],
                       "path": pin["license_path"], "sha256": digest,
                       "runs_copy": path.relative_to(ROOT / "runs").as_posix()})
    return copies


def contrast(parent, sources, entry, compiled, reserved):
    """Use the unmodified general glob and extglob-only packages on the same assertions."""
    test = ROOT / "runs/ir-bulk-packages/debian/sources/is-glob/test.js"
    if file_sha(test) != GLOB_TEST_SHA:
        raise ValueError("pinned primary glob assertions changed")
    text = test.read_text()
    ext_path = "is-extglob/index.js"
    dependency = parent["provenance"]["is-extglob"]
    ext_parent = {**parent, "id": "multifile-contrast/is-extglob",
                  "oss_repo": dependency["repository"], "oss_commit": dependency["revision"],
                  "oss_license": dependency["license"]}
    ext = {ext_path: sources[ext_path]}
    ext_compiled = {ext_path: compiled[ext_path]}
    pairs, rows = [], []
    for index, pattern in enumerate(GLOB_PATTERNS, 1):
        if f"assert(isGlob('{pattern}'));" not in text:
            raise ValueError("missing authored native assertion")
        fixture = {"id": f"glob-api-{index}", "calls": [{"method": None, "args": [pattern]}]}
        if sha(package_inputs(fixture)["calls"]) in reserved:
            raise ValueError("contrast reuses a reserved parent case")
        outcomes = []
        for row, files, main, ir, expected in (
            (parent, sources, entry, compiled, True), (ext_parent, ext, ext_path, ext_compiled, False),
        ):
            native, _ = execute("native", files, main, fixture)
            if native["calls"] != [{"return": expected}]:
                raise ValueError("the two unmodified upstream APIs no longer contrast")
            record = prepare((row, files, files, main, {"fixture": fixture, "observable": native}),
                             compiled=ir)[1]
            record["contrast_group"] = fixture["id"]
            record["upstream_fixture"] = {"path": "test.js", "fixture_sha256": GLOB_TEST_SHA,
                                          "repository": parent["oss_repo"], "revision": parent["oss_commit"]}
            outcomes.append(record)
        for row, opposite in (outcomes, outcomes[::-1]):
            answer = opposite["messages"][-1]["content"]
            if verify_downstream(row, answer)["passed"]:
                raise ValueError("the other real artifact's result passed the strict Apply verifier")
        rows.extend(outcomes)
        pairs.append({"input_sha256": sha(fixture_inputs(fixture)), "outcomes": {
            row["oss_repo"]: row["native_output_sha256"] for row in outcomes},
            "opposite_outcomes_rejected": True})
    return rows, pairs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    out = args.out.resolve()
    base = out.relative_to(ROOT / "runs").as_posix()
    out.mkdir(parents=True, exist_ok=True)
    before = ROOT / "runs/shared-vocabulary-control/encoder.jsonl"
    held = ROOT / "runs/shared-vocabulary-holdout/cases.private.jsonl"
    prior = json.loads((HERE / "shared-vocabulary-control-observed.json").read_bytes())
    if file_sha(before) != prior["exports"]["encoder"] or file_sha(held) != prior["held_manifest_sha256"]:
        raise ValueError("baseline encoder or held manifest differs from its frozen digest")
    previous = read_rows(before)
    for folder in PAIRED_PATHS:
        directory = ROOT / "runs" / folder
        encoder = directory / "encoder.jsonl"
        report = json.loads((directory / "report.json").read_bytes())
        if file_sha(encoder) != report["exports"]["encoder"]:
            raise ValueError(f"{folder}: existing encoder export digest changed")
        previous.extend(read_rows(encoder))
    seen_artifacts = {row["artifact_sha256"] for row in previous}
    seen_projects = {lineage(row["oss_repo"]) for row in previous}
    held_projects = set().union(*(row_lineages(row) for row in read_rows(held))) | {"sindresorhus/camelcase"}
    sibling = ROOT / "runs/ir-sibling-routing-final"
    previous_apply = sibling / "apply.jsonl"
    if file_sha(previous_apply) != json.loads((sibling / "report.json").read_bytes())["exports"]["apply.jsonl"]:
        raise ValueError("published sibling Apply cases differ from the frozen digest")
    sibling_inputs = {(row["parent_task_id"], row["pair_id"].rsplit("/", 1)[-1])
                      for row in read_rows(previous_apply) if row["variant"] == "published"}
    prior_glob = ROOT / "runs/universal-ir-package-expansion/train.jsonl"
    glob_cases = [case for row in read_rows(prior_glob) if lineage(row["oss_repo"]) == "micromatch/is-glob"
                  for field in ("public_cases", "private_cases") for case in row["verifier"][field]]
    packs = []
    paths = []
    for folder in PARENT_PATHS:
        directory = ROOT / "runs" / folder
        path = directory / "train.jsonl"
        if file_sha(path) != json.loads((directory / "report.json").read_bytes())["exports"]["train.jsonl"]:
            raise ValueError(f"{folder}: qualified train export digest changed")
        paths.append(path)
        packs.extend(package_rows([path]))
    outputs = {"encoder": [], "executor": [], "contrast": []}
    qualified, rejected, contrast_pairs, supporting = {}, {}, [], {}
    for parent, sources, projection, entry, case in packs:
        ident = parent["id"]
        project = lineage(parent["oss_repo"])
        glob = ident == "bulk-package/is-glob"
        if len(sources) < 2 or (project in seen_projects and not glob):
            continue
        try:
            if parent["split"] != "train" or row_lineages(parent) & held_projects:
                raise ValueError("train source or a dependency overlaps a held project")
            exposed = sha(fixture_inputs(case["fixture"]))
            if exposed in {sha(fixture_inputs(item["fixture"])) for item in parent["verifier"]["private_cases"]}:
                raise ValueError("the public scenario repeats a concealed parent fixture")
            sibling_key = digest_json(package_inputs(case["fixture"]))[:16]
            if (ident, sibling_key) in sibling_inputs:
                raise ValueError("the same original-package Apply input is already registered")
            ir = encoded(projection)
            artifact = sha(ir)
            if glob:
                reserved = {sha(package_inputs({"calls": [call]})["calls"]) for item in (
                    *glob_cases, *parent["verifier"]["public_cases"], *parent["verifier"]["private_cases"],
                ) for call in item["fixture"]["calls"]}
                alternate, evidence = contrast(parent, sources, entry, ir, reserved)
                outputs["contrast"].extend(alternate)
                contrast_pairs.extend(evidence)
                for pin in notices(parent, out):
                    supporting[pin["repo"], pin["revision"], pin["license"]] = pin
                continue
            if artifact in seen_artifacts:
                raise ValueError("IR artifact already occurs in the paired course")
            encoder, executor = verified_pair(out, parent, sources, projection, entry, case, ir)
            notice_copies = notices(parent, out)
        except (ValueError, KeyError, TypeError, RuntimeError, subprocess.SubprocessError) as error:
            rejected[ident] = str(error)[:240]
            continue
        seen_projects.add(project)
        seen_artifacts.add(artifact)
        outputs["encoder"].append(encoder)
        outputs["executor"].append(executor)
        for pin in notice_copies:
            supporting[pin["repo"], pin["revision"], pin["license"]] = pin
        qualified[ident] = {"repo": project, "modules": len(sources), "artifact_sha256": artifact,
                            "public_input_sha256": exposed,
                            "concealed_worlds_checked": len(parent["verifier"]["private_cases"])}
        print(ident, len(sources), flush=True)
    if (validate_public(outputs["encoder"], "encoder") != validate_public(outputs["executor"], "executor")
            or not contrast_pairs):
        raise ValueError(f"no complete paired course and discriminating controls: {rejected}")
    validate_public(outputs["contrast"], "executor")
    exports = {}
    for role, records in outputs.items():
        path = out / f"{role}.jsonl"
        frozen_write(path, "".join(wire(row) + "\n" for row in records).encode())
        exports[role] = file_sha(path)
    report = {"exports": exports, "rows": {role: len(rows) for role, rows in outputs.items()},
              "qualified": qualified, "rejected": rejected, "contrast_pairs": contrast_pairs,
              "held_manifest_sha256": file_sha(held), "held_project_collisions": 0,
              "new_multifile_root_projects": len(qualified),
              "distinct_paired_artifacts": len({row["artifact_sha256"] for row in outputs["encoder"]}),
              "distinct_contrast_artifacts": len({row["artifact_sha256"] for row in outputs["contrast"]}),
              "distinct_apply_public_observations": len({row["native_output_sha256"]
                                                         for role in ("executor", "contrast") for row in outputs[role]}),
              "parent_exports": {path.relative_to(ROOT / "runs").as_posix(): file_sha(path) for path in paths}}
    frozen_write(out / "report.json", (json.dumps(report, indent=2, sort_keys=True) + "\n").encode())
    row_digests = {f"{base}/{role}.jsonl": ["exports", role] for role in exports}
    registry = {
        "inventory_entry": {"id": INVENTORY, "operator": "pseudo", "evidence": "native_reference",
                            "path": f"{base}/report.json", "rows": list(row_digests), "select": list(report),
                            "row_sha256": row_digests, "supporting_notices": list(supporting.values())},
        "sources": [{"path": path, "inventory": INVENTORY, "pool": "likelihood_rl_sources", "privileged_trace": True}
                    for path in row_digests],
    }
    frozen_write(out / "registry.json", (json.dumps(registry, indent=2, sort_keys=True) + "\n").encode())
    print(report["rows"], report["new_multifile_root_projects"], rejected, flush=True)


if __name__ == "__main__":
    main()
