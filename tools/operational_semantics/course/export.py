#!/usr/bin/env python3
"""Package already verified public traces and tasks with pinned course provenance."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parents[3]
JQ = ("jqlang/jq", "2b0e51cfb1cc8b6608c0caf4aab299944317a99f")
JQ_NOTICE = f"https://github.com/{JQ[0]}/blob/{JQ[1]}/COPYING"
MANUAL = "docs/content/manual/v1.8/manual.yml"
ESO = ("https://github.com/bangyen/esolangs", "203bf6fcd8f1bea0f73b2fba61d17aee0086aae6")
ESO_NOTICE = f"{ESO[0]}/blob/{ESO[1]}/LICENSE"
DATASETS = {
    "jq": "operational-jq/train.jsonl",
    "jq-dialects": "jq-dialects/train.jsonl",
    "esoteric": "esoteric-semantics-final/train.jsonl",
    "effectful": "repo-transform-effects/train.jsonl",
    "performance": "transform-performance/train.jsonl",
}


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def rows(path):
    return [json.loads(line) for line in path.read_bytes().splitlines() if line.strip()]


def write(path, content):
    pending = path.with_suffix(".tmp")
    pending.write_text(content)
    pending.replace(path)


def notice_pin(repo, revision, license_id, **more):
    return {"repo": repo, "revision": revision, "license": license_id, **more}


def jq_row(row, notice):
    upstream = row.get("provenance") or row["source"]
    if tuple(upstream[:3]) != (*JQ, MANUAL) or (row["oss_repo"], row["oss_commit"]) != JQ:
        raise ValueError(f"{row['id']} is outside the pinned jq manual")
    return {**row, "oss_license": "CC-BY-3.0", "provenance": {
        "manual": notice_pin(*JQ, "CC-BY-3.0", path=MANUAL, heading=upstream[3], example=int(upstream[4]),
                             license_url=JQ_NOTICE, notice_sha256=notice),
    }}


def esoteric_row(row, receipt, license_hash):
    page = urlparse(row["published_case"])
    oldid = parse_qs(page.query).get("oldid", [])
    if (page.scheme, page.netloc, page.path) != ("https", "esolangs.org", "/w/index.php") or len(oldid) != 1 or not oldid[0].isdigit():
        raise ValueError("Expected a revision-pinned Esolang Wiki fixture")
    if (row["oss_repo"], row["oss_commit"]) != ESO or not receipt["trace_sha256"] or receipt.get("error"):
        raise ValueError("Expected a successful pinned runtime receipt")
    return {**row, "oss_license": "GPL-3.0-only", "provenance": {
        "runtime": notice_pin(*ESO, "GPL-3.0-only", path=receipt["interpreter"],
                              source_sha256=receipt["interpreter_sha256"], notice_sha256=license_hash,
                              license_url=ESO_NOTICE),
        "fixture": {"repo": "https://esolangs.org/wiki", "revision": oldid[0], "license": "CC0-1.0",
                    "url": row["published_case"], "source_sha256": receipt["source_sha256"],
                    "license_url": "https://esolangs.org/wiki/Esolang:Copyrights"},
        "trace_sha256": receipt["trace_sha256"],
    }}


def effectful_row(row, audited):
    verifier = row["verifier"]
    cases = verifier["public_cases"] + verifier["private_cases"]
    if (not audited.get("passed") or audited["verified_cases"] != len(cases)
            or audited["task_id"] != row["id"]
            or any(audited[key] != row[key] for key in ("oss_repo", "oss_commit", "oss_license"))):
        raise ValueError("Effectful reference lacks matching verified fixture evidence")
    pin = notice_pin(row["oss_repo"], row["oss_commit"], row["oss_license"])
    fixtures = {name: row["source_sha256"][name] for case in cases for name in case["lineage"]}
    return {**row, "provenance": {
        "source": {**pin, "path": row["source_entry"], "source_sha256": row["source_sha256"][row["source_entry"]]},
        "fixtures": {**pin, "files_sha256": fixtures},
        "reference_artifact": audited["artifact"],
    }}


def performance_row(row):
    task_id = row["id"]
    if not row["verifier"].get("performance"):
        raise ValueError("Expected a qualified performance control")
    return {**row, "id": f"performance/{task_id}", "task_id": task_id, "native_task_id": task_id}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=ROOT / "runs")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    base = args.runs
    out = args.out or base / "operational-course"
    out.mkdir(parents=True, exist_ok=True)
    jq_notice = (base / "operational-jq/sources/jq.LICENSE").read_bytes()
    if b"Creative Commons CC BY 3.0" not in jq_notice:
        raise ValueError("Pinned jq notice does not identify the manual license")
    eso_license = (ROOT / "tools/polyglot_farm/expansion/notices/esolangs-GPL-3.0.txt").read_bytes()
    eso_hash = sha(eso_license)
    published = read(base / "esoteric-published/verification.json")
    if (published["repo"], published["revision"]) != ESO or published["upstream_license_sha256"] != eso_hash:
        raise ValueError("Pinned esoteric runtime notice differs from the native receipts")
    esoteric_receipts = read(base / "esoteric-semantics-final/native.private.json")["train"]
    esoteric = {"esoteric:" + row["id"]: row for row in esoteric_receipts if "trace_sha256" in row}
    effects = {row["task_id"]: row for row in rows(base / "repo-transform-effects-replay/train.jsonl")}
    proof_paths = {
        "jq": ["operational-jq/report.json"],
        "jq-dialects": ["jq-dialects/report.json"],
        "esoteric": ["esoteric-published/verification.json", "esoteric-semantics-final/native.private.json"],
        "effectful": ["repo-transform-effects/audit.json", "repo-transform-effects-replay/audit.json"],
        "performance": ["transform-performance/qualify-report.json", "transform-performance/replay-report.json"],
    }
    jq_report = read(base / proof_paths["jq"][0])
    dialect_report = read(base / proof_paths["jq-dialects"][0])
    timing = read(base / proof_paths["performance"][1])
    verified_ids = {
        "jq-dialects": set(dialect_report["qualified"]),
        "esoteric": set(esoteric),
        "effectful": set(effects),
        "performance": {name for name, result in timing["qualified"].items()
                        if result["result"]["passed"] and result["result"]["performance"]["status"] == "measured"},
    }
    transforms = {
        "jq": lambda row: jq_row(row, sha(jq_notice)),
        "jq-dialects": lambda row: jq_row(row, sha(jq_notice)),
        "esoteric": lambda row: esoteric_row(row, esoteric[row["id"]], eso_hash),
        "effectful": lambda row: effectful_row(row, effects[row["id"]]),
        "performance": performance_row,
    }
    manifest = {}
    seen = set()
    for name, path in DATASETS.items():
        source = base / path
        original = rows(source)
        if not original or any(row["split"] != "train" for row in original):
            raise ValueError("Course export accepts qualified train rows only")
        native_ids = {row["id"] for row in original}
        if name == "jq":
            if len(native_ids) != jq_report["native_examples"]["train"] or any(
                not row.get("native_receipt") for row in original
            ):
                raise ValueError("jq rows differ from their native run")
        elif not native_ids <= verified_ids[name]:
            raise ValueError(f"{name} contains a row without an existing native qualification")
        selected = [transforms[name](row) for row in original]
        ids = {row["id"] for row in selected}
        if len(ids) != len(selected) or seen & ids:
            raise ValueError(f"Duplicate course row IDs in {path}")
        seen.update(ids)
        target = out / f"{name}.jsonl"
        write(target, "".join(json.dumps(row, ensure_ascii=True) + "\n" for row in selected))
        manifest[name] = {"source": path, "source_sha256": sha(source.read_bytes()), "rows": len(selected),
                          "train_sha256": sha(target.read_bytes()), "licenses": dict(Counter(
                              row["oss_license"] for row in selected))}
    write(out / "manifest.json", json.dumps(manifest, indent=2) + "\n")
    report = {
        "native_verified_rows": sum(item["rows"] for item in manifest.values()),
        "native_evidence": {name: {path: sha((base / path).read_bytes()) for path in paths}
                            for name, paths in proof_paths.items()},
        "exports": manifest,
        "performance_native_ids": sorted(verified_ids["performance"]),
    }
    write(out / "report.json", json.dumps(report, indent=2) + "\n")
    print(json.dumps({name: row["rows"] for name, row in manifest.items()}))


if __name__ == "__main__":
    main()
