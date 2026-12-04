"""Publish the train-eligible projection of the native portable PLE release."""

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
HISTORICAL = ROOT / "runs/polyglot-bulk/releases/wave56-portable-ple"
DEST = ROOT / "runs/polyglot-breadth/portable-ple"
QUARANTINED = frozenset({"uxntal", "uiua", "icon", "rexx", "snobol4"})


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def main():
    report = json.loads((HISTORICAL / "release.json").read_bytes())
    original = (HISTORICAL / "train.jsonl").read_bytes()
    if digest(original) != report["sha256"]:
        raise ValueError("portable PLE bytes differ from the audited native release")
    kept, languages, omitted = [], set(), set()
    for line in original.splitlines(keepends=True):
        row = json.loads(line)
        if row["split"] != "train":
            raise ValueError("portable release contains a non-training row")
        lang = row["language"]
        if lang.casefold() in QUARANTINED:
            omitted.add(lang.casefold())
            continue
        kept.append(line)
        languages.add(lang)
    result = b"".join(kept)
    DEST.mkdir(parents=True, exist_ok=True)
    (DEST / "train.jsonl").write_bytes(result)
    (DEST / "report.json").write_text(json.dumps({
        "sha256": digest(result), "parent_sha256": report["sha256"],
        "train_rows": len(kept), "guests": sorted(languages),
        "excluded_languages": sorted(omitted), "excluded_rows": report["verified"] - len(kept),
        "qualification": "Exact-byte train subset of the independently verified bare-source release",
    }, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
