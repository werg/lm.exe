#!/usr/bin/env python3
"""Replay stored Bridge actions and verify closed-loop UI receipts, one row at a time."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "training"))
from tinker_multilang.reactive import ReactiveSession


def verify_row(row):
    if (row.get("task") or {}).get("worldMode") == "reactive":
        session = ReactiveSession(row["task"])
        try:
            grade = None
            for message in row["messages"]:
                if message["role"] == "assistant":
                    grade = session.step(message)["grade"]
            if not grade or not grade["success"]:
                raise ValueError(f"saved Bridge trajectory failed: {grade}")
        finally:
            session.close()
        return "bridge_replayed"
    meta = row["metadata"]
    if not meta.get("replay_verified") or meta.get("replay_reward") != 1:
        raise ValueError("missing successful native UI replay receipt")
    if not row.get("image_paths"):
        raise ValueError("missing UI screenshot paths")
    for screenshot in row["image_paths"]:
        if not (ROOT / screenshot).is_file():
            raise ValueError(f"missing screenshot {screenshot}")
    return "ui_receipt_checked"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    report = {"inputs": {}, "errors": []}
    for path in args.inputs:
        digest = sha256()
        counts = {"rows": 0, "bridge_replayed": 0, "ui_receipt_checked": 0}
        with path.open("rb") as rows:
            for number, line in enumerate(rows, 1):
                digest.update(line)
                counts["rows"] += 1
                try:
                    counts[verify_row(json.loads(line))] += 1
                except Exception as exc:
                    report["errors"].append(
                        {"input": str(path), "line": number, "error": str(exc)}
                    )
        report["inputs"][str(path)] = {**counts, "sha256": digest.hexdigest()}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    return bool(report["errors"])


if __name__ == "__main__":
    raise SystemExit(main())
