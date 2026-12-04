"""Regrade the frozen held-out deterministic-IR executor panel before producer RL."""
from __future__ import annotations

from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path

from .downstream_package import verify_downstream

RELEASE = Path(__file__).resolve().parents[2] / "tools/operational_semantics/downstream_rl/round1"


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def wire(value):
    return json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(",", ":"), allow_nan=False)


def load_panel():
    receipt = json.loads((RELEASE / "observed.json").read_bytes())
    raw = gzip.decompress((RELEASE / "panel.private.json.gz").read_bytes())
    if digest(raw) != receipt["panel_sha256"]:
        raise ValueError("Round 1 held-out panel digest mismatch")
    return receipt["panel_sha256"], json.loads(raw)


def size_band(count):
    if count == 1:
        return "1"
    if 1 < count < 10:
        return "2-9"
    if 10 <= count < 50:
        return "10-49"
    if count >= 50:
        return "50+"
    raise ValueError("expected an initialized module")


def score(panel, panel_sha, observations, checkpoint):
    if observations.get("checkpoint") != checkpoint or observations.get("panel_sha256") != panel_sha:
        raise ValueError("Round 1 predictions belong to a different checkpoint or panel")
    cases = panel["cases"]
    answers = observations["predictions"]
    if answers.keys() - cases.keys():
        raise ValueError("prediction outside frozen Round 1 panel")
    totals, passed, answered = Counter(), Counter(), Counter()
    by_project = {}
    for key, case in cases.items():
        band = size_band(case["initialized"])
        totals[band] += 1
        project = panel["packages"][case["package"]]["repo"]
        counts = by_project.setdefault(project, {"passed": 0, "total": 0})
        counts["total"] += 1
        answer = answers.get(key, {})
        if key in answers and (answer.get("checkpoint") != checkpoint or answer.get("case_id") != key):
            raise ValueError("Round 1 observation belongs to a different case or sampler")
        if answer.get("status") != "ok":
            continue
        answered[band] += 1
        grade = verify_downstream({"verifier": {"expected_json": wire(case["native"])}}, answer.get("text", ""))
        passed[band] += grade["passed"]
        counts["passed"] += int(grade["passed"])
    bands = {b: {"total": n, "answered": answered[b], "passed": passed[b], "accuracy": passed[b] / n}
             for b, n in totals.items()}
    return {"checkpoint": checkpoint, "panel_sha256": panel_sha, "by_initialized_modules": bands,
            "by_project": by_project, "total": sum(totals.values()), "passed": sum(passed.values()),
            "mastered": {"1", "50+"} <= totals.keys() and all(10 * passed[b] >= 9 * n for b, n in totals.items())}


def require_mastery(path, checkpoint):
    if not path:
        raise ValueError("free-pseudocode producer training requires Round 1 executor predictions (round1_predictions)")
    panel_sha, panel = load_panel()
    verdict = score(panel, panel_sha, json.loads(Path(path).read_bytes()), checkpoint)
    if not verdict["mastered"]:
        raise ValueError("frozen executor has not reached 90% on the held-out deterministic IR size bands")
    return verdict
