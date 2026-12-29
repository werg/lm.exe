"""Unit tests for `tools/build_wave30_real_oss_6fam.py`."""
from __future__ import annotations

import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(REPO_ROOT / "training"), str(REPO_ROOT / "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import build_wave30_real_oss_6fam as w30


def test_github_client_enforces_min_search_interval() -> None:
    gh = w30.PacedGitHubClient(token="dummy", search_interval_s=0.5)
    assert gh.search_interval_s >= 2.25


def test_extract_minimal_unique_edits_roundtrip() -> None:
    parent = "def f(x):\n    if x == 0:\n        return 1\n    return x + 1\n"
    fixed = "def f(x):\n    if x == 0:\n        return 0\n    return x + 1\n"
    edits = w30.extract_minimal_unique_edits(parent, fixed, "pkg/mod.py")
    assert len(edits) == 1
    ed = edits[0]
    assert ed["file"] == "pkg/mod.py"
    assert parent.count(ed["old"]) == 1
    assert parent.replace(ed["old"], ed["new"], 1) == fixed


def test_detect_permissive_license_strict(tmp_path: Path) -> None:
    d_mit = tmp_path / "mit_repo"
    d_mit.mkdir()
    (d_mit / "LICENSE").write_text("MIT License\nPermission is hereby granted, free of charge...", encoding="utf-8")
    assert w30.detect_permissive_license_strict(d_mit) == "MIT"

    d_gpl = tmp_path / "gpl_repo"
    d_gpl.mkdir()
    (d_gpl / "LICENSE").write_text("GNU GENERAL PUBLIC LICENSE Version 3", encoding="utf-8")
    assert w30.detect_permissive_license_strict(d_gpl) == "GPL"
    assert "GPL" not in w30.PERMISSIVE_LICENSES


def test_exclusion_audit_blocks_heldout_and_seen_and_alien_langs() -> None:
    ctx = w30.Wave30ExclusionAudit()
    # Held-out BugRes v2 repos must be blocked
    assert ctx.repo_forbidden_reason("frewsxcv/python-geojson") is not None
    assert ctx.repo_forbidden_reason("gruns/orderedmultidict") is not None

    # Held-out miniF2F theorem prefixes must be blocked
    assert ctx.lean_theorem_forbidden_reason("mathd_algebra_999", "theorem mathd_algebra_999 : True") is not None
    assert ctx.lean_theorem_forbidden_reason("imo_1959_p1", "theorem imo_1959_p1 : True") is not None

    # Held-out AlienLangBench languages must be blocked on wave30d rows
    for bad_lang in w30.FORBIDDEN_ALIEN_LANGUAGES:
        reason = ctx.row_forbidden_reason({
            "id": f"w30d-test-{bad_lang}",
            "task_id": f"w30d-test-{bad_lang}",
            "track": "wave30d_alien_oss_manual_single",
            "language": bad_lang,
            "messages": [{"role": "user", "content": f"unique prompt for {bad_lang}"}],
        })
        assert reason is not None and "forbidden_alien_bench_lang" in reason

    # Any task already in seen_task_ledger_23f_lineage.json must be blocked
    seen_tasks = ctx.lineage_ledger.get("tasks") or {}
    assert len(seen_tasks) > 0, "Expected non-empty seen_task_ledger_23f_lineage.json"
    sample_seen_tid = next(iter(seen_tasks.keys()))
    reason = ctx.row_forbidden_reason({
        "id": sample_seen_tid,
        "task_id": sample_seen_tid,
        "track": "wave30c_mathlib4_single",
        "messages": [{"role": "user", "content": "fresh prompt"}],
    })
    assert reason is not None and "seen_23f_lineage" in reason


def test_dry_run_cli(tmp_path: Path) -> None:
    out_dir = tmp_path / "w30-dry"
    rc = w30.main(["--part", "all", "--dry-run", "--out-dir", str(out_dir)])
    assert rc == 0
    mpath = out_dir / "manifest.json"
    assert mpath.is_file()
    manifest = json.loads(mpath.read_text(encoding="utf-8"))
    assert manifest["dry_run"] is True
    assert manifest["zero_contamination_audit"]["passed"] is True
    assert set(manifest["parts"].keys()) == {"bugres", "psb_specialize", "mathlib4", "alien"}
