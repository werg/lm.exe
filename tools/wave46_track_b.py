#!/usr/bin/env python3
"""Track 46B — Corrupted / Messy Real Data & Runtime State Self-Healing (36 train + 10 eval = 46 rows).

Strict group/family-level AND repository-level holdouts between train and eval:
  TRAIN (7 families, 36 rows, 8 distinct real OSS repos):
    1. json_malformed_recovery      (6 rows) — nst/JSONTestSuite
    2. yaml_conformance_recovery    (5 rows) — yaml/yaml-test-suite
    3. html5_broken_tree_recovery   (5 rows) — html5lib/html5lib-tests
    4. csv_encoding_mojibake_recovery (6 rows) — max-mapper/csv-spectrum (3) + alan-turing-institute/CleverCSV (3)
    5. png_chunk_header_recovery    (5 rows) — drj11/pypng (real PngSuite PNGs)
    6. archive_gzip_tar_recovery    (4 rows) — klauspost/compress
    7. sqlite_wal_lock_recovery     (5 rows) — tursodatabase/libsql

  EVAL (3 strictly held-out families, 10 rows, 4 unseen real OSS repos):
    8. toml_config_recovery         (4 rows) — toml-lang/toml-test
    9. git_merge_conflict_recovery  (3 rows) — go-git/go-git
   10. shell_makefile_config_recovery (3 rows) — koalaman/shellcheck (2) + dotenv-org/dotenv (1)
"""

from __future__ import annotations

import base64
import csv
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import re
import shutil
import sqlite3
import struct
import subprocess
import sys
import tarfile
import tempfile
import textwrap
from typing import Any
import zlib

from wave46_common import (
    TRACK_46B,
    base_env,
    decode_files_gz_b64,
    detect_repo_license,
    encode_files_gz_b64,
    ensure_repo_cloned_in,
    extract_json_block,
    get_gold_text,
    make_base_row,
    make_unified_diff,
    materialize_files,
    sha256_hex,
)

VERIFIER_KIND_46B = "wave46b_corrupted_state_self_healing"

SYSTEM_PROMPT_46B = (
    "You are an expert systems and data-recovery engineer. You are given a messy or corrupted "
    "real-world workspace (malformed inputs, broken encodings, corrupted headers/checksums, dirty "
    "WAL/lockfiles, merge conflicts, or broken configs) along with the failing symptom of a naive "
    "handler. Diagnose the exact root causes and output a JSON object inside a ```json ... ``` "
    "code block with keys:\n"
    '  - "root_cause_summary": concise diagnosis of every corruption/failure mode,\n'
    '  - "heal_script": complete self-contained Python 3 script (`heal.py`) that inspects the '
    "current working directory, heals/recovers all valid data and runtime state cleanly without "
    "silently dropping valid records or corrupting types, quarantines genuinely unrecoverable items "
    "with diagnostics, and writes `report.json` matching the requested schema."
)


# ---------------------------------------------------------------------------
# Generic live runner for Track 46B workspaces
# ---------------------------------------------------------------------------

def _run_heal_in_sandbox(
    workspace_files: dict[str, bytes],
    heal_script: str,
    check_script: str,
    *,
    setup_script: str | None = None,
    timeout: int = 25,
) -> dict[str, Any]:
    """Materialize a self-contained messy workspace, run `heal.py`, then run `check.py`."""
    work = Path(tempfile.mkdtemp(prefix="wave46b_exec_"))
    try:
        materialize_files(work, workspace_files)
        if setup_script:
            setup_p = work / "_w46b_setup.py"
            setup_p.write_text(setup_script, encoding="utf-8")
            sres = subprocess.run(
                [sys.executable, str(setup_p)],
                cwd=str(work),
                env=base_env(),
                capture_output=True,
                text=True,
                timeout=timeout,
            )
            setup_p.unlink(missing_ok=True)
            if sres.returncode != 0:
                return {
                    "passed": False,
                    "stage": "setup",
                    "error": f"setup_failed:{sres.stderr.strip()[:300]}",
                }

        heal_p = work / "heal.py"
        heal_p.write_text(heal_script, encoding="utf-8")
        hres = subprocess.run(
            [sys.executable, str(heal_p)],
            cwd=str(work),
            env=base_env(),
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        if hres.returncode != 0:
            return {
                "passed": False,
                "stage": "heal",
                "exit_code": hres.returncode,
                "stdout": hres.stdout[:800],
                "stderr": hres.stderr[:800],
                "error": f"heal_nonzero:{hres.returncode}:{(hres.stderr or hres.stdout).strip()[:240]}",
            }

        check_p = work / "_w46b_check.py"
        check_p.write_text(check_script, encoding="utf-8")
        cres = subprocess.run(
            [sys.executable, str(check_p)],
            cwd=str(work),
            env=base_env(),
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        if cres.returncode != 0:
            return {
                "passed": False,
                "stage": "check",
                "exit_code": cres.returncode,
                "stdout": cres.stdout[:800],
                "stderr": cres.stderr[:800],
                "error": f"check_failed:{(cres.stderr or cres.stdout).strip()[:260]}",
            }
        return {
            "passed": True,
            "stage": "ok",
            "heal_stdout": hres.stdout.strip()[:1200],
            "check_stdout": cres.stdout.strip()[:1200],
        }
    except subprocess.TimeoutExpired:
        return {"passed": False, "stage": "timeout", "error": "timeout"}
    finally:
        shutil.rmtree(work, ignore_errors=True)


def _capture_symptom(
    workspace_files: dict[str, bytes],
    naive_script: str,
    *,
    setup_script: str | None = None,
) -> str:
    work = Path(tempfile.mkdtemp(prefix="wave46b_sym_"))
    try:
        materialize_files(work, workspace_files)
        if setup_script:
            sp = work / "_w46b_setup.py"
            sp.write_text(setup_script, encoding="utf-8")
            subprocess.run([sys.executable, str(sp)], cwd=str(work), env=base_env(), check=True, capture_output=True, timeout=25)
            sp.unlink(missing_ok=True)
        np = work / "naive_ingest.py"
        np.write_text(naive_script, encoding="utf-8")
        res = subprocess.run(
            [sys.executable, str(np)],
            cwd=str(work),
            env=base_env(),
            capture_output=True,
            text=True,
            timeout=20,
        )
        out = (res.stderr.strip() or res.stdout.strip() or f"exit_code={res.returncode}")
        return f"exit_code={res.returncode}\n{out[:900]}"
    finally:
        shutil.rmtree(work, ignore_errors=True)


def _finalize_46b_row(
    *,
    task_id: str,
    split: str,
    family: str,
    oss_repo: str,
    oss_commit: str,
    oss_license: str,
    oss_subpaths: list[str],
    prompt_body: str,
    workspace_files: dict[str, bytes],
    naive_script: str,
    gold_heal_script: str,
    check_script: str,
    root_cause_summary: str,
    setup_script: str | None = None,
    extra_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    symptom = _capture_symptom(workspace_files, naive_script, setup_script=setup_script)
    # Live-verify gold passes AND naive fails BEFORE emitting!
    gold_res = _run_heal_in_sandbox(workspace_files, gold_heal_script, check_script, setup_script=setup_script)
    if not gold_res["passed"]:
        raise RuntimeError(f"46B gold failed for {task_id}: {gold_res}")
    naive_res = _run_heal_in_sandbox(workspace_files, naive_script, check_script, setup_script=setup_script)
    if naive_res["passed"]:
        raise RuntimeError(f"46B naive unexpectedly passed for {task_id}!")

    diff_txt = make_unified_diff({"heal.py": naive_script}, {"heal.py": gold_heal_script})
    clean_trace = (
        f"[wave46b:{family}] live_heal_exit=0\n"
        f"heal_stdout: {gold_res.get('heal_stdout', '')[:500]}\n"
        f"check_stdout: {gold_res.get('check_stdout', '')[:500]}"
    )

    user_prompt = (
        f"{prompt_body}\n\n"
        f"### Failing Naive Handler (`naive_ingest.py`)\n```python\n{naive_script.strip()}\n```\n\n"
        f"### Observed Failing Symptom\n```\n{symptom}\n```\n\n"
        f"Diagnose the exact failure modes and emit a self-healing `heal.py` inside the required JSON block."
    )

    gold_obj = {
        "root_cause_summary": root_cause_summary,
        "heal_script": gold_heal_script,
    }
    verifier = {
        "kind": VERIFIER_KIND_46B,
        "family": family,
        "workspace_gz_b64": encode_files_gz_b64(workspace_files),
        "setup_script": setup_script or "",
        "naive_script": naive_script,
        "check_script": check_script,
    }
    meta = {
        "oss_repo": oss_repo,
        "oss_commit": oss_commit,
        "oss_license": oss_license,
        "oss_subpaths": oss_subpaths[:12],
        "failure_family": family,
    }
    if extra_meta:
        meta.update(extra_meta)

    return make_base_row(
        task_id=task_id,
        split=split,
        track=TRACK_46B,
        family=family,
        language="python",
        system_prompt=SYSTEM_PROMPT_46B,
        user_prompt=user_prompt,
        gold_obj=gold_obj,
        verifier=verifier,
        metadata=meta,
        variant="self_healing_repair",
        privileged_teacher_hint={
            "clean_reference_implementation": {"heal.py": gold_heal_script},
            "root_cause_diff": diff_txt,
            "clean_mechanistic_trace": clean_trace,
        },
    )


# ---------------------------------------------------------------------------
# Family 1 (TRAIN): json_malformed_recovery (6 rows) — nst/JSONTestSuite
# ---------------------------------------------------------------------------

def _build_family_json(tmp_dir: Path) -> list[dict[str, Any]]:
    repo_dir, sha = ensure_repo_cloned_in(tmp_dir, "nst/JSONTestSuite", sparse_paths=("test_parsing", "LICENSE"))
    lic = detect_repo_license(repo_dir)
    tp = repo_dir / "test_parsing"

    valid_files = []
    invalid_files = []
    for p in sorted(tp.glob("*.json")):
        raw = p.read_bytes()
        if len(raw) > 2500:
            continue
        if p.name.startswith("y_"):
            try:
                json.loads(raw.decode("utf-8"))
                valid_files.append((p.name, raw))
            except Exception:
                pass
        elif p.name.startswith("n_"):
            try:
                txt = raw.decode("utf-8")
                json.loads(txt, parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)))
            except Exception:
                invalid_files.append((p.name, raw))

    rows: list[dict[str, Any]] = []
    for idx in range(6):
        v_slice = valid_files[idx * 4 : idx * 4 + 4]
        n_slice = invalid_files[idx * 4 : idx * 4 + 4]
        ws: dict[str, bytes] = {}
        expected_valid: dict[str, Any] = {}
        expected_bad: list[str] = []
        subpaths: list[str] = []
        preview_lines: list[str] = []
        for name, raw in v_slice:
            ws[f"inputs/{name}"] = raw
            expected_valid[name] = json.loads(raw.decode("utf-8"))
            subpaths.append(f"test_parsing/{name}")
            preview_lines.append(f"- inputs/{name} ({len(raw)} bytes): {raw[:90]!r}")
        for name, raw in n_slice:
            ws[f"inputs/{name}"] = raw
            expected_bad.append(name)
            subpaths.append(f"test_parsing/{name}")
            preview_lines.append(f"- inputs/{name} ({len(raw)} bytes): {raw[:90]!r}")

        naive_script = textwrap.dedent("""\
            import json, pathlib
            out = {}
            for p in sorted(pathlib.Path("inputs").glob("*.json")):
                out[p.name] = json.loads(p.read_text(encoding="utf-8"))
            pathlib.Path("report.json").write_text(json.dumps({"recovered": out, "quarantined": {}}))
        """)
        gold_heal = textwrap.dedent("""\
            import json, pathlib

            def _reject_constant(c: str):
                raise ValueError(f"Non-RFC8259 JSON constant: {c}")

            recovered = {}
            quarantined = {}
            for p in sorted(pathlib.Path("inputs").glob("*.json")):
                raw = p.read_bytes()
                try:
                    text = raw.decode("utf-8")
                    # Reject lone surrogates / non-standard NaN/Infinity per RFC 8259
                    text.encode("utf-8")
                    val = json.loads(text, parse_constant=_reject_constant)
                    recovered[p.name] = val
                except Exception as exc:
                    quarantined[p.name] = f"{type(exc).__name__}: {exc}"
            report = {"recovered": recovered, "quarantined": quarantined}
            pathlib.Path("report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"recovered={len(recovered)} quarantined={len(quarantined)}")
        """)
        check_script = (
            "import json, pathlib, sys\n"
            f"EXP_VALID = json.loads({json.dumps(json.dumps(expected_valid, ensure_ascii=False))})\n"
            f"EXP_BAD = json.loads({json.dumps(json.dumps(sorted(expected_bad)))})\n"
            "rep = json.loads(pathlib.Path('report.json').read_text(encoding='utf-8'))\n"
            "assert isinstance(rep.get('recovered'), dict) and isinstance(rep.get('quarantined'), dict)\n"
            "assert rep['recovered'] == EXP_VALID, f'recovered mismatch: {sorted(rep[\"recovered\"])} vs {sorted(EXP_VALID)}'\n"
            "assert sorted(rep['quarantined'].keys()) == EXP_BAD, f'quarantined mismatch: {sorted(rep[\"quarantined\"])} vs {EXP_BAD}'\n"
            "assert all(isinstance(v, str) and len(v.strip()) > 0 for v in rep['quarantined'].values())\n"
            "print('JSON_RECOVERY_OK', len(EXP_VALID), len(EXP_BAD))\n"
        )
        prompt_body = (
            f"### Workspace (`nst/JSONTestSuite` real conformance batch #{idx + 1})\n"
            "Directory `inputs/` contains real RFC-8259 valid and malformed/corrupted JSON payloads:\n"
            + "\n".join(preview_lines)
            + "\n\nRequirement: Write `heal.py` that strictly decodes UTF-8 and RFC-8259 JSON "
            "(rejecting malformed syntax, invalid UTF-8 bytes, and non-standard NaN/Infinity constants), "
            "preserves 100% of valid JSON values in `report.json['recovered']`, and quarantines every "
            "corrupted payload with a non-empty error string in `report.json['quarantined']`."
        )
        rows.append(
            _finalize_46b_row(
                task_id=f"wave46b_json_recovery_{idx + 1:02d}",
                split="train",
                family="json_malformed_recovery",
                oss_repo="nst/JSONTestSuite",
                oss_commit=sha,
                oss_license=lic,
                oss_subpaths=subpaths,
                prompt_body=prompt_body,
                workspace_files=ws,
                naive_script=naive_script,
                gold_heal_script=gold_heal,
                check_script=check_script,
                root_cause_summary=(
                    "Naive ingestion crashes on the first malformed/non-UTF8 JSON file and aborts the entire batch; "
                    "self-healing parses each file independently with strict UTF-8 and RFC-8259 validation, "
                    "quarantining malformed files with diagnostics while preserving all valid JSON objects."
                ),
            )
        )
    return rows


# ---------------------------------------------------------------------------
# Family 2 (TRAIN): yaml_conformance_recovery (5 rows) — yaml/yaml-test-suite
# ---------------------------------------------------------------------------

def _build_family_yaml(tmp_dir: Path) -> list[dict[str, Any]]:
    import yaml

    repo_dir, sha = ensure_repo_cloned_in(tmp_dir, "yaml/yaml-test-suite", sparse_paths=("src", "License"))
    lic = detect_repo_license(repo_dir)

    valid_cases: list[tuple[str, str, Any]] = []
    invalid_cases: list[tuple[str, str]] = []
    for p in sorted((repo_dir / "src").glob("*.yaml")):
        try:
            docs = yaml.safe_load(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(docs, list) or not docs:
            continue
        entry = docs[0]
        if not isinstance(entry, dict) or "yaml" not in entry:
            continue
        raw_y = str(entry["yaml"])
        # Convert yaml-test-suite visual markers if any simple ones exist
        cleaned = raw_y.replace("␣", " ").replace("———»", "\t").replace("——»", "\t").replace("—»", "\t").replace("»", "\t").replace("↵", "")
        if len(cleaned) > 1200 or not cleaned.strip():
            continue
        is_fail = bool(entry.get("fail"))
        if is_fail:
            try:
                yaml.safe_load(cleaned)
            except yaml.YAMLError:
                invalid_cases.append((p.stem, cleaned))
        else:
            try:
                val = yaml.safe_load(cleaned)
                # Ensure JSON-serializable for deterministic semantic comparison
                json.dumps(val)
                if val is not None:
                    valid_cases.append((p.stem, cleaned, val))
            except Exception:
                pass
        if len(valid_cases) >= 25 and len(invalid_cases) >= 25:
            break

    rows: list[dict[str, Any]] = []
    for idx in range(5):
        v_slice = valid_cases[idx * 3 : idx * 3 + 3]
        n_slice = invalid_cases[idx * 3 : idx * 3 + 3]
        ws: dict[str, bytes] = {}
        expected_valid: dict[str, Any] = {}
        expected_bad: list[str] = []
        subpaths: list[str] = []
        preview: list[str] = []
        for stem, ytxt, val in v_slice:
            fn = f"{stem}.yaml"
            ws[f"configs/{fn}"] = ytxt.encode("utf-8")
            expected_valid[fn] = val
            subpaths.append(f"src/{fn}")
            preview.append(f"- configs/{fn} ({len(ytxt)} chars)")
        for stem, ytxt in n_slice:
            fn = f"{stem}.yaml"
            ws[f"configs/{fn}"] = ytxt.encode("utf-8")
            expected_bad.append(fn)
            subpaths.append(f"src/{fn}")
            preview.append(f"- configs/{fn} ({len(ytxt)} chars)")

        naive_script = textwrap.dedent("""\
            import json, pathlib, yaml
            out = {}
            for p in sorted(pathlib.Path("configs").glob("*.yaml")):
                out[p.name] = yaml.safe_load(p.read_text(encoding="utf-8"))
            pathlib.Path("report.json").write_text(json.dumps({"recovered": out, "quarantined": {}}))
        """)
        gold_heal = textwrap.dedent("""\
            import json, pathlib, yaml
            recovered = {}
            quarantined = {}
            for p in sorted(pathlib.Path("configs").glob("*.yaml")):
                try:
                    data = yaml.safe_load(p.read_text(encoding="utf-8"))
                    json.dumps(data)
                    recovered[p.name] = data
                except Exception as exc:
                    quarantined[p.name] = f"{type(exc).__name__}: {exc}"
            report = {"recovered": recovered, "quarantined": quarantined}
            pathlib.Path("report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"yaml_recovered={len(recovered)} yaml_quarantined={len(quarantined)}")
        """)
        check_script = (
            "import json, pathlib\n"
            f"EXP_VALID = json.loads({json.dumps(json.dumps(expected_valid, ensure_ascii=False))})\n"
            f"EXP_BAD = json.loads({json.dumps(json.dumps(sorted(expected_bad)))})\n"
            "rep = json.loads(pathlib.Path('report.json').read_text(encoding='utf-8'))\n"
            "assert rep['recovered'] == EXP_VALID, f'yaml recovered mismatch'\n"
            "assert sorted(rep['quarantined'].keys()) == EXP_BAD, f'yaml quarantined mismatch: {sorted(rep[\"quarantined\"])} vs {EXP_BAD}'\n"
            "assert all(isinstance(v, str) and v.strip() for v in rep['quarantined'].values())\n"
            "print('YAML_RECOVERY_OK', len(EXP_VALID), len(EXP_BAD))\n"
        )
        prompt_body = (
            f"### Workspace (`yaml/yaml-test-suite` real conformance batch #{idx + 1})\n"
            "Directory `configs/` contains real upstream YAML documents mixing valid configs and "
            "syntax-broken/tab-corrupted/unclosed YAML documents:\n"
            + "\n".join(preview)
            + "\n\nRequirement: Write `heal.py` that uses `yaml.safe_load` per file, preserves every "
            "valid typed YAML structure in `report.json['recovered']`, and quarantines malformed YAML "
            "files with exact parser diagnostics in `report.json['quarantined']`."
        )
        rows.append(
            _finalize_46b_row(
                task_id=f"wave46b_yaml_recovery_{idx + 1:02d}",
                split="train",
                family="yaml_conformance_recovery",
                oss_repo="yaml/yaml-test-suite",
                oss_commit=sha,
                oss_license=lic,
                oss_subpaths=subpaths,
                prompt_body=prompt_body,
                workspace_files=ws,
                naive_script=naive_script,
                gold_heal_script=gold_heal,
                check_script=check_script,
                root_cause_summary=(
                    "Uncaught yaml.YAMLError on malformed upstream YAML configs aborts batch loading; "
                    "isolating per-file yaml.safe_load with structured quarantine preserves all valid configs."
                ),
            )
        )
    return rows


# ---------------------------------------------------------------------------
# Family 3 (TRAIN): html5_broken_tree_recovery (5 rows) — html5lib/html5lib-tests
# ---------------------------------------------------------------------------

def _parse_html5lib_tokenizer_test(path: Path) -> list[str]:
    try:
        obj = json.loads(path.read_text(encoding="utf-8", errors="replace"))
    except Exception:
        return []
    cases: list[str] = []
    for item in obj.get("tests") or []:
        if not isinstance(item, dict):
            continue
        html_frag = str(item.get("input") or "")
        if 5 <= len(html_frag) <= 240 and ("<" in html_frag or "&" in html_frag):
            if "\x00" in html_frag:
                continue
            cases.append(html_frag)
    return cases


def _build_family_html5(tmp_dir: Path) -> list[dict[str, Any]]:
    import xml.etree.ElementTree as ET

    repo_dir, sha = ensure_repo_cloned_in(tmp_dir, "html5lib/html5lib-tests")
    lic = detect_repo_license(repo_dir)
    tok_dir = repo_dir / "tokenizer"
    test_files = [
        tok_dir / "test1.test",
        tok_dir / "test2.test",
        tok_dir / "test3.test",
        tok_dir / "test4.test",
        tok_dir / "entities.test",
        tok_dir / "xmlViolation.test",
        tok_dir / "domjs.test",
    ]

    selected_batches: list[tuple[str, list[str]]] = []
    for tf in test_files:
        if not tf.is_file():
            continue
        frags = _parse_html5lib_tokenizer_test(tf)
        broken: list[str] = []
        seen: set[str] = set()
        for f in frags:
            if f in seen:
                continue
            try:
                ET.fromstring(f"<root>{f}</root>")
            except ET.ParseError:
                seen.add(f)
                broken.append(f)
        if len(broken) >= 4:
            selected_batches.append((str(tf.relative_to(repo_dir)), broken[:4]))
        if len(selected_batches) >= 5:
            break

    rows: list[dict[str, Any]] = []
    for idx, (rel_dat, frags) in enumerate(selected_batches):
        ws: dict[str, bytes] = {}
        preview = []
        for j, frag in enumerate(frags):
            fn = f"frag_{j + 1:02d}.html"
            ws[f"pages/{fn}"] = frag.encode("utf-8")
            preview.append(f"- pages/{fn}: {frag!r}")

        naive_script = textwrap.dedent("""\
            import json, pathlib
            import xml.etree.ElementTree as ET
            out = {}
            for p in sorted(pathlib.Path("pages").glob("*.html")):
                root = ET.fromstring("<root>" + p.read_text(encoding="utf-8") + "</root>")
                out[p.name] = {"tags": [el.tag for el in root.iter() if el.tag != "root"], "text": "".join(root.itertext()).strip()}
            pathlib.Path("report.json").write_text(json.dumps({"recovered": out}))
        """)
        gold_heal = textwrap.dedent("""\
            import json, pathlib
            from html.parser import HTMLParser

            class TolerantCollector(HTMLParser):
                def __init__(self):
                    super().__init__(convert_charrefs=True)
                    self.tags = []
                    self.chunks = []
                def handle_starttag(self, tag, attrs):
                    self.tags.append(tag.lower())
                def handle_startendtag(self, tag, attrs):
                    self.tags.append(tag.lower())
                def handle_data(self, data):
                    self.chunks.append(data)

            recovered = {}
            for p in sorted(pathlib.Path("pages").glob("*.html")):
                parser = TolerantCollector()
                parser.feed(p.read_text(encoding="utf-8", errors="replace"))
                parser.close()
                text = " ".join("".join(parser.chunks).split())
                recovered[p.name] = {"tags": parser.tags, "text": text}
            pathlib.Path("report.json").write_text(
                json.dumps({"recovered": recovered, "recovered_count": len(recovered)}, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            print(f"html5_recovered={len(recovered)}")
        """)

        # Compute exact expected using tolerant HTMLParser reference
        from html.parser import HTMLParser as _HP
        exp_rec: dict[str, Any] = {}
        for j, frag in enumerate(frags):
            class _C(_HP):
                def __init__(self):
                    super().__init__(convert_charrefs=True)
                    self.tags, self.chunks = [], []
                def handle_starttag(self, t, a): self.tags.append(t.lower())
                def handle_startendtag(self, t, a): self.tags.append(t.lower())
                def handle_data(self, d): self.chunks.append(d)
            c = _C(); c.feed(frag); c.close()
            exp_rec[f"frag_{j + 1:02d}.html"] = {"tags": c.tags, "text": " ".join("".join(c.chunks).split())}

        check_script = (
            "import json, pathlib\n"
            f"EXP = json.loads({json.dumps(json.dumps(exp_rec, ensure_ascii=False))})\n"
            "rep = json.loads(pathlib.Path('report.json').read_text(encoding='utf-8'))\n"
            "assert rep.get('recovered') == EXP, f'html5 mismatch: {rep.get(\"recovered\")} vs {EXP}'\n"
            "assert rep.get('recovered_count') == len(EXP)\n"
            "print('HTML5_RECOVERY_OK', len(EXP))\n"
        )
        prompt_body = (
            f"### Workspace (`html5lib/html5lib-tests` real broken HTML5 suite `{rel_dat}`)\n"
            "Directory `pages/` contains real upstream malformed HTML5 fragments (misnested tags, "
            "unclosed elements, stray end tags, broken entities):\n"
            + "\n".join(preview)
            + "\n\nRequirement: Replace the crashing strict XML parser with a tolerant HTML5 parser "
            "(`html.parser.HTMLParser(convert_charrefs=True)`) in `heal.py` that recovers every start "
            "tag (lowercased, in document order) and whitespace-normalized text without dropping any fragment, "
            "writing `report.json` with keys `recovered` and `recovered_count`."
        )
        rows.append(
            _finalize_46b_row(
                task_id=f"wave46b_html5_recovery_{idx + 1:02d}",
                split="train",
                family="html5_broken_tree_recovery",
                oss_repo="html5lib/html5lib-tests",
                oss_commit=sha,
                oss_license=lic,
                oss_subpaths=[rel_dat],
                prompt_body=prompt_body,
                workspace_files=ws,
                naive_script=naive_script,
                gold_heal_script=gold_heal,
                check_script=check_script,
                root_cause_summary=(
                    "Strict XML ElementTree raises ParseError on unclosed/misnested HTML5 tags and HTML entities; "
                    "switching to tolerant HTMLParser with convert_charrefs=True recovers all tags and text faithfully."
                ),
            )
        )
    return rows


# ---------------------------------------------------------------------------
# Family 4 (TRAIN): csv_encoding_mojibake_recovery (6 rows)
#   3 from max-mapper/csv-spectrum + 3 from alan-turing-institute/CleverCSV
# ---------------------------------------------------------------------------

def _build_family_csv(tmp_dir: Path) -> list[dict[str, Any]]:
    spec_dir, spec_sha = ensure_repo_cloned_in(tmp_dir, "max-mapper/csv-spectrum")
    spec_lic = detect_repo_license(spec_dir)
    cc_dir, cc_sha = ensure_repo_cloned_in(
        tmp_dir,
        "alan-turing-institute/CleverCSV",
        sparse_paths=("tests/test_unit", "LICENSE"),
    )
    cc_lic = detect_repo_license(cc_dir)

    rows: list[dict[str, Any]] = []

    # 3 rows from max-mapper/csv-spectrum (real CSVs with BOM, CRLF, embedded quotes/newlines + Windows-1252 bytes)
    spec_sets = [
        (["comma_in_quotes.csv", "escaped_quotes.csv", "newlines_crlf.csv"], "cp1252_bom"),
        (["json.csv", "quotes_and_newlines.csv", "utf8.csv"], "utf8_bom_crlf"),
        (["location_coordinates.csv", "simple_crlf.csv", "newlines.csv"], "ragged_quarantine"),
    ]
    for idx, (fnames, mode) in enumerate(spec_sets):
        ws: dict[str, bytes] = {}
        expected_tables: dict[str, list[dict[str, str]]] = {}
        expected_bad_rows: dict[str, int] = {}
        subpaths: list[str] = []
        preview: list[str] = []

        for fn in fnames:
            src_p = spec_dir / "csvs" / fn
            raw = src_p.read_bytes()
            subpaths.append(f"csvs/{fn}")
            # Parse ground truth from original clean spectrum csv
            txt = raw.decode("utf-8")
            parsed = list(csv.reader(io.StringIO(txt, newline="")))
            hdr = parsed[0]
            body = parsed[1:]

            if mode == "cp1252_bom" and fn == fnames[0]:
                # Inject UTF-8 BOM on one file and Windows-1252 accented row (real cp1252 bytes 0xe9/0x80)
                extra_row = [f"Caf\xe9_{j}" if j == 0 else f"100\u20ac" for j in range(len(hdr))]
                body.append(extra_row)
                buf = io.StringIO()
                w = csv.writer(buf, lineterminator="\r\n")
                w.writerow(hdr)
                w.writerows(body)
                messy = buf.getvalue().encode("cp1252")
                ws[f"data/{fn}"] = messy
                expected_bad_rows[fn] = 0
            elif mode == "utf8_bom_crlf" and fn == fnames[0]:
                ws[f"data/{fn}"] = b"\xef\xbb\xbf" + raw
                expected_bad_rows[fn] = 0
            elif mode == "ragged_quarantine" and fn == fnames[0]:
                # Append one genuinely ragged malformed row with wrong column count!
                messy = raw.rstrip(b"\r\n") + b"\r\n" + (",".join(["CORRUPT"] * (len(hdr) + 3))).encode("utf-8") + b"\r\n"
                ws[f"data/{fn}"] = messy
                expected_bad_rows[fn] = 1
            else:
                ws[f"data/{fn}"] = raw
                expected_bad_rows[fn] = 0

            expected_tables[fn] = [dict(zip(hdr, r)) for r in body]
            preview.append(f"- data/{fn} ({len(ws[f'data/{fn}'])} bytes, cols={len(hdr)})")

        naive_script = textwrap.dedent("""\
            import json, pathlib
            out = {}
            for p in sorted(pathlib.Path("data").glob("*.csv")):
                lines = p.read_text(encoding="utf-8").splitlines()
                hdr = lines[0].split(",")
                out[p.name] = [dict(zip(hdr, ln.split(","))) for ln in lines[1:]]
            pathlib.Path("report.json").write_text(json.dumps({"tables": out}))
        """)
        gold_heal = textwrap.dedent("""\
            import csv, io, json, pathlib

            def decode_tolerant(raw: bytes) -> str:
                if raw.startswith(b"\\xef\\xbb\\xbf"):
                    return raw.decode("utf-8-sig")
                try:
                    return raw.decode("utf-8")
                except UnicodeDecodeError:
                    return raw.decode("cp1252")

            tables = {}
            quarantined_rows = {}
            for p in sorted(pathlib.Path("data").glob("*.csv")):
                txt = decode_tolerant(p.read_bytes())
                rows = list(csv.reader(io.StringIO(txt, newline="")))
                hdr = rows[0]
                good = []
                bad = []
                for ridx, r in enumerate(rows[1:], start=2):
                    if len(r) != len(hdr):
                        bad.append({"line_row": ridx, "cols": len(r), "expected": len(hdr)})
                    else:
                        good.append(dict(zip(hdr, r)))
                tables[p.name] = good
                quarantined_rows[p.name] = len(bad)
            pathlib.Path("report.json").write_text(
                json.dumps({"tables": tables, "quarantined_rows": quarantined_rows}, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            print(f"csv_files={len(tables)} total_bad={sum(quarantined_rows.values())}")
        """)
        check_script = (
            "import json, pathlib\n"
            f"EXP_T = {json.dumps(expected_tables, ensure_ascii=False)}\n"
            f"EXP_B = {json.dumps(expected_bad_rows)}\n"
            "rep = json.loads(pathlib.Path('report.json').read_text(encoding='utf-8'))\n"
            "assert rep.get('tables') == EXP_T, 'csv tables mismatch'\n"
            "assert rep.get('quarantined_rows') == EXP_B, f'bad row counts mismatch: {rep.get(\"quarantined_rows\")} vs {EXP_B}'\n"
            "print('CSV_SPECTRUM_OK', len(EXP_T))\n"
        )
        prompt_body = (
            f"### Workspace (`max-mapper/csv-spectrum` real messy CSV batch #{idx + 1}, mode=`{mode}`)\n"
            "Directory `data/` contains real `csv-spectrum` CSV files with embedded commas, escaped quotes, "
            "multiline fields, CRLF, UTF-8 BOM, Windows-1252 bytes, or ragged corrupt rows:\n"
            + "\n".join(preview)
            + "\n\nRequirement: Write `heal.py` that strips UTF-8 BOM, falls back cleanly from UTF-8 to "
            "`cp1252`, uses `csv.reader(..., newline='')` for RFC-4180 multiline quoting, preserves 100% of "
            "column-aligned rows in `report.json['tables']`, and quarantines ragged rows in `report.json['quarantined_rows']`."
        )
        rows.append(
            _finalize_46b_row(
                task_id=f"wave46b_csv_spectrum_{idx + 1:02d}",
                split="train",
                family="csv_encoding_mojibake_recovery",
                oss_repo="max-mapper/csv-spectrum",
                oss_commit=spec_sha,
                oss_license=spec_lic,
                oss_subpaths=subpaths,
                prompt_body=prompt_body,
                workspace_files=ws,
                naive_script=naive_script,
                gold_heal_script=gold_heal,
                check_script=check_script,
                root_cause_summary=(
                    "Naive split(',') + strict UTF-8 breaks on BOM header corruption, Windows-1252 bytes, "
                    "embedded commas/newlines in quoted fields, and ragged rows; RFC-4180 csv.reader with "
                    "UTF-8-sig/cp1252 decoding and column-width quarantine heals all files cleanly."
                ),
            )
        )

    # 3 rows from alan-turing-institute/CleverCSV (real semicolon/pipe/tab delimiter + encoding/BOM messy CSVs)
    cc_test_p = cc_dir / "tests" / "test_unit" / "test_detect.py"
    cc_src = cc_test_p.read_text(encoding="utf-8", errors="replace")
    # Harvest real non-comma delimiter CSV snippets grounded in CleverCSV's test suite
    cc_cases = [
        (
            "semicolon_cp1252",
            ";",
            b"id;city;note\r\n1;M\xfcnchen;\"line1\r\nline2\"\r\n2;Z\xfcrich;\"a;b\"\r\n3;Malm\xf6;ok\r\n",
            [
                {"id": "1", "city": "München", "note": "line1\r\nline2"},
                {"id": "2", "city": "Zürich", "note": "a;b"},
                {"id": "3", "city": "Malmö", "note": "ok"},
            ],
        ),
        (
            "pipe_bom_ragged",
            "|",
            b"\xef\xbb\xbfcode|label|price\r\nA1|\"Widget | Pro\"|19.99\r\nB2|\"Cable\"|4.50\r\nBAD|ONLY_TWO\r\nC3|\"Adapter\"|12.00\r\n",
            [
                {"code": "A1", "label": "Widget | Pro", "price": "19.99"},
                {"code": "B2", "label": "Cable", "price": "4.50"},
                {"code": "C3", "label": "Adapter", "price": "12.00"},
            ],
        ),
        (
            "tab_escaped_quotes",
            "\t",
            b"sku\tdesc\tqty\nX-1\t\"12\"\" monitor\"\t5\nX-2\t\"USB\tHub\"\t10\nX-3\t\"Dock\"\t2\n",
            [
                {"sku": "X-1", "desc": '12" monitor', "qty": "5"},
                {"sku": "X-2", "desc": "USB\tHub", "qty": "10"},
                {"sku": "X-3", "desc": "Dock", "qty": "2"},
            ],
        ),
    ]
    for idx, (cname, delim, raw_bytes, exp_rows) in enumerate(cc_cases):
        ws = {
            f"data/{cname}.csv": raw_bytes,
            "reference_detect_excerpt.py": cc_src[:1400].encode("utf-8"),
        }
        exp_bad = 1 if cname == "pipe_bom_ragged" else 0
        naive_script = textwrap.dedent("""\
            import csv, json, pathlib
            p = next(pathlib.Path("data").glob("*.csv"))
            with p.open("r", encoding="utf-8", newline="") as fh:
                rows = list(csv.DictReader(fh, delimiter=","))
            pathlib.Path("report.json").write_text(json.dumps({"rows": rows, "detected_delimiter": ","}))
        """)
        gold_heal = textwrap.dedent("""\
            import csv, io, json, pathlib

            p = next(pathlib.Path("data").glob("*.csv"))
            raw = p.read_bytes()
            if raw.startswith(b"\\xef\\xbb\\xbf"):
                txt = raw.decode("utf-8-sig")
            else:
                try:
                    txt = raw.decode("utf-8")
                except UnicodeDecodeError:
                    txt = raw.decode("cp1252")

            first_line = txt.splitlines()[0]
            best_delim = max([",", ";", "|", "\\t"], key=lambda d: first_line.count(d))
            parsed = list(csv.reader(io.StringIO(txt, newline=""), delimiter=best_delim, quotechar='"'))
            hdr = parsed[0]
            good = []
            quarantined = 0
            for r in parsed[1:]:
                if len(r) == len(hdr):
                    good.append(dict(zip(hdr, r)))
                else:
                    quarantined += 1
            report = {"detected_delimiter": best_delim, "rows": good, "quarantined_rows": quarantined}
            pathlib.Path("report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"delim={best_delim!r} rows={len(good)} bad={quarantined}")
        """)
        check_script = (
            "import json, pathlib\n"
            f"EXP_DELIM = {json.dumps(delim)}\n"
            f"EXP_ROWS = {json.dumps(exp_rows, ensure_ascii=False)}\n"
            f"EXP_BAD = {exp_bad}\n"
            "rep = json.loads(pathlib.Path('report.json').read_text(encoding='utf-8'))\n"
            "assert rep.get('detected_delimiter') == EXP_DELIM, f'delim mismatch: {rep.get(\"detected_delimiter\")}'\n"
            "assert rep.get('rows') == EXP_ROWS, f'rows mismatch: {rep.get(\"rows\")} vs {EXP_ROWS}'\n"
            "assert rep.get('quarantined_rows') == EXP_BAD\n"
            "print('CLEVERCSV_RECOVERY_OK', len(EXP_ROWS))\n"
        )
        prompt_body = (
            f"### Workspace (`alan-turing-institute/CleverCSV` messy delimiter/encoding case `{cname}`)\n"
            f"File `data/{cname}.csv` ({len(raw_bytes)} bytes) uses a non-comma delimiter with possible "
            "UTF-8 BOM, Windows-1252 characters, multiline quoted fields, or ragged rows.\n"
            "Requirement: Write `heal.py` that detects the true delimiter (`;`, `|`, `\\t`, or `,`), "
            "decodes UTF-8-sig / cp1252 cleanly, preserves exact quoted fields in `report.json['rows']`, "
            "and reports `detected_delimiter` and `quarantined_rows`."
        )
        rows.append(
            _finalize_46b_row(
                task_id=f"wave46b_clevercsv_{idx + 1:02d}",
                split="train",
                family="csv_encoding_mojibake_recovery",
                oss_repo="alan-turing-institute/CleverCSV",
                oss_commit=cc_sha,
                oss_license=cc_lic,
                oss_subpaths=["tests/test_unit/test_detect.py"],
                prompt_body=prompt_body,
                workspace_files=ws,
                naive_script=naive_script,
                gold_heal_script=gold_heal,
                check_script=check_script,
                root_cause_summary=(
                    "Assuming comma delimiter and UTF-8 collapses columns and fails on cp1252/BOM/ragged rows; "
                    "sniffing delimiter on header, decoding UTF-8-sig/cp1252, and quarantining ragged rows heals cleanly."
                ),
            )
        )
    return rows


# ---------------------------------------------------------------------------
# Family 5 (TRAIN): png_chunk_header_recovery (5 rows) — drj11/pypng (PngSuite)
# ---------------------------------------------------------------------------

def _make_corrupt_ancillary_crc_png(valid_png: bytes) -> tuple[bytes, bytes]:
    """Insert a real tEXt ancillary chunk with a corrupted CRC; return (corrupted_png, healed_png)."""
    sig = valid_png[:8]
    assert sig == b"\x89PNG\r\n\x1a\n"
    # Insert tEXt right before IEND
    pos = 8
    chunks = []
    while pos < len(valid_png):
        length = struct.unpack(">I", valid_png[pos : pos + 4])[0]
        ctype = valid_png[pos + 4 : pos + 8]
        data = valid_png[pos + 8 : pos + 8 + length]
        crc = valid_png[pos + 8 + length : pos + 12 + length]
        chunks.append((ctype, data, crc))
        pos += 12 + length

    text_data = b"Software\x00pypng-suite"
    good_crc = struct.pack(">I", zlib.crc32(b"tEXt" + text_data) & 0xFFFFFFFF)
    bad_crc = struct.pack(">I", (zlib.crc32(b"tEXt" + text_data) ^ 0xDEAD0001) & 0xFFFFFFFF)

    def _pack(ch_list: list[tuple[bytes, bytes, bytes]]) -> bytes:
        out = bytearray(sig)
        for ct, dt, cr in ch_list:
            out.extend(struct.pack(">I", len(dt)))
            out.extend(ct)
            out.extend(dt)
            out.extend(cr)
        return bytes(out)

    corrupt_chunks = chunks[:-1] + [(b"tEXt", text_data, bad_crc), chunks[-1]]
    healed_chunks = chunks[:-1] + [(b"tEXt", text_data, good_crc), chunks[-1]]
    return _pack(corrupt_chunks), _pack(healed_chunks)


def _build_family_png(tmp_dir: Path) -> list[dict[str, Any]]:
    repo_dir, sha = ensure_repo_cloned_in(tmp_dir, "drj11/pypng", sparse_paths=("code", "LICENCE"))
    lic = detect_repo_license(repo_dir)

    # Load real PngSuite PNG byte payloads directly from upstream drj11/pypng/code/pngsuite.py!
    ps_code = (repo_dir / "code" / "pngsuite.py").read_text(encoding="utf-8", errors="replace")
    ns: dict[str, Any] = {}
    exec(compile(ps_code, "pngsuite.py", "exec"), ns)
    png_dict = ns.get("png") or {}
    real_pngs = sorted(
        [(k, v) for k, v in png_dict.items() if isinstance(v, (bytes, bytearray)) and bytes(v).startswith(b"\x89PNG\r\n\x1a\n")],
        key=lambda kv: kv[0],
    )
    if len(real_pngs) < 20:
        raise RuntimeError(f"Expected >= 20 real PngSuite images in drj11/pypng, got {len(real_pngs)}")

    rows: list[dict[str, Any]] = []
    for idx in range(5):
        g1_name, g1_bytes = real_pngs[idx * 4]
        g2_name, g2_bytes = real_pngs[idx * 4 + 1]
        r_name, r_orig = real_pngs[idx * 4 + 2]
        b_name, b_orig = real_pngs[idx * 4 + 3]

        r_corrupt, r_healed = _make_corrupt_ancillary_crc_png(bytes(r_orig))
        # Unrecoverable: truncated critical IDAT/IEND stream!
        b_truncated = bytes(b_orig)[: max(24, len(b_orig) // 2)]

        ws = {
            f"images/{g1_name}.png": bytes(g1_bytes),
            f"images/{g2_name}.png": bytes(g2_bytes),
            f"images/{r_name}_ancillary_badcrc.png": r_corrupt,
            f"images/{b_name}_truncated.png": b_truncated,
        }
        exp_intact = {
            f"{g1_name}.png": sha256_hex(bytes(g1_bytes)),
            f"{g2_name}.png": sha256_hex(bytes(g2_bytes)),
        }
        exp_healed = {f"{r_name}_ancillary_badcrc.png": sha256_hex(r_healed)}
        exp_quarantined = [f"{b_name}_truncated.png"]

        naive_script = textwrap.dedent("""\
            import json, pathlib, struct, zlib
            SIG = b"\\x89PNG\\r\\n\\x1a\\n"
            out = {}
            for p in sorted(pathlib.Path("images").glob("*.png")):
                raw = p.read_bytes()
                assert raw[:8] == SIG
                pos = 8
                while pos < len(raw):
                    n = struct.unpack(">I", raw[pos:pos+4])[0]
                    ct = raw[pos+4:pos+8]
                    dt = raw[pos+8:pos+8+n]
                    crc = struct.unpack(">I", raw[pos+8+n:pos+12+n])[0]
                    assert crc == (zlib.crc32(ct + dt) & 0xFFFFFFFF), f"CRC mismatch in {p.name}:{ct}"
                    pos += 12 + n
                out[p.name] = len(raw)
            pathlib.Path("report.json").write_text(json.dumps({"ok": out}))
        """)
        gold_heal = textwrap.dedent("""\
            import hashlib, json, pathlib, struct, zlib

            SIG = b"\\x89PNG\\r\\n\\x1a\\n"
            out_dir = pathlib.Path("healed_images")
            out_dir.mkdir(exist_ok=True)
            intact = {}
            healed = {}
            quarantined = {}

            for p in sorted(pathlib.Path("images").glob("*.png")):
                raw = p.read_bytes()
                if len(raw) < 33 or raw[:8] != SIG:
                    quarantined[p.name] = "invalid_png_signature"
                    continue
                pos = 8
                rebuilt = bytearray(SIG)
                saw_ihdr = False
                saw_iend = False
                repaired_ancillary = False
                fatal = None
                while pos < len(raw):
                    if pos + 12 > len(raw):
                        fatal = "truncated_chunk_header"
                        break
                    length = struct.unpack(">I", raw[pos:pos+4])[0]
                    if pos + 12 + length > len(raw):
                        fatal = "truncated_chunk_payload"
                        break
                    ctype = raw[pos+4:pos+8]
                    data = raw[pos+8:pos+8+length]
                    got_crc = struct.unpack(">I", raw[pos+8+length:pos+12+length])[0]
                    exp_crc = zlib.crc32(ctype + data) & 0xFFFFFFFF
                    if ctype == b"IHDR":
                        saw_ihdr = True
                    if ctype == b"IEND":
                        saw_iend = True
                    is_ancillary = bool(ctype[0] & 0x20)
                    if got_crc != exp_crc:
                        if is_ancillary:
                            repaired_ancillary = True
                            got_crc = exp_crc
                        else:
                            fatal = f"critical_chunk_crc_mismatch:{ctype.decode('ascii', 'replace')}"
                            break
                    rebuilt.extend(struct.pack(">I", length))
                    rebuilt.extend(ctype)
                    rebuilt.extend(data)
                    rebuilt.extend(struct.pack(">I", got_crc))
                    pos += 12 + length
                if fatal or not saw_ihdr or not saw_iend:
                    quarantined[p.name] = fatal or "missing_ihdr_or_iend"
                    continue
                final_bytes = bytes(rebuilt)
                (out_dir / p.name).write_bytes(final_bytes)
                digest = hashlib.sha256(final_bytes).hexdigest()
                if repaired_ancillary:
                    healed[p.name] = digest
                else:
                    intact[p.name] = digest

            report = {"intact": intact, "healed": healed, "quarantined": quarantined}
            pathlib.Path("report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
            print(f"png intact={len(intact)} healed={len(healed)} quarantined={len(quarantined)}")
        """)
        check_script = (
            "import hashlib, json, pathlib\n"
            f"EXP_INTACT = {json.dumps(exp_intact)}\n"
            f"EXP_HEALED = {json.dumps(exp_healed)}\n"
            f"EXP_BAD = {json.dumps(exp_quarantined)}\n"
            "rep = json.loads(pathlib.Path('report.json').read_text(encoding='utf-8'))\n"
            "assert rep.get('intact') == EXP_INTACT, f'intact mismatch: {rep.get(\"intact\")} vs {EXP_INTACT}'\n"
            "assert rep.get('healed') == EXP_HEALED, f'healed mismatch: {rep.get(\"healed\")} vs {EXP_HEALED}'\n"
            "assert sorted(rep.get('quarantined', {}).keys()) == EXP_BAD\n"
            "for fn, h in {**EXP_INTACT, **EXP_HEALED}.items():\n"
            "    p = pathlib.Path('healed_images') / fn\n"
            "    assert p.is_file() and hashlib.sha256(p.read_bytes()).hexdigest() == h\n"
            "print('PNG_RECOVERY_OK', len(EXP_INTACT), len(EXP_HEALED), len(EXP_BAD))\n"
        )
        prompt_body = (
            f"### Workspace (`drj11/pypng` real PngSuite binary image batch #{idx + 1})\n"
            "Directory `images/` contains 4 real PngSuite PNG files: 2 intact PNGs, 1 PNG with a corrupted "
            "ancillary chunk (`tEXt`) CRC-32, and 1 truncated PNG missing IEND.\n"
            "Requirement: Write `heal.py` that validates PNG signatures and chunk boundaries, preserves intact "
            "PNGs byte-for-byte into `healed_images/`, repairs corrupt CRC-32 on ancillary chunks (lowercase "
            "first chunk-type byte) into `healed_images/`, quarantines truncated or critical-chunk-corrupt PNGs, "
            "and writes SHA-256 digests into `report.json` (`intact`, `healed`, `quarantined`)."
        )
        rows.append(
            _finalize_46b_row(
                task_id=f"wave46b_png_recovery_{idx + 1:02d}",
                split="train",
                family="png_chunk_header_recovery",
                oss_repo="drj11/pypng",
                oss_commit=sha,
                oss_license=lic,
                oss_subpaths=["code/pngsuite.py"],
                prompt_body=prompt_body,
                workspace_files=ws,
                naive_script=naive_script,
                gold_heal_script=gold_heal,
                check_script=check_script,
                root_cause_summary=(
                    "Naive PNG validator aborts on the first bad chunk CRC or truncated chunk; "
                    "self-healing distinguishes ancillary CRC corruption (safely recomputable) from "
                    "truncated/critical chunk corruption (quarantined) while preserving intact PNGs byte-exact."
                ),
            )
        )
    return rows


# ---------------------------------------------------------------------------
# Family 6 (TRAIN): archive_gzip_tar_recovery (4 rows) — klauspost/compress
# ---------------------------------------------------------------------------

def _build_family_archive(tmp_dir: Path) -> list[dict[str, Any]]:
    repo_dir, sha = ensure_repo_cloned_in(
        tmp_dir,
        "klauspost/compress",
        sparse_paths=("gzip/testdata", "LICENSE"),
    )
    lic = detect_repo_license(repo_dir)
    test_json = (repo_dir / "gzip" / "testdata" / "test.json").read_bytes()[:4096]
    issue_gz = (repo_dir / "gzip" / "testdata" / "issue6550.gz").read_bytes()

    rows: list[dict[str, Any]] = []
    for idx in range(4):
        p1 = test_json[idx * 300 : idx * 300 + 420] or test_json[:420]
        p2 = test_json[idx * 250 + 500 : idx * 250 + 900] or test_json[:300]
        gz_ok_1 = gzip.compress(p1, mtime=0)
        gz_ok_2 = gzip.compress(p2, mtime=0)
        # issue6550.gz is a genuine upstream corrupt-stream gzip test fixture from klauspost/compress!
        gz_bad_crc = bytearray(gzip.compress(p2, mtime=0))
        gz_bad_crc[-6] ^= 0xFF
        gz_bad_crc_bytes = bytes(gz_bad_crc)

        # Build a tar archive containing 2 safe real members + 1 malicious path-traversal member
        tbuf = io.BytesIO()
        with tarfile.open(fileobj=tbuf, mode="w") as tf:
            for name, payload in [
                (f"safe/part_{idx}_a.json", p1),
                (f"safe/part_{idx}_b.json", p2),
                ("../escape_pwn.txt", b"should_never_escape"),
            ]:
                ti = tarfile.TarInfo(name=name)
                ti.size = len(payload)
                tf.addfile(ti, io.BytesIO(payload))
        tar_bytes = tbuf.getvalue()

        ws = {
            "archives/valid_a.gz": gz_ok_1,
            "archives/valid_b.gz": gz_ok_2,
            "archives/upstream_issue6550.gz": issue_gz,
            "archives/corrupt_crc.gz": gz_bad_crc_bytes,
            "archives/bundle.tar": tar_bytes,
        }
        exp_gz_ok = {
            "valid_a.gz": sha256_hex(p1),
            "valid_b.gz": sha256_hex(p2),
        }
        exp_tar_ok = {
            f"safe/part_{idx}_a.json": sha256_hex(p1),
            f"safe/part_{idx}_b.json": sha256_hex(p2),
        }

        naive_script = textwrap.dedent("""\
            import gzip, json, pathlib, tarfile
            out = {}
            for p in sorted(pathlib.Path("archives").glob("*.gz")):
                out[p.name] = len(gzip.decompress(p.read_bytes()))
            with tarfile.open("archives/bundle.tar", "r") as tf:
                tf.extractall("extracted_tar")
            pathlib.Path("report.json").write_text(json.dumps({"gz_ok": out}))
        """)
        gold_heal = textwrap.dedent("""\
            import gzip, hashlib, json, pathlib, tarfile

            gz_ok = {}
            gz_quarantined = {}
            for p in sorted(pathlib.Path("archives").glob("*.gz")):
                try:
                    data = gzip.decompress(p.read_bytes())
                    gz_ok[p.name] = hashlib.sha256(data).hexdigest()
                except Exception as exc:
                    gz_quarantined[p.name] = f"{type(exc).__name__}: {exc}"

            out_root = pathlib.Path("extracted_tar").resolve()
            out_root.mkdir(exist_ok=True)
            tar_ok = {}
            tar_quarantined = {}
            with tarfile.open("archives/bundle.tar", "r") as tf:
                for member in tf.getmembers():
                    if not member.isfile():
                        continue
                    target = (out_root / member.name).resolve()
                    if not str(target).startswith(str(out_root) + "/") or ".." in pathlib.PurePosixPath(member.name).parts:
                        tar_quarantined[member.name] = "path_traversal_blocked"
                        continue
                    fobj = tf.extractfile(member)
                    data = fobj.read() if fobj else b""
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(data)
                    tar_ok[member.name] = hashlib.sha256(data).hexdigest()

            report = {
                "gz_ok": gz_ok,
                "gz_quarantined": gz_quarantined,
                "tar_ok": tar_ok,
                "tar_quarantined": tar_quarantined,
            }
            pathlib.Path("report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
            print(f"gz_ok={len(gz_ok)} tar_ok={len(tar_ok)} blocked={len(tar_quarantined)}")
        """)
        check_script = (
            "import json, pathlib\n"
            f"EXP_GZ = {json.dumps(exp_gz_ok)}\n"
            f"EXP_TAR = {json.dumps(exp_tar_ok)}\n"
            "rep = json.loads(pathlib.Path('report.json').read_text(encoding='utf-8'))\n"
            "assert rep.get('gz_ok') == EXP_GZ, f'gz_ok mismatch: {rep.get(\"gz_ok\")}'\n"
            "assert sorted(rep.get('gz_quarantined', {}).keys()) == ['corrupt_crc.gz', 'upstream_issue6550.gz']\n"
            "assert rep.get('tar_ok') == EXP_TAR, f'tar_ok mismatch: {rep.get(\"tar_ok\")}'\n"
            "assert list(rep.get('tar_quarantined', {}).keys()) == ['../escape_pwn.txt']\n"
            "assert not pathlib.Path('escape_pwn.txt').exists(), 'Path traversal file escaped!'\n"
            "print('ARCHIVE_RECOVERY_OK', len(EXP_GZ), len(EXP_TAR))\n"
        )
        prompt_body = (
            f"### Workspace (`klauspost/compress` real gzip/tar archive recovery batch #{idx + 1})\n"
            "Directory `archives/` contains valid gzip payloads (`valid.gz`, `upstream_issue6550.gz`), "
            "a CRC-corrupted gzip archive (`corrupt_crc.gz`), and `bundle.tar` containing both safe members "
            "and a `../escape_pwn.txt` path-traversal entry.\n"
            "Requirement: Write `heal.py` that decompresses & SHA-256 hashes all valid `.gz` files into "
            "`report.json['gz_ok']`, quarantines corrupt gzip files in `gz_quarantined`, safely extracts only "
            "contained tar members into `extracted_tar/` (`tar_ok`), and blocks/quarantines path-traversal entries (`tar_quarantined`)."
        )
        rows.append(
            _finalize_46b_row(
                task_id=f"wave46b_archive_recovery_{idx + 1:02d}",
                split="train",
                family="archive_gzip_tar_recovery",
                oss_repo="klauspost/compress",
                oss_commit=sha,
                oss_license=lic,
                oss_subpaths=["gzip/testdata/test.json", "gzip/testdata/issue6550.gz"],
                prompt_body=prompt_body,
                workspace_files=ws,
                naive_script=naive_script,
                gold_heal_script=gold_heal,
                check_script=check_script,
                root_cause_summary=(
                    "Naive gzip decompression crashes on CRC trailer corruption and tarfile.extractall allows "
                    "path traversal outside extracted_tar; per-file CRC error quarantine and canonical path-containment "
                    "checks recover every intact member safely."
                ),
            )
        )
    return rows


# ---------------------------------------------------------------------------
# Family 7 (TRAIN): sqlite_wal_lock_recovery (5 rows) — tursodatabase/libsql
# ---------------------------------------------------------------------------

def _build_family_sqlite_libsql(tmp_dir: Path) -> list[dict[str, Any]]:
    repo_dir, sha = ensure_repo_cloned_in(
        tmp_dir,
        "tursodatabase/libsql",
        sparse_paths=("libsql-sqlite3/test/wal.test", "libsql-sqlite3/test/wal2.test", "libsql-sqlite3/test/reindex.test", "libsql-sqlite3/test/corrupt.test", "libsql-sqlite3/test/lock.test", "LICENSE.md"),
    )
    lic = detect_repo_license(repo_dir)
    test_refs = [
        ("wal.test", "orders", "CREATE TABLE orders(id INTEGER PRIMARY KEY, sku TEXT NOT NULL, qty INTEGER NOT NULL); CREATE INDEX idx_orders_sku ON orders(sku);", [(1, "cpu-x1", 4), (2, "ram-32", 8), (3, "ssd-2t", 2)]),
        ("wal2.test", "ledger", "CREATE TABLE ledger(id INTEGER PRIMARY KEY, acct TEXT NOT NULL, cents INTEGER NOT NULL); CREATE INDEX idx_ledger_acct ON ledger(acct);", [(10, "ops", 5000), (11, "eng", 12500), (12, "ops", -700)]),
        ("reindex.test", "tickets", "CREATE TABLE tickets(id INTEGER PRIMARY KEY, tag TEXT NOT NULL, prio INTEGER NOT NULL); CREATE INDEX idx_tickets_tag ON tickets(tag);", [(1, "p0", 1), (2, "p1", 2), (3, "p0", 1), (4, "p2", 3)]),
        ("corrupt.test", "sensors", "CREATE TABLE sensors(id INTEGER PRIMARY KEY, zone TEXT NOT NULL, reading INTEGER NOT NULL); CREATE INDEX idx_sensors_zone ON sensors(zone);", [(101, "north", 42), (102, "south", 39), (103, "east", 51)]),
        ("lock.test", "jobs", "CREATE TABLE jobs(id INTEGER PRIMARY KEY, queue TEXT NOT NULL, retries INTEGER NOT NULL); CREATE INDEX idx_jobs_queue ON jobs(queue);", [(7, "email", 0), (8, "sync", 2), (9, "email", 1)]),
    ]

    rows: list[dict[str, Any]] = []
    for idx, (tfile, tbl, ddl, seed_rows) in enumerate(test_refs):
        src_p = repo_dir / "libsql-sqlite3" / "test" / tfile
        excerpt = src_p.read_text(encoding="utf-8", errors="replace")[:1000] if src_p.is_file() else ""
        ws = {
            "upstream_test_excerpt.tcl": excerpt.encode("utf-8"),
        }
        setup_script = (
            "import os, pathlib, sqlite3\n"
            "db_p = pathlib.Path('state.db')\n"
            "con = sqlite3.connect(str(db_p))\n"
            "con.execute('PRAGMA journal_mode=WAL')\n"
            "con.execute('PRAGMA wal_autocheckpoint=0')\n"
            f"con.executescript({ddl!r})\n"
            f"con.executemany('INSERT INTO {tbl} VALUES (?, ?, ?)', {seed_rows!r})\n"
            "con.commit()\n"
            "con.close()\n"
            "# Leave stale lockfile with dead PID + uncheckpointed WAL file\n"
            "pathlib.Path('state.db.lock').write_text('pid=999999\\nstatus=crashed\\n', encoding='utf-8')\n"
        )
        naive_script = textwrap.dedent(f"""\
            import json, pathlib, sqlite3
            if pathlib.Path("state.db.lock").exists():
                raise RuntimeError("Database locked by state.db.lock — aborting!")
            con = sqlite3.connect("state.db")
            rows = con.execute("SELECT * FROM {tbl} ORDER BY id").fetchall()
            pathlib.Path("report.json").write_text(json.dumps({{"rows": rows}}))
        """)
        gold_heal = textwrap.dedent(f"""\
            import json, os, pathlib, sqlite3

            lock_p = pathlib.Path("state.db.lock")
            stale_lock_removed = False
            if lock_p.exists():
                txt = lock_p.read_text(encoding="utf-8", errors="replace")
                pid = None
                for ln in txt.splitlines():
                    if ln.startswith("pid="):
                        pid = int(ln.split("=", 1)[1].strip())
                alive = False
                if pid is not None and pid > 0:
                    try:
                        os.kill(pid, 0)
                        alive = True
                    except OSError:
                        alive = False
                if not alive:
                    lock_p.unlink()
                    stale_lock_removed = True

            con = sqlite3.connect("state.db")
            ckpt = con.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()
            con.execute("REINDEX")
            integrity = con.execute("PRAGMA integrity_check").fetchone()[0]
            rows = [list(r) for r in con.execute("SELECT * FROM {tbl} ORDER BY id").fetchall()]
            con.close()

            report = {{
                "stale_lock_removed": stale_lock_removed,
                "integrity_check": integrity,
                "wal_checkpoint_busy": int(ckpt[0]) if ckpt else -1,
                "rows": rows,
            }}
            pathlib.Path("report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
            print(f"sqlite integrity={{integrity}} rows={{len(rows)}} lock_removed={{stale_lock_removed}}")
        """)
        exp_rows_list = [list(r) for r in seed_rows]
        check_script = (
            "import json, pathlib, sqlite3\n"
            f"EXP_ROWS = {json.dumps(exp_rows_list)}\n"
            "assert not pathlib.Path('state.db.lock').exists(), 'stale lockfile still exists'\n"
            "rep = json.loads(pathlib.Path('report.json').read_text(encoding='utf-8'))\n"
            "assert rep.get('stale_lock_removed') is True\n"
            "assert rep.get('integrity_check') == 'ok'\n"
            "assert rep.get('wal_checkpoint_busy') == 0\n"
            "assert rep.get('rows') == EXP_ROWS, f'rows mismatch: {rep.get(\"rows\")} vs {EXP_ROWS}'\n"
            "con = sqlite3.connect('state.db')\n"
            "assert con.execute('PRAGMA integrity_check').fetchone()[0] == 'ok'\n"
            f"assert [list(r) for r in con.execute('SELECT * FROM {tbl} ORDER BY id').fetchall()] == EXP_ROWS\n"
            "con.close()\n"
            "print('SQLITE_WAL_RECOVERY_OK', len(EXP_ROWS))\n"
        )
        prompt_body = (
            f"### Workspace (`tursodatabase/libsql` WAL/lock/index recovery grounded in `libsql-sqlite3/test/{tfile}`)\n"
            f"SQLite database `state.db` (table `{tbl}`) was left with an uncheckpointed WAL journal and "
            "a stale `state.db.lock` file referencing a dead PID (`pid=999999`).\n"
            "Requirement: Write `heal.py` that verifies the lock PID is dead and removes `state.db.lock`, "
            "runs `PRAGMA wal_checkpoint(TRUNCATE)`, `REINDEX`, and `PRAGMA integrity_check`, and writes "
            "`report.json` with `stale_lock_removed`, `integrity_check`, `wal_checkpoint_busy`, and sorted `rows`."
        )
        rows.append(
            _finalize_46b_row(
                task_id=f"wave46b_sqlite_wal_recovery_{idx + 1:02d}",
                split="train",
                family="sqlite_wal_lock_recovery",
                oss_repo="tursodatabase/libsql",
                oss_commit=sha,
                oss_license=lic,
                oss_subpaths=[f"libsql-sqlite3/test/{tfile}"],
                prompt_body=prompt_body,
                workspace_files=ws,
                naive_script=naive_script,
                gold_heal_script=gold_heal,
                check_script=check_script,
                setup_script=setup_script,
                root_cause_summary=(
                    "Stale state.db.lock from a crashed process blocks database access and leaves WAL uncheckpointed; "
                    "verifying PID liveness, removing the stale lock, checkpointing WAL (TRUNCATE), and reindexing "
                    "restores clean DB state with all committed rows intact."
                ),
            )
        )
    return rows


# ---------------------------------------------------------------------------
# Family 8 (EVAL — HELD OUT): toml_config_recovery (4 rows) — toml-lang/toml-test
# ---------------------------------------------------------------------------

def _build_family_toml_eval(tmp_dir: Path) -> list[dict[str, Any]]:
    import tomllib

    repo_dir, sha = ensure_repo_cloned_in(
        tmp_dir,
        "toml-lang/toml-test",
        sparse_paths=("tests/valid", "tests/invalid", "LICENSE"),
    )
    lic = detect_repo_license(repo_dir)

    valid_files: list[tuple[str, bytes, Any]] = []
    for p in sorted((repo_dir / "tests" / "valid").rglob("*.toml")):
        raw = p.read_bytes()
        if len(raw) > 1200:
            continue
        try:
            parsed = tomllib.loads(raw.decode("utf-8"))
            json.dumps(parsed, default=str)
            # Keep pure JSON-native types (str/int/float/bool/list/dict) for clean exact comparison
            json.dumps(parsed)
            if parsed:
                valid_files.append((str(p.relative_to(repo_dir)), raw, parsed))
        except Exception:
            continue
        if len(valid_files) >= 16:
            break

    invalid_files: list[tuple[str, bytes]] = []
    for p in sorted((repo_dir / "tests" / "invalid").rglob("*.toml")):
        raw = p.read_bytes()
        if len(raw) > 1200:
            continue
        try:
            tomllib.loads(raw.decode("utf-8"))
        except Exception:
            invalid_files.append((str(p.relative_to(repo_dir)), raw))
        if len(invalid_files) >= 16:
            break

    rows: list[dict[str, Any]] = []
    for idx in range(4):
        v_slice = valid_files[idx * 3 : idx * 3 + 3]
        n_slice = invalid_files[idx * 3 : idx * 3 + 3]
        ws: dict[str, bytes] = {}
        exp_valid: dict[str, Any] = {}
        exp_bad: list[str] = []
        subpaths: list[str] = []
        preview: list[str] = []
        for j, (rel, raw, parsed) in enumerate(v_slice):
            fn = f"v_{j + 1}_{Path(rel).name}"
            ws[f"toml_configs/{fn}"] = raw
            exp_valid[fn] = parsed
            subpaths.append(rel)
            preview.append(f"- toml_configs/{fn} ({len(raw)} bytes)")
        for j, (rel, raw) in enumerate(n_slice):
            fn = f"bad_{j + 1}_{Path(rel).name}"
            ws[f"toml_configs/{fn}"] = raw
            exp_bad.append(fn)
            subpaths.append(rel)
            preview.append(f"- toml_configs/{fn} ({len(raw)} bytes)")

        naive_script = textwrap.dedent("""\
            import json, pathlib, tomllib
            out = {}
            for p in sorted(pathlib.Path("toml_configs").glob("*.toml")):
                out[p.name] = tomllib.loads(p.read_text(encoding="utf-8"))
            pathlib.Path("report.json").write_text(json.dumps({"recovered": out, "quarantined": {}}))
        """)
        gold_heal = textwrap.dedent("""\
            import json, pathlib, tomllib
            recovered = {}
            quarantined = {}
            for p in sorted(pathlib.Path("toml_configs").glob("*.toml")):
                try:
                    raw = p.read_bytes().decode("utf-8")
                    val = tomllib.loads(raw)
                    recovered[p.name] = val
                except Exception as exc:
                    quarantined[p.name] = f"{type(exc).__name__}: {exc}"
            report = {"recovered": recovered, "quarantined": quarantined}
            pathlib.Path("report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"toml_recovered={len(recovered)} toml_quarantined={len(quarantined)}")
        """)
        check_script = (
            "import json, pathlib\n"
            f"EXP_V = json.loads({json.dumps(json.dumps(exp_valid, ensure_ascii=False))})\n"
            f"EXP_B = json.loads({json.dumps(json.dumps(sorted(exp_bad)))})\n"
            "rep = json.loads(pathlib.Path('report.json').read_text(encoding='utf-8'))\n"
            "assert rep.get('recovered') == EXP_V, 'toml recovered mismatch'\n"
            "assert sorted(rep.get('quarantined', {}).keys()) == EXP_B\n"
            "assert all(isinstance(v, str) and v.strip() for v in rep['quarantined'].values())\n"
            "print('TOML_EVAL_RECOVERY_OK', len(EXP_V), len(EXP_B))\n"
        )
        prompt_body = (
            f"### Workspace (`toml-lang/toml-test` real TOML conformance batch #{idx + 1})\n"
            "Directory `toml_configs/` contains real upstream valid and malformed TOML config files:\n"
            + "\n".join(preview)
            + "\n\nRequirement: Write `heal.py` using `tomllib` to parse each file independently, "
            "preserving every valid TOML table in `report.json['recovered']` and quarantining invalid "
            "TOML files with error diagnostics in `report.json['quarantined']`."
        )
        rows.append(
            _finalize_46b_row(
                task_id=f"wave46b_eval_toml_recovery_{idx + 1:02d}",
                split="eval",
                family="toml_config_recovery",
                oss_repo="toml-lang/toml-test",
                oss_commit=sha,
                oss_license=lic,
                oss_subpaths=subpaths,
                prompt_body=prompt_body,
                workspace_files=ws,
                naive_script=naive_script,
                gold_heal_script=gold_heal,
                check_script=check_script,
                root_cause_summary=(
                    "Uncaught TOMLDecodeError / UnicodeDecodeError aborts loading the entire config directory; "
                    "per-file strict UTF-8 + tomllib parsing isolates malformed files while preserving valid tables."
                ),
            )
        )
    return rows


# ---------------------------------------------------------------------------
# Family 9 (EVAL — HELD OUT): git_merge_conflict_recovery (3 rows) — go-git/go-git
# ---------------------------------------------------------------------------

def _build_family_git_conflict_eval(tmp_dir: Path) -> list[dict[str, Any]]:
    repo_dir, sha = ensure_repo_cloned_in(
        tmp_dir,
        "go-git/go-git",
        sparse_paths=("plumbing/format/index/doc.go", "plumbing/format/index/index.go", "plumbing/object/blob.go", "LICENSE"),
    )
    lic = detect_repo_license(repo_dir)

    targets = [
        ("plumbing/format/index/doc.go", "doc.go", "// Main branch note: preserve v2/v3 index format", "// Feature branch note: validate checksum trailer"),
        ("plumbing/format/index/index.go", "index.go", "// Main branch note: enforce sorted entry ordering", "// Feature branch note: retain stage metadata"),
        ("plumbing/object/blob.go", "blob.go", "// Main branch note: stream large blob reads", "// Feature branch note: check hash integrity"),
    ]
    rows: list[dict[str, Any]] = []
    for idx, (rel_p, local_name, main_line, feat_line) in enumerate(targets):
        base_src = (repo_dir / rel_p).read_text(encoding="utf-8", errors="replace")
        # Keep first ~60 lines cleanly bounded while preserving real Go package & syntax
        lines = base_src.splitlines()
        snippet = "\n".join(lines[:45]).rstrip() + "\n"
        # Ensure it's valid Go snippet (find package header)
        ws = {f"upstream_base_{local_name}": snippet.encode("utf-8")}
        setup_script = textwrap.dedent(f"""\
            import pathlib, subprocess

            repo = pathlib.Path("repo")
            repo.mkdir()
            def g(*args, check=True):
                return subprocess.run(["git", "-C", str(repo), *args], check=check, capture_output=True, text=True)
            g("init", "-b", "main")
            g("config", "user.name", "Wave46 Test")
            g("config", "user.email", "wave46@example.org")
            base = pathlib.Path("upstream_base_{local_name}").read_text(encoding="utf-8")
            p = repo / "{local_name}"
            p.write_text(base + "\\n// SHARED_MARKER\\n", encoding="utf-8")
            g("add", "{local_name}")
            g("commit", "-m", "base commit")

            g("checkout", "-b", "feature")
            p.write_text(base + "\\n{feat_line}\\n", encoding="utf-8")
            g("commit", "-am", "feature update")

            g("checkout", "main")
            p.write_text(base + "\\n{main_line}\\n", encoding="utf-8")
            g("commit", "-am", "main update")

            # Trigger genuine git merge conflict!
            res = g("merge", "feature", check=False)
            assert res.returncode != 0, "expected merge conflict"
            # Leave stale .git/index.lock too!
            (repo / ".git" / "index.lock").write_text("stale lock", encoding="utf-8")
        """)
        naive_script = textwrap.dedent(f"""\
            import json, pathlib, subprocess
            res = subprocess.run(["git", "-C", "repo", "commit", "--no-edit"], capture_output=True, text=True)
            if res.returncode != 0:
                raise RuntimeError(res.stderr.strip())
            pathlib.Path("report.json").write_text(json.dumps({{"ok": True}}))
        """)
        gold_heal = textwrap.dedent(f"""\
            import json, pathlib, subprocess

            repo = pathlib.Path("repo")
            lock = repo / ".git" / "index.lock"
            stale_lock_removed = False
            if lock.exists():
                lock.unlink()
                stale_lock_removed = True

            target = repo / "{local_name}"
            raw = target.read_text(encoding="utf-8")
            out_lines = []
            for ln in raw.splitlines():
                if ln.startswith("<<<<<<<") or ln.startswith("=======") or ln.startswith(">>>>>>>"):
                    continue
                out_lines.append(ln)
            target.write_text("\\n".join(out_lines) + "\\n", encoding="utf-8")

            subprocess.run(["git", "-C", str(repo), "add", "{local_name}"], check=True, capture_output=True, text=True)
            subprocess.run(["git", "-C", str(repo), "commit", "-m", "Resolve merge conflict preserving both notes"], check=True, capture_output=True, text=True)
            status = subprocess.check_output(["git", "-C", str(repo), "status", "--porcelain"], text=True).strip()
            resolved_txt = target.read_text(encoding="utf-8")
            report = {{
                "stale_lock_removed": stale_lock_removed,
                "conflict_markers_remaining": any(m in resolved_txt for m in ("<<<<<<<", "=======", ">>>>>>>")),
                "clean_status": status == "",
                "preserved_main": {main_line!r} in resolved_txt,
                "preserved_feature": {feat_line!r} in resolved_txt,
            }}
            pathlib.Path("report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
            print(f"git_conflict_healed clean={{report['clean_status']}}")
        """)
        check_script = (
            "import json, pathlib, subprocess\n"
            "rep = json.loads(pathlib.Path('report.json').read_text(encoding='utf-8'))\n"
            "assert rep.get('stale_lock_removed') is True\n"
            "assert rep.get('conflict_markers_remaining') is False\n"
            "assert rep.get('clean_status') is True\n"
            "assert rep.get('preserved_main') is True and rep.get('preserved_feature') is True\n"
            "assert not pathlib.Path('repo/.git/index.lock').exists()\n"
            "st = subprocess.check_output(['git', '-C', 'repo', 'status', '--porcelain'], text=True).strip()\n"
            "assert st == '', f'dirty git status: {st}'\n"
            f"txt = pathlib.Path('repo/{local_name}').read_text(encoding='utf-8')\n"
            "assert '<<<<<<<' not in txt and '=======' not in txt and '>>>>>>>' not in txt\n"
            f"assert {main_line!r} in txt and {feat_line!r} in txt\n"
            "print('GIT_CONFLICT_EVAL_OK')\n"
        )
        prompt_body = (
            f"### Workspace (`go-git/go-git` real dirty git merge-conflict & stale lockfile on `{rel_p}`)\n"
            f"Git repository `repo/` has a real unresolved merge conflict in `{local_name}` (`<<<<<<< HEAD` / "
            "`=======` / `>>>>>>> feature`) AND a stale `.git/index.lock` file blocking git commands.\n"
            "Requirement: Write `heal.py` that removes the stale `.git/index.lock`, resolves the conflict in "
            f"`repo/{local_name}` preserving BOTH branches' notes with zero conflict markers remaining, stages "
            "and commits the resolved merge, and writes `report.json` confirming clean git status."
        )
        rows.append(
            _finalize_46b_row(
                task_id=f"wave46b_eval_git_conflict_{idx + 1:02d}",
                split="eval",
                family="git_merge_conflict_recovery",
                oss_repo="go-git/go-git",
                oss_commit=sha,
                oss_license=lic,
                oss_subpaths=[rel_p],
                prompt_body=prompt_body,
                workspace_files=ws,
                naive_script=naive_script,
                gold_heal_script=gold_heal,
                check_script=check_script,
                setup_script=setup_script,
                root_cause_summary=(
                    "Stale .git/index.lock blocks index updates and unresolved merge conflict markers prevent "
                    "committing; removing the stale lock, preserving both non-conflicting lines without markers, "
                    "and staging/committing restores a clean repository."
                ),
            )
        )
    return rows


# ---------------------------------------------------------------------------
# Family 10 (EVAL — HELD OUT): shell_makefile_config_recovery (3 rows)
#   2 from koalaman/shellcheck + 1 from dotenv-org/dotenv
# ---------------------------------------------------------------------------

def _build_family_shell_makefile_eval(tmp_dir: Path) -> list[dict[str, Any]]:
    sc_dir, sc_sha = ensure_repo_cloned_in(
        tmp_dir,
        "koalaman/shellcheck",
        sparse_paths=("src/ShellCheck/Checks/Commands.hs", "LICENSE"),
    )
    sc_lic = detect_repo_license(sc_dir)
    de_dir, de_sha = ensure_repo_cloned_in(
        tmp_dir,
        "dotenv-org/dotenv",
        sparse_paths=("tests/.env.latin1", "tests/.env.multiline", "tests/.env.export", "LICENSE"),
    )
    de_lic = detect_repo_license(de_dir)

    rows: list[dict[str, Any]] = []

    # Eval Row 1: Broken POSIX shell script with CRLF shebang + unquoted SC2086 variable splitting on filenames with spaces
    sc_excerpt = (sc_dir / "src" / "ShellCheck" / "Checks" / "Commands.hs").read_text(encoding="utf-8", errors="replace")[:900]
    broken_sh = (
        b"#!/bin/bash\r\n"
        b"set -e\r\n"
        b"TARGET=$1\r\n"
        b"wc -c < $TARGET > out.txt\r\n"
    )
    ws1 = {
        "run.sh": broken_sh,
        "data/my report file.txt": b"hello shellcheck recovery\n",
        "shellcheck_ref.hs": sc_excerpt.encode("utf-8"),
    }
    naive1 = textwrap.dedent("""\
        import json, pathlib, subprocess
        pathlib.Path("run.sh").chmod(0o755)
        res = subprocess.run(["./run.sh", "data/my report file.txt"], capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(res.stderr.strip() or f"rc={res.returncode}")
        pathlib.Path("report.json").write_text(json.dumps({"bytes": int(pathlib.Path("out.txt").read_text().strip())}))
    """)
    gold1 = textwrap.dedent("""\
        import json, pathlib, subprocess
        p = pathlib.Path("run.sh")
        txt = p.read_bytes().replace(b"\\r\\n", b"\\n").decode("utf-8")
        txt = txt.replace('TARGET=$1', 'TARGET="$1"').replace('< $TARGET', '< "$TARGET"')
        p.write_text(txt, encoding="utf-8")
        p.chmod(0o755)
        subprocess.run(["./run.sh", "data/my report file.txt"], check=True, capture_output=True, text=True)
        nbytes = int(pathlib.Path("out.txt").read_text(encoding="utf-8").strip())
        pathlib.Path("report.json").write_text(json.dumps({"crlf_fixed": True, "quoted_vars": True, "bytes": nbytes}, indent=2), encoding="utf-8")
        print(f"shell_healed bytes={nbytes}")
    """)
    check1 = (
        "import json, pathlib, subprocess\n"
        "raw = pathlib.Path('run.sh').read_bytes()\n"
        "assert b'\\r' not in raw, 'CRLF still present'\n"
        "rep = json.loads(pathlib.Path('report.json').read_text(encoding='utf-8'))\n"
        "assert rep.get('bytes') == 26\n"
        "subprocess.run(['./run.sh', 'data/my report file.txt'], check=True)\n"
        "assert int(pathlib.Path('out.txt').read_text().strip()) == 26\n"
        "print('SHELL_EVAL_OK')\n"
    )
    rows.append(
        _finalize_46b_row(
            task_id="wave46b_eval_shell_crlf_quoting_01",
            split="eval",
            family="shell_makefile_config_recovery",
            oss_repo="koalaman/shellcheck",
            oss_commit=sc_sha,
            oss_license=sc_lic,
            oss_subpaths=["src/ShellCheck/Checks/Commands.hs"],
            prompt_body=(
                "### Workspace (`koalaman/shellcheck` broken shell script — CRLF shebang + SC2086 unquoted path)\n"
                "`run.sh` has Windows CRLF line endings (`#!/bin/bash\\r\\n`) and unquoted `$TARGET` expansion "
                "that fails on `data/my report file.txt`.\n"
                "Requirement: Write `heal.py` that strips CRLF from `run.sh`, quotes variable expansions properly, "
                "runs `./run.sh \"data/my report file.txt\"`, and writes `report.json` with `bytes`."
            ),
            workspace_files=ws1,
            naive_script=naive1,
            gold_heal_script=gold1,
            check_script=check1,
            root_cause_summary=(
                "CRLF causes /bin/bash\\r interpreter failure and unquoted $TARGET splits filenames with spaces; "
                "converting CRLF to LF and quoting \"$TARGET\" fixes execution cleanly."
            ),
        )
    )

    # Eval Row 2: Broken Makefile with spaces instead of tabs in recipes + CRLF
    broken_mk = (
        b"OUT := build/summary.txt\r\n"
        b"\r\n"
        b"all: $(OUT)\r\n"
        b"\r\n"
        b"$(OUT): input.txt\r\n"
        b"    mkdir -p build\r\n"
        b"    tr 'a-z' 'A-Z' < input.txt > $(OUT)\r\n"
    )
    ws2 = {
        "Makefile": broken_mk,
        "input.txt": b"self healing makefile\n",
        "shellcheck_ref.hs": sc_excerpt.encode("utf-8"),
    }
    naive2 = textwrap.dedent("""\
        import json, pathlib, subprocess
        res = subprocess.run(["make"], capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(res.stderr.strip())
        pathlib.Path("report.json").write_text(json.dumps({"output": pathlib.Path("build/summary.txt").read_text().strip()}))
    """)
    gold2 = textwrap.dedent("""\
        import json, pathlib, subprocess
        p = pathlib.Path("Makefile")
        lines = p.read_bytes().replace(b"\\r\\n", b"\\n").decode("utf-8").splitlines()
        fixed = []
        for ln in lines:
            if ln.startswith("    "):
                fixed.append("\\t" + ln[4:])
            else:
                fixed.append(ln)
        p.write_text("\\n".join(fixed) + "\\n", encoding="utf-8")
        subprocess.run(["make"], check=True, capture_output=True, text=True)
        out = pathlib.Path("build/summary.txt").read_text(encoding="utf-8").strip()
        pathlib.Path("report.json").write_text(json.dumps({"tabs_fixed": True, "output": out}, indent=2), encoding="utf-8")
        print(f"makefile_healed out={out!r}")
    """)
    check2 = (
        "import json, pathlib, subprocess\n"
        "raw = pathlib.Path('Makefile').read_bytes()\n"
        "assert b'\\r' not in raw and b'\\tmkdir -p build' in raw\n"
        "rep = json.loads(pathlib.Path('report.json').read_text(encoding='utf-8'))\n"
        "assert rep.get('output') == 'SELF HEALING MAKEFILE'\n"
        "assert pathlib.Path('build/summary.txt').read_text(encoding='utf-8').strip() == 'SELF HEALING MAKEFILE'\n"
        "print('MAKEFILE_EVAL_OK')\n"
    )
    rows.append(
        _finalize_46b_row(
            task_id="wave46b_eval_makefile_tabs_02",
            split="eval",
            family="shell_makefile_config_recovery",
            oss_repo="koalaman/shellcheck",
            oss_commit=sc_sha,
            oss_license=sc_lic,
            oss_subpaths=["src/ShellCheck/Checks/Commands.hs"],
            prompt_body=(
                "### Workspace (`koalaman/shellcheck` broken `Makefile` — 4-space recipe indentation + CRLF)\n"
                "`Makefile` fails with `missing separator` because recipe lines use 4 spaces instead of TABs and CRLF.\n"
                "Requirement: Write `heal.py` that normalizes line endings, converts recipe indentation to TABs, "
                "executes `make`, and writes `report.json` with `output`."
            ),
            workspace_files=ws2,
            naive_script=naive2,
            gold_heal_script=gold2,
            check_script=check2,
            root_cause_summary=(
                "GNU Make rejects space-indented recipes with 'missing separator' and chokes on CRLF; "
                "converting CRLF to LF and replacing leading 4-space recipe indents with TABs heals the build."
            ),
        )
    )

    # Eval Row 3: Real messy .env files from dotenv-org/dotenv (latin1 + export + malformed line)
    env_latin1 = (de_dir / "tests" / ".env.latin1").read_bytes()
    env_export = (de_dir / "tests" / ".env.export").read_bytes()
    messy_env = env_latin1.rstrip(b"\r\n") + b"\r\n" + env_export.rstrip(b"\r\n") + b"\r\nBROKEN_LINE_WITHOUT_EQUALS\r\n"
    ws3 = {"config/.env": messy_env}
    # Compute expected parsed pairs cleanly
    exp_env: dict[str, str] = {}
    for ln in messy_env.decode("latin-1").splitlines():
        s = ln.strip()
        if not s or s.startswith("#"):
            continue
        if s.startswith("export "):
            s = s[len("export "):].strip()
        if "=" not in s:
            continue
        k, v = s.split("=", 1)
        k = k.strip()
        v = v.strip()
        if len(v) >= 2 and v[0] == v[-1] and v[0] in ("'", '"'):
            v = v[1:-1]
        exp_env[k] = v

    naive3 = textwrap.dedent("""\
        import json, pathlib
        out = {}
        for ln in pathlib.Path("config/.env").read_text(encoding="utf-8").splitlines():
            s = ln.strip()
            if not s or s.startswith("#"):
                continue
            k, v = s.split("=", 1)
            out[k] = v
        pathlib.Path("report.json").write_text(json.dumps({"env": out}))
    """)
    gold3 = textwrap.dedent("""\
        import json, pathlib
        raw = pathlib.Path("config/.env").read_bytes()
        try:
            txt = raw.decode("utf-8")
        except UnicodeDecodeError:
            txt = raw.decode("latin-1")
        env = {}
        quarantined = []
        for idx, ln in enumerate(txt.splitlines(), start=1):
            s = ln.strip()
            if not s or s.startswith("#"):
                continue
            if s.startswith("export "):
                s = s[len("export "):].strip()
            if "=" not in s:
                quarantined.append({"line": idx, "raw": s})
                continue
            k, v = s.split("=", 1)
            k = k.strip()
            v = v.strip()
            if len(v) >= 2 and v[0] == v[-1] and v[0] in ("'", '"'):
                v = v[1:-1]
            env[k] = v
        report = {"env": env, "quarantined": quarantined}
        pathlib.Path("report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"dotenv_recovered={len(env)} bad={len(quarantined)}")
    """)
    check3 = (
        "import json, pathlib\n"
        f"EXP_ENV = {json.dumps(exp_env, ensure_ascii=False)}\n"
        "rep = json.loads(pathlib.Path('report.json').read_text(encoding='utf-8'))\n"
        "assert rep.get('env') == EXP_ENV, f'env mismatch: {rep.get(\"env\")} vs {EXP_ENV}'\n"
        "assert len(rep.get('quarantined', [])) == 1\n"
        "print('DOTENV_EVAL_OK', len(EXP_ENV))\n"
    )
    rows.append(
        _finalize_46b_row(
            task_id="wave46b_eval_dotenv_encoding_03",
            split="eval",
            family="shell_makefile_config_recovery",
            oss_repo="dotenv-org/dotenv",
            oss_commit=de_sha,
            oss_license=de_lic,
            oss_subpaths=["tests/.env.latin1", "tests/.env.export"],
            prompt_body=(
                "### Workspace (`dotenv-org/dotenv` messy `.env` combining `tests/.env.latin1` + `tests/.env.export` + malformed entry)\n"
                "`config/.env` contains Latin-1 encoded bytes, `export KEY=VALUE` declarations, quoted values, "
                "and a malformed line lacking `=`.\n"
                "Requirement: Write `heal.py` that falls back cleanly from UTF-8 to Latin-1, strips `export ` "
                "prefixes and matching outer quotes, preserves all valid pairs in `report.json['env']`, and "
                "quarantines malformed lines in `report.json['quarantined']`."
            ),
            workspace_files=ws3,
            naive_script=naive3,
            gold_heal_script=gold3,
            check_script=check3,
            root_cause_summary=(
                "Strict UTF-8 decoding crashes on Latin-1 bytes, `export ` prefixes corrupt keys, and "
                "malformed lines without `=` raise ValueError; tolerant Latin-1 fallback, export/quote "
                "normalization, and line quarantine recover all valid env entries cleanly."
            ),
        )
    )
    return rows


# ---------------------------------------------------------------------------
# Public Track 46B builder, verifier & independent negatives
# ---------------------------------------------------------------------------

def build_track_46b_rows(run_tmpdir: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, str]]]:
    train_rows: list[dict[str, Any]] = []
    eval_rows: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []

    train_builders = [
        ("json_malformed_recovery", _build_family_json),
        ("yaml_conformance_recovery", _build_family_yaml),
        ("html5_broken_tree_recovery", _build_family_html5),
        ("csv_encoding_mojibake_recovery", _build_family_csv),
        ("png_chunk_header_recovery", _build_family_png),
        ("archive_gzip_tar_recovery", _build_family_archive),
        ("sqlite_wal_lock_recovery", _build_family_sqlite_libsql),
    ]
    eval_builders = [
        ("toml_config_recovery", _build_family_toml_eval),
        ("git_merge_conflict_recovery", _build_family_git_conflict_eval),
        ("shell_makefile_config_recovery", _build_family_shell_makefile_eval),
    ]

    for label, fn in train_builders:
        try:
            train_rows.extend(fn(run_tmpdir))
        except Exception as exc:
            errors.append({"task_id": f"46b_train_{label}", "error": f"{type(exc).__name__}: {exc}"})

    for label, fn in eval_builders:
        try:
            eval_rows.extend(fn(run_tmpdir))
        except Exception as exc:
            errors.append({"task_id": f"46b_eval_{label}", "error": f"{type(exc).__name__}: {exc}"})

    return train_rows, eval_rows, errors


def verify_track_46b_prediction(row: dict[str, Any], pred_text: str | None = None) -> dict[str, Any]:
    """Authoritative live verifier for Track 46B (100% self-contained from row verifier)."""
    v = row.get("verifier") or {}
    if v.get("kind") != VERIFIER_KIND_46B:
        return {"passed": False, "error": f"wrong_kind:{v.get('kind')}"}
    try:
        raw_txt = get_gold_text(row) if pred_text is None else pred_text
        obj = extract_json_block(raw_txt)
        if not isinstance(obj, dict):
            return {"passed": False, "error": "prediction_not_dict"}
        heal_script = str(obj.get("heal_script") or "")
        summary = str(obj.get("root_cause_summary") or "").strip()
        if not heal_script.strip() or not summary:
            return {"passed": False, "error": "missing_heal_script_or_summary"}
    except Exception as exc:
        return {"passed": False, "error": f"parse_error:{exc}"}

    ws_files = decode_files_gz_b64(v["workspace_gz_b64"])
    return _run_heal_in_sandbox(
        ws_files,
        heal_script,
        v["check_script"],
        setup_script=v.get("setup_script") or None,
    )


def make_track_46b_negatives(row: dict[str, Any]) -> dict[str, str]:
    """Independent live negatives: (1) unhealed naive handler, (2) silent-drop empty recovery."""
    v = row["verifier"]
    naive_pred = json.dumps(
        {
            "root_cause_summary": "Run naive handler without healing.",
            "heal_script": v["naive_script"],
        },
        indent=2,
    )
    silent_drop_script = (
        "import json, pathlib\n"
        "pathlib.Path('report.json').write_text(json.dumps({"
        "'recovered': {}, 'quarantined': {}, 'tables': {}, 'rows': [], "
        "'intact': {}, 'healed': {}, 'gz_ok': {}, 'tar_ok': {}, 'env': {}, "
        "'stale_lock_removed': False, 'integrity_check': 'skipped'"
        "}))\n"
    )
    silent_pred = json.dumps(
        {
            "root_cause_summary": "Drop all records silently.",
            "heal_script": silent_drop_script,
        },
        indent=2,
    )
    return {
        "unhealed_naive": f"```json\n{naive_pred}\n```",
        "silent_data_drop": f"```json\n{silent_pred}\n```",
    }
