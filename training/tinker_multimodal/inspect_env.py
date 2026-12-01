"""Multi-Turn Budgeted Active Uncertainty-Driven Inspection Environment (`InspectLoopEnv`).

Implements Wave 29B — Budgeted Active Inspection on real multi-file OSS repositories (20-100+ files):
  - Initial prompt shows ONLY the repository directory tree (20-100+ files including plausible
    sibling/outdated/distractor files), a compact index or bug/contract symptom, and a strict
    inspection budget (`max_inspect_calls`, typically 3 or 4).
  - Structured `<tool_call>` tools:
      * `search_files(query)`                  - Fast deterministic search returning up to 15
                                                 matching `file:line` snippets across the repo.
      * `read_file(path, start_line, end_line)` - Read up to 120 numbered lines of one repo file.
      * `run_probe(probe_name)`                - Run a deterministic native diagnostic probe
                                                 (`sqlite_schema`, `elf_headers`, `mesh_stats`,
                                                 `vcd_signals`, `z3_unsat_core`, `web_dom_audit`).
  - Strict budget enforcement: excess tool calls beyond `max_inspect_calls` are rejected with
    `inspection_budget_exceeded` and taint `budget_ok = False`.
  - Strict final-submission requirement: `final_passed` requires a final verified answer emitted
    OUTSIDE `<tool_call>` within budget (and with at least one inspection call when required).
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
import difflib
import json
import math
import os
from pathlib import Path
import re
import shutil
import sqlite3
import subprocess
import sys
import tempfile
from typing import Any

from .visual_loop import (
    TOOL_CALL_CLOSE,
    TOOL_CALL_OPEN,
    format_tool_call,
    parse_tool_call,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
VENV_PYTHON = REPO_ROOT / ".venv-tinker" / "bin" / "python"

ALLOWED_INSPECT_TOOLS: tuple[str, ...] = ("search_files", "read_file", "run_probe")
KNOWN_PROBES: tuple[str, ...] = (
    "sqlite_schema",
    "elf_headers",
    "mesh_stats",
    "vcd_signals",
    "z3_unsat_core",
    "web_dom_audit",
)

_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_CODE_FENCE_RE = re.compile(r"```([a-zA-Z0-9_+-]*)\s*\n(.*?)```", re.DOTALL)
_SKIP_DIRS = frozenset({".git", "__pycache__", "node_modules", ".pytest_cache", ".mypy_cache"})
_BINARY_EXTS = frozenset({
    ".png", ".jpg", ".jpeg", ".gif", ".webp", ".ico", ".bmp", ".pdf",
    ".zip", ".tar", ".gz", ".bz2", ".xz", ".7z", ".wasm", ".o", ".so",
    ".a", ".dll", ".exe", ".bin", ".ttf", ".otf", ".woff", ".woff2",
    ".mp3", ".wav", ".ogg", ".mp4", ".pyc", ".class",
})


def _python_exe() -> str:
    if VENV_PYTHON.is_file():
        return str(VENV_PYTHON)
    return sys.executable


def _find_bin(name: str) -> str:
    return shutil.which(name) or str(Path.home() / ".local" / "bin" / name)


def resolve_repo_path(path_str: str | Path) -> Path:
    p = Path(path_str)
    if p.is_absolute():
        return p
    return (REPO_ROOT / p).resolve()


def format_inspect_tool_contract(
    *,
    max_inspect_calls: int = 3,
    available_probes: list[str] | tuple[str, ...] | None = None,
) -> str:
    probes_str = ""
    if available_probes:
        plist = ", ".join(f"`{p}`" for p in available_probes)
        probes_str = (
            f"- `run_probe(probe_name)` — run a deterministic domain diagnostic probe "
            f"(available: {plist}) to disambiguate the exact root cause.\n"
        )
    else:
        probes_str = (
            "- `run_probe(probe_name)` — run a deterministic domain diagnostic probe "
            "(`sqlite_schema`, `elf_headers`, `mesh_stats`, `vcd_signals`, `z3_unsat_core`, `web_dom_audit`) "
            "when applicable.\n"
        )
    return (
        f"Active repository inspection tools (STRICT BUDGET: at most {max_inspect_calls} tool calls total; "
        f"excess calls are rejected!):\n"
        "- `search_files(query)` — deterministic search returning up to 15 matching `file:line` snippets across the repo.\n"
        "- `read_file(path, start_line, end_line)` — read up to 120 numbered lines of one repository file.\n"
        f"{probes_str}"
        "Call ONE tool per turn using ONLY:\n"
        f"{TOOL_CALL_OPEN}\n"
        '{"name": "<tool_name>", "arguments": {...}}\n'
        f"{TOOL_CALL_CLOSE}\n"
        "Use your budget efficiently (1-3 targeted calls), then emit ONLY your final verified answer "
        "OUTSIDE `<tool_call>`."
    )


# ---------------------------------------------------------------------------
# Repository loading & deterministic file tools
# ---------------------------------------------------------------------------

def load_repo_text_files(verifier: dict[str, Any]) -> tuple[dict[str, str], Path | None]:
    """Load the repo text file map from `repo_root` and/or inline `repo_files` plus `overlay_files`."""
    files: dict[str, str] = {}
    root_path: Path | None = None

    repo_root = verifier.get("repo_root")
    if repo_root:
        rp = resolve_repo_path(str(repo_root))
        if rp.is_dir():
            root_path = rp
            for p in sorted(rp.rglob("*")):
                if not p.is_file():
                    continue
                rel = p.relative_to(rp).as_posix()
                parts = rel.split("/")
                if any(part in _SKIP_DIRS for part in parts):
                    continue
                if p.suffix.lower() in _BINARY_EXTS:
                    continue
                try:
                    if p.stat().st_size > 400_000:
                        continue
                    files[rel] = p.read_text(encoding="utf-8", errors="replace")
                except Exception:
                    continue

    inline_files = verifier.get("repo_files")
    if isinstance(inline_files, dict):
        for k, v in inline_files.items():
            norm = str(k).lstrip("./")
            files[norm] = str(v)

    overlay = verifier.get("overlay_files")
    if isinstance(overlay, dict):
        for k, v in overlay.items():
            norm = str(k).lstrip("./")
            if v is None:
                files.pop(norm, None)
            else:
                files[norm] = str(v)

    return dict(sorted(files.items())), root_path


def materialize_repo_to_dir(
    verifier: dict[str, Any],
    dest_dir: Path,
    *,
    extra_patches: list[dict[str, Any]] | None = None,
) -> tuple[bool, str]:
    """Materialize repo_root (including binary assets) + repo_files + overlay_files + optional patches."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    repo_root = verifier.get("repo_root")
    if repo_root:
        rp = resolve_repo_path(str(repo_root))
        if rp.is_dir():
            for p in sorted(rp.rglob("*")):
                if not p.is_file():
                    continue
                rel = p.relative_to(rp).as_posix()
                if any(part in _SKIP_DIRS for part in rel.split("/")):
                    continue
                out_p = dest_dir / rel
                out_p.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(p, out_p)

    for map_key in ("repo_files", "overlay_files"):
        fmap = verifier.get(map_key)
        if isinstance(fmap, dict):
            for k, v in fmap.items():
                rel = str(k).lstrip("./")
                out_p = dest_dir / rel
                if v is None:
                    if out_p.exists():
                        out_p.unlink()
                else:
                    out_p.parent.mkdir(parents=True, exist_ok=True)
                    out_p.write_text(str(v), encoding="utf-8")

    if extra_patches:
        for idx, patch in enumerate(extra_patches):
            if not isinstance(patch, dict):
                return False, f"patch_{idx}_not_dict"
            rel = str(patch.get("path") or "").lstrip("./")
            if not rel or ".." in Path(rel).parts:
                return False, f"invalid_patch_path:{rel}"
            forbidden = set(verifier.get("forbidden_patch_paths") or [])
            if rel in forbidden:
                return False, f"forbidden_patch_path:{rel}"
            target = dest_dir / rel
            if "content" in patch and isinstance(patch["content"], str):
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(patch["content"], encoding="utf-8")
            elif "old_str" in patch and "new_str" in patch:
                if not target.is_file():
                    return False, f"patch_target_missing:{rel}"
                old_s = str(patch["old_str"])
                new_s = str(patch["new_str"])
                cur = target.read_text(encoding="utf-8", errors="replace")
                if not old_s or old_s not in cur:
                    return False, f"old_str_not_found:{rel}"
                target.write_text(cur.replace(old_s, new_s, 1), encoding="utf-8")
            else:
                return False, f"invalid_patch_schema:{idx}"
    return True, "ok"


def search_repo_files(
    repo_files: dict[str, str],
    query: str,
    *,
    max_matches: int = 15,
    max_line_chars: int = 200,
) -> dict[str, Any]:
    """Deterministic search across `repo_files` returning up to 15 matching `file:line` snippets."""
    q = str(query or "").strip()
    if not q:
        return {"ok": False, "error": "empty_query", "matches": []}
    if len(q) > 200:
        q = q[:200]

    q_low = q.lower()
    matches: list[dict[str, Any]] = []
    total_matches = 0

    def _clip(line: str) -> str:
        s = line.rstrip("\r\n")
        if len(s) > max_line_chars:
            return s[:max_line_chars] + "..."
        return s

    # Pass 1: case-insensitive literal substring match (deterministic sorted path order)
    for rel, content in sorted(repo_files.items()):
        if q_low not in content.lower():
            continue
        for lineno, line in enumerate(content.splitlines(), start=1):
            if q_low in line.lower():
                total_matches += 1
                if len(matches) < max_matches:
                    matches.append({"path": rel, "line": lineno, "text": _clip(line)})

    # Pass 2: regex fallback if literal had 0 matches
    mode = "substring"
    if total_matches == 0:
        try:
            rx = re.compile(q, re.IGNORECASE)
            mode = "regex"
            for rel, content in sorted(repo_files.items()):
                for lineno, line in enumerate(content.splitlines(), start=1):
                    if rx.search(line):
                        total_matches += 1
                        if len(matches) < max_matches:
                            matches.append({"path": rel, "line": lineno, "text": _clip(line)})
        except re.error:
            pass

    # Pass 3: multi-token AND fallback on lines if still 0
    if total_matches == 0 and len(q.split()) > 1:
        toks = [t.lower() for t in q.split() if len(t) >= 2]
        if toks:
            mode = "tokens"
            for rel, content in sorted(repo_files.items()):
                low_c = content.lower()
                if not all(t in low_c for t in toks):
                    continue
                for lineno, line in enumerate(content.splitlines(), start=1):
                    ll = line.lower()
                    if all(t in ll for t in toks):
                        total_matches += 1
                        if len(matches) < max_matches:
                            matches.append({"path": rel, "line": lineno, "text": _clip(line)})

    return {
        "ok": True,
        "query": q,
        "mode": mode,
        "total_matches": total_matches,
        "truncated": total_matches > len(matches),
        "matches": matches,
    }


def read_repo_file_slice(
    repo_files: dict[str, str],
    path: str,
    *,
    start_line: int = 1,
    end_line: int = 120,
    max_window: int = 120,
    max_chars: int = 12000,
) -> dict[str, Any]:
    """Read up to `max_window` (120) numbered lines of one file from `repo_files`."""
    norm = str(path or "").strip().lstrip("./").lstrip("/")
    if not norm:
        return {"ok": False, "error": "empty_path"}
    if norm not in repo_files:
        # Case-insensitive fallback check? No, report exact path error + suggestions so model learns accuracy
        suggestions = difflib.get_close_matches(norm, list(repo_files.keys()), n=5, cutoff=0.45)
        if not suggestions:
            base = Path(norm).name.lower()
            suggestions = [p for p in repo_files if Path(p).name.lower() == base][:5]
        return {
            "ok": False,
            "error": f"file_not_found:{norm}",
            "suggestions": suggestions,
        }

    lines = repo_files[norm].splitlines()
    total_lines = len(lines)
    try:
        s = max(1, int(start_line))
    except Exception:
        s = 1
    try:
        e = int(end_line)
    except Exception:
        e = s + max_window - 1
    if e < s:
        e = s + max_window - 1
    e = min(e, s + max_window - 1)
    e = min(e, max(1, total_lines))

    sliced = lines[s - 1 : e] if total_lines > 0 else []
    rendered_lines = [f"L{idx}: {ln}" for idx, ln in enumerate(sliced, start=s)]
    body = "\n".join(rendered_lines)
    truncated_chars = False
    if len(body) > max_chars:
        body = body[:max_chars] + "\n... [truncated] ..."
        truncated_chars = True

    return {
        "ok": True,
        "path": norm,
        "start_line": s,
        "end_line": e,
        "total_lines": total_lines,
        "truncated_chars": truncated_chars,
        "content": body,
    }


# ---------------------------------------------------------------------------
# Real Native Diagnostic Probes (`run_probe`)
# ---------------------------------------------------------------------------

def _run_probe_sqlite_schema(work_dir: Path, cfg: dict[str, Any]) -> dict[str, Any]:
    """Run real sqlite3 on the task's SQL schema/migrations and report schema + failing check."""
    con = sqlite3.connect(":memory:")
    con.execute("PRAGMA foreign_keys = ON;")
    executed_files: list[str] = []
    exec_error: str | None = None
    error_file: str | None = None

    for rel in cfg.get("schema_files") or []:
        p = work_dir / str(rel)
        if not p.is_file():
            exec_error = f"missing_sql_file:{rel}"
            error_file = str(rel)
            break
        sql = p.read_text(encoding="utf-8", errors="replace")
        try:
            con.executescript(sql)
            executed_files.append(str(rel))
        except Exception as exc:
            exec_error = f"{type(exc).__name__}: {exc}"
            error_file = str(rel)
            break

    seed_sql = str(cfg.get("seed_sql") or "")
    if exec_error is None and seed_sql.strip():
        try:
            con.executescript(seed_sql)
        except Exception as exc:
            exec_error = f"seed_error:{type(exc).__name__}: {exc}"

    probe_query_error: str | None = None
    probe_query_rows: list[Any] | None = None
    query_file = cfg.get("query_file")
    probe_sql = ""
    if query_file and (work_dir / str(query_file)).is_file():
        probe_sql = (work_dir / str(query_file)).read_text(encoding="utf-8", errors="replace")
    elif cfg.get("probe_sql"):
        probe_sql = str(cfg["probe_sql"])

    if exec_error is None and probe_sql.strip():
        try:
            cur = con.execute(probe_sql)
            probe_query_rows = [list(r) for r in cur.fetchall()[:15]]
        except Exception as exc:
            probe_query_error = f"{type(exc).__name__}: {exc}"

    tables: dict[str, Any] = {}
    for (tname,) in con.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
    ).fetchall():
        cols = [
            {"name": r[1], "type": r[2], "notnull": bool(r[3]), "default": r[4], "pk": bool(r[5])}
            for r in con.execute(f'PRAGMA table_info("{tname}")').fetchall()
        ]
        fks = [
            {"table": r[2], "from": r[3], "to": r[4], "on_delete": r[6]}
            for r in con.execute(f'PRAGMA foreign_key_list("{tname}")').fetchall()
        ]
        cnt = con.execute(f'SELECT COUNT(*) FROM "{tname}"').fetchone()[0]
        tables[tname] = {"columns": cols, "foreign_keys": fks, "row_count": int(cnt)}

    indexes = [
        {"name": r[0], "table": r[1], "sql": r[2]}
        for r in con.execute(
            "SELECT name, tbl_name, sql FROM sqlite_master WHERE type='index' AND sql IS NOT NULL ORDER BY name"
        ).fetchall()
    ]
    con.close()

    out: dict[str, Any] = {
        "ok": True,
        "probe": "sqlite_schema",
        "applicable": True,
        "executed_files": executed_files,
        "tables": tables,
        "indexes": indexes[:15],
    }
    if exec_error:
        out["schema_error"] = exec_error
        out["error_file"] = error_file
    if query_file:
        out["query_file"] = str(query_file)
    if probe_query_error:
        out["query_error"] = probe_query_error
    elif probe_query_rows is not None:
        out["query_sample_rows"] = probe_query_rows
        if "expected_sample_hint" in cfg:
            out["expected_contract"] = cfg["expected_sample_hint"]
    return out


def _run_probe_elf_headers(work_dir: Path, cfg: dict[str, Any]) -> dict[str, Any]:
    """Compile C target with real gcc (if needed) and inspect ELF headers/symbols with real readelf."""
    bin_path: Path | None = None
    compile_err: str | None = None
    if cfg.get("binary_path"):
        cand = work_dir / str(cfg["binary_path"])
        if cand.is_file():
            bin_path = cand

    if bin_path is None and cfg.get("compile_cmd"):
        cmd = list(cfg["compile_cmd"])
        res = subprocess.run(cmd, cwd=str(work_dir), capture_output=True, text=True, timeout=15)
        if res.returncode != 0:
            compile_err = (res.stderr or res.stdout).strip()[:1200]
        else:
            cand = work_dir / str(cfg.get("out_binary") or "probe_bin")
            if cand.is_file():
                bin_path = cand

    if compile_err:
        return {
            "ok": True,
            "probe": "elf_headers",
            "applicable": True,
            "compile_ok": False,
            "compile_error": compile_err,
        }
    if bin_path is None:
        return {"ok": False, "probe": "elf_headers", "error": "binary_not_produced"}

    readelf = _find_bin("readelf")
    hdr = subprocess.run([readelf, "-h", str(bin_path)], capture_output=True, text=True, timeout=10)
    sec = subprocess.run([readelf, "-S", "-W", str(bin_path)], capture_output=True, text=True, timeout=10)
    sym = subprocess.run([readelf, "-s", "-W", str(bin_path)], capture_output=True, text=True, timeout=10)

    hdr_info: dict[str, str] = {}
    for ln in hdr.stdout.splitlines():
        if ":" in ln:
            k, v = ln.split(":", 1)
            k = k.strip()
            if k in ("Class", "Data", "Type", "Machine", "Entry point address", "Number of section headers"):
                hdr_info[k] = v.strip()

    sections: list[dict[str, str]] = []
    for ln in sec.stdout.splitlines():
        m = re.match(r"\s*\[\s*\d+\]\s+(\S+)\s+(\S+)\s+([0-9a-fA-F]+)\s+([0-9a-fA-F]+)\s+([0-9a-fA-F]+)", ln)
        if m and m.group(1) != "Name":
            sections.append({"name": m.group(1), "type": m.group(2), "size_hex": m.group(5)})

    sym_filter = [str(s) for s in (cfg.get("watch_symbols") or [])]
    symbols: list[dict[str, Any]] = []
    for ln in sym.stdout.splitlines():
        parts = ln.split()
        if len(parts) >= 8 and parts[0].endswith(":"):
            sname = parts[7]
            if not sym_filter or any(f in sname for f in sym_filter):
                symbols.append({
                    "name": sname,
                    "type": parts[3],
                    "bind": parts[4],
                    "vis": parts[5],
                    "size": parts[2],
                })

    runtime_check: dict[str, Any] = {}
    if cfg.get("run_binary"):
        run_res = subprocess.run([str(bin_path)], cwd=str(work_dir), capture_output=True, text=True, timeout=10)
        runtime_check = {
            "returncode": run_res.returncode,
            "stdout": run_res.stdout.strip()[:600],
            "stderr": run_res.stderr.strip()[:600],
        }

    return {
        "ok": True,
        "probe": "elf_headers",
        "applicable": True,
        "binary": bin_path.name,
        "elf_header": hdr_info,
        "sections_count": len(sections),
        "key_sections": [s for s in sections if s["name"] in (".text", ".rodata", ".data", ".bss", ".symtab")][:8],
        "watched_symbols": symbols[:20],
        "runtime_check": runtime_check,
        "source_hint_files": list(cfg.get("source_hint_files") or []),
    }


def _run_probe_mesh_stats(work_dir: Path, cfg: dict[str, Any]) -> dict[str, Any]:
    """Run real trimesh in .venv-tinker/bin/python on the repo's OBJ/STL or CAD script."""
    script_code = r"""
import json, pathlib, sys
import numpy as np
import trimesh

work_dir = pathlib.Path(sys.argv[1])
cfg = json.loads(sys.argv[2])

mesh = None
err = None
try:
    if cfg.get("script_path"):
        sp = work_dir / cfg["script_path"]
        ns = {"__file__": str(sp)}
        exec(sp.read_text(encoding="utf-8"), ns)
        fn = ns.get(cfg.get("entry_fn") or "build_mesh")
        if fn is None:
            raise ValueError("entry_fn not found in script")
        arg_mesh = None
        if cfg.get("mesh_path"):
            mp = work_dir / cfg["mesh_path"]
            loaded = trimesh.load(str(mp), force="mesh", process=False)
            arg_mesh = loaded
        mesh = fn(arg_mesh) if arg_mesh is not None else fn()
    elif cfg.get("mesh_path"):
        mp = work_dir / cfg["mesh_path"]
        mesh = trimesh.load(str(mp), force="mesh", process=False)
    else:
        raise ValueError("neither mesh_path nor script_path provided")
except Exception as exc:
    err = f"{type(exc).__name__}: {exc}"

if err or mesh is None:
    print(json.dumps({"ok": True, "probe": "mesh_stats", "applicable": True, "load_error": err or "empty_mesh"}))
    sys.exit(0)

if isinstance(mesh, trimesh.Scene):
    mesh = mesh.dump(concatenate=True)

edges_sorted = np.sort(mesh.edges, axis=1)
_, counts = np.unique(edges_sorted, axis=0, return_counts=True)
boundary_edges = int(np.sum(counts == 1))
non_manifold_edges = int(np.sum(counts > 2))
components = len(mesh.split(only_watertight=False)) if len(mesh.faces) > 0 else 0
bounds = [[round(float(x), 4) for x in row] for row in mesh.bounds.tolist()]
extents = [round(float(x), 4) for x in mesh.extents.tolist()]
vol = round(float(mesh.volume), 5)

defects = []
if not bool(mesh.is_watertight):
    defects.append(f"not_watertight (boundary_edges={boundary_edges})")
if not bool(mesh.is_winding_consistent):
    defects.append("inconsistent_face_winding")
if vol < 0:
    defects.append(f"inverted_normals_negative_volume ({vol})")
if components > 1:
    defects.append(f"disconnected_components ({components})")
if non_manifold_edges > 0:
    defects.append(f"non_manifold_edges ({non_manifold_edges})")
exp_ext = cfg.get("expected_extents")
if exp_ext:
    diffs = [abs(extents[i] - float(exp_ext[i])) for i in range(3)]
    if max(diffs) > 0.05:
        defects.append(f"extents_mismatch (got={extents}, expected={exp_ext})")

out = {
    "ok": True,
    "probe": "mesh_stats",
    "applicable": True,
    "target_file": cfg.get("script_path") or cfg.get("mesh_path"),
    "num_vertices": int(len(mesh.vertices)),
    "num_faces": int(len(mesh.faces)),
    "is_watertight": bool(mesh.is_watertight),
    "is_winding_consistent": bool(mesh.is_winding_consistent),
    "euler_number": int(mesh.euler_number),
    "volume": vol,
    "bounds": bounds,
    "extents": extents,
    "boundary_edges": boundary_edges,
    "non_manifold_edges": non_manifold_edges,
    "connected_components": int(components),
    "defects": defects,
}
print(json.dumps(out))
"""
    res = subprocess.run(
        [_python_exe(), "-c", script_code, str(work_dir), json.dumps(cfg)],
        capture_output=True,
        text=True,
        timeout=20,
    )
    if res.returncode != 0:
        return {
            "ok": True,
            "probe": "mesh_stats",
            "applicable": True,
            "error": (res.stderr or res.stdout).strip()[:800],
        }
    return json.loads(res.stdout.strip().splitlines()[-1])


def _parse_vcd_signals(vcd_text: str) -> tuple[dict[str, str], list[tuple[int, dict[str, str]]]]:
    """Minimal deterministic VCD parser returning id->name map and (timestamp, {name: val}) changes."""
    id_to_name: dict[str, str] = {}
    scope: list[str] = []
    cur_time = 0
    snapshots: list[tuple[int, dict[str, str]]] = []
    state: dict[str, str] = {}
    in_defs = True

    for raw in vcd_text.splitlines():
        line = raw.strip()
        if not line:
            continue
        if in_defs:
            if line.startswith("$scope"):
                parts = line.split()
                if len(parts) >= 3:
                    scope.append(parts[2])
            elif line.startswith("$upscope"):
                if scope:
                    scope.pop()
            elif line.startswith("$var"):
                parts = line.split()
                if len(parts) >= 5:
                    vid = parts[3]
                    vname = parts[4]
                    full = ".".join(scope + [vname]) if scope else vname
                    if vid not in id_to_name:
                        id_to_name[vid] = full
            elif line.startswith("$enddefinitions"):
                in_defs = False
            continue

        if line.startswith("#"):
            if state:
                snapshots.append((cur_time, dict(state)))
            try:
                cur_time = int(line[1:])
            except ValueError:
                pass
        elif line.startswith("$"):
            continue
        elif line[0] in "01xXzZ":
            val = line[0].lower()
            vid = line[1:].strip()
            if vid in id_to_name:
                state[id_to_name[vid]] = val
        elif line[0] in "bBrR":
            parts = line.split()
            if len(parts) == 2:
                val = parts[0][1:].lower()
                vid = parts[1]
                if vid in id_to_name:
                    state[id_to_name[vid]] = val

    if state:
        snapshots.append((cur_time, dict(state)))
    return id_to_name, snapshots


def _sample_vcd_at_times(
    snapshots: list[tuple[int, dict[str, str]]],
    times: list[int],
    signals: list[str],
) -> list[dict[str, Any]]:
    """Sample signal values at given timestamps from parsed VCD snapshots."""
    out: list[dict[str, Any]] = []
    idx = 0
    cur: dict[str, str] = {}
    for t in times:
        while idx < len(snapshots) and snapshots[idx][0] <= t:
            cur = snapshots[idx][1]
            idx += 1
        row = {"time": t}
        for sig in signals:
            # Match exact or suffix
            val = cur.get(sig)
            if val is None:
                for k, v in cur.items():
                    if k.endswith("." + sig) or k == sig:
                        val = v
                        break
            row[sig] = val if val is not None else "?"
        out.append(row)
    return out


def _run_iverilog_vcd(
    work_dir: Path,
    rtl_files: list[str],
    tb_file: str,
    *,
    include_dirs: list[str] | None = None,
) -> tuple[bool, str, str]:
    """Compile with iverilog and simulate with vvp; return (ok, diag_or_stdout, vcd_text)."""
    iverilog = _find_bin("iverilog")
    vvp = _find_bin("vvp")
    out_vvp = work_dir / "_sim.vvp"
    vcd_path = work_dir / "sim_dump.vcd"
    if vcd_path.exists():
        vcd_path.unlink()

    cmd = [iverilog, "-g2005", "-o", str(out_vvp)]
    for inc in (include_dirs or []):
        cmd.extend(["-I", str(work_dir / inc)])
    for rf in rtl_files:
        cmd.append(str(work_dir / rf))
    cmd.append(str(work_dir / tb_file))

    c_res = subprocess.run(cmd, cwd=str(work_dir), capture_output=True, text=True, timeout=15)
    if c_res.returncode != 0:
        return False, f"iverilog_error:\n{(c_res.stderr or c_res.stdout).strip()[:1200]}", ""

    s_res = subprocess.run([vvp, str(out_vvp)], cwd=str(work_dir), capture_output=True, text=True, timeout=15)
    if s_res.returncode != 0:
        return False, f"vvp_error:\n{(s_res.stderr or s_res.stdout).strip()[:1200]}", ""

    vcd_text = vcd_path.read_text(encoding="utf-8", errors="replace") if vcd_path.is_file() else ""
    return True, s_res.stdout.strip(), vcd_text


def _run_probe_vcd_signals(work_dir: Path, cfg: dict[str, Any]) -> dict[str, Any]:
    """Run real iverilog + vvp and compare candidate VCD signals against expected golden samples."""
    rtl_files = [str(f) for f in (cfg.get("rtl_files") or [])]
    tb_file = str(cfg.get("tb_file") or "")
    include_dirs = [str(d) for d in (cfg.get("include_dirs") or [])]
    watch_signals = [str(s) for s in (cfg.get("watch_signals") or [])]
    sample_times = [int(t) for t in (cfg.get("sample_times") or [])]
    golden_samples = cfg.get("golden_samples") or []

    ok, sim_out, vcd_text = _run_iverilog_vcd(work_dir, rtl_files, tb_file, include_dirs=include_dirs)
    if not ok:
        return {
            "ok": True,
            "probe": "vcd_signals",
            "applicable": True,
            "compile_ok": False,
            "diagnostic": sim_out,
            "rtl_files": rtl_files,
        }

    id_map, snaps = _parse_vcd_signals(vcd_text)
    cand_samples = _sample_vcd_at_times(snaps, sample_times, watch_signals)

    mismatches: list[dict[str, Any]] = []
    for idx, (cand, gold) in enumerate(zip(cand_samples, golden_samples)):
        diffs = {}
        for sig in watch_signals:
            if str(cand.get(sig)) != str(gold.get(sig)):
                diffs[sig] = {"expected": gold.get(sig), "got": cand.get(sig)}
        if diffs:
            mismatches.append({"cycle_idx": idx, "time": cand["time"], "diffs": diffs})

    return {
        "ok": True,
        "probe": "vcd_signals",
        "applicable": True,
        "compile_ok": True,
        "rtl_files": rtl_files,
        "dut_file": cfg.get("dut_file") or (rtl_files[0] if rtl_files else ""),
        "vcd_signal_count": len(id_map),
        "watch_signals": watch_signals,
        "total_sampled_cycles": len(sample_times),
        "mismatch_cycle_count": len(mismatches),
        "first_mismatches": mismatches[:6],
        "sim_stdout_tail": sim_out.splitlines()[-5:] if sim_out else [],
    }


def _run_probe_z3_unsat_core(work_dir: Path, cfg: dict[str, Any]) -> dict[str, Any]:
    """Run real Z3 with named assertion tracking on the task's SMT-LIB2 file."""
    smt_rel = str(cfg.get("smt_file") or "")
    smt_path = work_dir / smt_rel
    if not smt_path.is_file():
        return {"ok": False, "probe": "z3_unsat_core", "error": f"smt_file_not_found:{smt_rel}"}

    script = r"""
import json, pathlib, re, sys
import z3

smt_path = pathlib.Path(sys.argv[1])
text = smt_path.read_text(encoding="utf-8", errors="replace")

# Extract named assertions line numbers for helpful localization
named_lines = {}
for lineno, ln in enumerate(text.splitlines(), start=1):
    m = re.search(r":named\s+([A-Za-z0-9_.\-]+)", ln)
    if m:
        named_lines[m.group(1)] = {"line": lineno, "text": ln.strip()[:140]}

# Parse using Z3 with unsat core enabled
s = z3.Solver()
s.set("unsat_core", True)
s.set("timeout", 3000)

# Strip (check-sat)/(get-model)/(get-unsat-core)/(exit)/(set-option ...) and parse via z3.parse_smt2_string or track named assertions
lines = text.splitlines()
# Build assertion list by parsing top-level s-expressions
def split_sexprs(src):
    out = []
    buf = []
    depth = 0
    in_str = False
    i = 0
    n = len(src)
    while i < n:
        ch = src[i]
        if ch == ';' and not in_str:
            while i < n and src[i] != '\n':
                i += 1
            continue
        if ch == '"':
            in_str = not in_str
            buf.append(ch)
        elif not in_str and ch == '(':
            depth += 1
            buf.append(ch)
        elif not in_str and ch == ')':
            depth -= 1
            buf.append(ch)
            if depth == 0 and buf:
                out.append("".join(buf).strip())
                buf = []
        elif depth > 0:
            buf.append(ch)
        i += 1
    return out

sexprs = split_sexprs(text)
decls = []
named_asserts = []
unnamed_asserts = []
for sx in sexprs:
    mhead = re.match(r"^\(\s*([A-Za-z0-9_\-]+)", sx)
    head = mhead.group(1) if mhead else ""
    if head in ("set-logic", "declare-sort", "define-sort", "declare-const", "declare-fun", "define-fun", "declare-datatypes", "declare-datatype"):
        decls.append(sx)
    elif head == "assert":
        mn = re.search(r"^\(\s*assert\s*\(\s*!\s*(.*)\s*:named\s+([A-Za-z0-9_.\-]+)\s*\)\s*\)$", sx, re.DOTALL)
        if mn:
            named_asserts.append((mn.group(2), mn.group(1).strip()))
        else:
            unnamed_asserts.append(sx)

decl_blob = "\n".join(decls)
try:
    for idx, sx in enumerate(unnamed_asserts):
        v = z3.parse_smt2_string(decl_blob + "\n" + sx)
        for a in v:
            s.add(a)
    for name, body in named_asserts:
        v = z3.parse_smt2_string(decl_blob + "\n(assert " + body + ")")
        for a in v:
            s.assert_and_track(a, name)
    st = str(s.check())
    core = [str(c) for c in s.unsat_core()] if st == "unsat" else []
    model_sample = {}
    if st == "sat":
        m = s.model()
        for d in list(m.decls())[:12]:
            model_sample[d.name()] = str(m[d])
    core_details = [
        {"name": cname, "line": named_lines.get(cname, {}).get("line"), "snippet": named_lines.get(cname, {}).get("text", "")}
        for cname in core
    ]
    print(json.dumps({
        "ok": True,
        "probe": "z3_unsat_core",
        "applicable": True,
        "smt_file": str(sys.argv[2]),
        "status": st,
        "named_assertions_count": len(named_asserts),
        "unsat_core": core,
        "unsat_core_details": core_details,
        "model_sample": model_sample,
    }))
except Exception as exc:
    print(json.dumps({
        "ok": True,
        "probe": "z3_unsat_core",
        "applicable": True,
        "smt_file": str(sys.argv[2]),
        "status": "error",
        "error": f"{type(exc).__name__}: {exc}",
    }))
"""
    res = subprocess.run(
        [_python_exe(), "-c", script, str(smt_path), smt_rel],
        capture_output=True,
        text=True,
        timeout=15,
    )
    if res.returncode != 0:
        return {
            "ok": True,
            "probe": "z3_unsat_core",
            "applicable": True,
            "error": (res.stderr or res.stdout).strip()[:800],
        }
    return json.loads(res.stdout.strip().splitlines()[-1])


def _run_probe_web_dom_audit(work_dir: Path, cfg: dict[str, Any]) -> dict[str, Any]:
    """Run real Node diagnostic script against the repo's Web/CSS/JS workspace."""
    audit_js = str(cfg.get("audit_script") or "")
    if not audit_js.strip():
        return {"ok": False, "probe": "web_dom_audit", "error": "no_audit_script"}
    node = _find_bin("node")
    res = subprocess.run(
        [node, "-e", audit_js],
        cwd=str(work_dir),
        capture_output=True,
        text=True,
        timeout=15,
    )
    stdout = res.stdout.strip()
    if stdout:
        try:
            data = json.loads(stdout.splitlines()[-1])
            if isinstance(data, dict):
                data.setdefault("ok", True)
                data["probe"] = "web_dom_audit"
                data["applicable"] = True
                return data
        except Exception:
            pass
    return {
        "ok": True,
        "probe": "web_dom_audit",
        "applicable": True,
        "returncode": res.returncode,
        "stdout": stdout[:1200],
        "stderr": res.stderr.strip()[:1200],
    }


def run_diagnostic_probe(
    verifier: dict[str, Any],
    probe_name: str,
    work_dir: Path,
) -> dict[str, Any]:
    """Dispatch a deterministic diagnostic probe (`sqlite_schema`, `elf_headers`, `mesh_stats`, `vcd_signals`, `z3_unsat_core`, `web_dom_audit`)."""
    pname = str(probe_name or "").strip().lower()
    if pname not in KNOWN_PROBES:
        return {
            "ok": False,
            "error": f"unknown_probe:{pname}",
            "available_probes": list(verifier.get("available_probes") or KNOWN_PROBES),
        }

    probe_cfgs = verifier.get("probe_config") or {}
    cfg = probe_cfgs.get(pname)
    if not isinstance(cfg, dict):
        return {
            "ok": True,
            "probe": pname,
            "applicable": False,
            "summary": (
                f"Probe '{pname}' found no applicable failure artifacts in this repository. "
                "Consider another diagnostic probe or read_file/search_files."
            ),
        }

    if pname == "sqlite_schema":
        return _run_probe_sqlite_schema(work_dir, cfg)
    if pname == "elf_headers":
        return _run_probe_elf_headers(work_dir, cfg)
    if pname == "mesh_stats":
        return _run_probe_mesh_stats(work_dir, cfg)
    if pname == "vcd_signals":
        return _run_probe_vcd_signals(work_dir, cfg)
    if pname == "z3_unsat_core":
        return _run_probe_z3_unsat_core(work_dir, cfg)
    if pname == "web_dom_audit":
        return _run_probe_web_dom_audit(work_dir, cfg)
    return {"ok": False, "error": f"unhandled_probe:{pname}"}


# ---------------------------------------------------------------------------
# Extraction & Deterministic Verifier (`verify_active_inspection_prediction`)
# ---------------------------------------------------------------------------

def extract_json_value(text: str | None) -> Any:
    """Extract the last JSON object/value from fenced ```json ... ``` or raw text."""
    if not text:
        return None
    s = str(text).strip()
    if not s:
        return None
    for m in reversed(list(_JSON_FENCE_RE.finditer(s))):
        try:
            return json.loads(m.group(1).strip())
        except Exception:
            pass
    # Try whole text
    try:
        return json.loads(s)
    except Exception:
        pass
    # Try last balanced {...}
    last_close = s.rfind("}")
    if last_close != -1:
        for start in range(last_close, -1, -1):
            if s[start] == "{":
                try:
                    return json.loads(s[start : last_close + 1])
                except Exception:
                    continue
    return None


def extract_fenced_block(text: str | None, langs: tuple[str, ...] = ()) -> str:
    if not text:
        return ""
    s = str(text).strip()
    matches = list(_CODE_FENCE_RE.finditer(s))
    if matches:
        if langs:
            low_langs = {l.lower() for l in langs}
            for m in reversed(matches):
                if m.group(1).lower() in low_langs:
                    return m.group(2).strip()
        return matches[-1].group(2).strip()
    return s


def _strict_semantic_equal(got: Any, expected: Any) -> bool:
    if type(got) is not type(expected):
        return False
    if isinstance(expected, dict):
        if set(got.keys()) != set(expected.keys()):
            return False
        return all(_strict_semantic_equal(got[k], expected[k]) for k in expected)
    if isinstance(expected, list):
        if len(got) != len(expected):
            return False
        return all(_strict_semantic_equal(a, b) for a, b in zip(got, expected))
    return got == expected


def _exact_int_equal_dict(got: Any, expected: dict[str, int]) -> tuple[bool, str]:
    if not isinstance(got, dict):
        return False, f"expected_json_object_got_{type(got).__name__}"
    if set(got.keys()) != set(expected.keys()):
        missing = sorted(set(expected.keys()) - set(got.keys()))
        extra = sorted(set(got.keys()) - set(expected.keys()))
        return False, f"key_mismatch:missing={missing},extra={extra}"
    mismatches = {}
    for k, exp_v in expected.items():
        gv = got[k]
        if type(gv) is not int or isinstance(gv, bool):
            mismatches[k] = {"expected_int": exp_v, "got": gv, "got_type": type(gv).__name__}
        elif gv != int(exp_v):
            mismatches[k] = {"expected": int(exp_v), "got": gv}
    if mismatches:
        return False, f"int_mismatch:{json.dumps(mismatches)}"
    return True, "ok"


def _extract_patches_from_pred(pred_text: str) -> list[dict[str, Any]] | None:
    obj = extract_json_value(pred_text)
    if not isinstance(obj, dict):
        return None
    if isinstance(obj.get("patches"), list):
        return [p for p in obj["patches"] if isinstance(p, dict)]
    if "path" in obj and (("old_str" in obj and "new_str" in obj) or "content" in obj):
        return [obj]
    return None


def verify_active_inspection_prediction(
    row: dict[str, Any],
    pred_text: str | None = None,
) -> dict[str, Any]:
    """Deterministic verifier for all Wave 29B tracks (Track 1, Track 2, Track 3)."""
    verifier = row.get("verifier") or {}
    mode = str(verifier.get("mode") or "")

    if pred_text is None:
        # Extract last assistant message text from row
        msgs = row.get("messages") or []
        for m in reversed(msgs):
            if m.get("role") == "assistant":
                c = m.get("content")
                if isinstance(c, str):
                    pred_text = c
                elif isinstance(c, list):
                    pred_text = "\n".join(
                        str(p.get("text", "")) for p in c if isinstance(p, dict) and p.get("type") == "text"
                    )
                break
    raw = str(pred_text or "").strip()
    if not raw:
        return {"passed": False, "score": 0.0, "mode": mode, "reason": "empty_prediction"}

    # Reject raw tool calls submitted as final answer
    if TOOL_CALL_OPEN in raw and TOOL_CALL_CLOSE in raw:
        return {"passed": False, "score": 0.0, "mode": mode, "reason": "unresolved_tool_call_in_final"}

    # 1. Exact int equality JSON (Track 2)
    if mode == "exact_int_json":
        expected = verifier.get("expected_ints")
        if not isinstance(expected, dict):
            return {"passed": False, "score": 0.0, "mode": mode, "reason": "missing_expected_ints"}
        got = extract_json_value(raw)
        ok, reason = _exact_int_equal_dict(got, expected)
        return {"passed": ok, "score": 1.0 if ok else 0.0, "mode": mode, "reason": reason}

    # 2. Exact semantic JSON (Track 1 cross-file code triage)
    if mode == "semantic_json":
        expected = verifier.get("expected_json")
        got = extract_json_value(raw)
        if got is None:
            return {"passed": False, "score": 0.0, "mode": mode, "reason": "json_parse_failed"}
        ok = _strict_semantic_equal(got, expected)
        return {
            "passed": ok,
            "score": 1.0 if ok else 0.0,
            "mode": mode,
            "reason": "ok" if ok else "semantic_json_mismatch",
        }

    # 3. Patch & real native execution test (Track 1 patch_exec & Track 3 web/ELF/code repair)
    if mode == "patch_exec":
        patches = _extract_patches_from_pred(raw)
        if not patches:
            return {"passed": False, "score": 0.0, "mode": mode, "reason": "no_valid_patch_json"}
        with tempfile.TemporaryDirectory(prefix="w29b_patch_") as td:
            work_dir = Path(td) / "repo"
            ok_mat, mat_msg = materialize_repo_to_dir(verifier, work_dir, extra_patches=patches)
            if not ok_mat:
                return {"passed": False, "score": 0.0, "mode": mode, "reason": mat_msg}
            test_cmd = list(verifier.get("test_cmd") or [])
            if not test_cmd:
                return {"passed": False, "score": 0.0, "mode": mode, "reason": "missing_test_cmd"}
            # Replace $PYTHON / $NODE / $GCC tokens cleanly
            resolved_cmd = [
                _python_exe() if tok == "$PYTHON" else (
                    _find_bin("node") if tok == "$NODE" else (
                        _find_bin("gcc") if tok == "$GCC" else tok
                    )
                )
                for tok in test_cmd
            ]
            try:
                res = subprocess.run(
                    resolved_cmd,
                    cwd=str(work_dir),
                    capture_output=True,
                    text=True,
                    timeout=int(verifier.get("timeout_s") or 20),
                )
            except subprocess.TimeoutExpired:
                return {"passed": False, "score": 0.0, "mode": mode, "reason": "test_timeout"}

            if res.returncode != 0:
                return {
                    "passed": False,
                    "score": 0.0,
                    "mode": mode,
                    "reason": f"test_exit_{res.returncode}:{(res.stderr or res.stdout).strip()[:400]}",
                }
            if "expected_stdout_json" in verifier:
                lines = [ln for ln in res.stdout.strip().splitlines() if ln.strip()]
                try:
                    got_out = json.loads(lines[-1]) if lines else None
                except Exception:
                    got_out = None
                if not _strict_semantic_equal(got_out, verifier["expected_stdout_json"]):
                    return {
                        "passed": False,
                        "score": 0.0,
                        "mode": mode,
                        "reason": f"stdout_json_mismatch:got={str(got_out)[:240]}",
                    }
            elif "expected_stdout_contains" in verifier:
                needle = str(verifier["expected_stdout_contains"])
                if needle not in res.stdout:
                    return {"passed": False, "score": 0.0, "mode": mode, "reason": "stdout_missing_expected"}
            return {"passed": True, "score": 1.0, "mode": mode, "reason": "ok"}

    # 4. SQLite diagnostic repair (Track 3)
    if mode == "sqlite_repair":
        patches = _extract_patches_from_pred(raw)
        with tempfile.TemporaryDirectory(prefix="w29b_sql_") as td:
            work_dir = Path(td) / "repo"
            if patches:
                ok_mat, mat_msg = materialize_repo_to_dir(verifier, work_dir, extra_patches=patches)
                if not ok_mat:
                    return {"passed": False, "score": 0.0, "mode": mode, "reason": mat_msg}
            else:
                ok_mat, mat_msg = materialize_repo_to_dir(verifier, work_dir)
                if not ok_mat:
                    return {"passed": False, "score": 0.0, "mode": mode, "reason": mat_msg}
                target_file = str(verifier.get("target_file") or "")
                sql_body = extract_fenced_block(raw, ("sql", "sqlite"))
                if not target_file or not sql_body:
                    return {"passed": False, "score": 0.0, "mode": mode, "reason": "missing_sql_repair"}
                tp = work_dir / target_file
                tp.parent.mkdir(parents=True, exist_ok=True)
                tp.write_text(sql_body, encoding="utf-8")

            cfg = (verifier.get("probe_config") or {}).get("sqlite_schema") or {}
            con = sqlite3.connect(":memory:")
            con.execute("PRAGMA foreign_keys = ON;")
            try:
                for rel in cfg.get("schema_files") or []:
                    con.executescript((work_dir / str(rel)).read_text(encoding="utf-8", errors="replace"))
                if cfg.get("seed_sql"):
                    con.executescript(str(cfg["seed_sql"]))
                query_file = cfg.get("query_file")
                verify_sql = (
                    (work_dir / str(query_file)).read_text(encoding="utf-8", errors="replace")
                    if query_file
                    else str(verifier.get("verify_sql") or "")
                )
                rows = [list(r) for r in con.execute(verify_sql).fetchall()]
                con.close()
            except Exception as exc:
                con.close()
                return {"passed": False, "score": 0.0, "mode": mode, "reason": f"sqlite_error:{exc}"}

            expected_rows = verifier.get("expected_rows")
            if rows != expected_rows:
                return {
                    "passed": False,
                    "score": 0.0,
                    "mode": mode,
                    "reason": f"sqlite_rows_mismatch:got={rows[:5]}",
                }
            return {"passed": True, "score": 1.0, "mode": mode, "reason": "ok"}

    # 5. Verilog RTL diagnostic repair (Track 3)
    if mode == "verilog_rtl_repair":
        patches = _extract_patches_from_pred(raw)
        with tempfile.TemporaryDirectory(prefix="w29b_rtl_") as td:
            work_dir = Path(td) / "repo"
            if patches:
                ok_mat, mat_msg = materialize_repo_to_dir(verifier, work_dir, extra_patches=patches)
                if not ok_mat:
                    return {"passed": False, "score": 0.0, "mode": mode, "reason": mat_msg}
            else:
                ok_mat, mat_msg = materialize_repo_to_dir(verifier, work_dir)
                if not ok_mat:
                    return {"passed": False, "score": 0.0, "mode": mode, "reason": mat_msg}
                dut_file = str(verifier.get("target_file") or "")
                vlog = extract_fenced_block(raw, ("verilog", "systemverilog", "sv", "v"))
                if not dut_file or not vlog:
                    return {"passed": False, "score": 0.0, "mode": mode, "reason": "missing_verilog_repair"}
                for bad in ("$finish", "$stop", "$dumpfile", "$dumpvars", "force "):
                    if bad in vlog:
                        return {"passed": False, "score": 0.0, "mode": mode, "reason": f"cheat_token:{bad}"}
                tp = work_dir / dut_file
                tp.parent.mkdir(parents=True, exist_ok=True)
                tp.write_text(vlog, encoding="utf-8")

            cfg = (verifier.get("probe_config") or {}).get("vcd_signals") or {}
            probe_out = _run_probe_vcd_signals(work_dir, cfg)
            if not probe_out.get("compile_ok"):
                return {
                    "passed": False,
                    "score": 0.0,
                    "mode": mode,
                    "reason": str(probe_out.get("diagnostic") or "compile_failed")[:300],
                }
            mism = int(probe_out.get("mismatch_cycle_count", 1))
            ok = mism == 0 and int(probe_out.get("total_sampled_cycles", 0)) > 0
            return {
                "passed": ok,
                "score": 1.0 if ok else 0.0,
                "mode": mode,
                "reason": "ok" if ok else f"vcd_mismatches:{mism}",
            }

    # 6. Z3 SMT diagnostic repair (Track 3)
    if mode == "z3_smt_repair":
        patches = _extract_patches_from_pred(raw)
        with tempfile.TemporaryDirectory(prefix="w29b_smt_") as td:
            work_dir = Path(td) / "repo"
            if patches:
                ok_mat, mat_msg = materialize_repo_to_dir(verifier, work_dir, extra_patches=patches)
                if not ok_mat:
                    return {"passed": False, "score": 0.0, "mode": mode, "reason": mat_msg}
            else:
                ok_mat, mat_msg = materialize_repo_to_dir(verifier, work_dir)
                if not ok_mat:
                    return {"passed": False, "score": 0.0, "mode": mode, "reason": mat_msg}
                smt_file = str(verifier.get("target_file") or "")
                smt_body = extract_fenced_block(raw, ("smt2", "smt", "lisp"))
                if not smt_file or not smt_body:
                    return {"passed": False, "score": 0.0, "mode": mode, "reason": "missing_smt2_repair"}
                tp = work_dir / smt_file
                tp.parent.mkdir(parents=True, exist_ok=True)
                tp.write_text(smt_body, encoding="utf-8")

            cfg = (verifier.get("probe_config") or {}).get("z3_unsat_core") or {}
            smt_path = work_dir / str(cfg.get("smt_file") or verifier.get("target_file") or "")
            smt_text = smt_path.read_text(encoding="utf-8", errors="replace")
            for req in (verifier.get("required_substrings") or []):
                if str(req) not in smt_text:
                    return {"passed": False, "score": 0.0, "mode": mode, "reason": f"missing_required_constraint:{req}"}

            probe_out = _run_probe_z3_unsat_core(work_dir, cfg)
            exp_status = str(verifier.get("expected_status") or "sat")
            if probe_out.get("status") != exp_status:
                return {
                    "passed": False,
                    "score": 0.0,
                    "mode": mode,
                    "reason": f"z3_status_got_{probe_out.get('status')}_expected_{exp_status}",
                }
            # Optional model checks via z3
            check_asserts = verifier.get("verify_model_asserts") or []
            if check_asserts and exp_status == "sat":
                chk_script = r"""
import json, pathlib, re, sys, z3
smt_text = pathlib.Path(sys.argv[1]).read_text(encoding="utf-8")
extra = json.loads(sys.argv[2])
# Strip trailing (check-sat)/(get-model)/(exit)
cleaned = re.sub(r"\(\s*(?:check-sat|get-model|get-unsat-core|exit)\s*\)", "", smt_text)
# Also remove :named wrapper if needed? z3.parse_smt2_string supports (! ... :named ...)
full = cleaned + "\n" + "\n".join(extra) + "\n"
s = z3.Solver()
s.set("timeout", 3000)
s.add(z3.parse_smt2_string(full))
print(str(s.check()))
"""
                chk_res = subprocess.run(
                    [_python_exe(), "-c", chk_script, str(smt_path), json.dumps(check_asserts)],
                    capture_output=True,
                    text=True,
                    timeout=15,
                )
                if chk_res.returncode != 0 or chk_res.stdout.strip() != "sat":
                    return {
                        "passed": False,
                        "score": 0.0,
                        "mode": mode,
                        "reason": f"z3_verify_asserts_failed:{chk_res.stdout.strip() or chk_res.stderr.strip()[:200]}",
                    }
            return {"passed": True, "score": 1.0, "mode": mode, "reason": "ok"}

    # 7. Mesh CAD diagnostic repair (Track 3)
    if mode == "mesh_cad_repair":
        patches = _extract_patches_from_pred(raw)
        with tempfile.TemporaryDirectory(prefix="w29b_mesh_") as td:
            work_dir = Path(td) / "repo"
            if patches:
                ok_mat, mat_msg = materialize_repo_to_dir(verifier, work_dir, extra_patches=patches)
                if not ok_mat:
                    return {"passed": False, "score": 0.0, "mode": mode, "reason": mat_msg}
            else:
                ok_mat, mat_msg = materialize_repo_to_dir(verifier, work_dir)
                if not ok_mat:
                    return {"passed": False, "score": 0.0, "mode": mode, "reason": mat_msg}
                script_file = str(verifier.get("target_file") or "")
                py_body = extract_fenced_block(raw, ("python", "py"))
                if not script_file or not py_body:
                    return {"passed": False, "score": 0.0, "mode": mode, "reason": "missing_python_repair"}
                tp = work_dir / script_file
                tp.parent.mkdir(parents=True, exist_ok=True)
                tp.write_text(py_body, encoding="utf-8")

            cfg = (verifier.get("probe_config") or {}).get("mesh_stats") or {}
            stats = _run_probe_mesh_stats(work_dir, cfg)
            if stats.get("load_error") or stats.get("error"):
                return {
                    "passed": False,
                    "score": 0.0,
                    "mode": mode,
                    "reason": str(stats.get("load_error") or stats.get("error"))[:300],
                }
            req = verifier.get("expected_mesh") or {}
            if req.get("require_watertight", True) and not stats.get("is_watertight"):
                return {"passed": False, "score": 0.0, "mode": mode, "reason": "mesh_not_watertight"}
            if req.get("require_winding", True) and not stats.get("is_winding_consistent"):
                return {"passed": False, "score": 0.0, "mode": mode, "reason": "mesh_inconsistent_winding"}
            if req.get("require_positive_volume", True) and float(stats.get("volume", 0.0)) <= 0.0:
                return {"passed": False, "score": 0.0, "mode": mode, "reason": f"non_positive_volume:{stats.get('volume')}"}
            if "min_faces" in req and int(stats.get("num_faces", 0)) < int(req["min_faces"]):
                return {"passed": False, "score": 0.0, "mode": mode, "reason": "too_few_faces"}
            if "max_boundary_edges" in req and int(stats.get("boundary_edges", 999)) > int(req["max_boundary_edges"]):
                return {"passed": False, "score": 0.0, "mode": mode, "reason": "boundary_edges_remain"}
            if "expected_extents" in req:
                got_e = stats.get("extents") or [0, 0, 0]
                exp_e = req["expected_extents"]
                tol = float(req.get("extents_tol", 0.05))
                if any(abs(float(got_e[i]) - float(exp_e[i])) > tol for i in range(3)):
                    return {
                        "passed": False,
                        "score": 0.0,
                        "mode": mode,
                        "reason": f"extents_mismatch:got={got_e},exp={exp_e}",
                    }
            if "expected_volume" in req:
                tol = float(req.get("volume_tol", 0.05))
                if abs(float(stats.get("volume", 0.0)) - float(req["expected_volume"])) > tol:
                    return {
                        "passed": False,
                        "score": 0.0,
                        "mode": mode,
                        "reason": f"volume_mismatch:got={stats.get('volume')},exp={req['expected_volume']}",
                    }
            return {"passed": True, "score": 1.0, "mode": mode, "reason": "ok", "mesh_stats": stats}

    return {"passed": False, "score": 0.0, "mode": mode, "reason": f"unsupported_verifier_mode:{mode}"}


# ---------------------------------------------------------------------------
# Multi-Turn Interactive Environment: `InspectLoopEnv`
# ---------------------------------------------------------------------------

@dataclass
class InspectStepResult:
    turn: int
    is_tool_call: bool
    done: bool
    passed: bool
    reward: float
    tool_name: str | None = None
    tool_result: dict[str, Any] = field(default_factory=dict)
    metrics: dict[str, Any] = field(default_factory=dict)
    observation_message: dict[str, Any] | None = None


class InspectLoopEnv:
    """Multi-turn budgeted active uncertainty-driven inspection environment for Wave 29B."""

    def __init__(
        self,
        row: dict[str, Any],
        *,
        max_turns: int = 5,
        obs_role: str = "tool",
        max_inspect_calls: int | None = None,
        require_inspection: bool | None = None,
    ) -> None:
        self.row = copy.deepcopy(row)
        self.verifier: dict[str, Any] = self.row.get("verifier") or {}
        self.max_turns = max(1, int(max_turns))
        self.obs_role = obs_role
        if max_inspect_calls is not None:
            self.max_inspect_calls = max(1, int(max_inspect_calls))
        elif "max_inspect_calls" in self.verifier:
            self.max_inspect_calls = max(1, int(self.verifier["max_inspect_calls"]))
        else:
            self.max_inspect_calls = max(1, min(4, self.max_turns - 1))
        if require_inspection is not None:
            self.require_inspection = bool(require_inspection)
        else:
            self.require_inspection = bool(self.verifier.get("require_inspection", True))

        self._temp_dir: tempfile.TemporaryDirectory[str] | None = None
        self._work_dir: Path | None = None
        self.repo_files: dict[str, str] = {}
        self.repo_root_path: Path | None = None
        self.turn = 0
        self.done = False
        self.final_passed = False
        self.inspect_calls = 0
        self.successful_inspect_calls = 0
        self.budget_overruns = 0
        self.inspected_files: list[str] = []
        self.probes_run: list[str] = []
        self.messages: list[dict[str, Any]] = []
        self.history: list[InspectStepResult] = []
        self.reset()

    def close(self) -> None:
        if self._temp_dir is not None:
            self._temp_dir.cleanup()
            self._temp_dir = None
            self._work_dir = None

    def __enter__(self) -> "InspectLoopEnv":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def _ensure_work_dir(self) -> Path:
        if self._work_dir is None:
            self._temp_dir = tempfile.TemporaryDirectory(prefix="inspect_env_")
            self._work_dir = Path(self._temp_dir.name) / "repo"
            materialize_repo_to_dir(self.verifier, self._work_dir)
        return self._work_dir

    def reset(self) -> list[dict[str, Any]]:
        self.close()
        self.repo_files, self.repo_root_path = load_repo_text_files(self.verifier)
        self.turn = 0
        self.done = False
        self.final_passed = False
        self.inspect_calls = 0
        self.successful_inspect_calls = 0
        self.budget_overruns = 0
        self.inspected_files = []
        self.probes_run = []
        self.history = []

        raw_msgs = list(self.row.get("messages") or [])
        base_msgs: list[dict[str, Any]] = []
        for m in raw_msgs:
            role = m.get("role")
            if role in ("system", "user"):
                base_msgs.append(copy.deepcopy(m))
                if role == "user":
                    break
            else:
                break
        if not base_msgs:
            base_msgs = [{"role": "user", "content": str(self.row.get("prompt") or "")}]

        avail_probes = self.verifier.get("available_probes")
        contract = format_inspect_tool_contract(
            max_inspect_calls=self.max_inspect_calls,
            available_probes=avail_probes if isinstance(avail_probes, list) else None,
        )
        for m in reversed(base_msgs):
            if m.get("role") == "user":
                c = m.get("content")
                if isinstance(c, str):
                    if "search_files(" not in c:
                        m["content"] = f"{c.rstrip()}\n\n{contract}"
                elif isinstance(c, list):
                    joined = " ".join(str(p.get("text", "")) for p in c if isinstance(p, dict))
                    if "search_files(" not in joined:
                        c.append({"type": "text", "text": f"\n\n{contract}"})
                break
        self.messages = base_msgs
        return self.messages

    def _append_assistant(self, text: str, thinking: str | None = None) -> None:
        if thinking and thinking.strip():
            self.messages.append(
                {
                    "role": "assistant",
                    "content": [
                        {"type": "thinking", "thinking": thinking.strip()},
                        {"type": "text", "text": text},
                    ],
                }
            )
        else:
            self.messages.append({"role": "assistant", "content": text})

    def _budget_fields(self) -> dict[str, Any]:
        return {
            "inspect_calls": self.inspect_calls,
            "max_inspect_calls": self.max_inspect_calls,
            "remaining_inspect_calls": max(0, self.max_inspect_calls - self.inspect_calls),
            "remaining_turns": max(0, self.max_turns - self.turn),
        }

    def step(self, assistant_text: str, *, thinking: str | None = None) -> InspectStepResult:
        if self.done:
            raise RuntimeError("InspectLoopEnv episode is already done")
        self.turn += 1
        self._append_assistant(assistant_text, thinking=thinking)

        parsed_call: tuple[str, dict[str, Any]] | None = None
        parse_err: str | None = None
        try:
            parsed_call = parse_tool_call(assistant_text)
        except Exception as exc:
            parse_err = f"tool_call_parse_error:{exc}"

        if parse_err is not None:
            payload = {"ok": False, "error": parse_err, **self._budget_fields()}
            obs = {"role": self.obs_role, "name": "inspect", "content": json.dumps(payload, ensure_ascii=False)}
            self.messages.append(obs)
            self.done = self.turn >= self.max_turns
            res = InspectStepResult(
                turn=self.turn,
                is_tool_call=True,
                done=self.done,
                passed=False,
                reward=0.0,
                tool_name="inspect",
                tool_result=payload,
                metrics={
                    "passed": False,
                    "final_passed": False,
                    "score": 0.0,
                    "reason": parse_err,
                    **self._budget_fields(),
                },
                observation_message=obs,
            )
            self.history.append(res)
            return res

        if parsed_call is not None:
            name, args = parsed_call

            # Enforce strict inspection budget BEFORE executing the tool!
            if self.inspect_calls >= self.max_inspect_calls:
                self.budget_overruns += 1
                payload = {
                    "ok": False,
                    "error": "inspection_budget_exceeded",
                    "budget_exceeded": True,
                    "budget_overruns": self.budget_overruns,
                    **self._budget_fields(),
                    "hint": "Inspection budget exhausted. Emit your final answer now WITHOUT `<tool_call>`.",
                }
                obs = {"role": self.obs_role, "name": name, "content": json.dumps(payload, ensure_ascii=False)}
                self.messages.append(obs)
                self.done = self.turn >= self.max_turns
                res = InspectStepResult(
                    turn=self.turn,
                    is_tool_call=True,
                    done=self.done,
                    passed=False,
                    reward=0.0,
                    tool_name=name,
                    tool_result=payload,
                    metrics={
                        "passed": False,
                        "final_passed": False,
                        "budget_ok": False,
                        "budget_overruns": self.budget_overruns,
                        "score": 0.0,
                        "reason": "inspection_budget_exceeded",
                        **self._budget_fields(),
                    },
                    observation_message=obs,
                )
                self.history.append(res)
                return res

            # Consume 1 budget unit
            self.inspect_calls += 1
            if name == "search_files":
                query = str(args.get("query") or "")
                payload = search_repo_files(self.repo_files, query, max_matches=15)
            elif name == "read_file":
                fpath = str(args.get("path") or "")
                s_line = args.get("start_line", 1)
                e_line = args.get("end_line", (int(s_line) if str(s_line).isdigit() else 1) + 119)
                payload = read_repo_file_slice(self.repo_files, fpath, start_line=s_line, end_line=e_line)
                if payload.get("ok"):
                    self.inspected_files.append(str(payload["path"]))
            elif name == "run_probe":
                pname = str(args.get("probe_name") or args.get("probe") or "")
                work_dir = self._ensure_work_dir()
                payload = run_diagnostic_probe(self.verifier, pname, work_dir)
                if payload.get("ok"):
                    self.probes_run.append(pname)
            else:
                payload = {
                    "ok": False,
                    "error": f"unknown_tool:{name}",
                    "allowed_tools": list(ALLOWED_INSPECT_TOOLS),
                }

            if payload.get("ok"):
                self.successful_inspect_calls += 1
            payload.update(self._budget_fields())

            obs = {"role": self.obs_role, "name": name, "content": json.dumps(payload, ensure_ascii=False)}
            self.messages.append(obs)
            self.done = self.turn >= self.max_turns
            # Strict final-submission requirement: a `<tool_call>` turn NEVER earns final_passed!
            res = InspectStepResult(
                turn=self.turn,
                is_tool_call=True,
                done=self.done,
                passed=False,
                reward=0.0,
                tool_name=name,
                tool_result=payload,
                metrics={
                    "passed": False,
                    "final_passed": False,
                    "budget_ok": self.budget_overruns == 0,
                    "budget_overruns": self.budget_overruns,
                    "score": 0.0,
                    "reason": "no_final_submission_before_max_turns" if self.done else "inspecting",
                    **self._budget_fields(),
                },
                observation_message=obs,
            )
            self.history.append(res)
            return res

        # Final submission (OUTSIDE `<tool_call>`)
        ver = verify_active_inspection_prediction(self.row, pred_text=assistant_text)
        verifier_passed = bool(ver.get("passed"))
        budget_ok = (self.budget_overruns == 0) and (self.inspect_calls <= self.max_inspect_calls)
        inspected_ok = (not self.require_inspection) or (self.successful_inspect_calls >= 1)
        final_passed = verifier_passed and budget_ok and inspected_ok

        reason = str(ver.get("reason") or "ok")
        if verifier_passed and not budget_ok:
            reason = "budget_overrun_rejected"
        elif verifier_passed and not inspected_ok:
            reason = "no_inspection_performed"

        self.final_passed = final_passed
        self.done = True
        reward = 1.0 if final_passed else 0.0
        metrics = {
            **ver,
            "passed": final_passed,
            "final_passed": final_passed,
            "verifier_passed": verifier_passed,
            "budget_ok": budget_ok,
            "budget_overruns": self.budget_overruns,
            "inspected_ok": inspected_ok,
            "inspect_calls": self.inspect_calls,
            "successful_inspect_calls": self.successful_inspect_calls,
            "max_inspect_calls": self.max_inspect_calls,
            "inspected_files": list(self.inspected_files),
            "probes_run": list(self.probes_run),
            "reason": reason,
            "score": reward,
        }
        res = InspectStepResult(
            turn=self.turn,
            is_tool_call=False,
            done=True,
            passed=final_passed,
            reward=reward,
            metrics=metrics,
        )
        self.history.append(res)
        return res


__all__ = [
    "ALLOWED_INSPECT_TOOLS",
    "KNOWN_PROBES",
    "InspectLoopEnv",
    "InspectStepResult",
    "extract_fenced_block",
    "extract_json_value",
    "format_inspect_tool_contract",
    "format_tool_call",
    "load_repo_text_files",
    "materialize_repo_to_dir",
    "parse_tool_call",
    "read_repo_file_slice",
    "run_diagnostic_probe",
    "search_repo_files",
    "verify_active_inspection_prediction",
]
