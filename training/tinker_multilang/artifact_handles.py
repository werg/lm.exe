"""Typed Artifact Handles & Independent Native Readers for Large Binary, Matrix, MILP, Geo, DB, and Media Files.

Keeps real megabyte artifacts on disk inside the episode workspace, lets agents inspect
compact structured summaries or bounded byte slices via ``artifact.inspect`` / ``artifact.slice``,
and provides independent native verifiers (residual norms, MILP constraint/gap checkers,
geospatial CRS/NoData/topology readers, SQLite WAL-safe integrity/DDL readers, media headers).
"""

from __future__ import annotations

import base64
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import sqlite3
import subprocess
import tempfile
from typing import Any, Mapping, Sequence

import numpy as np


_SQLITE_MAGIC = b"SQLite format 3\x00"


def _safe_resolve(path: str | Path, workspace_root: str | Path | None = None) -> Path:
    p = Path(path)
    if workspace_root is not None:
        root = Path(workspace_root).resolve()
        resolved = (root / p).resolve() if not p.is_absolute() else p.resolve()
        if resolved != root and root not in resolved.parents:
            raise ValueError(f"Artifact path escapes workspace_root: {path!r}")
        return resolved
    return p.resolve()


def _detect_artifact_kind(path: Path) -> str:
    ext = path.suffix.lower()
    if ext in (".db", ".sqlite", ".sqlite3", ".fossil"):
        return "sqlite"
    if ext == ".mtx":
        return "mtx"
    if ext in (".mps", ".lp"):
        return "mps"
    if ext in (".geojson",):
        return "geojson"
    if ext in (".tif", ".tiff"):
        return "geotiff"
    if ext in (".wav", ".mp3", ".ogg", ".flac", ".mp4", ".mkv", ".webm", ".avi"):
        return "media"
    if ext == ".wasm":
        return "wasm"
    if ext == ".vcd":
        return "vcd"
    if ext in (".s1p", ".s2p", ".s3p", ".s4p"):
        return "touchstone"
    if ext == ".dbc":
        return "dbc"
    try:
        hdr = path.read_bytes()[:16]
    except OSError:
        return "binary"
    if hdr.startswith(_SQLITE_MAGIC):
        return "sqlite"
    if hdr.startswith(b"\x00asm"):
        return "wasm"
    if hdr.startswith(b"\x7fELF"):
        return "elf"
    if hdr.startswith(b"%%MatrixMarket"):
        return "mtx"
    return "binary"


def _inspect_sqlite(path: Path) -> dict[str, Any]:
    """Non-destructive SQLite inspection (copies DB + WAL/SHM/journal sidecars first!)."""
    sidecars: dict[str, int] = {}
    for suf in ("-wal", "-shm", "-journal"):
        sp = Path(f"{path}{suf}")
        if sp.is_file():
            sidecars[suf] = int(sp.stat().st_size)

    with tempfile.TemporaryDirectory(prefix="tinker_art_sqlite_") as td:
        dst = Path(td) / path.name
        shutil.copy2(path, dst)
        for suf in sidecars:
            shutil.copy2(Path(f"{path}{suf}"), Path(f"{dst}{suf}"))
        conn = sqlite3.connect(str(dst))
        try:
            integrity = [r[0] for r in conn.execute("PRAGMA integrity_check").fetchall()]
            journal_mode = conn.execute("PRAGMA journal_mode").fetchone()[0]
            tbls = [
                r[0]
                for r in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
                ).fetchall()
            ]
            tables_meta: dict[str, dict[str, Any]] = {}
            for t in tbls:
                q = '"' + str(t).replace('"', '""') + '"'
                rows = conn.execute(f"SELECT * FROM {q}").fetchall()
                row_strs = sorted(
                    json.dumps([v.hex() if isinstance(v, (bytes, bytearray)) else v for v in r], ensure_ascii=False)
                    for r in rows
                )
                tables_meta[str(t)] = {
                    "row_count": len(rows),
                    "rows_sha256": hashlib.sha256("\n".join(row_strs).encode("utf-8")).hexdigest()[:16],
                }
            schema_objs: dict[str, list[str]] = {"tables": [], "indexes": [], "triggers": [], "views": []}
            tmap = {"table": "tables", "index": "indexes", "trigger": "triggers", "view": "views"}
            for obj_t, obj_n in conn.execute(
                "SELECT type, name FROM sqlite_master "
                "WHERE type IN ('table','index','trigger','view') AND name NOT LIKE 'sqlite_%' AND sql IS NOT NULL "
                "ORDER BY type, name"
            ).fetchall():
                schema_objs[tmap[str(obj_t)]].append(str(obj_n))
        finally:
            conn.close()

    return {
        "kind": "sqlite",
        "byte_length": int(path.stat().st_size),
        "journal_mode": str(journal_mode),
        "sidecars": sidecars,
        "integrity_ok": integrity == ["ok"],
        "integrity_check": integrity[:5],
        "tables": tables_meta,
        "schema_objects": schema_objs,
    }


def _inspect_mtx(path: Path) -> dict[str, Any]:
    from scipy.io import mmread
    import scipy.sparse as sp

    mat = mmread(str(path), spmatrix=False)
    if not sp.issparse(mat):
        mat = sp.csc_array(mat)
    else:
        mat = mat.tocsr()
    nrows, ncols = int(mat.shape[0]), int(mat.shape[1])
    nnz = int(mat.nnz)
    density = float(nnz) / max(1, nrows * ncols)
    data = np.asarray(mat.data, dtype=np.float64)
    frob = float(np.linalg.norm(data)) if data.size else 0.0
    is_square = nrows == ncols
    is_symmetric = False
    diag_dom_frac = 0.0
    if is_square and nrows > 0:
        diff = mat - mat.T
        is_symmetric = bool(diff.nnz == 0 or float(np.max(np.abs(diff.data))) <= 1e-12 * max(1.0, frob))
        diag = np.abs(mat.diagonal())
        row_abs_sum = np.asarray(np.abs(mat).sum(axis=1)).ravel() - diag
        diag_dom_frac = float(np.mean(diag >= row_abs_sum - 1e-12))
    row_nnz = np.diff(mat.indptr) if sp.isspmatrix_csr(mat) else np.array([nnz])
    return {
        "kind": "mtx",
        "byte_length": int(path.stat().st_size),
        "shape": [nrows, ncols],
        "nnz": nnz,
        "density": round(density, 8),
        "is_square": is_square,
        "is_symmetric": is_symmetric,
        "diag_dominant_frac": round(diag_dom_frac, 4),
        "frobenius_norm": round(frob, 6),
        "value_min": round(float(np.min(data)), 6) if data.size else 0.0,
        "value_max": round(float(np.max(data)), 6) if data.size else 0.0,
        "row_nnz_min": int(np.min(row_nnz)) if row_nnz.size else 0,
        "row_nnz_p50": float(np.median(row_nnz)) if row_nnz.size else 0.0,
        "row_nnz_max": int(np.max(row_nnz)) if row_nnz.size else 0,
    }


def _inspect_mps(path: Path) -> dict[str, Any]:
    """Summarize a standard MPS MILP file (problem name, rows/constraints, columns/vars, integrality)."""
    text = path.read_text(encoding="utf-8", errors="replace")
    section = ""
    name = ""
    n_eq = n_le = n_ge = n_obj = 0
    cols: set[str] = set()
    int_cols: set[str] = set()
    in_int = False
    nnz = 0
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("*"):
            continue
        if line.startswith("NAME"):
            parts = line.split()
            name = parts[1] if len(parts) > 1 else ""
            continue
        if line in ("ROWS", "COLUMNS", "RHS", "BOUNDS", "RANGES", "ENDATA"):
            section = line
            continue
        parts = line.split()
        if section == "ROWS" and len(parts) >= 2:
            rtype = parts[0].upper()
            if rtype == "N":
                n_obj += 1
            elif rtype == "E":
                n_eq += 1
            elif rtype == "L":
                n_le += 1
            elif rtype == "G":
                n_ge += 1
        elif section == "COLUMNS" and len(parts) >= 3:
            if "'MARKER'" in parts:
                if "'INTORG'" in parts:
                    in_int = True
                elif "'INTEND'" in parts:
                    in_int = False
                continue
            cname = parts[0]
            cols.add(cname)
            if in_int:
                int_cols.add(cname)
            nnz += (len(parts) - 1) // 2
    return {
        "kind": "mps",
        "byte_length": int(path.stat().st_size),
        "problem_name": name,
        "num_vars": len(cols),
        "num_integer_vars": len(int_cols),
        "num_constraints": n_eq + n_le + n_ge,
        "constraint_counts": {"E": n_eq, "L": n_le, "G": n_ge, "N": n_obj},
        "approx_nnz": nnz,
    }


def _inspect_geojson(path: Path) -> dict[str, Any]:
    from pyproj import Geod
    from shapely.geometry import shape

    obj = json.loads(path.read_text(encoding="utf-8"))
    feats = obj.get("features") if obj.get("type") == "FeatureCollection" else [obj]
    geom_types: dict[str, int] = {}
    invalid_cnt = 0
    minx = miny = float("inf")
    maxx = maxy = float("-inf")
    geod = Geod(ellps="WGS84")
    total_area_m2 = 0.0
    for f in feats or []:
        g_dict = f.get("geometry") if isinstance(f, dict) and "geometry" in f else f
        if not isinstance(g_dict, dict):
            continue
        g = shape(g_dict)
        gt = str(g.geom_type)
        geom_types[gt] = geom_types.get(gt, 0) + 1
        if not g.is_valid:
            invalid_cnt += 1
        bx0, by0, bx1, by1 = g.bounds
        minx, miny = min(minx, bx0), min(miny, by0)
        maxx, maxy = max(maxx, bx1), max(maxy, by1)
        if gt in ("Polygon", "MultiPolygon") and -180.0 <= bx0 and bx1 <= 180.0 and -90.0 <= by0 and by1 <= 90.0:
            try:
                area, _perim = geod.geometry_area_perimeter(g)
                total_area_m2 += abs(float(area))
            except Exception:
                pass
    bounds = [round(minx, 6), round(miny, 6), round(maxx, 6), round(maxy, 6)] if math.isfinite(minx) else None
    return {
        "kind": "geojson",
        "byte_length": int(path.stat().st_size),
        "crs": obj.get("crs") or "EPSG:4326 (RFC 7946 default)",
        "feature_count": len(feats or []),
        "geometry_types": geom_types,
        "invalid_geometry_count": invalid_cnt,
        "bounds": bounds,
        "geodesic_area_km2": round(total_area_m2 / 1e6, 6),
    }


def _inspect_geotiff(path: Path) -> dict[str, Any]:
    import rasterio

    with rasterio.open(str(path)) as ds:
        nodata = ds.nodata
        arr = ds.read(1)
        if nodata is not None:
            if isinstance(nodata, float) and math.isnan(nodata):
                nodata_mask = np.isnan(arr)
            else:
                nodata_mask = arr == nodata
        else:
            nodata_mask = np.zeros(arr.shape, dtype=bool)
        valid = arr[~nodata_mask]
        nodata_count = int(np.sum(nodata_mask))
        total_px = int(arr.size)
        return {
            "kind": "geotiff",
            "byte_length": int(path.stat().st_size),
            "crs": str(ds.crs) if ds.crs else None,
            "width": int(ds.width),
            "height": int(ds.height),
            "band_count": int(ds.count),
            "dtypes": list(ds.dtypes),
            "bounds": [round(float(x), 6) for x in ds.bounds],
            "nodata": nodata,
            "nodata_pixels": nodata_count,
            "nodata_fraction": round(nodata_count / max(1, total_px), 6),
            "band1_valid_min": round(float(np.min(valid)), 6) if valid.size else None,
            "band1_valid_max": round(float(np.max(valid)), 6) if valid.size else None,
            "band1_valid_mean": round(float(np.mean(valid)), 6) if valid.size else None,
        }


def _inspect_media(path: Path) -> dict[str, Any]:
    ffprobe = shutil.which("ffprobe")
    if ffprobe:
        proc = subprocess.run(
            [
                ffprobe,
                "-v",
                "error",
                "-show_format",
                "-show_streams",
                "-of",
                "json",
                str(path),
            ],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            meta = json.loads(proc.stdout)
            fmt = meta.get("format") or {}
            streams = [
                {
                    "index": s.get("index"),
                    "codec_type": s.get("codec_type"),
                    "codec_name": s.get("codec_name"),
                    "sample_rate": s.get("sample_rate"),
                    "channels": s.get("channels"),
                    "width": s.get("width"),
                    "height": s.get("height"),
                    "duration": s.get("duration"),
                    "nb_frames": s.get("nb_frames"),
                }
                for s in (meta.get("streams") or [])
            ]
            return {
                "kind": "media",
                "byte_length": int(path.stat().st_size),
                "format_name": fmt.get("format_name"),
                "duration_s": float(fmt["duration"]) if fmt.get("duration") else None,
                "streams": streams,
            }
    return _inspect_binary(path)


def _inspect_binary(path: Path, kind_override: str | None = None) -> dict[str, Any]:
    raw = path.read_bytes()
    magic = "RAW"
    if raw.startswith(b"\x7fELF"):
        magic = "ELF"
    elif raw.startswith(b"\x00asm"):
        magic = "WASM"
    elif raw.startswith(b"\x89PNG\r\n\x1a\n"):
        magic = "PNG"
    elif raw.startswith(b"\x1f\x8b"):
        magic = "GZIP"
    elif raw.startswith(b"PK\x03\x04"):
        magic = "ZIP"
    elif raw.startswith(_SQLITE_MAGIC):
        magic = "SQLITE"
    return {
        "kind": kind_override or magic.lower(),
        "magic": magic,
        "byte_length": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
        "hex_head": raw[:64].hex(),
    }


def _inspect_vcd(path: Path) -> dict[str, Any]:
    """Summarize a Verilog Value Change Dump (.vcd) waveform file (signals, timescale, transitions, final values)."""
    text = path.read_text(encoding="utf-8", errors="replace")
    timescale = ""
    signals: dict[str, dict[str, Any]] = {}
    id_to_name: dict[str, str] = {}
    scope_stack: list[str] = []
    in_defs = True
    cur_time = 0
    max_time = 0
    transitions: dict[str, int] = {}
    final_vals: dict[str, str] = {}

    lines = text.splitlines()
    i = 0
    while i < len(lines):
        ln = lines[i].strip()
        i += 1
        if not ln:
            continue
        if in_defs:
            if ln.startswith("$timescale"):
                parts = ln.split()
                if len(parts) >= 2 and parts[1] != "$end":
                    timescale = " ".join(p for p in parts[1:] if p != "$end")
                elif i < len(lines):
                    timescale = lines[i].strip().replace("$end", "").strip()
            elif ln.startswith("$scope"):
                parts = ln.split()
                if len(parts) >= 3:
                    scope_stack.append(parts[2])
            elif ln.startswith("$upscope"):
                if scope_stack:
                    scope_stack.pop()
            elif ln.startswith("$var"):
                parts = ln.split()
                if len(parts) >= 5:
                    vtype, width, sym, name = parts[1], int(parts[2]), parts[3], parts[4]
                    full_name = ".".join(scope_stack + [name]) if scope_stack else name
                    if sym not in id_to_name:
                        id_to_name[sym] = full_name
                        signals[full_name] = {"type": vtype, "width": width}
                        transitions[full_name] = 0
            elif ln.startswith("$enddefinitions"):
                in_defs = False
        else:
            if ln.startswith("#"):
                try:
                    cur_time = int(ln[1:])
                    max_time = max(max_time, cur_time)
                except ValueError:
                    pass
            elif ln.startswith(("0", "1", "x", "X", "z", "Z")) and len(ln) >= 2:
                val, sym = ln[0], ln[1:]
                name = id_to_name.get(sym)
                if name:
                    transitions[name] = transitions.get(name, 0) + 1
                    final_vals[name] = val
            elif ln.startswith(("b", "B", "r", "R")):
                parts = ln.split()
                if len(parts) >= 2:
                    val, sym = parts[0], parts[1]
                    name = id_to_name.get(sym)
                    if name:
                        transitions[name] = transitions.get(name, 0) + 1
                        final_vals[name] = val

    return {
        "kind": "vcd",
        "byte_length": int(path.stat().st_size),
        "timescale": timescale,
        "end_time": max_time,
        "signal_count": len(signals),
        "signals": {
            k: {
                **v,
                "transitions": transitions.get(k, 0),
                "final_value": final_vals.get(k),
            }
            for k, v in list(signals.items())[:64]
        },
    }


def _inspect_touchstone(path: Path) -> dict[str, Any]:
    """Summarize an RF/VNA Touchstone (.s1p/.s2p/...) S-parameter file via `scikit-rf`."""
    import skrf

    ntwk = skrf.Network(str(path))
    f_hz = np.asarray(ntwk.f, dtype=np.float64)
    s11_db = np.asarray(ntwk.s_db[:, 0, 0], dtype=np.float64)
    out: dict[str, Any] = {
        "kind": "touchstone",
        "byte_length": int(path.stat().st_size),
        "nports": int(ntwk.nports),
        "npoints": int(f_hz.size),
        "freq_min_hz": float(f_hz[0]) if f_hz.size else None,
        "freq_max_hz": float(f_hz[-1]) if f_hz.size else None,
        "z0_ohm": float(np.real(ntwk.z0[0, 0])) if ntwk.z0.size else None,
        "s11_min_db": round(float(np.min(s11_db)), 4) if s11_db.size else None,
        "s11_max_db": round(float(np.max(s11_db)), 4) if s11_db.size else None,
    }
    if ntwk.nports >= 2:
        s21_db = np.asarray(ntwk.s_db[:, 1, 0], dtype=np.float64)
        out["s21_min_db"] = round(float(np.min(s21_db)), 4) if s21_db.size else None
        out["s21_max_db"] = round(float(np.max(s21_db)), 4) if s21_db.size else None
    return out


def _inspect_dbc(path: Path) -> dict[str, Any]:
    """Summarize a CAN bus `.dbc` database file via `cantools`."""
    import cantools

    db = cantools.database.load_file(str(path))
    msgs = [
        {
            "name": m.name,
            "frame_id": int(m.frame_id),
            "frame_id_hex": hex(int(m.frame_id)),
            "length": int(m.length),
            "is_extended": bool(m.is_extended_frame),
            "signal_count": len(m.signals),
            "signals": [s.name for s in m.signals[:16]],
        }
        for m in db.messages[:64]
    ]
    return {
        "kind": "dbc",
        "byte_length": int(path.stat().st_size),
        "message_count": len(db.messages),
        "total_signals": sum(len(m.signals) for m in db.messages),
        "messages": msgs,
    }


def inspect_artifact(
    path: str | Path,
    *,
    kind: str = "auto",
    workspace_root: str | Path | None = None,
) -> dict[str, Any]:
    """Return a compact, typed structural summary of a workspace artifact using native readers."""
    p = _safe_resolve(path, workspace_root=workspace_root)
    if not p.is_file():
        raise FileNotFoundError(f"Artifact not found: {path}")
    resolved_kind = _detect_artifact_kind(p) if kind == "auto" else str(kind).lower()
    if resolved_kind == "sqlite":
        res = _inspect_sqlite(p)
    elif resolved_kind in ("mtx", "sparse_matrix"):
        res = _inspect_mtx(p)
    elif resolved_kind in ("mps", "milp"):
        res = _inspect_mps(p)
    elif resolved_kind == "geojson":
        res = _inspect_geojson(p)
    elif resolved_kind == "geotiff":
        res = _inspect_geotiff(p)
    elif resolved_kind == "media":
        res = _inspect_media(p)
    elif resolved_kind == "vcd":
        res = _inspect_vcd(p)
    elif resolved_kind in ("touchstone", "s1p", "s2p"):
        res = _inspect_touchstone(p)
    elif resolved_kind == "dbc":
        res = _inspect_dbc(p)
    else:
        res = _inspect_binary(p, kind_override=resolved_kind)
    res["path"] = str(path)
    return res


def slice_artifact(
    path: str | Path,
    *,
    offset: int = 0,
    length: int = 256,
    encoding: str = "hex",
    workspace_root: str | Path | None = None,
) -> dict[str, Any]:
    """Read a bounded byte slice from a workspace artifact safely."""
    p = _safe_resolve(path, workspace_root=workspace_root)
    if not p.is_file():
        raise FileNotFoundError(f"Artifact not found: {path}")
    off = max(0, int(offset))
    ln = max(1, min(int(length), 8192))
    total = int(p.stat().st_size)
    with p.open("rb") as fh:
        fh.seek(off)
        chunk = fh.read(ln)
    enc = str(encoding or "hex").lower()
    if enc == "base64":
        data_str = base64.b64encode(chunk).decode("ascii")
    elif enc in ("utf-8", "utf8", "text"):
        data_str = chunk.decode("utf-8", errors="replace")
    else:
        enc = "hex"
        data_str = chunk.hex()
    return {
        "path": str(path),
        "offset": off,
        "length": len(chunk),
        "total_bytes": total,
        "encoding": enc,
        "data": data_str,
        "eof": off + len(chunk) >= total,
    }


# ---------------------------------------------------------------------------
# Independent Native Verifiers for Sparse Linear Systems & MILP
# ---------------------------------------------------------------------------


def verify_sparse_linear_solution(
    mtx_path: str | Path,
    rhs: Sequence[float] | np.ndarray,
    solution: Sequence[float] | np.ndarray,
    *,
    rel_tol: float = 1e-6,
) -> dict[str, Any]:
    """Independently grade a sparse linear system solution `x` by computing `||Ax - b||_2 / ||b||_2`."""
    from scipy.io import mmread
    import scipy.sparse as sp

    A = mmread(str(mtx_path), spmatrix=False)
    if sp.issparse(A):
        A = A.tocsr()
    b = np.asarray(rhs, dtype=np.float64).ravel()
    x = np.asarray(solution, dtype=np.float64).ravel()
    if A.shape[1] != x.size or A.shape[0] != b.size:
        return {
            "passed": False,
            "error": f"dimension_mismatch: A={A.shape}, x={x.shape}, b={b.shape}",
            "rel_residual": float("inf"),
        }
    if not np.all(np.isfinite(x)):
        return {"passed": False, "error": "non_finite_solution", "rel_residual": float("inf")}
    r = A @ x - b
    b_norm = float(np.linalg.norm(b))
    r_norm = float(np.linalg.norm(r))
    rel_res = r_norm / max(b_norm, 1e-15)
    return {
        "passed": bool(rel_res <= float(rel_tol)),
        "abs_residual": r_norm,
        "rel_residual": rel_res,
        "rel_tol": float(rel_tol),
    }


def verify_milp_solution(
    *,
    c: Sequence[float],
    A_ub: Sequence[Sequence[float]] | None = None,
    b_ub: Sequence[float] | None = None,
    A_eq: Sequence[Sequence[float]] | None = None,
    b_eq: Sequence[float] | None = None,
    bounds: Sequence[tuple[float | None, float | None]] | None = None,
    integrality: Sequence[int] | None = None,
    assignment: Sequence[float],
    reference_objective: float | None = None,
    sense: str = "min",
    feas_tol: float = 1e-6,
    rel_gap_tol: float = 1e-4,
) -> dict[str, Any]:
    """Independently check MILP constraint feasibility, integrality, objective value, and optimality gap."""
    x = np.asarray(assignment, dtype=np.float64).ravel()
    c_vec = np.asarray(c, dtype=np.float64).ravel()
    if x.size != c_vec.size or not np.all(np.isfinite(x)):
        return {"passed": False, "feasible": False, "error": "invalid_assignment_shape_or_nan"}

    max_viol = 0.0
    violations: list[str] = []

    if bounds is not None:
        for i, (lb, ub) in enumerate(bounds):
            if lb is not None and x[i] < float(lb) - feas_tol:
                max_viol = max(max_viol, float(lb) - float(x[i]))
                violations.append(f"lb[{i}]")
            if ub is not None and x[i] > float(ub) + feas_tol:
                max_viol = max(max_viol, float(x[i]) - float(ub))
                violations.append(f"ub[{i}]")

    if integrality is not None:
        for i, is_int in enumerate(integrality):
            if int(is_int) != 0:
                frac = abs(float(x[i]) - round(float(x[i])))
                if frac > feas_tol:
                    max_viol = max(max_viol, frac)
                    violations.append(f"int[{i}]")

    if A_ub is not None and b_ub is not None and len(b_ub) > 0:
        res_ub = np.asarray(A_ub, dtype=np.float64) @ x - np.asarray(b_ub, dtype=np.float64)
        worst_ub = float(np.max(res_ub))
        if worst_ub > feas_tol:
            max_viol = max(max_viol, worst_ub)
            violations.append(f"A_ub(max={worst_ub:.3e})")

    if A_eq is not None and b_eq is not None and len(b_eq) > 0:
        res_eq = np.abs(np.asarray(A_eq, dtype=np.float64) @ x - np.asarray(b_eq, dtype=np.float64))
        worst_eq = float(np.max(res_eq))
        if worst_eq > feas_tol:
            max_viol = max(max_viol, worst_eq)
            violations.append(f"A_eq(max={worst_eq:.3e})")

    feasible = len(violations) == 0
    obj = float(c_vec @ x)
    rel_gap: float | None = None
    gap_ok = True
    if reference_objective is not None:
        ref = float(reference_objective)
        denom = max(abs(ref), 1.0)
        if str(sense).lower() == "max":
            rel_gap = max(0.0, (ref - obj) / denom)
        else:
            rel_gap = max(0.0, (obj - ref) / denom)
        gap_ok = rel_gap <= float(rel_gap_tol)

    return {
        "passed": bool(feasible and gap_ok),
        "feasible": feasible,
        "objective": obj,
        "reference_objective": reference_objective,
        "rel_gap": rel_gap,
        "max_violation": max_viol,
        "violations": violations[:10],
    }


__all__ = [
    "inspect_artifact",
    "slice_artifact",
    "verify_milp_solution",
    "verify_sparse_linear_solution",
]
