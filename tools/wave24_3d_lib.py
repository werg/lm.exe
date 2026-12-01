"""Core 3D geometry, fast vectorized rendering, CSG/SDF DSL, and deterministic
verifiers for Wave 24 (`runs/wave24-3d-modeling`) and its strictly repo-disjoint
held-out benchmark `3DModelBench v1` (`runs/3d-model-bench-v1`).

Pure local CPU (NumPy + PyTorch + PIL):
  - Real 3D mesh parsers: OBJ, OFF, ASCII/Binary STL, glTF JSON + .bin
  - Vectorized Phong triangle mesh rasterizer with exact per-pixel z-buffer
  - Expressive Python 3D CSG/SDF DSL + vectorized PyTorch sphere-tracer
  - Deterministic geometric & visual metrics (multi-view SSIM, silhouette IoU,
    3D occupancy IoU, 3D Chamfer distance, mesh topology/volume/winding checks)
  - Sandboxed execution + deterministic `verify_3d_prediction(row, pred_text)`
"""

from __future__ import annotations

import base64
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import math
import os
from pathlib import Path
import re
import struct
import subprocess
from typing import Any, Callable

import numpy as np
from PIL import Image, ImageDraw
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
OSS_CACHE_DIR = Path("/tmp/wave24_oss_repos")
WAVE27C_OSS_CACHE_DIR = Path("/tmp/wave27c_oss_3d_repos")
WAVE23_OSS_CACHE_DIR = Path("/tmp/wave23_oss_repos")
TRAIN_OUT_DIR = REPO_ROOT / "runs" / "wave24-3d-modeling"
EVAL_OUT_DIR = REPO_ROOT / "runs" / "3d-model-bench-v1"

STUDIO_BG_RGB = (240, 242, 246)
STUDIO_BG_FLOAT = np.array([240.0 / 255.0, 242.0 / 255.0, 246.0 / 255.0], dtype=np.float32)

# Canonical camera views: (name, azim_deg, elev_deg, dist)
CANONICAL_VIEWS: list[tuple[str, float, float, float]] = [
    ("front", 0.0, 8.0, 3.1),
    ("iso", 42.0, 26.0, 3.1),
    ("side", 90.0, 10.0, 3.1),
    ("top", 25.0, 72.0, 3.1),
]
NOVEL_EVAL_VIEW: tuple[str, float, float, float] = ("novel_rear_iso", -138.0, 30.0, 3.1)
NOVEL_EVAL_VIEW_ALT: tuple[str, float, float, float] = ("novel_low_left", -55.0, 22.0, 3.1)


# ---------------------------------------------------------------------------
# Path, JSONL, & OSS repo helpers
# ---------------------------------------------------------------------------

def split_out_dir(split: str) -> Path:
    if split == "train":
        return TRAIN_OUT_DIR
    if split == "eval":
        return EVAL_OUT_DIR
    raise ValueError(f"Unknown split: {split!r}")


def assets_dir_for(split: str, subdir: str = "") -> Path:
    base = split_out_dir(split) / "assets"
    target = base / subdir if subdir else base
    target.mkdir(parents=True, exist_ok=True)
    return target


def repo_rel(path: Path) -> str:
    return path.resolve().relative_to(REPO_ROOT.resolve()).as_posix()


def resolve_repo_path(rel_or_abs: str | Path) -> Path:
    p = Path(rel_or_abs)
    return p if p.is_absolute() else (REPO_ROOT / p)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def get_oss_repo_dir(repo: str, *, cache_dir: Path | None = None) -> tuple[Path, str]:
    """Return local path and HEAD commit SHA for a cloned OSS repo."""
    slug = repo.replace("/", "__")
    search_dirs = [cache_dir] if cache_dir is not None else []
    search_dirs.extend([OSS_CACHE_DIR, WAVE27C_OSS_CACHE_DIR, WAVE23_OSS_CACHE_DIR])
    dest: Path | None = None
    for base in search_dirs:
        cand = base / slug
        if (cand / ".git").exists():
            dest = cand
            break
    if dest is None:
        expected = (cache_dir if cache_dir is not None else OSS_CACHE_DIR) / slug
        raise FileNotFoundError(f"OSS repo not cloned locally: {repo} (expected {expected})")
    proc = subprocess.run(
        ["git", "-C", str(dest), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        timeout=15,
    )
    commit = proc.stdout.strip() if proc.returncode == 0 else ""
    return dest, commit


def save_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.is_file():
        return rows
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if s:
                rows.append(json.loads(s))
    return rows


def run_parallel(fn: Callable[[Any], Any], items: list[Any], max_workers: int = 8) -> list[Any]:
    if max_workers <= 1 or len(items) <= 1:
        return [fn(x) for x in items]
    out: list[Any] = [None] * len(items)
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = {pool.submit(fn, item): idx for idx, item in enumerate(items)}
        for fut in as_completed(futs):
            out[futs[fut]] = fut.result()
    return out


# ---------------------------------------------------------------------------
# Pure-NumPy 3D Mesh Parsers (OBJ, OFF, ASCII/Binary STL, glTF JSON + .bin)
# ---------------------------------------------------------------------------

def _deduplicate_vertices(V: np.ndarray, F: np.ndarray, decimals: int = 6) -> tuple[np.ndarray, np.ndarray]:
    if len(V) == 0 or len(F) == 0:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.int32)
    rounded = np.round(V.astype(np.float64), decimals=decimals)
    # Use structured view for fast exact row deduplication
    rounded = np.ascontiguousarray(rounded)
    view = rounded.view(np.dtype((np.void, rounded.dtype.itemsize * 3))).ravel()
    _, idx, inv = np.unique(view, return_index=True, return_inverse=True)
    # Preserve original vertex ordering for stability
    order = np.argsort(idx)
    rank = np.empty_like(order)
    rank[order] = np.arange(len(order))
    new_V = V[idx[order]].astype(np.float32)
    new_F = rank[inv[F]].astype(np.int32)
    # Remove degenerate triangles
    valid = (new_F[:, 0] != new_F[:, 1]) & (new_F[:, 1] != new_F[:, 2]) & (new_F[:, 2] != new_F[:, 0])
    return new_V, new_F[valid]


def load_obj(path: Path | str) -> tuple[np.ndarray, np.ndarray]:
    p = Path(path)
    verts: list[list[float]] = []
    faces: list[list[int]] = []
    text = p.read_text(encoding="utf-8", errors="ignore")
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("v "):
            parts = line.split()
            if len(parts) >= 4:
                try:
                    verts.append([float(parts[1]), float(parts[2]), float(parts[3])])
                except ValueError:
                    continue
        elif line.startswith("f "):
            parts = line.split()[1:]
            idxs: list[int] = []
            n_v = len(verts)
            ok = True
            for tok in parts:
                v_str = tok.split("/")[0]
                if not v_str:
                    ok = False
                    break
                try:
                    vi = int(v_str)
                except ValueError:
                    ok = False
                    break
                vi = vi - 1 if vi > 0 else n_v + vi
                if vi < 0 or vi >= n_v:
                    ok = False
                    break
                idxs.append(vi)
            if ok and len(idxs) >= 3:
                v0 = idxs[0]
                for i in range(1, len(idxs) - 1):
                    faces.append([v0, idxs[i], idxs[i + 1]])
    V = np.asarray(verts, dtype=np.float32) if verts else np.zeros((0, 3), dtype=np.float32)
    F = np.asarray(faces, dtype=np.int32) if faces else np.zeros((0, 3), dtype=np.int32)
    if len(F) > 0:
        valid = (F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 2] != F[:, 0])
        F = F[valid]
    return V, F


def load_off(path: Path | str) -> tuple[np.ndarray, np.ndarray]:
    p = Path(path)
    lines = []
    for raw in p.read_text(encoding="utf-8", errors="ignore").splitlines():
        s = raw.split("#", 1)[0].strip()
        if s:
            lines.append(s)
    if not lines:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.int32)
    idx = 0
    header = lines[0]
    if header.upper().endswith("OFF"):
        idx = 1
    elif header.upper().startswith(("OFF", "NOFF", "COFF")):
        parts = header.split()
        if len(parts) >= 4:
            lines[0] = " ".join(parts[1:])
            idx = 0
        else:
            idx = 1
    counts = lines[idx].split()
    n_v, n_f = int(counts[0]), int(counts[1])
    idx += 1
    verts = []
    for i in range(n_v):
        parts = lines[idx + i].split()
        verts.append([float(parts[0]), float(parts[1]), float(parts[2])])
    idx += n_v
    faces = []
    for i in range(n_f):
        if idx + i >= len(lines):
            break
        parts = lines[idx + i].split()
        k = int(parts[0])
        if k >= 3 and len(parts) >= 1 + k:
            f_idx = [int(parts[1 + j]) for j in range(k)]
            for j in range(1, k - 1):
                faces.append([f_idx[0], f_idx[j], f_idx[j + 1]])
    V = np.asarray(verts, dtype=np.float32)
    F = np.asarray(faces, dtype=np.int32) if faces else np.zeros((0, 3), dtype=np.int32)
    return V, F


def load_stl(path: Path | str) -> tuple[np.ndarray, np.ndarray]:
    p = Path(path)
    data = p.read_bytes()
    if len(data) < 84:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.int32)

    # Check if binary STL matches exact byte size
    n_tri = struct.unpack("<I", data[80:84])[0]
    expected_bin_size = 84 + n_tri * 50
    is_binary = (expected_bin_size == len(data)) or (not data[:5].lower().startswith(b"solid"))
    if is_binary and expected_bin_size <= len(data) and n_tri > 0:
        dt = np.dtype([("normal", "<f4", (3,)), ("verts", "<f4", (3, 3)), ("attr", "<u2")])
        arr = np.frombuffer(data, dtype=dt, count=n_tri, offset=84)
        raw_v = arr["verts"].reshape(-1, 3).astype(np.float32)
        raw_f = np.arange(len(raw_v), dtype=np.int32).reshape(-1, 3)
        return _deduplicate_vertices(raw_v, raw_f, decimals=6)

    # ASCII STL
    text = data.decode("utf-8", errors="ignore")
    verts: list[list[float]] = []
    for raw in text.splitlines():
        s = raw.strip()
        if s.lower().startswith("vertex "):
            parts = s.split()
            if len(parts) >= 4:
                verts.append([float(parts[1]), float(parts[2]), float(parts[3])])
    n = (len(verts) // 3) * 3
    if n == 0:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.int32)
    raw_v = np.asarray(verts[:n], dtype=np.float32)
    raw_f = np.arange(n, dtype=np.int32).reshape(-1, 3)
    return _deduplicate_vertices(raw_v, raw_f, decimals=6)


def _quat_to_mat4(q: list[float]) -> np.ndarray:
    x, y, z, w = [float(c) for c in q]
    m = np.eye(4, dtype=np.float64)
    m[0, 0] = 1 - 2 * (y * y + z * z)
    m[0, 1] = 2 * (x * y - z * w)
    m[0, 2] = 2 * (x * z + y * w)
    m[1, 0] = 2 * (x * y + z * w)
    m[1, 1] = 1 - 2 * (x * x + z * z)
    m[1, 2] = 2 * (y * z - x * w)
    m[2, 0] = 2 * (x * z - y * w)
    m[2, 1] = 2 * (y * z + x * w)
    m[2, 2] = 1 - 2 * (x * x + y * y)
    return m


def _node_local_mat4(node: dict[str, Any]) -> np.ndarray:
    if "matrix" in node:
        return np.asarray(node["matrix"], dtype=np.float64).reshape(4, 4).T
    t = np.eye(4, dtype=np.float64)
    if "translation" in node:
        t[:3, 3] = np.asarray(node["translation"], dtype=np.float64)
    r = _quat_to_mat4(node["rotation"]) if "rotation" in node else np.eye(4, dtype=np.float64)
    s = np.eye(4, dtype=np.float64)
    if "scale" in node:
        sc = node["scale"]
        s[0, 0], s[1, 1], s[2, 2] = float(sc[0]), float(sc[1]), float(sc[2])
    return t @ r @ s


def _load_gltf_doc_and_buffers(doc: dict[str, Any], buffers: list[bytes]) -> tuple[np.ndarray, np.ndarray]:
    comp_dtype = {
        5120: np.int8,
        5121: np.uint8,
        5122: np.int16,
        5123: np.uint16,
        5125: np.uint32,
        5126: np.float32,
    }
    type_num = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT2": 4, "MAT3": 9, "MAT4": 16}

    def read_accessor(acc_idx: int) -> np.ndarray:
        acc = doc["accessors"][acc_idx]
        if "bufferView" not in acc:
            count = int(acc["count"])
            n_comp = type_num[acc["type"]]
            dt = np.dtype(comp_dtype[acc["componentType"]])
            return np.zeros((count, n_comp), dtype=dt) if n_comp > 1 else np.zeros((count,), dtype=dt)
        bv = doc["bufferViews"][acc["bufferView"]]
        buf = buffers[bv["buffer"]]
        dt = np.dtype(comp_dtype[acc["componentType"]])
        n_comp = type_num[acc["type"]]
        count = int(acc["count"])
        offset = int(bv.get("byteOffset", 0)) + int(acc.get("byteOffset", 0))
        stride = int(bv.get("byteStride", 0))
        item_bytes = dt.itemsize * n_comp
        if stride == 0 or stride == item_bytes:
            arr = np.frombuffer(buf, dtype=dt, count=count * n_comp, offset=offset)
            return arr.reshape((count, n_comp)) if n_comp > 1 else arr.copy()
        out = np.empty((count, n_comp), dtype=dt)
        for i in range(count):
            off = offset + i * stride
            out[i] = np.frombuffer(buf, dtype=dt, count=n_comp, offset=off)
        return out if n_comp > 1 else out[:, 0]

    all_v: list[np.ndarray] = []
    all_f: list[np.ndarray] = []
    v_offset = 0

    def emit_mesh(mesh_idx: int, world_m: np.ndarray) -> None:
        nonlocal v_offset
        mesh = doc["meshes"][mesh_idx]
        for prim in mesh.get("primitives", []):
            mode = int(prim.get("mode", 4))
            if mode != 4:
                continue
            pos_acc = prim.get("attributes", {}).get("POSITION")
            if pos_acc is None:
                continue
            pos = read_accessor(pos_acc).astype(np.float64)
            ones = np.ones((len(pos), 1), dtype=np.float64)
            pos_w = (np.hstack([pos, ones]) @ world_m.T)[:, :3].astype(np.float32)
            if "indices" in prim:
                idx = read_accessor(prim["indices"]).astype(np.int32).ravel()
            else:
                idx = np.arange(len(pos_w), dtype=np.int32)
            n_tri = len(idx) // 3
            if n_tri == 0:
                continue
            tris = idx[: n_tri * 3].reshape(-1, 3) + v_offset
            # If negative determinant transform, flip winding
            if np.linalg.det(world_m[:3, :3]) < 0:
                tris = tris[:, [0, 2, 1]]
            all_v.append(pos_w)
            all_f.append(tris)
            v_offset += len(pos_w)

    nodes = doc.get("nodes", [])
    scenes = doc.get("scenes", [])
    if scenes:
        sc = scenes[int(doc.get("scene", 0))]
        roots = sc.get("nodes", [])
    else:
        roots = list(range(len(nodes)))

    def walk(node_idx: int, parent_m: np.ndarray) -> None:
        node = nodes[node_idx]
        cur_m = parent_m @ _node_local_mat4(node)
        if "mesh" in node:
            emit_mesh(int(node["mesh"]), cur_m)
        for ch in node.get("children", []):
            walk(int(ch), cur_m)

    if roots:
        for r_idx in roots:
            walk(int(r_idx), np.eye(4, dtype=np.float64))
    else:
        for mi in range(len(doc.get("meshes", []))):
            emit_mesh(mi, np.eye(4, dtype=np.float64))

    if not all_v:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.int32)
    V = np.vstack(all_v)
    F = np.vstack(all_f)
    return _deduplicate_vertices(V, F, decimals=6)


def _has_draco_extension(doc: dict[str, Any]) -> bool:
    used = set(doc.get("extensionsUsed") or []) | set(doc.get("extensionsRequired") or [])
    if "KHR_draco_mesh_compression" in used:
        return True
    for mesh in doc.get("meshes") or []:
        for prim in mesh.get("primitives") or []:
            if "KHR_draco_mesh_compression" in (prim.get("extensions") or {}):
                return True
    return False


def load_gltf(path: Path | str) -> tuple[np.ndarray, np.ndarray]:
    p = Path(path)
    doc = json.loads(p.read_text(encoding="utf-8"))
    if _has_draco_extension(doc):
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.int32)
    buffers: list[bytes] = []
    for buf in doc.get("buffers", []):
        uri = buf.get("uri", "")
        if uri.startswith("data:"):
            _, b64 = uri.split(",", 1)
            buffers.append(base64.b64decode(b64))
        else:
            buffers.append((p.parent / uri).read_bytes())
    return _load_gltf_doc_and_buffers(doc, buffers)


def load_glb(path: Path | str) -> tuple[np.ndarray, np.ndarray]:
    """Pure-NumPy binary glTF 2.0 (.glb) parser with safe trimesh fallback for non-Draco files."""
    p = Path(path)
    data = p.read_bytes()
    if len(data) < 20 or data[:4] != b"glTF":
        return _load_mesh_trimesh(p)
    _version, total_len = struct.unpack("<II", data[4:12])
    offset = 12
    doc: dict[str, Any] | None = None
    bin_chunk: bytes = b""
    while offset + 8 <= min(len(data), total_len):
        chunk_len, chunk_type = struct.unpack("<II", data[offset : offset + 8])
        chunk_data = data[offset + 8 : offset + 8 + chunk_len]
        offset += 8 + chunk_len
        if chunk_type == 0x4E4F534A:  # JSON
            doc = json.loads(chunk_data.decode("utf-8"))
        elif chunk_type == 0x004E4942:  # BIN
            bin_chunk = chunk_data
    if doc is None:
        return _load_mesh_trimesh(p)
    # Skip Draco-compressed GLBs cleanly unless DracoPy is installed
    if _has_draco_extension(doc):
        try:
            import DracoPy  # noqa: F401
        except ImportError:
            return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.int32)
        return _load_mesh_trimesh(p)
    buffers: list[bytes] = []
    for i, buf in enumerate(doc.get("buffers", [])):
        uri = buf.get("uri", "")
        if not uri:
            buffers.append(bin_chunk if i == 0 else b"")
        elif uri.startswith("data:"):
            _, b64 = uri.split(",", 1)
            buffers.append(base64.b64decode(b64))
        else:
            buffers.append((p.parent / uri).read_bytes())
    if not buffers and bin_chunk:
        buffers.append(bin_chunk)
    try:
        V, F = _load_gltf_doc_and_buffers(doc, buffers)
        if len(V) > 0 and len(F) > 0:
            return V, F
    except Exception:
        pass
    return _load_mesh_trimesh(p)


_PLY_TYPE_MAP: dict[str, tuple[str, int]] = {
    "char": ("b", 1),
    "int8": ("b", 1),
    "uchar": ("B", 1),
    "uint8": ("B", 1),
    "short": ("h", 2),
    "int16": ("h", 2),
    "ushort": ("H", 2),
    "uint16": ("H", 2),
    "int": ("i", 4),
    "int32": ("i", 4),
    "uint": ("I", 4),
    "uint32": ("I", 4),
    "float": ("f", 4),
    "float32": ("f", 4),
    "double": ("d", 8),
    "float64": ("d", 8),
}


def load_ply(path: Path | str) -> tuple[np.ndarray, np.ndarray]:
    """Pure-NumPy ASCII & binary PLY triangle mesh parser with trimesh fallback."""
    p = Path(path)
    raw = p.read_bytes()
    end_marker = b"end_header"
    h_idx = raw.find(end_marker)
    if h_idx < 0:
        return _load_mesh_trimesh(p)
    # Advance past newline after end_header
    nl = raw.find(b"\n", h_idx)
    if nl < 0:
        return _load_mesh_trimesh(p)
    header_text = raw[:nl].decode("ascii", errors="ignore")
    body = raw[nl + 1 :]

    fmt = ""
    elements: list[dict[str, Any]] = []
    cur_elem: dict[str, Any] | None = None
    for ln in header_text.splitlines():
        s = ln.strip()
        if not s or s.startswith(("comment", "obj_info", "ply", "end_header")):
            continue
        parts = s.split()
        if parts[0] == "format" and len(parts) >= 2:
            fmt = parts[1]
        elif parts[0] == "element" and len(parts) >= 3:
            cur_elem = {"name": parts[1], "count": int(parts[2]), "props": []}
            elements.append(cur_elem)
        elif parts[0] == "property" and cur_elem is not None:
            if parts[1] == "list" and len(parts) >= 5:
                cur_elem["props"].append(("list", parts[2], parts[3], parts[4]))
            elif len(parts) >= 3:
                cur_elem["props"].append(("scalar", parts[1], parts[2]))

    if fmt == "ascii":
        try:
            lines = [ln.strip() for ln in body.decode("utf-8", errors="ignore").splitlines() if ln.strip()]
            li = 0
            verts: list[list[float]] = []
            faces: list[list[int]] = []
            for el in elements:
                cnt = el["count"]
                if el["name"] == "vertex":
                    names = [pr[2] for pr in el["props"] if pr[0] == "scalar"]
                    ix, iy, iz = names.index("x"), names.index("y"), names.index("z")
                    for _ in range(cnt):
                        toks = lines[li].split()
                        li += 1
                        verts.append([float(toks[ix]), float(toks[iy]), float(toks[iz])])
                elif el["name"] == "face":
                    for _ in range(cnt):
                        toks = lines[li].split()
                        li += 1
                        k = int(toks[0])
                        if k >= 3 and len(toks) >= 1 + k:
                            idx_f = [int(toks[1 + j]) for j in range(k)]
                            for j in range(1, k - 1):
                                faces.append([idx_f[0], idx_f[j], idx_f[j + 1]])
                else:
                    li += cnt
            if verts and faces:
                V = np.asarray(verts, dtype=np.float32)
                F = np.asarray(faces, dtype=np.int32)
                valid = (
                    (F[:, 0] >= 0) & (F[:, 0] < len(V))
                    & (F[:, 1] >= 0) & (F[:, 1] < len(V))
                    & (F[:, 2] >= 0) & (F[:, 2] < len(V))
                    & (F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 2] != F[:, 0])
                )
                return V, F[valid]
        except Exception:
            pass
        return _load_mesh_trimesh(p)

    if fmt in ("binary_little_endian", "binary_big_endian"):
        endian = "<" if fmt == "binary_little_endian" else ">"
        try:
            pos = 0
            V_out = np.zeros((0, 3), dtype=np.float32)
            faces_list: list[list[int]] = []
            for el in elements:
                cnt = el["count"]
                has_list = any(pr[0] == "list" for pr in el["props"])
                if el["name"] == "vertex" and not has_list:
                    dt_fields = []
                    for pr in el["props"]:
                        code, _sz = _PLY_TYPE_MAP[pr[1]]
                        dt_fields.append((pr[2], endian + code))
                    v_dt = np.dtype(dt_fields)
                    arr = np.frombuffer(body, dtype=v_dt, count=cnt, offset=pos)
                    pos += cnt * v_dt.itemsize
                    V_out = np.stack([arr["x"], arr["y"], arr["z"]], axis=-1).astype(np.float32)
                elif el["name"] == "face":
                    for _ in range(cnt):
                        for pr in el["props"]:
                            if pr[0] == "list":
                                c_code, c_sz = _PLY_TYPE_MAP[pr[1]]
                                i_code, i_sz = _PLY_TYPE_MAP[pr[2]]
                                k = struct.unpack_from(endian + c_code, body, pos)[0]
                                pos += c_sz
                                vals = struct.unpack_from(f"{endian}{k}{i_code}", body, pos)
                                pos += k * i_sz
                                if pr[3] in ("vertex_indices", "vertex_index") and k >= 3:
                                    for j in range(1, k - 1):
                                        faces_list.append([int(vals[0]), int(vals[j]), int(vals[j + 1])])
                            else:
                                _code, sz = _PLY_TYPE_MAP[pr[1]]
                                pos += sz
                else:
                    if not has_list:
                        stride = sum(_PLY_TYPE_MAP[pr[1]][1] for pr in el["props"])
                        pos += cnt * stride
                    else:
                        for _ in range(cnt):
                            for pr in el["props"]:
                                if pr[0] == "list":
                                    c_code, c_sz = _PLY_TYPE_MAP[pr[1]]
                                    _i_code, i_sz = _PLY_TYPE_MAP[pr[2]]
                                    k = struct.unpack_from(endian + c_code, body, pos)[0]
                                    pos += c_sz + k * i_sz
                                else:
                                    pos += _PLY_TYPE_MAP[pr[1]][1]
            if len(V_out) > 0 and faces_list:
                F_out = np.asarray(faces_list, dtype=np.int32)
                valid = (
                    (F_out[:, 0] >= 0) & (F_out[:, 0] < len(V_out))
                    & (F_out[:, 1] >= 0) & (F_out[:, 1] < len(V_out))
                    & (F_out[:, 2] >= 0) & (F_out[:, 2] < len(V_out))
                    & (F_out[:, 0] != F_out[:, 1]) & (F_out[:, 1] != F_out[:, 2]) & (F_out[:, 2] != F_out[:, 0])
                )
                return V_out, F_out[valid]
        except Exception:
            pass
    return _load_mesh_trimesh(p)


def _load_mesh_trimesh(path: Path | str) -> tuple[np.ndarray, np.ndarray]:
    """Fallback loader via `trimesh.load(..., force='mesh')` for complex PLY/GLB/glTF scenes."""
    try:
        import trimesh  # type: ignore
    except ImportError as exc:
        raise RuntimeError(f"trimesh fallback unavailable for {path}: {exc}") from exc
    loaded = trimesh.load(str(path), force="mesh")
    if hasattr(loaded, "dump"):
        loaded = loaded.dump(concatenate=True)
    if not hasattr(loaded, "vertices") or not hasattr(loaded, "faces"):
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.int32)
    V = np.asarray(loaded.vertices, dtype=np.float32)
    F = np.asarray(loaded.faces, dtype=np.int32)
    if V.ndim != 2 or V.shape[1] != 3 or F.ndim != 2 or F.shape[1] != 3 or len(F) == 0:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.int32)
    valid = (F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 2] != F[:, 0])
    return V, F[valid]


def load_mesh(path: Path | str) -> tuple[np.ndarray, np.ndarray]:
    p = Path(path)
    ext = p.suffix.lower()
    if ext == ".obj":
        V, F = load_obj(p)
    elif ext == ".off":
        V, F = load_off(p)
    elif ext == ".stl":
        V, F = load_stl(p)
    elif ext == ".gltf":
        try:
            V, F = load_gltf(p)
        except Exception:
            V, F = np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.int32)
        return V, F
    elif ext == ".glb":
        return load_glb(p)
    elif ext == ".ply":
        V, F = load_ply(p)
    else:
        raise ValueError(f"Unsupported mesh extension: {ext!r} ({p})")
    if (len(V) == 0 or len(F) == 0) and ext in (".obj", ".off", ".stl", ".ply"):
        try:
            return _load_mesh_trimesh(p)
        except Exception:
            pass
    return V, F


def save_obj(path: Path | str, V: np.ndarray, F: np.ndarray) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    lines = [f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}" for v in V]
    lines.extend(f"f {int(f[0]) + 1} {int(f[1]) + 1} {int(f[2]) + 1}" for f in F)
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return p


def normalize_mesh(V: np.ndarray, F: np.ndarray, target_extent: float = 1.7) -> tuple[np.ndarray, np.ndarray]:
    V = np.asarray(V, dtype=np.float32)
    F = np.asarray(F, dtype=np.int32)
    if len(V) == 0:
        return V, F
    vmin = V.min(axis=0)
    vmax = V.max(axis=0)
    center = 0.5 * (vmin + vmax)
    extent = float(np.max(vmax - vmin))
    if extent < 1e-8:
        return V - center, F
    Vn = (V - center) * (target_extent / extent)
    return Vn.astype(np.float32), F.astype(np.int32)


def simplify_mesh_grid(V: np.ndarray, F: np.ndarray, grid_res: int = 42) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic vertex-clustering simplification for overly dense OSS meshes (>6000 faces)."""
    Vn, F = normalize_mesh(V, F, target_extent=1.7)
    vmin = Vn.min(axis=0)
    vmax = Vn.max(axis=0)
    span = np.maximum(vmax - vmin, 1e-6)
    cell = np.floor((Vn - vmin) / span * (grid_res - 1)).astype(np.int32)
    cell = np.clip(cell, 0, grid_res - 1)
    keys = cell[:, 0] * (grid_res * grid_res) + cell[:, 1] * grid_res + cell[:, 2]
    uniq, inv = np.unique(keys, return_inverse=True)
    new_V = np.zeros((len(uniq), 3), dtype=np.float64)
    counts = np.bincount(inv).astype(np.float64)
    for d in range(3):
        new_V[:, d] = np.bincount(inv, weights=Vn[:, d]) / counts
    new_F = inv[F].astype(np.int32)
    valid = (new_F[:, 0] != new_F[:, 1]) & (new_F[:, 1] != new_F[:, 2]) & (new_F[:, 2] != new_F[:, 0])
    new_F = new_F[valid]
    return new_V.astype(np.float32), new_F


# ---------------------------------------------------------------------------
# Mesh Geometry Metrics & Deterministic Surface Point Sampling
# ---------------------------------------------------------------------------

def mesh_stats(V: np.ndarray, F: np.ndarray) -> dict[str, Any]:
    V = np.asarray(V, dtype=np.float64)
    F = np.asarray(F, dtype=np.int32)
    if len(V) == 0 or len(F) == 0:
        return {
            "num_vertices": int(len(V)),
            "num_faces": int(len(F)),
            "bbox_min": [0.0, 0.0, 0.0],
            "bbox_max": [0.0, 0.0, 0.0],
            "extents": [0.0, 0.0, 0.0],
            "centroid": [0.0, 0.0, 0.0],
            "signed_volume": 0.0,
            "surface_area": 0.0,
            "outward_winding_ratio": 0.0,
        }
    v0 = V[F[:, 0]]
    v1 = V[F[:, 1]]
    v2 = V[F[:, 2]]
    cross = np.cross(v1 - v0, v2 - v0)
    areas = 0.5 * np.linalg.norm(cross, axis=1)
    surface_area = float(np.sum(areas))
    signed_vol = float(np.sum(np.einsum("ij,ij->i", v0, np.cross(v1, v2))) / 6.0)
    face_centers = (v0 + v1 + v2) / 3.0
    mesh_center = V.mean(axis=0)
    outward = np.einsum("ij,ij->i", face_centers - mesh_center, cross) > 0.0
    outward_ratio = float(np.mean(outward))
    bmin = V.min(axis=0)
    bmax = V.max(axis=0)
    ext = bmax - bmin
    # Area-weighted centroid
    if surface_area > 1e-12:
        centroid = (face_centers * areas[:, None]).sum(axis=0) / surface_area
    else:
        centroid = mesh_center
    return {
        "num_vertices": int(len(V)),
        "num_faces": int(len(F)),
        "bbox_min": [round(float(x), 6) for x in bmin],
        "bbox_max": [round(float(x), 6) for x in bmax],
        "extents": [round(float(x), 6) for x in ext],
        "centroid": [round(float(x), 6) for x in centroid],
        "signed_volume": round(signed_vol, 6),
        "surface_area": round(surface_area, 6),
        "outward_winding_ratio": round(outward_ratio, 6),
    }


def sample_mesh_surface(V: np.ndarray, F: np.ndarray, n_points: int = 1024, seed: int = 42) -> np.ndarray:
    V = np.asarray(V, dtype=np.float32)
    F = np.asarray(F, dtype=np.int32)
    if len(V) == 0 or len(F) == 0:
        return np.zeros((0, 3), dtype=np.float32)
    v0 = V[F[:, 0]]
    v1 = V[F[:, 1]]
    v2 = V[F[:, 2]]
    areas = 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1)
    total = float(areas.sum())
    rng = np.random.default_rng(seed)
    if total <= 1e-12:
        f_idx = rng.integers(0, len(F), size=n_points)
    else:
        probs = areas / total
        f_idx = rng.choice(len(F), size=n_points, replace=True, p=probs)
    r1 = np.sqrt(rng.random(n_points, dtype=np.float32))[:, None]
    r2 = rng.random(n_points, dtype=np.float32)[:, None]
    pts = (1.0 - r1) * v0[f_idx] + (r1 * (1.0 - r2)) * v1[f_idx] + (r1 * r2) * v2[f_idx]
    return pts.astype(np.float32)


def chamfer_distance_3d(pts_a: np.ndarray, pts_b: np.ndarray) -> float:
    """Symmetric L2 Chamfer distance (mean nearest-neighbor Euclidean distance)."""
    a = np.asarray(pts_a, dtype=np.float32)
    b = np.asarray(pts_b, dtype=np.float32)
    if len(a) == 0 or len(b) == 0:
        return 1e6
    ta = torch.from_numpy(a)
    tb = torch.from_numpy(b)
    # Chunked cdist to keep memory bounded
    d_ab = torch.cdist(ta, tb).min(dim=1).values.mean().item()
    d_ba = torch.cdist(tb, ta).min(dim=1).values.mean().item()
    return float(0.5 * (d_ab + d_ba))


def rotation_matrix_euler_xyz(rx_deg: float, ry_deg: float, rz_deg: float) -> np.ndarray:
    rx, ry, rz = math.radians(rx_deg), math.radians(ry_deg), math.radians(rz_deg)
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], dtype=np.float32)
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float32)
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], dtype=np.float32)
    return (Rz @ Ry @ Rx).astype(np.float32)


def apply_pose_to_vertices(
    V: np.ndarray,
    *,
    rx_deg: float = 0.0,
    ry_deg: float = 0.0,
    rz_deg: float = 0.0,
    tx: float = 0.0,
    ty: float = 0.0,
    tz: float = 0.0,
    scale: float = 1.0,
) -> np.ndarray:
    R = rotation_matrix_euler_xyz(rx_deg, ry_deg, rz_deg)
    t = np.array([tx, ty, tz], dtype=np.float32)
    return (V.astype(np.float32) * float(scale)) @ R.T + t[None, :]


# ---------------------------------------------------------------------------
# Camera Geometry & Fast Vectorized Phong Triangle Mesh Rasterizer
# ---------------------------------------------------------------------------

def _camera_basis(azim_deg: float, elev_deg: float, dist: float = 3.1) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Z-up right-handed spherical camera looking at origin.
    Returns (eye, right, up, forward) as float32 unit vectors (except eye).
    """
    az = math.radians(azim_deg)
    el = math.radians(elev_deg)
    eye = np.array(
        [
            dist * math.cos(el) * math.sin(az),
            -dist * math.cos(el) * math.cos(az),
            dist * math.sin(el),
        ],
        dtype=np.float32,
    )
    forward = -eye / max(float(np.linalg.norm(eye)), 1e-8)
    world_up = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    if abs(float(np.dot(forward, world_up))) > 0.995:
        world_up = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    right = np.cross(forward, world_up)
    right = right / max(float(np.linalg.norm(right)), 1e-8)
    up = np.cross(right, forward)
    up = up / max(float(np.linalg.norm(up)), 1e-8)
    return eye, right, up, forward


def render_mesh_view(
    V: np.ndarray,
    F: np.ndarray,
    *,
    azim_deg: float = 42.0,
    elev_deg: float = 26.0,
    dist: float = 3.1,
    size: int = 256,
    fov_deg: float = 38.0,
    base_color: tuple[float, float, float] = (0.35, 0.56, 0.78),
) -> np.ndarray:
    """Fast vectorized Phong triangle mesh rasterizer with exact per-pixel z-buffer.
    Returns uint8 RGB array of shape (size, size, 3).
    """
    H = W = int(size)
    img = np.broadcast_to(STUDIO_BG_FLOAT[None, None, :], (H, W, 3)).copy()
    if len(V) == 0 or len(F) == 0:
        return (img * 255.0 + 0.5).astype(np.uint8)

    eye, right, up, forward = _camera_basis(azim_deg, elev_deg, dist)
    rel = V.astype(np.float32) - eye[None, :]
    xc = rel @ right
    yc = rel @ up
    zc = rel @ forward  # positive in front of camera

    f_len = 0.5 * W / math.tan(math.radians(fov_deg) * 0.5)
    inv_z = 1.0 / np.maximum(zc, 0.05)
    xs = W * 0.5 + f_len * xc * inv_z
    ys = H * 0.5 - f_len * yc * inv_z

    # Per-face screen vertices
    f0, f1, f2 = F[:, 0], F[:, 1], F[:, 2]
    z0, z1, z2 = zc[f0], zc[f1], zc[f2]
    in_front = (z0 > 0.1) & (z1 > 0.1) & (z2 > 0.1)
    if not np.any(in_front):
        return (img * 255.0 + 0.5).astype(np.uint8)

    F_vis = F[in_front]
    f0, f1, f2 = F_vis[:, 0], F_vis[:, 1], F_vis[:, 2]
    x0, y0, z0 = xs[f0], ys[f0], zc[f0]
    x1, y1, z1 = xs[f1], ys[f1], zc[f1]
    x2, y2, z2 = xs[f2], ys[f2], zc[f2]

    # Signed 2D area (pixels^2)
    area2 = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0)
    non_deg = np.abs(area2) > 1e-3
    if not np.any(non_deg):
        return (img * 255.0 + 0.5).astype(np.uint8)

    F_vis = F_vis[non_deg]
    x0, y0, z0 = x0[non_deg], y0[non_deg], z0[non_deg]
    x1, y1, z1 = x1[non_deg], y1[non_deg], z1[non_deg]
    x2, y2, z2 = x2[non_deg], y2[non_deg], z2[non_deg]
    area2 = area2[non_deg]

    # Screen bounding boxes
    xmin = np.maximum(0, np.floor(np.minimum(np.minimum(x0, x1), x2)).astype(np.int32))
    xmax = np.minimum(W - 1, np.ceil(np.maximum(np.maximum(x0, x1), x2)).astype(np.int32))
    ymin = np.maximum(0, np.floor(np.minimum(np.minimum(y0, y1), y2)).astype(np.int32))
    ymax = np.minimum(H - 1, np.ceil(np.maximum(np.maximum(y0, y1), y2)).astype(np.int32))

    on_screen = (xmax >= xmin) & (ymax >= ymin)
    if not np.any(on_screen):
        return (img * 255.0 + 0.5).astype(np.uint8)

    F_vis = F_vis[on_screen]
    x0, y0, z0 = x0[on_screen], y0[on_screen], z0[on_screen]
    x1, y1, z1 = x1[on_screen], y1[on_screen], z1[on_screen]
    x2, y2, z2 = x2[on_screen], y2[on_screen], z2[on_screen]
    area2 = area2[on_screen]
    xmin, xmax = xmin[on_screen], xmax[on_screen]
    ymin, ymax = ymin[on_screen], ymax[on_screen]

    # Two-sided flat-face Phong lighting in world space (camera-relative key + fill light)
    v0 = V[F_vis[:, 0]]
    v1 = V[F_vis[:, 1]]
    v2 = V[F_vis[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    fn_len = np.linalg.norm(fn, axis=1, keepdims=True)
    fn = fn / np.maximum(fn_len, 1e-8)
    # Orient normal toward camera so both open & inverted-winding meshes render cleanly
    centers = (v0 + v1 + v2) / 3.0
    view_dir = eye[None, :] - centers
    view_dir = view_dir / np.maximum(np.linalg.norm(view_dir, axis=1, keepdims=True), 1e-8)
    facing = np.sum(fn * view_dir, axis=1)
    fn = np.where((facing < 0.0)[:, None], -fn, fn)

    key_dir = (0.55 * right + 0.65 * up - 0.52 * forward)
    key_dir = key_dir / np.linalg.norm(key_dir)
    fill_dir = (-0.65 * right + 0.25 * up - 0.72 * forward)
    fill_dir = fill_dir / np.linalg.norm(fill_dir)

    diff_key = np.maximum(0.0, fn @ key_dir)
    diff_fill = np.maximum(0.0, fn @ fill_dir)
    half_v = key_dir[None, :] + view_dir
    half_v = half_v / np.maximum(np.linalg.norm(half_v, axis=1, keepdims=True), 1e-8)
    spec = np.power(np.maximum(0.0, np.sum(fn * half_v, axis=1)), 28.0)

    albedo = np.array(base_color, dtype=np.float32)[None, :]
    shade = (0.24 + 0.62 * diff_key + 0.22 * diff_fill)[:, None] * albedo + (0.20 * spec)[:, None]
    colors = np.clip(shade, 0.0, 1.0).astype(np.float32)

    # Exact per-pixel z-buffer using hybrid vectorized rasterization:
    # Small triangles (bbox <= 6x6) batched in one vectorized pass; larger ones per-triangle numpy slice.
    zbuf = np.full((H, W), np.inf, dtype=np.float32)
    bw = xmax - xmin + 1
    bh = ymax - ymin + 1
    small_mask = (bw <= 6) & (bh <= 6)

    # 1) Batched small triangles
    small_idx = np.nonzero(small_mask)[0]
    if len(small_idx) > 0:
        # Process in chunks to keep peak memory small
        ox = np.arange(6, dtype=np.int32)
        oy = np.arange(6, dtype=np.int32)
        gx, gy = np.meshgrid(ox, oy)
        gx = gx.ravel()[None, :]  # (1, 36)
        gy = gy.ravel()[None, :]  # (1, 36)
        chunk = 4096
        for s in range(0, len(small_idx), chunk):
            ci = small_idx[s : s + chunk]
            px = xmin[ci, None] + gx  # (K, 36)
            py = ymin[ci, None] + gy
            in_box = (px <= xmax[ci, None]) & (py <= ymax[ci, None])
            pxf = px.astype(np.float32) + 0.5
            pyf = py.astype(np.float32) + 0.5
            inv_a = (1.0 / area2[ci])[:, None]
            w0 = ((x1[ci, None] - pxf) * (y2[ci, None] - pyf) - (y1[ci, None] - pyf) * (x2[ci, None] - pxf)) * inv_a
            w1 = ((x2[ci, None] - pxf) * (y0[ci, None] - pyf) - (y2[ci, None] - pyf) * (x0[ci, None] - pxf)) * inv_a
            w2 = 1.0 - w0 - w1
            inside = in_box & (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4)
            if not np.any(inside):
                continue
            ti_local, pi_local = np.nonzero(inside)
            z_hit = w0[ti_local, pi_local] * z0[ci[ti_local]] + w1[ti_local, pi_local] * z1[ci[ti_local]] + w2[ti_local, pi_local] * z2[ci[ti_local]]
            px_hit = px[ti_local, pi_local]
            py_hit = py[ti_local, pi_local]
            c_hit = colors[ci[ti_local]]
            # Sort hits by descending depth so nearest overwrites farthest in a single flat scatter!
            order = np.argsort(z_hit)[::-1]
            px_hit = px_hit[order]
            py_hit = py_hit[order]
            z_hit = z_hit[order]
            c_hit = c_hit[order]
            # Write only where closer than existing zbuf
            flat_pix = py_hit * W + px_hit
            zbuf_flat = zbuf.ravel()
            # Since sorted far-to-near, keep the last (nearest) occurrence per pixel
            closer = z_hit < zbuf_flat[flat_pix]
            if np.any(closer):
                fp = flat_pix[closer]
                zbuf_flat[fp] = z_hit[closer]
                img.reshape(-1, 3)[fp] = c_hit[closer]

    # 2) Larger triangles (> 6x6 bbox) via vectorized 2D bounding-box NumPy slice
    large_idx = np.nonzero(~small_mask)[0]
    for i in large_idx:
        x_lo, x_hi = int(xmin[i]), int(xmax[i])
        y_lo, y_hi = int(ymin[i]), int(ymax[i])
        xs_g = np.arange(x_lo, x_hi + 1, dtype=np.float32) + 0.5
        ys_g = np.arange(y_lo, y_hi + 1, dtype=np.float32) + 0.5
        gx, gy = np.meshgrid(xs_g, ys_g)
        inv_a = 1.0 / float(area2[i])
        w0 = ((x1[i] - gx) * (y2[i] - gy) - (y1[i] - gy) * (x2[i] - gx)) * inv_a
        w1 = ((x2[i] - gx) * (y0[i] - gy) - (y2[i] - gy) * (x0[i] - gx)) * inv_a
        w2 = 1.0 - w0 - w1
        mask = (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4)
        if not np.any(mask):
            continue
        z_sub = w0 * z0[i] + w1 * z1[i] + w2 * z2[i]
        zb_slice = zbuf[y_lo : y_hi + 1, x_lo : x_hi + 1]
        upd = mask & (z_sub < zb_slice)
        if np.any(upd):
            zb_slice[upd] = z_sub[upd]
            img[y_lo : y_hi + 1, x_lo : x_hi + 1][upd] = colors[i]

    return np.clip(img * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)


def render_mesh_multiview(
    V: np.ndarray,
    F: np.ndarray,
    views: list[tuple[str, float, float, float]] | None = None,
    *,
    size: int = 256,
    base_color: tuple[float, float, float] = (0.35, 0.56, 0.78),
) -> dict[str, np.ndarray]:
    if views is None:
        views = CANONICAL_VIEWS
    return {
        name: render_mesh_view(V, F, azim_deg=az, elev_deg=el, dist=dist, size=size, base_color=base_color)
        for name, az, el, dist in views
    }


def make_multiview_sheet(
    views: dict[str, np.ndarray],
    order: list[str] | None = None,
    *,
    grid: tuple[int, int] | None = None,
    border: int = 2,
) -> Image.Image:
    """Assemble multiple RGB view arrays into a clean labeled studio contact sheet."""
    keys = order if order is not None else list(views.keys())
    imgs = [views[k] for k in keys]
    h, w, _ = imgs[0].shape
    n = len(imgs)
    if grid is None:
        if n == 4:
            rows, cols = 2, 2
        elif n == 2:
            rows, cols = 1, 2
        elif n == 3:
            rows, cols = 1, 3
        else:
            cols = int(math.ceil(math.sqrt(n)))
            rows = int(math.ceil(n / cols))
    else:
        rows, cols = grid
    out_w = cols * w + (cols + 1) * border
    out_h = rows * h + (rows + 1) * border
    canvas = Image.new("RGB", (out_w, out_h), (210, 214, 222))
    draw = ImageDraw.Draw(canvas)
    for idx, (k, arr) in enumerate(zip(keys, imgs)):
        r = idx // cols
        c = idx % cols
        x0 = border + c * (w + border)
        y0 = border + r * (h + border)
        canvas.paste(Image.fromarray(arr, mode="RGB"), (x0, y0))
        # Subtle corner label pill
        label = k.upper()
        tw = len(label) * 6 + 10
        draw.rectangle([x0 + 6, y0 + 6, x0 + 6 + tw, y0 + 20], fill=(45, 52, 64))
        draw.text((x0 + 11, y0 + 8), label, fill=(245, 247, 250))
    return canvas


# ---------------------------------------------------------------------------
# Expressive 3D CSG / SDF DSL (Vectorized PyTorch) + Sphere-Tracer
# ---------------------------------------------------------------------------

class SDF:
    """Composable 3D Signed Distance Field operating on batched tensors `p` of shape (..., 3)."""

    def __init__(self, fn: Callable[[torch.Tensor], torch.Tensor]) -> None:
        self.fn = fn

    def __call__(self, p: torch.Tensor) -> torch.Tensor:
        return self.fn(p)

    def __or__(self, other: SDF) -> SDF:
        return union(self, other)

    def __sub__(self, other: SDF) -> SDF:
        return difference(self, other)

    def __and__(self, other: SDF) -> SDF:
        return intersection(self, other)

    def translate(self, x: float | tuple[float, float, float] = 0.0, y: float = 0.0, z: float = 0.0) -> SDF:
        if isinstance(x, (tuple, list)):
            return translate(self, x)
        return translate(self, (x, y, z))

    def rotate(self, rx: float = 0.0, ry: float = 0.0, rz: float = 0.0) -> SDF:
        return rotate(self, rx, ry, rz)

    def scale(self, s: float | tuple[float, float, float]) -> SDF:
        return scale(self, s)

    def shell(self, thickness: float) -> SDF:
        return shell(self, thickness)

    def round(self, r: float) -> SDF:
        return round_sdf(self, r)

    def mirror(self, axis: str = "x") -> SDF:
        return mirror(self, axis)


def _as_vec3(v: float | tuple[float, float, float] | list[float], device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    if isinstance(v, (int, float)):
        return torch.tensor([float(v), float(v), float(v)], device=device, dtype=dtype)
    return torch.tensor([float(v[0]), float(v[1]), float(v[2])], device=device, dtype=dtype)


def sphere(r: float = 0.5) -> SDF:
    rf = float(r)
    return SDF(lambda p: torch.linalg.norm(p, dim=-1) - rf)


def box(size: float | tuple[float, float, float] = 1.0) -> SDF:
    if isinstance(size, (int, float)):
        b_vals = (float(size) * 0.5, float(size) * 0.5, float(size) * 0.5)
    else:
        b_vals = (float(size[0]) * 0.5, float(size[1]) * 0.5, float(size[2]) * 0.5)

    def _fn(p: torch.Tensor) -> torch.Tensor:
        b = torch.tensor(b_vals, device=p.device, dtype=p.dtype)
        q = torch.abs(p) - b
        return torch.linalg.norm(torch.clamp(q, min=0.0), dim=-1) + torch.clamp(q.amax(dim=-1), max=0.0)

    return SDF(_fn)


def rounded_box(size: float | tuple[float, float, float] = 1.0, r: float = 0.08) -> SDF:
    rf = float(r)
    if isinstance(size, (int, float)):
        b_vals = (max(float(size) * 0.5 - rf, 1e-4),) * 3
    else:
        b_vals = tuple(max(float(c) * 0.5 - rf, 1e-4) for c in size)

    def _fn(p: torch.Tensor) -> torch.Tensor:
        b = torch.tensor(b_vals, device=p.device, dtype=p.dtype)
        q = torch.abs(p) - b
        return torch.linalg.norm(torch.clamp(q, min=0.0), dim=-1) + torch.clamp(q.amax(dim=-1), max=0.0) - rf

    return SDF(_fn)


def cylinder(r: float = 0.4, h: float = 1.0) -> SDF:
    rf = float(r)
    hh = float(h) * 0.5

    def _fn(p: torch.Tensor) -> torch.Tensor:
        dx = torch.sqrt(p[..., 0] ** 2 + p[..., 1] ** 2 + 1e-12) - rf
        dy = torch.abs(p[..., 2]) - hh
        out_d = torch.sqrt(torch.clamp(dx, min=0.0) ** 2 + torch.clamp(dy, min=0.0) ** 2 + 1e-12)
        in_d = torch.clamp(torch.maximum(dx, dy), max=0.0)
        return out_d + in_d

    return SDF(_fn)


def cone(r1: float = 0.5, r2: float = 0.0, h: float = 1.0) -> SDF:
    """Exact capped cone / frustum centered at origin along Z (bottom r1 at -h/2, top r2 at +h/2)."""
    ra = float(r1)
    rb = float(r2)
    hh = float(h) * 0.5

    def _fn(p: torch.Tensor) -> torch.Tensor:
        qx = torch.sqrt(p[..., 0] ** 2 + p[..., 1] ** 2 + 1e-12)
        qy = p[..., 2]
        k1x, k1y = rb, hh
        k2x, k2y = rb - ra, 2.0 * hh
        cax = qx - torch.minimum(qx, torch.where(qy < 0.0, torch.full_like(qx, ra), torch.full_like(qx, rb)))
        cay = torch.abs(qy) - hh
        t = torch.clamp(((k1x - qx) * k2x + (k1y - qy) * k2y) / (k2x * k2x + k2y * k2y + 1e-12), 0.0, 1.0)
        cbx = qx - k1x + k2x * t
        cby = qy - k1y + k2y * t
        s = torch.where((cbx < 0.0) & (cay < 0.0), torch.full_like(qx, -1.0), torch.full_like(qx, 1.0))
        return s * torch.sqrt(torch.minimum(cax * cax + cay * cay, cbx * cbx + cby * cby) + 1e-12)

    return SDF(_fn)


def torus(R: float = 0.5, r: float = 0.15) -> SDF:
    Rf, rf = float(R), float(r)

    def _fn(p: torch.Tensor) -> torch.Tensor:
        qx = torch.sqrt(p[..., 0] ** 2 + p[..., 1] ** 2 + 1e-12) - Rf
        qy = p[..., 2]
        return torch.sqrt(qx * qx + qy * qy + 1e-12) - rf

    return SDF(_fn)


def capsule(a: tuple[float, float, float], b: tuple[float, float, float], r: float = 0.15) -> SDF:
    a_t = tuple(float(x) for x in a)
    b_t = tuple(float(x) for x in b)
    rf = float(r)

    def _fn(p: torch.Tensor) -> torch.Tensor:
        av = torch.tensor(a_t, device=p.device, dtype=p.dtype)
        bv = torch.tensor(b_t, device=p.device, dtype=p.dtype)
        pa = p - av
        ba = bv - av
        denom = float((ba * ba).sum().item()) + 1e-12
        h = torch.clamp((pa * ba).sum(dim=-1) / denom, 0.0, 1.0)
        return torch.linalg.norm(pa - ba * h.unsqueeze(-1), dim=-1) - rf

    return SDF(_fn)


def octahedron(s: float = 0.7) -> SDF:
    sf = float(s)

    def _fn(p: torch.Tensor) -> torch.Tensor:
        q = torch.abs(p)
        return (q[..., 0] + q[..., 1] + q[..., 2] - sf) * 0.57735027

    return SDF(_fn)


def prism(n: int = 6, r: float = 0.5, h: float = 1.0) -> SDF:
    """Regular n-gon prism along Z with circumradius `r` and height `h`."""
    n = max(int(n), 3)
    angles = [2.0 * math.pi * i / n for i in range(n)]
    pts = [(float(r) * math.cos(a), float(r) * math.sin(a)) for a in angles]
    return extrude_polygon(pts, h=h)


def slab(z0: float = -0.5, z1: float = 0.5) -> SDF:
    lo, hi = float(min(z0, z1)), float(max(z0, z1))
    return SDF(lambda p: torch.maximum(lo - p[..., 2], p[..., 2] - hi))


def _sd_polygon_2d(px: torch.Tensor, py: torch.Tensor, pts_2d: list[tuple[float, float]]) -> torch.Tensor:
    """Exact 2D signed distance to a simple closed polygon (IQ algorithm, vectorized)."""
    n = len(pts_2d)
    vx = [float(pt[0]) for pt in pts_2d]
    vy = [float(pt[1]) for pt in pts_2d]
    d2 = (px - vx[0]) ** 2 + (py - vy[0]) ** 2
    s = torch.ones_like(px)
    for i in range(n):
        j = (i - 1) % n
        ex = vx[j] - vx[i]
        ey = vy[j] - vy[i]
        wx = px - vx[i]
        wy = py - vy[i]
        denom = ex * ex + ey * ey + 1e-12
        t = torch.clamp((wx * ex + wy * ey) / denom, 0.0, 1.0)
        bx = wx - ex * t
        by = wy - ey * t
        d2 = torch.minimum(d2, bx * bx + by * by)
        c1 = py >= vy[i]
        c2 = py < vy[j]
        c3 = ex * wy > ey * wx
        flip = (c1 & c2 & c3) | ((~c1) & (~c2) & (~c3))
        s = torch.where(flip, -s, s)
    return s * torch.sqrt(d2 + 1e-12)


def _extrude_2d(d2_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor], h: float, bevel: float = 0.0) -> SDF:
    hh = max(float(h) * 0.5 - float(bevel), 1e-4)
    bev = float(bevel)

    def _fn(p: torch.Tensor) -> torch.Tensor:
        d = d2_fn(p[..., 0], p[..., 1]) + bev
        w_z = torch.abs(p[..., 2]) - hh
        out_d = torch.sqrt(torch.clamp(d, min=0.0) ** 2 + torch.clamp(w_z, min=0.0) ** 2 + 1e-12)
        in_d = torch.clamp(torch.maximum(d, w_z), max=0.0)
        return out_d + in_d - bev

    return SDF(_fn)


def extrude_polygon(pts_2d: list[tuple[float, float]], h: float = 0.4, bevel: float = 0.0) -> SDF:
    pts = [(float(x), float(y)) for x, y in pts_2d]
    return _extrude_2d(lambda px, py: _sd_polygon_2d(px, py, pts), h=h, bevel=bevel)


def extrude_polyline(
    pts_2d: list[tuple[float, float]],
    width: float = 0.08,
    h: float = 0.3,
    bevel: float = 0.0,
    closed: bool = False,
) -> SDF:
    pts = [(float(x), float(y)) for x, y in pts_2d]
    hw = float(width) * 0.5
    segs = [(pts[i], pts[i + 1]) for i in range(len(pts) - 1)]
    if closed and len(pts) >= 3:
        segs.append((pts[-1], pts[0]))

    def _d2(px: torch.Tensor, py: torch.Tensor) -> torch.Tensor:
        d2 = torch.full_like(px, 1e6)
        for (ax, ay), (bx, by) in segs:
            pax, pay = px - ax, py - ay
            bax, bay = bx - ax, by - ay
            denom = bax * bax + bay * bay + 1e-12
            t = torch.clamp((pax * bax + pay * bay) / denom, 0.0, 1.0)
            dx = pax - bax * t
            dy = pay - bay * t
            d2 = torch.minimum(d2, dx * dx + dy * dy)
        return torch.sqrt(d2 + 1e-12) - hw

    return _extrude_2d(_d2, h=h, bevel=bevel)


def extrude_circle(
    cx: float = 0.0,
    cy: float = 0.0,
    r: float = 0.5,
    h: float = 0.3,
    stroke: float = 0.0,
    bevel: float = 0.0,
) -> SDF:
    cxf, cyf, rf, sf = float(cx), float(cy), float(r), float(stroke)

    def _d2(px: torch.Tensor, py: torch.Tensor) -> torch.Tensor:
        d = torch.sqrt((px - cxf) ** 2 + (py - cyf) ** 2 + 1e-12) - rf
        if sf > 0.0:
            return torch.abs(d) - sf * 0.5
        return d

    return _extrude_2d(_d2, h=h, bevel=bevel)


def extrude_rect(
    cx: float = 0.0,
    cy: float = 0.0,
    w: float = 1.0,
    h2d: float = 1.0,
    rx: float = 0.0,
    depth: float = 0.3,
    stroke: float = 0.0,
    bevel: float = 0.0,
) -> SDF:
    cxf, cyf = float(cx), float(cy)
    rxf = min(float(rx), float(w) * 0.49, float(h2d) * 0.49)
    bx, by = max(float(w) * 0.5 - rxf, 1e-4), max(float(h2d) * 0.5 - rxf, 1e-4)
    sf = float(stroke)

    def _d2(px: torch.Tensor, py: torch.Tensor) -> torch.Tensor:
        qx = torch.abs(px - cxf) - bx
        qy = torch.abs(py - cyf) - by
        d = torch.sqrt(torch.clamp(qx, min=0.0) ** 2 + torch.clamp(qy, min=0.0) ** 2 + 1e-12) + torch.clamp(
            torch.maximum(qx, qy), max=0.0
        ) - rxf
        if sf > 0.0:
            return torch.abs(d) - sf * 0.5
        return d

    return _extrude_2d(_d2, h=depth, bevel=bevel)


def union(*shapes: SDF) -> SDF:
    s_list = list(shapes)
    if len(s_list) == 1:
        return s_list[0]

    def _fn(p: torch.Tensor) -> torch.Tensor:
        d = s_list[0](p)
        for s in s_list[1:]:
            d = torch.minimum(d, s(p))
        return d

    return SDF(_fn)


def intersection(*shapes: SDF) -> SDF:
    s_list = list(shapes)
    if len(s_list) == 1:
        return s_list[0]

    def _fn(p: torch.Tensor) -> torch.Tensor:
        d = s_list[0](p)
        for s in s_list[1:]:
            d = torch.maximum(d, s(p))
        return d

    return SDF(_fn)


def difference(base: SDF, *cutters: SDF) -> SDF:
    c_list = list(cutters)

    def _fn(p: torch.Tensor) -> torch.Tensor:
        d = base(p)
        for c in c_list:
            d = torch.maximum(d, -c(p))
        return d

    return SDF(_fn)


def smooth_union(a: SDF, b: SDF, k: float = 0.12) -> SDF:
    kf = max(float(k), 1e-5)

    def _fn(p: torch.Tensor) -> torch.Tensor:
        da = a(p)
        db = b(p)
        h = torch.clamp(0.5 + 0.5 * (db - da) / kf, 0.0, 1.0)
        return db * (1.0 - h) + da * h - kf * h * (1.0 - h)

    return SDF(_fn)


def smooth_difference(base: SDF, cutter: SDF, k: float = 0.1) -> SDF:
    kf = max(float(k), 1e-5)

    def _fn(p: torch.Tensor) -> torch.Tensor:
        da = base(p)
        db = cutter(p)
        h = torch.clamp(0.5 - 0.5 * (da + db) / kf, 0.0, 1.0)
        return da * (1.0 - h) + (-db) * h + kf * h * (1.0 - h)

    return SDF(_fn)


def smooth_intersection(a: SDF, b: SDF, k: float = 0.1) -> SDF:
    kf = max(float(k), 1e-5)

    def _fn(p: torch.Tensor) -> torch.Tensor:
        da = a(p)
        db = b(p)
        h = torch.clamp(0.5 - 0.5 * (db - da) / kf, 0.0, 1.0)
        return db * (1.0 - h) + da * h + kf * h * (1.0 - h)

    return SDF(_fn)


def shell(shape: SDF, thickness: float = 0.08) -> SDF:
    ht = float(thickness) * 0.5
    return SDF(lambda p: torch.abs(shape(p)) - ht)


def round_sdf(shape: SDF, r: float = 0.05) -> SDF:
    rf = float(r)
    return SDF(lambda p: shape(p) - rf)


def translate(shape: SDF, offset: tuple[float, float, float]) -> SDF:
    off = (float(offset[0]), float(offset[1]), float(offset[2]))
    return SDF(lambda p: shape(p - torch.tensor(off, device=p.device, dtype=p.dtype)))


def rotate(
    shape: SDF,
    rx: float | tuple[float, float, float] | list[float] = 0.0,
    ry: float | tuple[float, float, float] | list[float] = 0.0,
    rz: float = 0.0,
) -> SDF:
    """Rotate `shape` by Euler XYZ degrees `(rx, ry, rz)`.

    Also gracefully accepts `rotate(shape, (rx, ry, rz))` and axis-angle `rotate(shape, deg, (ax, ay, az))`.
    """
    if isinstance(rx, (tuple, list)):
        rx_f, ry_f, rz_f = float(rx[0]), float(rx[1]), float(rx[2])
        R = rotation_matrix_euler_xyz(rx_f, ry_f, rz_f)
    elif isinstance(ry, (tuple, list)):
        ang = math.radians(float(rx))
        ax = np.asarray([float(ry[0]), float(ry[1]), float(ry[2])], dtype=np.float64)
        nrm = float(np.linalg.norm(ax))
        if nrm < 1e-8:
            R = np.eye(3, dtype=np.float64)
        else:
            ux, uy, uz = ax / nrm
            c, s = math.cos(ang), math.sin(ang)
            C = 1.0 - c
            R = np.array([
                [c + ux * ux * C, ux * uy * C - uz * s, ux * uz * C + uy * s],
                [uy * ux * C + uz * s, c + uy * uy * C, uy * uz * C - ux * s],
                [uz * ux * C - uy * s, uz * uy * C + ux * s, c + uz * uz * C],
            ], dtype=np.float64)
    else:
        R = rotation_matrix_euler_xyz(float(rx), float(ry), float(rz))
    # Inverse rotation is R.T, and p @ R applies R.T to column vectors!
    R_np = R.astype(np.float32)

    def _fn(p: torch.Tensor) -> torch.Tensor:
        Rt = torch.from_numpy(R_np).to(device=p.device, dtype=p.dtype)
        return shape(p @ Rt)

    return SDF(_fn)


def scale(shape: SDF, s: float | tuple[float, float, float]) -> SDF:
    if isinstance(s, (int, float)):
        sf = float(s)
        return SDF(lambda p: shape(p / sf) * sf)
    sx, sy, sz = float(s[0]), float(s[1]), float(s[2])
    min_s = min(abs(sx), abs(sy), abs(sz))

    def _fn(p: torch.Tensor) -> torch.Tensor:
        sv = torch.tensor([sx, sy, sz], device=p.device, dtype=p.dtype)
        return shape(p / sv) * min_s

    return SDF(_fn)


def mirror(shape: SDF, axis: str = "x") -> SDF:
    ax = {"x": 0, "y": 1, "z": 2}[axis.lower()]

    def _fn(p: torch.Tensor) -> torch.Tensor:
        q = p.clone()
        q[..., ax] = torch.abs(q[..., ax])
        return shape(q)

    return SDF(_fn)


def repeat_polar(shape: SDF, n: int = 4, axis: str = "z") -> SDF:
    """Repeat shape `n` times symmetrically around `axis` (exact angular sector fold)."""
    nf = max(int(n), 2)
    sector = 2.0 * math.pi / nf
    ax = axis.lower()

    def _fn(p: torch.Tensor) -> torch.Tensor:
        q = p.clone()
        if ax == "z":
            c0, c1 = 0, 1
        elif ax == "y":
            c0, c1 = 0, 2
        else:
            c0, c1 = 1, 2
        ang = torch.atan2(q[..., c1], q[..., c0])
        rad = torch.sqrt(q[..., c0] ** 2 + q[..., c1] ** 2 + 1e-12)
        ang_w = torch.remainder(ang + 0.5 * sector, sector) - 0.5 * sector
        q[..., c0] = rad * torch.cos(ang_w)
        q[..., c1] = rad * torch.sin(ang_w)
        return shape(q)

    return SDF(_fn)


# ---------------------------------------------------------------------------
# Vectorized PyTorch SDF Sphere-Tracer (Multi-View Phong + AO Renderer)
# ---------------------------------------------------------------------------

def render_sdf_view(
    sdf_fn: Callable[[torch.Tensor], torch.Tensor],
    *,
    azim_deg: float = 42.0,
    elev_deg: float = 26.0,
    dist: float = 3.1,
    size: int = 256,
    fov_deg: float = 38.0,
    max_steps: int = 64,
    base_color: tuple[float, float, float] = (0.35, 0.56, 0.78),
) -> np.ndarray:
    """Fast vectorized PyTorch sphere-tracer producing crisp Phong-shaded RGB PNG arrays."""
    H = W = int(size)
    eye_np, right_np, up_np, fwd_np = _camera_basis(azim_deg, elev_deg, dist)
    with torch.no_grad():
        eye = torch.from_numpy(eye_np)
        right = torch.from_numpy(right_np)
        up = torch.from_numpy(up_np)
        fwd = torch.from_numpy(fwd_np)

        tan_half = math.tan(math.radians(fov_deg) * 0.5)
        u = (torch.arange(W, dtype=torch.float32) + 0.5) / W * 2.0 - 1.0
        v = 1.0 - (torch.arange(H, dtype=torch.float32) + 0.5) / H * 2.0
        gv, gu = torch.meshgrid(v, u, indexing="ij")
        rd = fwd[None, None, :] + (gu * tan_half)[..., None] * right[None, None, :] + (gv * tan_half)[..., None] * up[None, None, :]
        rd = rd / torch.linalg.norm(rd, dim=-1, keepdim=True)
        rd_flat = rd.reshape(-1, 3)

        # Ray-sphere bounding test (bounding sphere radius R=1.85 around origin)
        b_dot = (rd_flat * eye[None, :]).sum(dim=-1)
        c_val = float((eye * eye).sum().item()) - 1.85 * 1.85
        disc = b_dot * b_dot - c_val
        active_mask = disc > 0.0
        active_idx = torch.nonzero(active_mask, as_tuple=False).squeeze(-1)

        img_flat = torch.from_numpy(STUDIO_BG_FLOAT).unsqueeze(0).repeat(H * W, 1)
        if active_idx.numel() == 0:
            return (img_flat.reshape(H, W, 3).numpy() * 255.0 + 0.5).astype(np.uint8)

        sqrt_disc = torch.sqrt(torch.clamp(disc[active_idx], min=0.0))
        t_cur = torch.clamp(-b_dot[active_idx] - sqrt_disc, min=0.05)
        t_max = torch.clamp(-b_dot[active_idx] + sqrt_disc, max=dist + 2.2)
        rd_act = rd_flat[active_idx]

        # Active ray compaction during sphere tracing for major CPU speedup
        hit_t = torch.full_like(t_cur, -1.0)
        alive = torch.arange(active_idx.numel(), dtype=torch.long)

        for _ in range(max_steps):
            if alive.numel() == 0:
                break
            p = eye[None, :] + rd_act[alive] * t_cur[alive, None]
            d = sdf_fn(p)
            if d.ndim > 1:
                d = d.squeeze(-1)
            hit_now = d < 1.5e-3
            if hit_now.any():
                hit_t[alive[hit_now]] = t_cur[alive[hit_now]]
            t_next = t_cur[alive] + d * 0.88
            t_cur[alive] = t_next
            keep = (~hit_now) & (t_next < t_max[alive])
            alive = alive[keep]

        hits = hit_t > 0.0
        if not hits.any():
            return (img_flat.reshape(H, W, 3).numpy() * 255.0 + 0.5).astype(np.uint8)

        hit_pix = active_idx[hits]
        hit_rd = rd_act[hits]
        hit_p = eye[None, :] + hit_rd * hit_t[hits, None]

        # Tetrahedral finite-difference normals (4 evaluations instead of 6)
        eps = 1.8e-3
        k1 = torch.tensor([1.0, -1.0, -1.0], dtype=torch.float32)
        k2 = torch.tensor([-1.0, -1.0, 1.0], dtype=torch.float32)
        k3 = torch.tensor([-1.0, 1.0, -1.0], dtype=torch.float32)
        k4 = torch.tensor([1.0, 1.0, 1.0], dtype=torch.float32)
        n = (
            k1 * sdf_fn(hit_p + eps * k1).reshape(-1, 1)
            + k2 * sdf_fn(hit_p + eps * k2).reshape(-1, 1)
            + k3 * sdf_fn(hit_p + eps * k3).reshape(-1, 1)
            + k4 * sdf_fn(hit_p + eps * k4).reshape(-1, 1)
        )
        n = n / torch.clamp(torch.linalg.norm(n, dim=-1, keepdim=True), min=1e-8)

        # 2-tap soft ambient occlusion
        ao1 = torch.clamp(sdf_fn(hit_p + 0.08 * n).reshape(-1) / 0.08, 0.0, 1.0)
        ao2 = torch.clamp(sdf_fn(hit_p + 0.18 * n).reshape(-1) / 0.18, 0.0, 1.0)
        ao = 0.55 + 0.45 * (0.5 * ao1 + 0.5 * ao2)

        key_dir = 0.55 * right + 0.65 * up - 0.52 * fwd
        key_dir = key_dir / torch.linalg.norm(key_dir)
        fill_dir = -0.65 * right + 0.25 * up - 0.72 * fwd
        fill_dir = fill_dir / torch.linalg.norm(fill_dir)

        view_dir = -hit_rd
        diff_key = torch.clamp((n * key_dir[None, :]).sum(dim=-1), min=0.0)
        diff_fill = torch.clamp((n * fill_dir[None, :]).sum(dim=-1), min=0.0)
        half_v = key_dir[None, :] + view_dir
        half_v = half_v / torch.clamp(torch.linalg.norm(half_v, dim=-1, keepdim=True), min=1e-8)
        spec = torch.pow(torch.clamp((n * half_v).sum(dim=-1), min=0.0), 28.0)

        albedo = torch.tensor(base_color, dtype=torch.float32)[None, :]
        shade = ((0.24 + 0.62 * diff_key + 0.22 * diff_fill) * ao).unsqueeze(-1) * albedo + (0.20 * spec).unsqueeze(-1)
        img_flat[hit_pix] = torch.clamp(shade, 0.0, 1.0)
        return (img_flat.reshape(H, W, 3).numpy() * 255.0 + 0.5).astype(np.uint8)


def render_sdf_multiview(
    sdf_fn: Callable[[torch.Tensor], torch.Tensor],
    views: list[tuple[str, float, float, float]] | None = None,
    *,
    size: int = 256,
    base_color: tuple[float, float, float] = (0.35, 0.56, 0.78),
) -> dict[str, np.ndarray]:
    if views is None:
        views = CANONICAL_VIEWS
    return {
        name: render_sdf_view(sdf_fn, azim_deg=az, elev_deg=el, dist=dist, size=size, base_color=base_color)
        for name, az, el, dist in views
    }


def sdf_occupancy_iou(
    sdf_a: Callable[[torch.Tensor], torch.Tensor],
    sdf_b: Callable[[torch.Tensor], torch.Tensor],
    *,
    grid_n: int = 28,
    bound: float = 1.35,
) -> float:
    with torch.no_grad():
        lin = torch.linspace(-bound, bound, grid_n, dtype=torch.float32)
        gx, gy, gz = torch.meshgrid(lin, lin, lin, indexing="ij")
        pts = torch.stack([gx, gy, gz], dim=-1).reshape(-1, 3)
        oa = sdf_a(pts).reshape(-1) <= 0.0
        ob = sdf_b(pts).reshape(-1) <= 0.0
        inter = int((oa & ob).sum().item())
        union_n = int((oa | ob).sum().item())
        if union_n == 0:
            return 0.0
        return float(inter / union_n)


def sdf_surface_points(
    sdf_fn: Callable[[torch.Tensor], torch.Tensor],
    *,
    grid_n: int = 32,
    bound: float = 1.35,
    max_points: int = 1024,
) -> np.ndarray:
    """Extract deterministic zero-isosurface point cloud by projecting near-zero grid samples along SDF gradient."""
    with torch.no_grad():
        lin = torch.linspace(-bound, bound, grid_n, dtype=torch.float32)
        step = (2.0 * bound) / max(grid_n - 1, 1)
        gx, gy, gz = torch.meshgrid(lin, lin, lin, indexing="ij")
        pts = torch.stack([gx, gy, gz], dim=-1).reshape(-1, 3)
        d = sdf_fn(pts).reshape(-1)
        band = torch.abs(d) < (step * 0.9)
        cand = pts[band]
        if cand.numel() == 0:
            return np.zeros((0, 3), dtype=np.float32)
        # Project once onto the zero isosurface via finite-difference normal.
        # Guard against near-zero gradients (medial axes / flat shells) and clamp Newton step
        # so ill-conditioned finite differences can never launch points far outside [-bound, bound]^3.
        eps = 2e-3
        d0 = sdf_fn(cand).reshape(-1, 1)
        dx = sdf_fn(cand + torch.tensor([eps, 0.0, 0.0])).reshape(-1, 1) - d0
        dy = sdf_fn(cand + torch.tensor([0.0, eps, 0.0])).reshape(-1, 1) - d0
        dz = sdf_fn(cand + torch.tensor([0.0, 0.0, eps])).reshape(-1, 1) - d0
        g = torch.cat([dx, dy, dz], dim=-1) / eps
        raw_norm = torch.linalg.norm(g, dim=-1, keepdim=True)
        valid_grad = (raw_norm.squeeze(-1) >= 0.05) & torch.isfinite(raw_norm.squeeze(-1)) & torch.isfinite(d0.squeeze(-1))
        if valid_grad.any():
            cand_v = cand[valid_grad]
            d0_v = d0[valid_grad]
            g_v = g[valid_grad]
            n_v = raw_norm[valid_grad]
            # Clamp step size to at most 1.5 voxels along unit normal
            step_len = torch.clamp(d0_v / n_v, min=-1.5 * step, max=1.5 * step)
            proj = cand_v - step_len * (g_v / n_v)
            in_bounds = (torch.abs(proj) <= (bound * 1.15)).all(dim=-1)
            if in_bounds.any():
                proj = proj[in_bounds]
            else:
                proj = cand_v
        else:
            proj = cand
        if len(proj) > max_points:
            idx = torch.linspace(0, len(proj) - 1, max_points).long()
            proj = proj[idx]
        return proj.numpy().astype(np.float32)


# ---------------------------------------------------------------------------
# Visual Metrics (Windowed SSIM + Foreground Silhouette IoU)
# ---------------------------------------------------------------------------

def _to_float_rgb(img: np.ndarray | Image.Image | Path | str) -> np.ndarray:
    if isinstance(img, (str, Path)):
        with Image.open(resolve_repo_path(img)) as im:
            arr = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0
        return arr
    if isinstance(img, Image.Image):
        return np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
    arr = np.asarray(img)
    if arr.dtype == np.uint8:
        return arr.astype(np.float32) / 255.0
    return arr.astype(np.float32)


def compute_ssim(img_a: np.ndarray | Image.Image | Path | str, img_b: np.ndarray | Image.Image | Path | str) -> float:
    a = _to_float_rgb(img_a)
    b = _to_float_rgb(img_b)
    if a.shape != b.shape:
        h, w = b.shape[:2]
        a = np.asarray(Image.fromarray((np.clip(a, 0, 1) * 255).astype(np.uint8)).resize((w, h)), dtype=np.float32) / 255.0
    # Convert to luminance
    ya = 0.299 * a[:, :, 0] + 0.587 * a[:, :, 1] + 0.114 * a[:, :, 2]
    yb = 0.299 * b[:, :, 0] + 0.587 * b[:, :, 1] + 0.114 * b[:, :, 2]
    ta = torch.from_numpy(ya)[None, None, :, :]
    tb = torch.from_numpy(yb)[None, None, :, :]
    k = 7
    pool = torch.nn.AvgPool2d(kernel_size=k, stride=1, padding=k // 2)
    mu_a = pool(ta)
    mu_b = pool(tb)
    sig_a2 = pool(ta * ta) - mu_a * mu_a
    sig_b2 = pool(tb * tb) - mu_b * mu_b
    sig_ab = pool(ta * tb) - mu_a * mu_b
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    num = (2.0 * mu_a * mu_b + c1) * (2.0 * sig_ab + c2)
    den = (mu_a * mu_a + mu_b * mu_b + c1) * (sig_a2 + sig_b2 + c2)
    return float(torch.clamp(num / den, -1.0, 1.0).mean().item())


def compute_silhouette_iou(
    img_a: np.ndarray | Image.Image | Path | str,
    img_b: np.ndarray | Image.Image | Path | str,
    bg_float: np.ndarray = STUDIO_BG_FLOAT,
    tol: float = 0.035,
) -> float:
    a = _to_float_rgb(img_a)
    b = _to_float_rgb(img_b)
    if a.shape != b.shape:
        h, w = b.shape[:2]
        a = np.asarray(Image.fromarray((np.clip(a, 0, 1) * 255).astype(np.uint8)).resize((w, h)), dtype=np.float32) / 255.0
    fa = np.max(np.abs(a - bg_float[None, None, :]), axis=-1) > tol
    fb = np.max(np.abs(b - bg_float[None, None, :]), axis=-1) > tol
    inter = int(np.sum(fa & fb))
    uni = int(np.sum(fa | fb))
    if uni == 0:
        return 1.0 if inter == 0 else 0.0
    return float(inter / uni)


def multiview_ssim_and_iou(
    pred_views: dict[str, np.ndarray],
    gt_views: dict[str, np.ndarray],
) -> dict[str, Any]:
    per_view: dict[str, dict[str, float]] = {}
    ssims: list[float] = []
    ious: list[float] = []
    for k, gt_img in gt_views.items():
        pr_img = pred_views[k]
        s = compute_ssim(pr_img, gt_img)
        iou = compute_silhouette_iou(pr_img, gt_img)
        per_view[k] = {"ssim": round(s, 6), "iou": round(iou, 6)}
        ssims.append(s)
        ious.append(iou)
    return {
        "mean_ssim": round(float(np.mean(ssims)), 6),
        "min_ssim": round(float(np.min(ssims)), 6),
        "mean_iou": round(float(np.mean(ious)), 6),
        "min_iou": round(float(np.min(ious)), 6),
        "per_view": per_view,
    }


# ---------------------------------------------------------------------------
# Code Extraction & Restricted Sandboxed Execution
# ---------------------------------------------------------------------------

def strip_markdown_fences(text: str) -> str:
    s = text.strip()
    m = re.search(r"```(?:python|py|json)?\s*\n(.*?)\n```", s, flags=re.S)
    if m:
        return m.group(1).strip()
    if s.startswith("```"):
        lines = s.splitlines()
        if len(lines) >= 2 and lines[-1].strip().startswith("```"):
            return "\n".join(lines[1:-1]).strip()
    return s


def extract_json_payload(text: str) -> Any:
    s = strip_markdown_fences(text)
    try:
        return json.loads(s)
    except Exception:
        pass
    m = re.search(r"(\{.*\}|\[.*\])", s, flags=re.S)
    if m:
        return json.loads(m.group(1))
    raise ValueError("Could not parse JSON payload from prediction")


_FORBIDDEN_RE = re.compile(
    r"\b(__import__|eval|exec|compile|globals|locals|vars|getattr|setattr|delattr|breakpoint|input|__subclasses__|__bases__|__mro__|__globals__|__builtins__|__class__)\b|\bopen\s*\("
)

_SAFE_BUILTINS: dict[str, Any] = {
    "abs": abs,
    "all": all,
    "any": any,
    "bool": bool,
    "dict": dict,
    "enumerate": enumerate,
    "float": float,
    "int": int,
    "isinstance": isinstance,
    "len": len,
    "list": list,
    "max": max,
    "min": min,
    "pow": pow,
    "range": range,
    "reversed": reversed,
    "round": round,
    "set": set,
    "sorted": sorted,
    "sum": sum,
    "tuple": tuple,
    "zip": zip,
    "map": map,
    "filter": filter,
    "slice": slice,
    "repr": repr,
    "callable": callable,
    "hasattr": hasattr,
    "Exception": Exception,
    "ValueError": ValueError,
    "TypeError": TypeError,
    "RuntimeError": RuntimeError,
    "AttributeError": AttributeError,
    "KeyError": KeyError,
    "IndexError": IndexError,
    "ZeroDivisionError": ZeroDivisionError,
    "True": True,
    "False": False,
    "None": None,
}

_ALLOWED_IMPORTS = {"math": math, "numpy": np, "np": np, "torch": torch}


def _safe_import(name: str, globals_: Any = None, locals_: Any = None, fromlist: Any = (), level: int = 0) -> Any:
    root = name.split(".")[0]
    if root in _ALLOWED_IMPORTS:
        return _ALLOWED_IMPORTS[root]
    raise ImportError(f"Import not permitted in 3D sandbox: {name!r}")


def _make_csg_namespace() -> dict[str, Any]:
    builtins_copy = dict(_SAFE_BUILTINS)
    builtins_copy["__import__"] = _safe_import
    return {
        "__builtins__": builtins_copy,
        "math": math,
        "np": np,
        "numpy": np,
        "torch": torch,
        "SDF": SDF,
        "sphere": sphere,
        "box": box,
        "rounded_box": rounded_box,
        "cylinder": cylinder,
        "cone": cone,
        "torus": torus,
        "capsule": capsule,
        "octahedron": octahedron,
        "prism": prism,
        "slab": slab,
        "extrude_polygon": extrude_polygon,
        "extrude_polyline": extrude_polyline,
        "extrude_circle": extrude_circle,
        "extrude_rect": extrude_rect,
        "union": union,
        "intersection": intersection,
        "difference": difference,
        "smooth_union": smooth_union,
        "smooth_difference": smooth_difference,
        "smooth_intersection": smooth_intersection,
        "shell": shell,
        "round_sdf": round_sdf,
        "translate": translate,
        "rotate": rotate,
        "scale": scale,
        "mirror": mirror,
        "repeat_polar": repeat_polar,
    }


def eval_csg_sdf(code: str) -> Callable[[torch.Tensor], torch.Tensor]:
    """Compile and execute sandboxed Python 3D CSG or analytic SDF code, returning callable `sdf(p)`."""
    src = strip_markdown_fences(code)
    if _FORBIDDEN_RE.search(src):
        raise ValueError("Forbidden identifier in candidate 3D code")
    ns = _make_csg_namespace()
    exec(compile(src, "<wave24_3d_code>", "exec"), ns, ns)
    if "build_model" in ns and callable(ns["build_model"]):
        obj = ns["build_model"]()
        if callable(obj):
            return obj
    if "sdf" in ns and callable(ns["sdf"]):
        return ns["sdf"]
    if "model" in ns and callable(ns["model"]):
        return ns["model"]
    raise ValueError("Code must define `build_model()`, `sdf(p)`, or `model`")


def eval_mesh_script(code: str) -> dict[str, Any]:
    """Compile and execute sandboxed Python mesh manipulation/analysis code."""
    src = strip_markdown_fences(code)
    if _FORBIDDEN_RE.search(src):
        raise ValueError("Forbidden identifier in candidate mesh script")
    builtins_copy = dict(_SAFE_BUILTINS)
    builtins_copy["__import__"] = _safe_import
    ns: dict[str, Any] = {
        "__builtins__": builtins_copy,
        "math": math,
        "np": np,
        "numpy": np,
    }
    exec(compile(src, "<wave24_mesh_script>", "exec"), ns, ns)
    return ns


# ---------------------------------------------------------------------------
# Row Builder & Unified Deterministic Verifier
# ---------------------------------------------------------------------------

def make_3d_row(
    *,
    row_id: str,
    split: str,
    family: str,
    track: str,
    task_type: str,
    oss_repo: str,
    oss_license: str,
    oss_file: str,
    oss_commit: str,
    image_paths: list[str],
    system_prompt: str,
    user_text: str,
    assistant_text: str,
    verifier: dict[str, Any],
    meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    user_parts: list[dict[str, Any]] = [{"type": "image_path", "path": p} for p in image_paths]
    user_parts.append({"type": "text", "text": user_text})
    return {
        "id": row_id,
        "split": split,
        "family": family,
        "track": track,
        "task_type": task_type,
        "oss_repo": oss_repo,
        "oss_license": oss_license,
        "oss_file": oss_file,
        "oss_commit": oss_commit,
        "image_paths": list(image_paths),
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_parts},
            {"role": "assistant", "content": assistant_text},
        ],
        "verifier": verifier,
        "meta": meta or {},
    }


def _extract_assistant_text(content: Any) -> str:
    if isinstance(content, list):
        parts = [
            str(b.get("text", ""))
            for b in content
            if isinstance(b, dict) and b.get("type") == "text"
        ]
        return "\n".join(parts)
    return str(content)


def verify_3d_prediction(row: dict[str, Any], pred_text: str | None = None) -> dict[str, Any]:
    """Deterministically verify a model prediction (or GT assistant response if `pred_text is None`)."""
    prediction = pred_text if pred_text is not None else _extract_assistant_text(row["messages"][-1]["content"])
    v = row["verifier"]
    kind = v["kind"]

    if kind in ("cad_csg_multiview", "cad_edit_multiview", "sdf_program_multiview", "svg_extrude_3d_multiview"):
        if kind == "cad_edit_multiview":
            orig_code = v.get("source_code", "").strip()
            if strip_markdown_fences(prediction).strip() == orig_code:
                return {"passed": False, "score": 0.0, "reason": "unedited_copy"}
        try:
            pred_sdf = eval_csg_sdf(prediction)
            gt_sdf = eval_csg_sdf(v["gt_code"])
            # Probe single point to catch shape/dtype errors early
            probe = pred_sdf(torch.zeros((2, 3), dtype=torch.float32))
            if not isinstance(probe, torch.Tensor) or probe.numel() != 2 or not torch.isfinite(probe).all():
                return {"passed": False, "score": 0.0, "reason": "invalid_sdf_output"}
        except Exception as exc:
            return {"passed": False, "score": 0.0, "reason": f"exec_error:{type(exc).__name__}:{exc}"}

        views_spec: list[tuple[str, float, float, float]] = [
            (str(it[0]), float(it[1]), float(it[2]), float(it[3])) for it in v["eval_views"]
        ]
        render_size = int(v.get("render_size", 192))
        base_color = tuple(float(c) for c in v.get("base_color", [0.35, 0.56, 0.78]))
        try:
            pred_views = render_sdf_multiview(pred_sdf, views_spec, size=render_size, base_color=base_color)
            gt_views = render_sdf_multiview(gt_sdf, views_spec, size=render_size, base_color=base_color)
        except Exception as exc:
            return {"passed": False, "score": 0.0, "reason": f"render_error:{type(exc).__name__}:{exc}"}

        mv = multiview_ssim_and_iou(pred_views, gt_views)
        # Thin extruded SVG strokes (~0.08) alias badly at grid_n=26 (voxel=0.108); use >=48 for svg_extrude_3d
        # and >=36 for general SDF/CSG tasks so thin shells and ridges are resolved cleanly.
        default_occ_grid = 48 if kind == "svg_extrude_3d_multiview" else 36
        occ_grid = max(int(v.get("occ_grid", 26)), default_occ_grid)
        occ_iou = sdf_occupancy_iou(pred_sdf, gt_sdf, grid_n=occ_grid, bound=float(v.get("occ_bound", 1.35)))
        novel_key = str(v.get("novel_view_name", views_spec[-1][0]))
        novel_ssim = mv["per_view"][novel_key]["ssim"]

        extra: dict[str, Any] = {}
        chamfer_ok = True
        if kind == "sdf_program_multiview":
            pts_p = sdf_surface_points(pred_sdf, grid_n=28, bound=float(v.get("occ_bound", 1.35)))
            pts_g = sdf_surface_points(gt_sdf, grid_n=28, bound=float(v.get("occ_bound", 1.35)))
            cd = chamfer_distance_3d(pts_p, pts_g)
            extra["chamfer_3d"] = round(cd, 6)
            chamfer_ok = cd <= float(v.get("max_chamfer", 0.06))

        min_ssim = float(v.get("min_ssim", 0.90))
        min_novel = float(v.get("min_novel_ssim", 0.88))
        min_iou = float(v.get("min_iou", 0.82))
        min_occ = float(v.get("min_occ_iou", 0.78))
        passed = (
            mv["mean_ssim"] >= min_ssim
            and novel_ssim >= min_novel
            and mv["mean_iou"] >= min_iou
            and occ_iou >= min_occ
            and chamfer_ok
        )
        score = 0.35 * max(mv["mean_ssim"], 0.0) + 0.25 * max(novel_ssim, 0.0) + 0.20 * mv["mean_iou"] + 0.20 * occ_iou
        if kind == "sdf_program_multiview" and "chamfer_3d" in extra:
            c_score = max(0.0, 1.0 - extra["chamfer_3d"] / 0.15)
            score = 0.85 * score + 0.15 * c_score
        return {
            "passed": bool(passed),
            "score": round(float(score), 6),
            "mean_ssim": mv["mean_ssim"],
            "novel_ssim": round(novel_ssim, 6),
            "mean_iou": mv["mean_iou"],
            "occ_iou": round(occ_iou, 6),
            **extra,
        }

    if kind == "mesh_script_invariants":
        mesh_path = resolve_repo_path(v["mesh_obj"])
        V_in, F_in = load_obj(mesh_path)
        op_mode = v["op_mode"]
        try:
            ns = eval_mesh_script(prediction)
        except Exception as exc:
            return {"passed": False, "score": 0.0, "reason": f"exec_error:{type(exc).__name__}:{exc}"}

        if op_mode == "analyze":
            if "analyze_mesh" not in ns or not callable(ns["analyze_mesh"]):
                return {"passed": False, "score": 0.0, "reason": "missing_analyze_mesh"}
            try:
                out = ns["analyze_mesh"](V_in.copy(), F_in.copy())
            except Exception as exc:
                return {"passed": False, "score": 0.0, "reason": f"runtime_error:{exc}"}
            exp = v["expected_stats"]
            if not isinstance(out, dict):
                return {"passed": False, "score": 0.0, "reason": "non_dict_output"}
            checks: list[bool] = []
            for key in ("num_vertices", "num_faces"):
                if key in exp:
                    checks.append(int(out.get(key, -1)) == int(exp[key]))
            for key in ("signed_volume", "surface_area", "outward_winding_ratio"):
                if key in exp:
                    ev = float(exp[key])
                    pv = float(out.get(key, -9999.0))
                    tol = max(abs(ev) * 1e-3, 2e-3)
                    checks.append(abs(pv - ev) <= tol)
            for key in ("bbox_min", "bbox_max", "extents", "centroid"):
                if key in exp:
                    ev_arr = np.asarray(exp[key], dtype=np.float64)
                    pv_arr = np.asarray(out.get(key, [999, 999, 999]), dtype=np.float64)
                    checks.append(pv_arr.shape == (3,) and float(np.max(np.abs(pv_arr - ev_arr))) <= 2e-3)
            score = sum(checks) / max(len(checks), 1)
            return {"passed": all(checks), "score": round(score, 6), "matched_checks": sum(checks), "total_checks": len(checks)}

        # Transform mode: execute `transform_mesh(V, F) -> (V_out, F_out)`
        if "transform_mesh" not in ns or not callable(ns["transform_mesh"]):
            return {"passed": False, "score": 0.0, "reason": "missing_transform_mesh"}
        try:
            res = ns["transform_mesh"](V_in.copy(), F_in.copy())
            Vp, Fp = np.asarray(res[0], dtype=np.float32), np.asarray(res[1], dtype=np.int32)
            if Vp.ndim != 2 or Vp.shape[1] != 3 or Fp.ndim != 2 or Fp.shape[1] != 3 or len(Fp) == 0:
                return {"passed": False, "score": 0.0, "reason": "bad_mesh_shapes"}
            if Fp.min() < 0 or Fp.max() >= len(Vp):
                return {"passed": False, "score": 0.0, "reason": "face_index_oob"}
            if not np.isfinite(Vp).all():
                return {"passed": False, "score": 0.0, "reason": "non_finite_vertices"}
        except Exception as exc:
            return {"passed": False, "score": 0.0, "reason": f"runtime_error:{exc}"}

        # Execute GT script to obtain exact reference mesh
        gt_ns = eval_mesh_script(v["gt_code"])
        Vg, Fg = gt_ns["transform_mesh"](V_in.copy(), F_in.copy())
        Vg, Fg = np.asarray(Vg, dtype=np.float32), np.asarray(Fg, dtype=np.int32)

        st_p = mesh_stats(Vp, Fp)
        st_g = mesh_stats(Vg, Fg)
        pts_p = sample_mesh_surface(Vp, Fp, n_points=1024, seed=17)
        pts_g = sample_mesh_surface(Vg, Fg, n_points=1024, seed=17)
        cd = chamfer_distance_3d(pts_p, pts_g)

        # Winding check (crucial for fix_winding & mirror ops)
        vol_ok = abs(st_p["signed_volume"] - st_g["signed_volume"]) <= max(abs(st_g["signed_volume"]) * 0.01, 2e-3)
        area_ok = abs(st_p["surface_area"] - st_g["surface_area"]) <= max(abs(st_g["surface_area"]) * 0.01, 2e-3)
        winding_ok = abs(st_p["outward_winding_ratio"] - st_g["outward_winding_ratio"]) <= 0.03
        bbox_err = float(
            max(
                np.max(np.abs(np.asarray(st_p["bbox_min"]) - np.asarray(st_g["bbox_min"]))),
                np.max(np.abs(np.asarray(st_p["bbox_max"]) - np.asarray(st_g["bbox_max"]))),
            )
        )
        bbox_ok = bbox_err <= 3e-3
        # Render multi-view SSIM comparison
        check_views = [("iso", 42.0, 26.0, 3.1), ("novel", -125.0, 22.0, 3.1)]
        pv = render_mesh_multiview(Vp, Fp, check_views, size=192)
        gv = render_mesh_multiview(Vg, Fg, check_views, size=192)
        mv = multiview_ssim_and_iou(pv, gv)

        max_cd = float(v.get("max_chamfer", 0.015))
        passed = cd <= max_cd and vol_ok and area_ok and winding_ok and bbox_ok and mv["mean_ssim"] >= 0.985
        cd_score = max(0.0, 1.0 - cd / max(max_cd * 4.0, 0.05))
        inv_score = (int(vol_ok) + int(area_ok) + int(winding_ok) + int(bbox_ok)) / 4.0
        score = 0.40 * mv["mean_ssim"] + 0.30 * cd_score + 0.30 * inv_score
        return {
            "passed": bool(passed),
            "score": round(float(score), 6),
            "chamfer_3d": round(cd, 6),
            "bbox_err": round(bbox_err, 6),
            "mean_ssim": mv["mean_ssim"],
            "vol_ok": vol_ok,
            "area_ok": area_ok,
            "winding_ok": winding_ok,
        }

    if kind == "mesh_pose_rerender":
        try:
            pred = extract_json_payload(prediction)
            rx = float(pred["rx_deg"])
            ry = float(pred["ry_deg"])
            rz = float(pred["rz_deg"])
            tx = float(pred["tx"])
            ty = float(pred["ty"])
            tz = float(pred["tz"])
            sc = float(pred["scale"])
        except Exception as exc:
            return {"passed": False, "score": 0.0, "reason": f"json_parse_error:{exc}"}

        mesh_path = resolve_repo_path(v["mesh_obj"])
        V_base, F_base = load_obj(mesh_path)
        V_pred = apply_pose_to_vertices(V_base, rx_deg=rx, ry_deg=ry, rz_deg=rz, tx=tx, ty=ty, tz=tz, scale=sc)
        cam = v["camera"]
        size = int(v.get("render_size", 256))
        base_color = tuple(float(c) for c in v.get("base_color", [0.35, 0.56, 0.78]))
        pred_img = render_mesh_view(
            V_pred,
            F_base,
            azim_deg=float(cam["azim_deg"]),
            elev_deg=float(cam["elev_deg"]),
            dist=float(cam["dist"]),
            size=size,
            base_color=base_color,
        )
        gt_path = resolve_repo_path(v["target_png"])
        ssim = compute_ssim(pred_img, gt_path)
        iou = compute_silhouette_iou(pred_img, gt_path)
        passed = ssim >= float(v.get("min_ssim", 0.88)) and iou >= float(v.get("min_iou", 0.82))
        score = 0.6 * max(ssim, 0.0) + 0.4 * iou
        return {
            "passed": bool(passed),
            "score": round(float(score), 6),
            "ssim": round(ssim, 6),
            "iou": round(iou, 6),
        }

    raise ValueError(f"Unknown 3D verifier kind: {kind!r}")


def self_verify_rows(rows: list[dict[str, Any]], max_workers: int = 8) -> list[dict[str, Any]]:
    def _check_one(row: dict[str, Any]) -> dict[str, Any]:
        res = verify_3d_prediction(row)
        row["verifier"]["self_check_passed"] = bool(res.get("passed")) and float(res.get("score", 0.0)) >= 0.98
        row["verifier"]["self_check_score"] = float(res.get("score", 0.0))
        row["verifier"]["self_check_details"] = res
        return row

    return run_parallel(_check_one, rows, max_workers=max_workers)
