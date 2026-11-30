"""Tracks 4 and 5 for Wave 24 + `3DModelBench v1` (100% real OSS 3D meshes):
  - Real OSS Mesh Harvester & Manifest Exporter (`meshes_manifest.json` + normalized `.obj` files
    under `runs/<split>/assets/meshes/` so downstream trainers like `track_f_3d.py` can also load them!)
  - Track 4 (`3d-mesh-script-ops`): Real OSS `.obj`/`.stl`/`.off`/`.gltf` mesh + rendered views ->
      executable Python mesh manipulation / geometric analysis script (`transform_mesh` / `analyze_mesh`)
      Train: `alecjacobson/common-3d-test-models`, `assimp/assimp`, `libigl/libigl-tutorial-data` -> 64 rows
      Eval : `KhronosGroup/glTF-Sample-Assets`, `mikedh/trimesh` -> 22 rows
  - Track 5 (`3d-pose-from-image`): Canonical reference view + rotated/translated/scaled view of a real
      OSS 3D mesh -> recover exact 3D pose JSON (`rx_deg`, `ry_deg`, `rz_deg`, `tx`, `ty`, `tz`, `scale`)
      Train: 48 rows, Eval: 16 rows
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

import wave24_3d_lib as lib


MESH_SCRIPT_SYSTEM_PROMPT = """You are an expert 3D computational geometry & mesh processing engineer.
Given a 1x2 multi-view render (ISO + FRONT) of a real 3D triangle mesh (vertices `V` of shape `(N, 3)` float32, triangle indices `F` of shape `(M, 3)` int32) and a concrete geometric processing or analysis specification, write clean, vectorized NumPy Python code implementing either:
- `def transform_mesh(V, F):` returning `(V_out, F_out)` as `(float32 [N', 3], int32 [M', 3])`, OR
- `def analyze_mesh(V, F):` returning a Python dict with the exact requested geometric metrics.
Use `import numpy as np` and `import math`. Return only valid executable Python code."""

POSE_RECOVERY_SYSTEM_PROMPT = """You are an expert 3D computer vision & rigid-body pose estimation engineer.
Given two 256x256 renders of the same 3D mesh from an identical fixed studio camera (`azim=35 deg, elev=22 deg, dist=3.35`, Z-up right-handed coordinates; bottom-left corner of Image 1 displays the camera-projected RGB axis compass: Red=+X, Green=+Y, Blue=+Z):
- Image 1: Canonical reference pose (`rx_deg=0, ry_deg=0, rz_deg=0, tx=0, ty=0, tz=0, scale=1.0`)
- Image 2: Transformed target pose obtained by applying `V' = (V * scale) @ (Rz @ Ry @ Rx).T + [tx, ty, tz]` (intrinsic XYZ Euler angles in degrees).
Recover the exact 3D pose parameters as a single JSON object with keys `rx_deg`, `ry_deg`, `rz_deg`, `tx`, `ty`, `tz`, `scale`.
Return only valid JSON."""


# ---------------------------------------------------------------------------
# Curated Real OSS Mesh Lists (100% repo-disjoint AND asset-disjoint!)
# ---------------------------------------------------------------------------

TRAIN_MESH_SPECS: list[tuple[str, str, str]] = [
    # (oss_repo, oss_license, rel_file)
    ("alecjacobson/common-3d-test-models", "MIT", "data/spot.obj"),
    ("alecjacobson/common-3d-test-models", "MIT", "data/cow.obj"),
    ("alecjacobson/common-3d-test-models", "MIT", "data/suzanne.obj"),
    ("alecjacobson/common-3d-test-models", "MIT", "data/teapot.obj"),
    ("alecjacobson/common-3d-test-models", "MIT", "data/beetle.obj"),
    ("alecjacobson/common-3d-test-models", "MIT", "data/rocker-arm.obj"),
    ("alecjacobson/common-3d-test-models", "MIT", "data/fandisk.obj"),
    ("alecjacobson/common-3d-test-models", "MIT", "data/homer.obj"),
    ("alecjacobson/common-3d-test-models", "MIT", "data/cheburashka.obj"),
    ("alecjacobson/common-3d-test-models", "MIT", "data/beetle-alt.obj"),
    ("assimp/assimp", "BSD-3-Clause", "test/models/OBJ/spider.obj"),
    ("assimp/assimp", "BSD-3-Clause", "test/models/OBJ/WusonOBJ.obj"),
    ("assimp/assimp", "BSD-3-Clause", "test/models/OBJ/regr01.obj"),
    ("assimp/assimp", "BSD-3-Clause", "test/models/STL/3DSMaxExport.STL"),
    ("assimp/assimp", "BSD-3-Clause", "test/models/STL/Spider_binary.stl"),
    ("assimp/assimp", "BSD-3-Clause", "test/models/STL/sphereWithHole.stl"),
    ("assimp/assimp", "BSD-3-Clause", "test/models/OBJ/box.obj"),
    ("libigl/libigl-tutorial-data", "MPL-2.0", "3holes.off"),
    ("libigl/libigl-tutorial-data", "MPL-2.0", "arm.obj"),
    ("libigl/libigl-tutorial-data", "MPL-2.0", "bumpy-cube.obj"),
    ("libigl/libigl-tutorial-data", "MPL-2.0", "bumpy.off"),
    ("libigl/libigl-tutorial-data", "MPL-2.0", "camelhead.off"),
    ("libigl/libigl-tutorial-data", "MPL-2.0", "decimated-knight.off"),
    ("libigl/libigl-tutorial-data", "MPL-2.0", "elephant.obj"),
    ("libigl/libigl-tutorial-data", "MPL-2.0", "fertility.off"),
    ("libigl/libigl-tutorial-data", "MPL-2.0", "halftunnel.off"),
    ("libigl/libigl-tutorial-data", "MPL-2.0", "horse_quad.obj"),
    ("libigl/libigl-tutorial-data", "MPL-2.0", "lilium.obj"),
    ("libigl/libigl-tutorial-data", "MPL-2.0", "lion.off"),
    ("libigl/libigl-tutorial-data", "MPL-2.0", "screwdriver.off"),
    ("libigl/libigl-tutorial-data", "MPL-2.0", "snail.obj"),
    ("libigl/libigl-tutorial-data", "MPL-2.0", "truck.obj"),
]

# Strictly repo-disjoint AND asset-disjoint from Train (skips box/cube/suzanne/fandisk/teapot/rabbit)
EVAL_MESH_SPECS: list[tuple[str, str, str]] = [
    ("KhronosGroup/glTF-Sample-Assets", "CC0-1.0", "Models/Avocado/glTF/Avocado.gltf"),
    ("KhronosGroup/glTF-Sample-Assets", "CC0-1.0", "Models/BarramundiFish/glTF/BarramundiFish.gltf"),
    ("KhronosGroup/glTF-Sample-Assets", "CC0-1.0", "Models/BoomBox/glTF/BoomBox.gltf"),
    ("KhronosGroup/glTF-Sample-Assets", "CC-BY-4.0", "Models/CesiumMilkTruck/glTF/CesiumMilkTruck.gltf"),
    ("KhronosGroup/glTF-Sample-Assets", "CC-BY-NC-4.0", "Models/DamagedHelmet/glTF/DamagedHelmet.gltf"),
    ("KhronosGroup/glTF-Sample-Assets", "CC0-1.0", "Models/Duck/glTF/Duck.gltf"),
    ("KhronosGroup/glTF-Sample-Assets", "CC0-1.0", "Models/Fox/glTF/Fox.gltf"),
    ("KhronosGroup/glTF-Sample-Assets", "CC0-1.0", "Models/Lantern/glTF/Lantern.gltf"),
    ("KhronosGroup/glTF-Sample-Assets", "CC0-1.0", "Models/WaterBottle/glTF/WaterBottle.gltf"),
    ("mikedh/trimesh", "MIT", "models/20mm-xyz-cube.stl"),
    ("mikedh/trimesh", "MIT", "models/ADIS16480.STL"),
    ("mikedh/trimesh", "MIT", "models/angle_block.STL"),
    ("mikedh/trimesh", "MIT", "models/ballA.off"),
    ("mikedh/trimesh", "MIT", "models/capsule.obj"),
    ("mikedh/trimesh", "MIT", "models/chair_model.obj"),
    ("mikedh/trimesh", "MIT", "models/cylinder.stl"),
    ("mikedh/trimesh", "MIT", "models/featuretype.STL"),
    ("mikedh/trimesh", "MIT", "models/fuze.obj"),
    ("mikedh/trimesh", "MIT", "models/ico4.obj"),
    ("mikedh/trimesh", "MIT", "models/idler_riser.STL"),
    ("mikedh/trimesh", "MIT", "models/octagonal_pocket.stl"),
    ("mikedh/trimesh", "MIT", "models/plate_holes.STL"),
    ("mikedh/trimesh", "MIT", "models/quadknot.obj"),
    ("mikedh/trimesh", "MIT", "models/torus.STL"),
    ("mikedh/trimesh", "MIT", "models/tube.obj"),
    ("mikedh/trimesh", "MIT", "models/wallhole.obj"),
]


def harvest_real_oss_meshes(split: str) -> list[dict[str, Any]]:
    """Load, normalize, optionally grid-simplify overly dense (>6500 faces) real OSS meshes,
    save them cleanly as `.obj` under `runs/<split>/assets/meshes/`, and write `meshes_manifest.json`
    so downstream components (e.g. `track_f_3d.py`) can load real OSS 3D meshes directly.
    """
    specs = TRAIN_MESH_SPECS if split == "train" else EVAL_MESH_SPECS
    mesh_dir = lib.assets_dir_for(split, "meshes")
    manifest: list[dict[str, Any]] = []

    for repo, lic, rel_file in specs:
        rdir, commit = lib.get_oss_repo_dir(repo)
        src_path = rdir / rel_file
        if not src_path.is_file():
            continue
        try:
            V, F = lib.load_mesh(src_path)
            if len(V) < 8 or len(F) < 12:
                continue
            if len(F) > 6500:
                V, F = lib.simplify_mesh_grid(V, F, grid_res=34)
            Vn, Fn = lib.normalize_mesh(V, F, target_extent=1.65)
            # Ensure finite & non-degenerate
            if len(Fn) < 12 or not np.isfinite(Vn).all():
                continue
            ext = Vn.max(axis=0) - Vn.min(axis=0)
            if float(np.min(ext)) < 0.04:
                continue
        except Exception:
            continue

        repo_tag = repo.split("/")[-1].lower().replace("-", "_")
        stem = Path(rel_file).stem.lower().replace("-", "_").replace(".", "_")
        slug = f"{repo_tag}__{stem}"
        obj_path = mesh_dir / f"{slug}.obj"
        lib.save_obj(obj_path, Vn, Fn)
        st = lib.mesh_stats(Vn, Fn)
        manifest.append({
            "slug": slug,
            "oss_repo": repo,
            "oss_license": lic,
            "oss_file": rel_file,
            "oss_commit": commit,
            "mesh_obj": lib.repo_rel(obj_path),
            "stats": st,
        })

    manifest_path = lib.split_out_dir(split) / "meshes_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


# ---------------------------------------------------------------------------
# Track 4 (`3d-mesh-script-ops`): 8 Diverse Geometric Mesh Operations
# ---------------------------------------------------------------------------

def _mesh_op_recipes(idx: int) -> dict[str, Any]:
    """Return one of 8 deterministic real-world 3D mesh script operations."""
    kind = idx % 8
    if kind == 0:
        return {
            "op_id": "normalize_unit_cube",
            "op_mode": "transform",
            "needs_perturbed_input": True,
            "desc": (
                "Center the mesh's axis-aligned bounding box at the origin `(0, 0, 0)` and uniformly scale it "
                "so the maximum bounding-box extent equals `1.0` (fitting tightly inside `[-0.5, 0.5]^3`)."
            ),
            "code": (
                "import numpy as np\n\n"
                "def transform_mesh(V, F):\n"
                "    V = np.asarray(V, dtype=np.float32)\n"
                "    F = np.asarray(F, dtype=np.int32)\n"
                "    bmin = V.min(axis=0)\n"
                "    bmax = V.max(axis=0)\n"
                "    center = 0.5 * (bmin + bmax)\n"
                "    extent = float(np.max(bmax - bmin))\n"
                "    V_out = (V - center) / max(extent, 1e-8)\n"
                "    return V_out.astype(np.float32), F"
            ),
        }
    if kind == 1:
        return {
            "op_id": "compute_mesh_metrics",
            "op_mode": "analyze",
            "needs_perturbed_input": False,
            "desc": (
                "Write `analyze_mesh(V, F)` returning a dictionary with exact keys: "
                "`num_vertices`, `num_faces`, `bbox_min`, `bbox_max`, `extents`, `centroid` (area-weighted surface centroid), "
                "`signed_volume`, `surface_area`, and `outward_winding_ratio` (fraction of faces whose cross-product normal has positive dot product with `face_center - mean(V)`)."
            ),
            "code": (
                "import numpy as np\n\n"
                "def analyze_mesh(V, F):\n"
                "    V = np.asarray(V, dtype=np.float64)\n"
                "    F = np.asarray(F, dtype=np.int32)\n"
                "    v0, v1, v2 = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]\n"
                "    cross = np.cross(v1 - v0, v2 - v0)\n"
                "    areas = 0.5 * np.linalg.norm(cross, axis=1)\n"
                "    surface_area = float(np.sum(areas))\n"
                "    signed_volume = float(np.sum(np.einsum('ij,ij->i', v0, np.cross(v1, v2))) / 6.0)\n"
                "    centers = (v0 + v1 + v2) / 3.0\n"
                "    centroid = (centers * areas[:, None]).sum(axis=0) / max(surface_area, 1e-12)\n"
                "    outward = np.einsum('ij,ij->i', centers - V.mean(axis=0), cross) > 0.0\n"
                "    bmin, bmax = V.min(axis=0), V.max(axis=0)\n"
                "    return {\n"
                "        'num_vertices': int(len(V)),\n"
                "        'num_faces': int(len(F)),\n"
                "        'bbox_min': [float(x) for x in bmin],\n"
                "        'bbox_max': [float(x) for x in bmax],\n"
                "        'extents': [float(x) for x in (bmax - bmin)],\n"
                "        'centroid': [float(x) for x in centroid],\n"
                "        'signed_volume': signed_volume,\n"
                "        'surface_area': surface_area,\n"
                "        'outward_winding_ratio': float(np.mean(outward)),\n"
                "    }"
            ),
        }
    if kind == 2:
        return {
            "op_id": "fix_inverted_winding",
            "op_mode": "transform",
            "invert_input_winding": True,
            "desc": (
                "This mesh's triangle face winding may be inverted (inward-pointing face normals / negative signed volume). "
                "Write `transform_mesh(V, F)` to check the outward-normal orientation (using `sum((face_center - mean(V)) . cross(v1-v0, v2-v0) > 0) < 0.5 * M`) "
                "and flip all triangle windings `(f0, f2, f1)` if inverted, leaving vertices unchanged."
            ),
            "code": (
                "import numpy as np\n\n"
                "def transform_mesh(V, F):\n"
                "    V = np.asarray(V, dtype=np.float32)\n"
                "    F = np.asarray(F, dtype=np.int32).copy()\n"
                "    v0, v1, v2 = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]\n"
                "    cross = np.cross(v1 - v0, v2 - v0)\n"
                "    centers = (v0 + v1 + v2) / 3.0\n"
                "    outward_ratio = float(np.mean(np.einsum('ij,ij->i', centers - V.mean(axis=0), cross) > 0.0))\n"
                "    if outward_ratio < 0.5:\n"
                "        F = F[:, [0, 2, 1]]\n"
                "    return V, F.astype(np.int32)"
            ),
        }
    if kind == 3:
        rot_choices = [(30, 0, 45), (0, 45, -30), (-25, 35, 15), (45, -20, 60)]
        sc_choices = [(1.25, 0.85, 1.10), (0.80, 1.30, 0.90), (1.15, 1.15, 0.70), (0.90, 0.75, 1.35)]
        rx, ry, rz = rot_choices[(idx // 8) % len(rot_choices)]
        sx, sy, sz = sc_choices[(idx // 8) % len(sc_choices)]
        return {
            "op_id": f"rotate_scale_{rx}_{ry}_{rz}",
            "op_mode": "transform",
            "desc": (
                f"Apply an intrinsic XYZ Euler rotation `(rx={rx} deg, ry={ry} deg, rz={rz} deg)` using `R = Rz @ Ry @ Rx` "
                f"(`V_rot = V @ R.T`), followed by non-uniform scaling `(sx={sx}, sy={sy}, sz={sz})`."
            ),
            "code": (
                "import math\nimport numpy as np\n\n"
                "def transform_mesh(V, F):\n"
                "    V = np.asarray(V, dtype=np.float32)\n"
                "    F = np.asarray(F, dtype=np.int32)\n"
                f"    rx, ry, rz = math.radians({rx}), math.radians({ry}), math.radians({rz})\n"
                "    cx, sx = math.cos(rx), math.sin(rx)\n"
                "    cy, sy = math.cos(ry), math.sin(ry)\n"
                "    cz, sz = math.cos(rz), math.sin(rz)\n"
                "    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], dtype=np.float32)\n"
                "    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float32)\n"
                "    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], dtype=np.float32)\n"
                "    R = Rz @ Ry @ Rx\n"
                f"    S = np.array([{sx}, {sy}, {sz}], dtype=np.float32)\n"
                "    V_out = (V @ R.T) * S[None, :]\n"
                "    return V_out.astype(np.float32), F"
            ),
        }
    if kind == 4:
        axis_idx = (idx // 8) % 3
        axis_name = ("X", "Y", "Z")[axis_idx]
        plane_name = ("YZ", "XZ", "XY")[axis_idx]
        return {
            "op_id": f"mirror_{axis_name.lower()}_preserve_winding",
            "op_mode": "transform",
            "desc": (
                f"Mirror the mesh across the {plane_name} plane by negating coordinate {axis_name} (`V[:, {axis_idx}] *= -1`), "
                f"and flip every triangle's winding `(f0, f2, f1)` to preserve outward-pointing surface normals."
            ),
            "code": (
                "import numpy as np\n\n"
                "def transform_mesh(V, F):\n"
                "    V_out = np.asarray(V, dtype=np.float32).copy()\n"
                f"    V_out[:, {axis_idx}] *= -1.0\n"
                "    F_out = np.asarray(F, dtype=np.int32)[:, [0, 2, 1]].copy()\n"
                "    return V_out, F_out"
            ),
        }
    if kind == 5:
        k_val = [0.28, -0.32, 0.22, -0.25][(idx // 8) % 4]
        return {
            "op_id": f"shear_xz_recenter",
            "op_mode": "transform",
            "desc": (
                f"Apply a horizontal X-from-Z shear (`x' = x + {k_val} * z`) to all vertices, "
                f"then recenter the sheared mesh's bounding-box midpoint to the origin `(0, 0, 0)`."
            ),
            "code": (
                "import numpy as np\n\n"
                "def transform_mesh(V, F):\n"
                "    V_out = np.asarray(V, dtype=np.float32).copy()\n"
                f"    V_out[:, 0] = V_out[:, 0] + {k_val} * V_out[:, 2]\n"
                "    center = 0.5 * (V_out.min(axis=0) + V_out.max(axis=0))\n"
                "    V_out = V_out - center[None, :]\n"
                "    return V_out.astype(np.float32), np.asarray(F, dtype=np.int32)"
            ),
        }
    if kind == 6:
        return {
            "op_id": "slice_upper_half_z0",
            "op_mode": "transform",
            "desc": (
                "Slice the mesh at the `z = 0.0` plane by keeping only triangles whose centroid satisfies `z >= 0.0`, "
                "compacting `V` to only the referenced vertices and remapping `F` indices to `0 .. N'-1`."
            ),
            "code": (
                "import numpy as np\n\n"
                "def transform_mesh(V, F):\n"
                "    V = np.asarray(V, dtype=np.float32)\n"
                "    F = np.asarray(F, dtype=np.int32)\n"
                "    tri_z = (V[F[:, 0], 2] + V[F[:, 1], 2] + V[F[:, 2], 2]) / 3.0\n"
                "    F_keep = F[tri_z >= 0.0]\n"
                "    used, inv = np.unique(F_keep.ravel(), return_inverse=True)\n"
                "    V_out = V[used].astype(np.float32)\n"
                "    F_out = inv.reshape(-1, 3).astype(np.int32)\n"
                "    return V_out, F_out"
            ),
        }
    return {
        "op_id": "align_build_plate_z0",
        "op_mode": "transform",
        "needs_perturbed_input": True,
        "desc": (
            "Seat the mesh flush on a 3D-printer build plate at `z = 0.0` by translating it so that "
            "`min(Z) == 0.0` while centering the X and Y bounding-box midpoints at `0.0`."
        ),
        "code": (
            "import numpy as np\n\n"
            "def transform_mesh(V, F):\n"
            "    V = np.asarray(V, dtype=np.float32)\n"
            "    F = np.asarray(F, dtype=np.int32)\n"
            "    bmin = V.min(axis=0)\n"
            "    bmax = V.max(axis=0)\n"
            "    shift = np.array([0.5 * (bmin[0] + bmax[0]), 0.5 * (bmin[1] + bmax[1]), bmin[2]], dtype=np.float32)\n"
            "    return (V - shift[None, :]).astype(np.float32), F"
        ),
    }


def build_track4_mesh_script_ops(
    train_manifest: list[dict[str, Any]],
    eval_manifest: list[dict[str, Any]],
    max_workers: int = 8,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Build Track 4 (`3d-mesh-script-ops`): 64 Train + 22 Eval rows on real OSS 3D meshes."""
    shown_views = [("iso", 42.0, 26.0, 3.1), ("front", 0.0, 8.0, 3.1)]

    def _build_split(split: str, manifest: list[dict[str, Any]], target_count: int) -> list[dict[str, Any]]:
        img_dir = lib.assets_dir_for(split, "mesh_ops")
        mesh_dir = lib.assets_dir_for(split, "meshes")
        tasks: list[tuple[int, dict[str, Any], dict[str, Any]]] = []
        for idx in range(target_count):
            m = manifest[idx % len(manifest)]
            rec = _mesh_op_recipes(idx)
            tasks.append((idx, m, rec))

        def _make_one(item: tuple[int, dict[str, Any], dict[str, Any]]) -> dict[str, Any] | None:
            idx, m, rec = item
            V, F = lib.load_obj(lib.resolve_repo_path(m["mesh_obj"]))
            use_mesh_rel = m["mesh_obj"]

            # For normalize/align ops, apply a known offset/scale to create an unnormalized real input mesh
            if rec.get("needs_perturbed_input"):
                V_in = V * 1.45 + np.array([0.35, -0.25, 0.40], dtype=np.float32)[None, :]
                F_in = F
                in_path = mesh_dir / f"{m['slug']}__in_{idx:02d}.obj"
                lib.save_obj(in_path, V_in, F_in)
                use_mesh_rel = lib.repo_rel(in_path)
            elif rec.get("invert_input_winding"):
                # Ensure input truly has inverted winding
                st_cur = lib.mesh_stats(V, F)
                F_in = F[:, [0, 2, 1]].copy() if st_cur["outward_winding_ratio"] >= 0.5 else F.copy()
                V_in = V
                in_path = mesh_dir / f"{m['slug']}__inv_{idx:02d}.obj"
                lib.save_obj(in_path, V_in, F_in)
                use_mesh_rel = lib.repo_rel(in_path)
            else:
                V_in, F_in = V, F

            # Sanity-check slice op yields enough faces
            if rec["op_id"] == "slice_upper_half_z0":
                tri_z = (V_in[F_in[:, 0], 2] + V_in[F_in[:, 1], 2] + V_in[F_in[:, 2], 2]) / 3.0
                if int(np.sum(tri_z >= 0.0)) < 12:
                    # Shift slightly so z=0 cuts cleanly across the mesh
                    V_in = V_in - np.array([0.0, 0.0, float(np.median(V_in[:, 2]))], dtype=np.float32)[None, :]
                    in_path = mesh_dir / f"{m['slug']}__slice_{idx:02d}.obj"
                    lib.save_obj(in_path, V_in, F_in)
                    use_mesh_rel = lib.repo_rel(in_path)

            st_in = lib.mesh_stats(V_in, F_in)
            # Render normalized view of input mesh for clean studio presentation
            Vn_vis, Fn_vis = lib.normalize_mesh(V_in, F_in, target_extent=1.65)
            views = lib.render_mesh_multiview(Vn_vis, Fn_vis, shown_views, size=256, base_color=(0.38, 0.56, 0.74))
            sheet = lib.make_multiview_sheet(views, ["iso", "front"], grid=(1, 2))
            img_path = img_dir / f"{m['slug']}__{rec['op_id']}_{idx:02d}.png"
            sheet.save(img_path, optimize=True)
            rel_img = lib.repo_rel(img_path)

            user_text = (
                f"The attached 1x2 render (ISO + FRONT) shows the real OSS 3D triangle mesh `{m['oss_file']}` "
                f"(from `{m['oss_repo']}`, license `{m['oss_license']}`).\n"
                f"Input mesh summary: `V` has {st_in['num_vertices']} vertices, `F` has {st_in['num_faces']} triangles, "
                f"bounding box `min={st_in['bbox_min']}`, `max={st_in['bbox_max']}`.\n\n"
                f"Task (`{rec['op_id']}`): {rec['desc']}\n\n"
                f"Return only executable Python code."
            )
            verifier: dict[str, Any] = {
                "kind": "mesh_script_invariants",
                "op_mode": rec["op_mode"],
                "mesh_obj": use_mesh_rel,
                "gt_code": rec["code"],
            }
            if rec["op_mode"] == "analyze":
                verifier["expected_stats"] = st_in
            else:
                verifier["max_chamfer"] = 0.015

            return lib.make_3d_row(
                row_id=f"w24_mesh_{split}_{idx:02d}_{m['slug']}_{rec['op_id']}",
                split=split,
                family="3d-mesh-ops",
                track="3d-mesh-script-ops",
                task_type=f"mesh_{rec['op_mode']}",
                oss_repo=m["oss_repo"],
                oss_license=m["oss_license"],
                oss_file=m["oss_file"],
                oss_commit=m["oss_commit"],
                image_paths=[rel_img],
                system_prompt=MESH_SCRIPT_SYSTEM_PROMPT,
                user_text=user_text,
                assistant_text=rec["code"],
                verifier=verifier,
                meta={
                    "mesh_slug": m["slug"],
                    "op_id": rec["op_id"],
                    "num_vertices": st_in["num_vertices"],
                    "num_faces": st_in["num_faces"],
                },
            )

        rows = [x for x in lib.run_parallel(_make_one, tasks, max_workers=max_workers) if x is not None]
        return lib.self_verify_rows(rows, max_workers=max_workers)

    train_rows = _build_split("train", train_manifest, 64)
    eval_rows = _build_split("eval", eval_manifest, 22)
    return train_rows, eval_rows


# ---------------------------------------------------------------------------
# Track 5 (`3d-pose-from-image`): Rigid + Scale 3D Pose Recovery
# ---------------------------------------------------------------------------

def _pose_schedule(idx: int) -> dict[str, float]:
    """Deterministic diverse 3D poses (clean Euler angles, translations, uniform scales)."""
    rx_pool = [-45.0, -30.0, -15.0, 0.0, 15.0, 30.0, 45.0]
    ry_pool = [-30.0, -15.0, 0.0, 15.0, 30.0, 45.0]
    rz_pool = [-120.0, -90.0, -60.0, -30.0, 30.0, 45.0, 60.0, 90.0, 120.0, 150.0]
    tx_pool = [-0.20, -0.10, 0.0, 0.10, 0.20]
    ty_pool = [-0.15, 0.0, 0.15]
    tz_pool = [-0.15, -0.08, 0.0, 0.08, 0.15]
    sc_pool = [0.78, 0.85, 0.92, 1.0, 1.08, 1.15]
    return {
        "rx_deg": rx_pool[(idx * 3 + 1) % len(rx_pool)],
        "ry_deg": ry_pool[(idx * 5 + 2) % len(ry_pool)],
        "rz_deg": rz_pool[(idx * 7 + 3) % len(rz_pool)],
        "tx": tx_pool[(idx * 2 + 1) % len(tx_pool)],
        "ty": ty_pool[(idx * 3) % len(ty_pool)],
        "tz": tz_pool[(idx * 4 + 2) % len(tz_pool)],
        "scale": sc_pool[(idx * 5 + 1) % len(sc_pool)],
    }


def build_track5_pose_from_image(
    train_manifest: list[dict[str, Any]],
    eval_manifest: list[dict[str, Any]],
    max_workers: int = 8,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Build Track 5 (`3d-pose-from-image`): 48 Train + 16 Eval rows on real OSS 3D meshes."""
    cam = {"azim_deg": 35.0, "elev_deg": 22.0, "dist": 3.35}
    pose_color = (0.45, 0.58, 0.72)

    def _build_split(split: str, manifest: list[dict[str, Any]], target_count: int) -> list[dict[str, Any]]:
        out_dir = lib.assets_dir_for(split, "pose")
        # Prefer visually asymmetric real meshes (skip plain cube/ico/sphere where rotations are ambiguous)
        ambiguous = {"box", "ico4", "balla", "cylinder", "torus", "capsule", "tube"}
        good_meshes = [m for m in manifest if m["slug"].split("__")[-1] not in ambiguous]
        if len(good_meshes) < 6:
            good_meshes = manifest

        tasks = [(idx, good_meshes[idx % len(good_meshes)], _pose_schedule(idx)) for idx in range(target_count)]

        def _make_one(item: tuple[int, dict[str, Any], dict[str, float]]) -> dict[str, Any]:
            idx, m, pose = item
            V, F = lib.load_obj(lib.resolve_repo_path(m["mesh_obj"]))
            ref_img = lib.render_mesh_view(
                V, F,
                azim_deg=cam["azim_deg"], elev_deg=cam["elev_deg"], dist=cam["dist"],
                size=256, base_color=pose_color,
            )
            # Overlay a crisp camera-projected RGB XYZ axis compass (Red=+X, Green=+Y, Blue=+Z) on Image 1
            ref_pil = Image.fromarray(ref_img, mode="RGB")
            try:
                from PIL import ImageDraw
                draw = ImageDraw.Draw(ref_pil)
                _eye, right, up, _fwd = lib._camera_basis(
                    float(cam["azim_deg"]), float(cam["elev_deg"]), float(cam["dist"])
                )
                ox, oy, arm = 30.0, 224.0, 20.0
                for vec, col, lbl in (
                    (np.array([1.0, 0.0, 0.0], dtype=np.float32), (220, 38, 38), "X"),
                    (np.array([0.0, 1.0, 0.0], dtype=np.float32), (22, 163, 74), "Y"),
                    (np.array([0.0, 0.0, 1.0], dtype=np.float32), (37, 99, 235), "Z"),
                ):
                    dx = float(np.dot(vec, right)) * arm
                    dy = -float(np.dot(vec, up)) * arm
                    draw.line([(ox, oy), (ox + dx, oy + dy)], fill=col, width=2)
                    draw.text((ox + dx + (2 if dx >= 0 else -7), oy + dy + (-6 if dy <= 0 else 1)), lbl, fill=col)
            except Exception:
                pass
            V_posed = lib.apply_pose_to_vertices(V, **pose)
            tgt_img = lib.render_mesh_view(
                V_posed, F,
                azim_deg=cam["azim_deg"], elev_deg=cam["elev_deg"], dist=cam["dist"],
                size=256, base_color=pose_color,
            )

            ref_path = out_dir / f"{m['slug']}_ref.png"
            ref_pil.save(ref_path, optimize=True)
            tgt_path = out_dir / f"{m['slug']}_pose_{idx:02d}.png"
            Image.fromarray(tgt_img, mode="RGB").save(tgt_path, optimize=True)

            rel_ref = lib.repo_rel(ref_path)
            rel_tgt = lib.repo_rel(tgt_path)
            gt_json = json.dumps(pose, indent=2)

            user_text = (
                f"Both 256x256 images render the same real OSS 3D mesh (`{m['oss_file']}` from `{m['oss_repo']}`) "
                f"from the identical studio camera (`azim={cam['azim_deg']} deg, elev={cam['elev_deg']} deg, dist={cam['dist']}`).\n"
                f"- Image 1 is the canonical reference pose (`rx_deg=0, ry_deg=0, rz_deg=0, tx=0, ty=0, tz=0, scale=1.0`).\n"
                f"- Image 2 shows the mesh after applying uniform scale `scale`, intrinsic XYZ Euler rotation `(rx_deg, ry_deg, rz_deg)` "
                f"via `R = Rz @ Ry @ Rx`, and translation `(tx, ty, tz)`.\n\n"
                f"Recover the exact 3D pose JSON object (`rx_deg`, `ry_deg`, `rz_deg`, `tx`, `ty`, `tz`, `scale`). "
                f"Return only valid JSON."
            )
            return lib.make_3d_row(
                row_id=f"w24_pose_{split}_{idx:02d}_{m['slug']}",
                split=split,
                family="3d-pose",
                track="3d-pose-from-image",
                task_type="pose_estimation_from_views",
                oss_repo=m["oss_repo"],
                oss_license=m["oss_license"],
                oss_file=m["oss_file"],
                oss_commit=m["oss_commit"],
                image_paths=[rel_ref, rel_tgt],
                system_prompt=POSE_RECOVERY_SYSTEM_PROMPT,
                user_text=user_text,
                assistant_text=gt_json,
                verifier={
                    "kind": "mesh_pose_rerender",
                    "mesh_obj": m["mesh_obj"],
                    "target_png": rel_tgt,
                    "camera": cam,
                    "base_color": list(pose_color),
                    "render_size": 256,
                    "min_ssim": 0.88,
                    "min_iou": 0.82,
                    "gt_pose": pose,
                },
                meta={"mesh_slug": m["slug"], "pose": pose},
            )

        rows = lib.run_parallel(_make_one, tasks, max_workers=max_workers)
        return lib.self_verify_rows(rows, max_workers=max_workers)

    train_rows = _build_split("train", train_manifest, 48)
    eval_rows = _build_split("eval", eval_manifest, 16)
    return train_rows, eval_rows


if __name__ == "__main__":
    tr_m = harvest_real_oss_meshes("train")
    ev_m = harvest_real_oss_meshes("eval")
    print(f"Harvested real OSS meshes: train={len(tr_m)}, eval={len(ev_m)}")
    t4_tr, t4_ev = build_track4_mesh_script_ops(tr_m, ev_m, max_workers=8)
    print(f"Track 4: train={len(t4_tr)} (pass={sum(r['verifier']['self_check_passed'] for r in t4_tr)}), eval={len(t4_ev)} (pass={sum(r['verifier']['self_check_passed'] for r in t4_ev)})")
    t5_tr, t5_ev = build_track5_pose_from_image(tr_m, ev_m, max_workers=8)
    print(f"Track 5: train={len(t5_tr)} (pass={sum(r['verifier']['self_check_passed'] for r in t5_tr)}), eval={len(t5_ev)} (pass={sum(r['verifier']['self_check_passed'] for r in t5_ev)})")
