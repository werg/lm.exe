"""Track 2 (`3d-model-edit`) for Wave 24 + `3DModelBench v1`:
  Given rendered views (ISO + FRONT) + existing Python 3D CSG/SDF code + concrete
  geometric/structural edit instruction -> output the edited Python 3D CAD code!

  Strictly repo-disjoint:
    Train: `openscad/openscad` (CC0-1.0), `mrdoob/three.js` (MIT) -> 52 rows
    Eval : `CadQuery/cadquery` (Apache-2.0), `BelfrySCAD/BOSL2` (BSD-2-Clause) -> 18 rows

  Verified deterministically by:
    - Executing edited code -> rendering seen views AND unseen novel camera angle
    - Multi-view SSIM >= 0.94, novel-view SSIM >= 0.92, silhouette IoU >= 0.88
    - 3D volumetric occupancy IoU >= 0.85
    - Rejecting unedited copies (strictly checks diff against source code)
"""

from __future__ import annotations

from typing import Any

import torch

import wave24_3d_lib as lib
import wave24_3d_cad_sdf as cad_mod


EDIT_SYSTEM_PROMPT = """You are an expert 3D CAD & parametric CSG editing engineer.
Given a 1x2 multi-view render (ISO + FRONT) of an existing 3D solid, its current Python CSG/SDF code defining `def build_model():`, and a concrete geometric/structural edit instruction, modify the Python code cleanly and minimally to implement the requested 3D edit.
Exact CSG/SDF function signatures (`math` is pre-imported):
- Primitives: `box(size)`, `rounded_box(size, r)`, `sphere(r)`, `cylinder(r, h)`, `cone(r1, r2, h)`, `torus(R, r)`, `capsule(a, b, r)`, `octahedron(s)`, `prism(n, r, h)`, `slab(z0, z1)`, `extrude_polygon(pts_2d, h, bevel=0.0)`
- Combinators & Transforms: `union(*shapes)`, `difference(base, *cutters)`, `intersection(*shapes)`, `smooth_union(a, b, k)`, `smooth_difference(base, cutter, k)`, `smooth_intersection(a, b, k)`, `shell(s, thickness)`, `round_sdf(s, r)`, `translate(s, (x, y, z))`, `rotate(s, rx=0.0, ry=0.0, rz=0.0)` (degrees), `scale(s, factor_or_vec3)`, `mirror(s, axis)`, `repeat_polar(s, n, axis)`.
Return only the complete updated executable Python code defining `build_model()`."""


def _wrap_edit(source_code: str, edit_lines: list[str]) -> str:
    """Apply a clean, minimal edit directly to `build_model()` by wrapping its returned expression."""
    lines = source_code.strip().splitlines()
    # Find the final `return ...` inside build_model()
    ret_idx = -1
    for i in range(len(lines) - 1, -1, -1):
        if lines[i].lstrip().startswith("return "):
            ret_idx = i
            break
    if ret_idx < 0:
        raise ValueError("Source CAD code missing `return ` statement")
    indent = lines[ret_idx][: len(lines[ret_idx]) - len(lines[ret_idx].lstrip())]
    expr = lines[ret_idx].lstrip()[len("return ") :]
    new_lines = list(lines[:ret_idx])
    new_lines.append(f"{indent}base = {expr}")
    for el in edit_lines:
        new_lines.append(f"{indent}{el}")
    return "\n".join(new_lines)


def _edit_recipes() -> list[dict[str, Any]]:
    """8 concrete, diverse geometric/structural 3D CAD edit operations."""
    return [
        {
            "edit_id": "hollow_shell_open_top",
            "category": "shell_hollow",
            "instruction": (
                "Hollow out the solid into a thin-walled shell with wall thickness `0.10` (`shell(base, 0.10)`) "
                "and slice away everything above `z = 0.28` using `intersection(..., slab(-1.5, 0.28))` so the interior cavity is open from the top."
            ),
            "edit_lines": [
                "hollowed = shell(base, 0.10)",
                "return intersection(hollowed, slab(-1.5, 0.28))",
            ],
        },
        {
            "edit_id": "drill_4_bolt_holes",
            "category": "boolean_drill_pattern",
            "instruction": (
                "Drill 4 symmetric vertical cylindrical mounting bolt holes of radius `0.095` (height `2.0`) "
                "completely through the model at `(x, y) = (+/-0.34, +/-0.34)` using `mirror` on X and Y."
            ),
            "edit_lines": [
                "bolt = translate(cylinder(0.095, 2.0), (0.34, 0.34, 0.0))",
                "bolts = mirror(mirror(bolt, 'x'), 'y')",
                "return difference(base, bolts)",
            ],
        },
        {
            "edit_id": "central_slot_along_x",
            "category": "boolean_slot_cut",
            "instruction": (
                "Cut a central open slot running completely along the X axis with Y-width `0.24` (`box((2.2, 0.24, 1.4))`) "
                "positioned at `z = 0.45` so it carves cleanly across the upper section of the solid."
            ),
            "edit_lines": [
                "slot = translate(box((2.2, 0.24, 1.4)), (0.0, 0.0, 0.45))",
                "return difference(base, slot)",
            ],
        },
        {
            "edit_id": "smooth_blend_base_flange",
            "category": "smooth_blend_flange",
            "instruction": (
                "Add a circular mounting base flange (`cylinder(0.76, 0.18)` translated to `(0.0, 0.0, -0.50)`) "
                "and smoothly fillet-blend it into the existing solid with `smooth_union(..., k=0.12)`."
            ),
            "edit_lines": [
                "flange = translate(cylinder(0.76, 0.18), (0.0, 0.0, -0.50))",
                "return smooth_union(base, flange, k=0.12)",
            ],
        },
        {
            "edit_id": "stretch_z_and_rotate_45",
            "category": "affine_stretch_rotate",
            "instruction": (
                "Non-uniformly rescale the solid by `(0.82, 0.82, 1.32)` (slimmer in XY, taller along Z) "
                "and then rotate the result by `45` degrees around the Z axis (`rz=45`)."
            ),
            "edit_lines": [
                "stretched = scale(base, (0.82, 0.82, 1.32))",
                "return rotate(stretched, rz=45)",
            ],
        },
        {
            "edit_id": "mirror_twin_assembly_x",
            "category": "symmetry_mirror",
            "instruction": (
                "Scale the solid uniformly by `0.65`, shift it by `+0.42` along X, mirror it symmetrically across the YZ plane (`mirror(..., 'x')`), "
                "and connect the mirrored pair with a horizontal bridge bar `box((0.84, 0.24, 0.20))`."
            ),
            "edit_lines": [
                "twin = mirror(translate(scale(base, 0.65), (0.42, 0.0, 0.0)), 'x')",
                "bridge = box((0.84, 0.24, 0.20))",
                "return union(twin, bridge)",
            ],
        },
        {
            "edit_id": "bevel_and_collar_ring",
            "category": "fillet_and_reinforce",
            "instruction": (
                "Apply uniform outer rounding/offset (`round_sdf(base, 0.035)`) and smoothly blend (`smooth_union`, `k=0.08`) "
                "an encircling horizontal reinforcement torus (`torus(0.66, 0.085)`) at `z = 0`."
            ),
            "edit_lines": [
                "rounded = round_sdf(base, 0.035)",
                "ring = torus(0.66, 0.085)",
                "return smooth_union(rounded, ring, k=0.08)",
            ],
        },
        {
            "edit_id": "top_boss_and_axial_bore",
            "category": "additive_subtractive_combo",
            "instruction": (
                "Add a raised cylindrical collar boss (`cylinder(0.36, 0.36)` at `(0.0, 0.0, 0.44)`) on top of the solid, "
                "then drill a central vertical through-bore (`cylinder(0.18, 2.2)`) through the entire combined part."
            ),
            "edit_lines": [
                "boss = translate(cylinder(0.36, 0.36), (0.0, 0.0, 0.44))",
                "return difference(union(base, boss), cylinder(0.18, 2.2))",
            ],
        },
    ]


def build_track2_3d_model_edit(max_workers: int = 8) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Build Track 2 (`3d-model-edit`): 52 Train + 18 Eval verified rows."""
    recipes = _edit_recipes()
    shown_views = [
        ("iso", 42.0, 26.0, 3.15),
        ("front", 0.0, 8.0, 3.15),
    ]
    eval_views = [
        ["iso", 42.0, 26.0, 3.15],
        ["front", 0.0, 8.0, 3.15],
        list(lib.NOVEL_EVAL_VIEW),
    ]
    edit_color = (0.42, 0.52, 0.78)

    def _build_split(split: str, base_specs: list[dict[str, Any]], target_count: int) -> list[dict[str, Any]]:
        out_dir = lib.assets_dir_for(split, "edits")
        # Pair base CAD specs with rotating edit recipes for broad coverage
        pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []
        n_base = len(base_specs)
        for idx in range(target_count + 14):
            b_spec = base_specs[idx % n_base]
            r_idx = (idx + idx // n_base * 3) % len(recipes)
            rec = recipes[r_idx]
            key = (b_spec["slug"], rec["edit_id"])
            if any((p[0]["slug"], p[1]["edit_id"]) == key for p in pairs):
                continue
            pairs.append((b_spec, rec))

        def _make_one(pair: tuple[dict[str, Any], dict[str, Any]]) -> dict[str, Any] | None:
            b_spec, rec = pair
            commit = cad_mod._assert_oss_file(b_spec["repo"], b_spec["file"])
            src_code = b_spec["code"]
            tgt_code = _wrap_edit(src_code, rec["edit_lines"])
            try:
                src_sdf = lib.eval_csg_sdf(src_code)
                tgt_sdf = lib.eval_csg_sdf(tgt_code)
                # Ensure edit makes a meaningful geometric change without erasing the solid
                occ_diff = lib.sdf_occupancy_iou(src_sdf, tgt_sdf, grid_n=24, bound=1.35)
                if occ_diff > 0.94 or occ_diff < 0.05:
                    return None
                before_views = lib.render_sdf_multiview(src_sdf, shown_views, size=256, base_color=edit_color)
                # Also sanity check edited target renders non-empty
                tgt_iso = lib.render_sdf_view(tgt_sdf, azim_deg=42.0, elev_deg=26.0, dist=3.15, size=128, base_color=edit_color)
                fg_tgt = float(((tgt_iso[:, :, 0] != 240) | (tgt_iso[:, :, 1] != 242)).mean())
                if fg_tgt < 0.05:
                    return None
            except Exception:
                return None

            slug = f"{b_spec['slug']}__{rec['edit_id']}"
            sheet = lib.make_multiview_sheet(before_views, ["iso", "front"], grid=(1, 2))
            img_path = out_dir / f"{slug}_before.png"
            sheet.save(img_path, optimize=True)
            rel_img = lib.repo_rel(img_path)

            user_text = (
                f"The attached 1x2 render (ISO + FRONT) shows the current 3D CAD solid (derived from `{b_spec['repo']}` `{b_spec['file']}`), "
                f"implemented by the Python CSG/SDF code below:\n\n"
                f"```python\n{src_code}\n```\n\n"
                f"Edit instruction ({rec['category']}): {rec['instruction']}\n\n"
                f"Return only the complete updated executable Python code defining `def build_model():`."
            )
            return lib.make_3d_row(
                row_id=f"w24_edit_{split}_{slug}",
                split=split,
                family="3d-model-edit",
                track="3d-model-edit",
                task_type="cad_structural_edit",
                oss_repo=b_spec["repo"],
                oss_license=b_spec["license"],
                oss_file=b_spec["file"],
                oss_commit=commit,
                image_paths=[rel_img],
                system_prompt=EDIT_SYSTEM_PROMPT,
                user_text=user_text,
                assistant_text=tgt_code,
                verifier={
                    "kind": "cad_edit_multiview",
                    "source_code": src_code,
                    "gt_code": tgt_code,
                    "eval_views": eval_views,
                    "novel_view_name": lib.NOVEL_EVAL_VIEW[0],
                    "render_size": 192,
                    "base_color": list(edit_color),
                    "min_ssim": 0.94,
                    "min_novel_ssim": 0.92,
                    "min_iou": 0.88,
                    "min_occ_iou": 0.85,
                },
                meta={
                    "base_slug": b_spec["slug"],
                    "edit_id": rec["edit_id"],
                    "edit_category": rec["category"],
                    "before_after_occ_iou": round(occ_diff, 4),
                },
            )

        built = [x for x in lib.run_parallel(_make_one, pairs, max_workers=max_workers) if x is not None]
        built = built[:target_count]
        return lib.self_verify_rows(built, max_workers=max_workers)

    train_rows = _build_split("train", cad_mod._cad_specs_train(), 52)
    eval_rows = _build_split("eval", cad_mod._cad_specs_eval(), 18)
    return train_rows, eval_rows


if __name__ == "__main__":
    torch.set_num_threads(2)
    tr, ev = build_track2_3d_model_edit(max_workers=8)
    print(f"Track 2: train={len(tr)} (pass={sum(r['verifier']['self_check_passed'] for r in tr)}), eval={len(ev)} (pass={sum(r['verifier']['self_check_passed'] for r in ev)})")
