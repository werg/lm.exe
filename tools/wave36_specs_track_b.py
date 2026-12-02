#!/usr/bin/env python3
"""Track B specs for Wave 36 (`wave36-spatial-geometry-indexing`):
Real-OSS Spatial Geometry, Computational Geometry & Spatial Indexing across 6 languages
(Rust, C++, Go, TypeScript, Python, OCaml) — 54 train / 12 eval = 66 rows
across 18 strictly disjoint permissive OSS repos (12 train + 6 eval).
"""

from __future__ import annotations

from typing import Any

from wave36_algorithms_codecs_geometry import (
    TRACK_B_NAME,
    build_bugfix_row,
    build_exec_row,
    read_repo_file,
)


def _safe_add(
    bucket: list[dict[str, Any]],
    errors: list[dict[str, str]],
    task_id: str,
    fn,
) -> None:
    try:
        bucket.append(fn())
    except Exception as exc:
        errors.append({"task_id": task_id, "error": f"{type(exc).__name__}: {exc}"})


# ===========================================================================
# RUST (9 train + 2 eval):
#   Train 1: fulara/kdtree-rust (Unlicense) — Sliding-midpoint 2D/3D KD-tree
#   Train 2: becheran/fast-hilbert (MIT) — LUT-based 2D Hilbert curve
#   Eval:    ReinierMaas/morton (MIT) — 2D Morton Z-order curve bit-interleaving
# ===========================================================================

def _build_rust_track_b(
    train: list[dict[str, Any]],
    eval_: list[dict[str, Any]],
    errors: list[dict[str, str]],
) -> None:
    # --- Train Repo 1: fulara/kdtree-rust (Unlicense) ---
    repo1 = "fulara/kdtree-rust"

    def _strip_cfg_test(src: str) -> str:
        idx = src.find("#[cfg(test)]")
        return src[:idx].rstrip() + "\n" if idx != -1 else src

    kd_files = {
        "src/lib.rs": read_repo_file("rust", repo1, "src/lib.rs"),
        "src/bounds.rs": _strip_cfg_test(read_repo_file("rust", repo1, "src/bounds.rs")),
        "src/distance.rs": _strip_cfg_test(read_repo_file("rust", repo1, "src/distance.rs")),
        "src/kdtree.rs": _strip_cfg_test(read_repo_file("rust", repo1, "src/kdtree.rs")),
        "src/partition.rs": _strip_cfg_test(read_repo_file("rust", repo1, "src/partition.rs")),
        "src/test_common.rs": read_repo_file("rust", repo1, "src/test_common.rs"),
    }
    kd_oss = list(kd_files.keys())
    kd_cfg = {
        "rust_lib_entry": "src/lib.rs",
        "rust_lib_name": "kdtree",
        "rust_lib_edition": "2015",
        "entry": "src/main.rs",
        "rust_edition": "2021",
    }

    def kd_ws(main_rs: str) -> dict[str, str]:
        ws = dict(kd_files)
        ws["src/main.rs"] = main_rs
        return ws

    # B-rs-01 (exec): 3D KD-tree nearest-neighbor & radius queries (euclidean vs squared_euclidean)
    _safe_add(train, errors, "w36_b_rs_kdtree_01", lambda: build_exec_row(
        task_id="w36_b_rs_kdtree_01",
        split="train",
        track=TRACK_B_NAME,
        language="rust",
        oss_repo=repo1,
        oss_files=kd_oss,
        workspace_files=kd_ws(r"""use kdtree::{Kdtree, Point3WithId};
use kdtree::distance::{euclidean, squared_euclidean};

fn main() {
    let mut pts = vec![
        Point3WithId::new(0, 0.0, 0.0, 0.0),
        Point3WithId::new(1, 1.0, 0.0, 0.0),
        Point3WithId::new(2, 1.0, 1.0, 0.0),
        Point3WithId::new(3, 1.0, 1.0, 1.0),
        Point3WithId::new(4, 3.0, 4.0, 0.0),
        Point3WithId::new(5, -2.0, 1.0, 2.0),
    ];
    let tree = Kdtree::new(&mut pts).unwrap();
    let q1 = Point3WithId::new(-1, 0.9, 0.8, 0.1);
    let q2 = Point3WithId::new(-2, 2.6, 3.7, 0.2);
    let n1 = tree.nearest_search(&q1).id;
    let n2 = tree.nearest_search(&q2).id;
    let origin = Point3WithId::new(-3, 0.0, 0.0, 0.0);
    let w_euc = tree.within(&origin, 1.5, &euclidean).len();
    let w_sq = tree.within(&origin, 9.5, &squared_euclidean).len();
    println!(
        r#"{{"nearest1":{},"nearest2":{},"within_euc_1_5":{},"within_sq_9_5":{}}}"#,
        n1, n2, w_euc, w_sq
    );
}
"""),
        run_config=kd_cfg,
        schema_description='JSON object with integer keys `nearest1`, `nearest2`, `within_euc_1_5`, `within_sq_9_5`.',
        subtopic="rust_kdtree_3d_nn_and_radius",
    ))

    # B-rs-02 (exec): 2D KD-tree collinear / grid degeneracy and k-nearest search
    _safe_add(train, errors, "w36_b_rs_kdtree_02", lambda: build_exec_row(
        task_id="w36_b_rs_kdtree_02",
        split="train",
        track=TRACK_B_NAME,
        language="rust",
        oss_repo=repo1,
        oss_files=kd_oss,
        workspace_files=kd_ws(r"""use kdtree::{Kdtree, Point2WithId};
use kdtree::distance::euclidean;

fn main() {
    let mut pts = Vec::new();
    let mut id = 0i32;
    for y in 0..4 {
        for x in 0..4 {
            pts.push(Point2WithId::new(id, (x * 2) as f64, (y * 2) as f64));
            id += 1;
        }
    }
    let tree = Kdtree::new(&mut pts).unwrap();
    let q = Point2WithId::new(-1, 2.2, 4.1);
    let nn = tree.nearest_search(&q);
    let mut rad_ids: Vec<i32> = tree.within(&q, 2.5, &euclidean).iter().map(|p| p.id).collect();
    rad_ids.sort();
    println!(
        r#"{{"nn_id":{},"rad_count":{},"rad_ids":{:?}}}"#,
        nn.id, rad_ids.len(), rad_ids
    );
}
"""),
        run_config=kd_cfg,
        schema_description='JSON object with `nn_id` (int), `rad_count` (int), `rad_ids` (sorted list of ints).',
        subtopic="rust_kdtree_2d_grid_range",
    ))

    # B-rs-03 (exec): Custom KdtreePointTrait in 2D with negative coordinates & exact boundary hits
    _safe_add(train, errors, "w36_b_rs_kdtree_03", lambda: build_exec_row(
        task_id="w36_b_rs_kdtree_03",
        split="train",
        track=TRACK_B_NAME,
        language="rust",
        oss_repo=repo1,
        oss_files=kd_oss,
        workspace_files=kd_ws(r"""use kdtree::{Kdtree, KdtreePointTrait};
use kdtree::distance::squared_euclidean;

#[derive(Copy, Clone, PartialEq)]
struct Site {
    dims: [f64; 2],
    code: i32,
}
impl KdtreePointTrait for Site {
    fn dims(&self) -> &[f64] { &self.dims }
}

fn main() {
    let mut sites = vec![
        Site { dims: [-5.0, -5.0], code: 10 },
        Site { dims: [-1.0, 2.0], code: 20 },
        Site { dims: [3.0, -4.0], code: 30 },
        Site { dims: [0.0, 0.0], code: 40 },
        Site { dims: [4.0, 3.0], code: 50 },
        Site { dims: [-3.0, 4.0], code: 60 },
    ];
    let tree = Kdtree::new(&mut sites).unwrap();
    let q = Site { dims: [0.0, 0.0], code: 0 };
    let exact = tree.nearest_search(&q).code;
    let ring = tree.within(&q, 25.0001, &squared_euclidean).len();
    let inner = tree.within(&q, 5.0001, &squared_euclidean).len();
    println!(r#"{{"exact_code":{},"ring_count":{},"inner_count":{}}}"#, exact, ring, inner);
}
"""),
        run_config=kd_cfg,
        schema_description='JSON object with integer keys `exact_code`, `ring_count`, `inner_count`.',
        subtopic="rust_kdtree_boundary_rings",
    ))

    # B-rs-04 (bugfix): Broken squared_euclidean formula in src/distance.rs
    _safe_add(train, errors, "w36_b_rs_kdtree_bf01", lambda: build_bugfix_row(
        task_id="w36_b_rs_kdtree_bf01",
        split="train",
        track=TRACK_B_NAME,
        language="rust",
        oss_repo=repo1,
        oss_files=kd_oss,
        clean_workspace_files=kd_ws(r"""use kdtree::{Kdtree, Point3WithId};
use kdtree::distance::squared_euclidean;

fn main() {
    let mut pts = vec![
        Point3WithId::new(0, 0.0, 0.0, 0.0),
        Point3WithId::new(1, 3.0, 4.0, 0.0),
        Point3WithId::new(2, 1.0, 1.0, 1.0),
        Point3WithId::new(3, -2.0, -2.0, -2.0),
    ];
    let tree = Kdtree::new(&mut pts).unwrap();
    let q = Point3WithId::new(-1, 2.9, 3.9, 0.1);
    if tree.nearest_search(&q).id != 1 {
        eprintln!("FAIL nearest_search expected 1 got {}", tree.nearest_search(&q).id);
        std::process::exit(1);
    }
    let d = squared_euclidean(&[0.0, 0.0], &[3.0, 4.0]);
    if (d - 25.0).abs() > 1e-9 {
        eprintln!("FAIL squared_euclidean expected 25.0 got {}", d);
        std::process::exit(1);
    }
    println!("WAVE36_PASS");
}
"""),
        bug_file="src/distance.rs",
        bug_old="    a.iter().zip(b.iter()).map(|(x, y)| (x - y) * (x - y)).sum()",
        bug_new="    a.iter().zip(b.iter()).map(|(x, y)| (x - y).abs()).sum()",
        run_config=kd_cfg,
        subtopic="rust_kdtree_sq_dist_bugfix",
    ))

    # B-rs-05 (bugfix): Broken euclidean sqrt omission in src/distance.rs
    _safe_add(train, errors, "w36_b_rs_kdtree_bf02", lambda: build_bugfix_row(
        task_id="w36_b_rs_kdtree_bf02",
        split="train",
        track=TRACK_B_NAME,
        language="rust",
        oss_repo=repo1,
        oss_files=kd_oss,
        clean_workspace_files=kd_ws(r"""use kdtree::{Kdtree, Point2WithId};
use kdtree::distance::euclidean;

fn main() {
    let mut pts = vec![
        Point2WithId::new(0, 0.0, 0.0),
        Point2WithId::new(1, 3.0, 4.0),
        Point2WithId::new(2, 6.0, 8.0),
    ];
    let tree = Kdtree::new(&mut pts).unwrap();
    let q = Point2WithId::new(-1, 0.0, 0.0);
    let got = tree.within(&q, 5.1, &euclidean).len();
    if got != 2 {
        eprintln!("FAIL within radius 5.1 expected 2 got {}", got);
        std::process::exit(1);
    }
    println!("WAVE36_PASS");
}
"""),
        bug_file="src/distance.rs",
        bug_old="        .fold(0f64, |acc, add| acc + add)\n        .sqrt()",
        bug_new="        .fold(0f64, |acc, add| acc + add)",
        run_config=kd_cfg,
        subtopic="rust_kdtree_euclidean_sqrt_bugfix",
    ))

    # --- Train Repo 2: becheran/fast-hilbert (MIT) ---
    repo2 = "becheran/fast-hilbert"
    hilb_lib = read_repo_file("rust", repo2, "src/lib.rs")
    hilb_cfg = {
        "rust_lib_entry": "src/lib.rs",
        "rust_lib_name": "fast_hilbert",
        "entry": "src/main.rs",
        "rust_edition": "2021",
    }

    def hilb_ws(main_rs: str) -> dict[str, str]:
        return {"src/lib.rs": hilb_lib, "src/main.rs": main_rs}

    # B-rs-06 (exec): Hilbert curve order-3 traversal & 1-step Manhattan adjacency invariant
    _safe_add(train, errors, "w36_b_rs_hilbert_01", lambda: build_exec_row(
        task_id="w36_b_rs_hilbert_01",
        split="train",
        track=TRACK_B_NAME,
        language="rust",
        oss_repo=repo2,
        oss_files=["src/lib.rs"],
        workspace_files=hilb_ws(r"""use fast_hilbert::{h2xy, xy2h};

fn main() {
    let order = 3u8; // 8x8 grid, 64 cells
    let mut adj_ok = true;
    let mut rt_ok = true;
    let mut prev = h2xy::<u32>(0, order);
    for h in 0u64..64 {
        let (x, y) = h2xy::<u32>(h, order);
        if xy2h(x, y, order) != h { rt_ok = false; }
        if h > 0 {
            let manhattan = (x as i64 - prev.0 as i64).abs() + (y as i64 - prev.1 as i64).abs();
            if manhattan != 1 { adj_ok = false; }
        }
        prev = (x, y);
    }
    let h_5_2 = xy2h(5u32, 2u32, order);
    let p_42 = h2xy::<u32>(42, order);
    println!(
        r#"{{"h_5_2":{},"p_42":[{},{}],"adj_ok":{},"rt_ok":{}}}"#,
        h_5_2, p_42.0, p_42.1, adj_ok, rt_ok
    );
}
"""),
        run_config=hilb_cfg,
        schema_description='JSON object with `h_5_2` (int), `p_42` (list of 2 ints), `adj_ok` (bool), `rt_ok` (bool).',
        subtopic="rust_hilbert_order3_locality",
    ))

    # B-rs-07 (exec): High-order (order=16) Hilbert curve encoding/decoding & corner indices
    _safe_add(train, errors, "w36_b_rs_hilbert_02", lambda: build_exec_row(
        task_id="w36_b_rs_hilbert_02",
        split="train",
        track=TRACK_B_NAME,
        language="rust",
        oss_repo=repo2,
        oss_files=["src/lib.rs"],
        workspace_files=hilb_ws(r"""use fast_hilbert::{h2xy, xy2h};

fn main() {
    let order = 8u8; // 256x256
    let c0 = xy2h(0u32, 0u32, order);
    let c1 = xy2h(255u32, 0u32, order);
    let mid = xy2h(127u32, 127u32, order);
    let sample = xy2h(173u32, 91u32, order);
    let back = h2xy::<u32>(sample, order);
    println!(
        r#"{{"c0":{},"c1":{},"mid":{},"sample":{},"back":[{},{}],"rt_ok":{}}}"#,
        c0, c1, mid, sample, back.0, back.1, back == (173, 91)
    );
}
"""),
        run_config=hilb_cfg,
        schema_description='JSON object with `c0` (int), `c1` (int), `mid` (int), `sample` (int), `back` (list of 2 ints), `rt_ok` (bool).',
        subtopic="rust_hilbert_order8_bijection",
    ))

    # B-rs-08 (bugfix): Broken state-mask extraction in xy2h LUT loop
    _safe_add(train, errors, "w36_b_rs_hilbert_bf01", lambda: build_bugfix_row(
        task_id="w36_b_rs_hilbert_bf01",
        split="train",
        track=TRACK_B_NAME,
        language="rust",
        oss_repo=repo2,
        oss_files=["src/lib.rs"],
        clean_workspace_files=hilb_ws(r"""use fast_hilbert::{h2xy, xy2h};

fn main() {
    for order in [4u8, 6u8] {
        let side = 1u32 << order;
        for y in (0..side).step_by(3) {
            for x in (0..side).step_by(3) {
                let h = xy2h(x, y, order);
                let (rx, ry) = h2xy::<u32>(h, order);
                if (rx, ry) != (x, y) {
                    eprintln!("FAIL order={} ({},{}) -> {} -> ({},{})", order, x, y, h, rx, ry);
                    std::process::exit(1);
                }
            }
        }
    }
    println!("WAVE36_PASS");
}
"""),
        bug_file="src/lib.rs",
        bug_old="        let r = LUT_3[index];\n        state = r & 0b1100_0000;",
        bug_new="        let r = LUT_3[index];\n        state = r & 0b0100_0000;",
        run_config=hilb_cfg,
        subtopic="rust_hilbert_state_mask_bugfix",
    ))

    # B-rs-09 (bugfix): Broken final shift-right in xy2h
    _safe_add(train, errors, "w36_b_rs_hilbert_bf02", lambda: build_bugfix_row(
        task_id="w36_b_rs_hilbert_bf02",
        split="train",
        track=TRACK_B_NAME,
        language="rust",
        oss_repo=repo2,
        oss_files=["src/lib.rs"],
        clean_workspace_files=hilb_ws(r"""use fast_hilbert::{h2xy, xy2h};

fn main() {
    for order in [1u8, 2u8, 4u8] {
        let n = 1u64 << (2 * order);
        for h in 0..n {
            let (x, y) = h2xy::<u32>(h, order);
            if xy2h(x, y, order) != h {
                eprintln!("FAIL order={} h={} ({},{}) got {}", order, h, x, y, xy2h(x, y, order));
                std::process::exit(1);
            }
        }
    }
    println!("WAVE36_PASS");
}
"""),
        bug_file="src/lib.rs",
        bug_old="    let mut hhh: T::Key = r & T::SIXTY_THREE;\n    hhh >>= ((shift_factor as u8) << 1).into();",
        bug_new="    let mut hhh: T::Key = r & T::SIXTY_THREE;\n    hhh >>= (shift_factor as u8).into();",
        run_config=hilb_cfg,
        subtopic="rust_hilbert_final_shift_bugfix",
    ))

    # --- Eval Repo: ReinierMaas/morton (MIT) ---
    repo_ev = "ReinierMaas/morton"
    morton_rs = read_repo_file("rust", repo_ev, "src/lib.rs")
    morton_cfg = {
        "rust_lib_entry": "src/lib.rs",
        "rust_lib_name": "morton",
        "entry": "src/main.rs",
        "rust_edition": "2021",
    }

    def morton_ws(main_rs: str) -> dict[str, str]:
        return {"src/lib.rs": morton_rs, "src/main.rs": main_rs}

    # B-rs-eval-01 (exec): Morton Z-order 2D interleaving/deinterleaving + quadrant monotonicity
    _safe_add(eval_, errors, "w36_b_rs_morton_ev01", lambda: build_exec_row(
        task_id="w36_b_rs_morton_ev01",
        split="eval",
        track=TRACK_B_NAME,
        language="rust",
        oss_repo=repo_ev,
        oss_files=["src/lib.rs"],
        workspace_files=morton_ws(r"""use morton::{deinterleave_morton, interleave_morton};

fn main() {
    let z1 = interleave_morton(5, 9);
    let z2 = interleave_morton(255, 128);
    let z_max = interleave_morton(u16::MAX, u16::MAX);
    let p1 = deinterleave_morton(z1);
    let p2 = deinterleave_morton(0xAAAA_5555);
    let rt_ok = p1 == (5, 9) && deinterleave_morton(z2) == (255, 128) && deinterleave_morton(z_max) == (u16::MAX, u16::MAX);
    println!(
        r#"{{"z_5_9":{},"z_255_128":{},"z_max":{},"p_aaaa5555":[{},{}],"rt_ok":{}}}"#,
        z1, z2, z_max, p2.0, p2.1, rt_ok
    );
}
"""),
        run_config=morton_cfg,
        schema_description='JSON object with `z_5_9` (int), `z_255_128` (int), `z_max` (int), `p_aaaa5555` (list of 2 ints), `rt_ok` (bool).',
        subtopic="rust_morton_zorder_bijection",
    ))

    # B-rs-eval-02 (bugfix): Broken high-word bit-shift in interleave_morton
    _safe_add(eval_, errors, "w36_b_rs_morton_ev02", lambda: build_bugfix_row(
        task_id="w36_b_rs_morton_ev02",
        split="eval",
        track=TRACK_B_NAME,
        language="rust",
        oss_repo=repo_ev,
        oss_files=["src/lib.rs"],
        clean_workspace_files=morton_ws(r"""use morton::{deinterleave_morton, interleave_morton};

fn main() {
    for &(x, y) in &[(0u16, 1u16), (3, 5), (17, 42), (300, 1025), (65535, 32768)] {
        let z = interleave_morton(x, y);
        let (rx, ry) = deinterleave_morton(z);
        if (rx, ry) != (x, y) {
            eprintln!("FAIL ({},{}) -> {} -> ({},{})", x, y, z, rx, ry);
            std::process::exit(1);
        }
    }
    if interleave_morton(0, 1) != 2 || interleave_morton(1, 0) != 1 {
        eprintln!("FAIL axis bit positions");
        std::process::exit(1);
    }
    println!("WAVE36_PASS");
}
"""),
        bug_file="src/lib.rs",
        bug_old="        let z = z | ((z >> 32) << 1);",
        bug_new="        let z = z | ((z >> 32) << 2);",
        run_config=morton_cfg,
        subtopic="rust_morton_yshift_bugfix",
    ))


# ===========================================================================
# C++ (9 train + 2 eval):
#   Train 1: pvigier/Quadtree (MIT) — Modern C++ Quadtree + collision pairs
#   Train 2: jbegaint/delaunay-cpp (MIT) — Bowyer-Watson 2D Delaunay triangulation
#   Eval:    MiguelVieira/ConvexHull2D (MIT) — GiftWrap/Graham/Monotone/QuickHull
# ===========================================================================

def _build_cpp_track_b(
    train: list[dict[str, Any]],
    eval_: list[dict[str, Any]],
    errors: list[dict[str, str]],
) -> None:
    # --- Train Repo 1: pvigier/Quadtree (MIT) ---
    repo1 = "pvigier/Quadtree"
    vec2_h = read_repo_file("cpp", repo1, "include/Vector2.h")
    box_h = read_repo_file("cpp", repo1, "include/Box.h")
    qt_h = read_repo_file("cpp", repo1, "include/Quadtree.h")
    qt_oss = ["include/Vector2.h", "include/Box.h", "include/Quadtree.h"]
    qt_cfg = {"cpp_sources": ["main.cpp"], "cpp_include_dirs": ["include"], "cpp_std": "c++17", "entry": "main.cpp"}

    def qt_ws(main_cpp: str) -> dict[str, str]:
        return {
            "include/Vector2.h": vec2_h,
            "include/Box.h": box_h,
            "include/Quadtree.h": qt_h,
            "main.cpp": main_cpp,
        }

    # B-cpp-01 (exec): Quadtree box insertion, range query, and all-pairs intersection detection
    _safe_add(train, errors, "w36_b_cpp_qt_01", lambda: build_exec_row(
        task_id="w36_b_cpp_qt_01",
        split="train",
        track=TRACK_B_NAME,
        language="cpp",
        oss_repo=repo1,
        oss_files=qt_oss,
        workspace_files=qt_ws(r"""#include <algorithm>
#include <iostream>
#include <vector>
#include "Quadtree.h"

struct Item { int id; quadtree::Box<float> box; };

int main() {
    auto getBox = [](const Item* it) { return it->box; };
    quadtree::Quadtree<Item*, decltype(getBox)> qt(quadtree::Box<float>(0, 0, 100, 100), getBox);

    std::vector<Item> items = {
        {1, {5, 5, 10, 10}},
        {2, {12, 12, 10, 10}},   // overlaps 1
        {3, {60, 60, 15, 15}},
        {4, {70, 65, 10, 10}},   // overlaps 3
        {5, {45, 45, 20, 20}},   // overlaps 3
        {6, {85, 10, 8, 8}},     // isolated
    };
    for (auto& it : items) qt.add(&it);

    auto qres = qt.query(quadtree::Box<float>(0, 0, 50, 50));
    std::vector<int> qids;
    for (auto* p : qres) qids.push_back(p->id);
    std::sort(qids.begin(), qids.end());

    auto pairs = qt.findAllIntersections();
    std::cout << "{\"query_ids\":[";
    for (size_t i = 0; i < qids.size(); i++) std::cout << (i ? "," : "") << qids[i];
    std::cout << "],\"intersection_pairs\":" << pairs.size() << "}\n";
    return 0;
}
"""),
        run_config=qt_cfg,
        schema_description='JSON object with `query_ids` (sorted list of ints) and `intersection_pairs` (int).',
        subtopic="cpp_quadtree_query_and_collisions",
    ))

    # B-cpp-02 (exec): Quadtree subdivision under dense cluster + dynamic removal & re-query
    _safe_add(train, errors, "w36_b_cpp_qt_02", lambda: build_exec_row(
        task_id="w36_b_cpp_qt_02",
        split="train",
        track=TRACK_B_NAME,
        language="cpp",
        oss_repo=repo1,
        oss_files=qt_oss,
        workspace_files=qt_ws(r"""#include <iostream>
#include <vector>
#include "Quadtree.h"

struct Item { int id; quadtree::Box<float> box; };

int main() {
    auto getBox = [](const Item* it) { return it->box; };
    quadtree::Quadtree<Item*, decltype(getBox)> qt(quadtree::Box<float>(0, 0, 100, 100), getBox);

    std::vector<Item> items;
    for (int i = 0; i < 24; i++) {
        float x = (i % 6) * 14.0f + 2.0f;
        float y = (i / 6) * 20.0f + 2.0f;
        items.push_back({i, {x, y, 5.0f, 5.0f}});
    }
    for (auto& it : items) qt.add(&it);
    auto before = qt.query(quadtree::Box<float>(0, 0, 50, 50)).size();

    for (int i = 0; i < 6; i++) qt.remove(&items[i]);
    auto after = qt.query(quadtree::Box<float>(0, 0, 50, 50)).size();
    auto total = qt.query(quadtree::Box<float>(0, 0, 100, 100)).size();
    std::cout << "{\"before\":" << before << ",\"after\":" << after << ",\"total_remaining\":" << total << "}\n";
    return 0;
}
"""),
        run_config=qt_cfg,
        schema_description='JSON object with integer keys `before`, `after`, `total_remaining`.',
        subtopic="cpp_quadtree_subdivide_and_remove",
    ))

    # B-cpp-03 (exec): Boundary-touching boxes & Box::contains / Box::intersects predicates
    _safe_add(train, errors, "w36_b_cpp_qt_03", lambda: build_exec_row(
        task_id="w36_b_cpp_qt_03",
        split="train",
        track=TRACK_B_NAME,
        language="cpp",
        oss_repo=repo1,
        oss_files=qt_oss,
        workspace_files=qt_ws(r"""#include <iostream>
#include "Box.h"

int main() {
    quadtree::Box<double> outer(0, 0, 10, 10);
    quadtree::Box<double> inner(2, 2, 5, 5);
    quadtree::Box<double> touch_edge(10, 0, 5, 5);
    quadtree::Box<double> partial(8, 8, 5, 5);
    quadtree::Box<double> disjoint(11, 0, 4, 4);
    std::cout << "{\"contains_inner\":" << (outer.contains(inner) ? "true" : "false")
              << ",\"contains_partial\":" << (outer.contains(partial) ? "true" : "false")
              << ",\"intersects_touch\":" << (outer.intersects(touch_edge) ? "true" : "false")
              << ",\"intersects_partial\":" << (outer.intersects(partial) ? "true" : "false")
              << ",\"intersects_disjoint\":" << (outer.intersects(disjoint) ? "true" : "false") << "}\n";
    return 0;
}
"""),
        run_config=qt_cfg,
        schema_description='JSON object with boolean keys `contains_inner`, `contains_partial`, `intersects_touch`, `intersects_partial`, `intersects_disjoint`.',
        subtopic="cpp_quadtree_box_predicates",
    ))

    # B-cpp-04 (bugfix): Broken Box::contains right-edge check in include/Box.h
    _safe_add(train, errors, "w36_b_cpp_qt_bf01", lambda: build_bugfix_row(
        task_id="w36_b_cpp_qt_bf01",
        split="train",
        track=TRACK_B_NAME,
        language="cpp",
        oss_repo=repo1,
        oss_files=qt_oss,
        clean_workspace_files=qt_ws(r"""#include <iostream>
#include "Box.h"

int main() {
    quadtree::Box<double> a(0, 0, 10, 10);
    quadtree::Box<double> b(5, 5, 5, 5);
    quadtree::Box<double> c(5, 5, 6, 5);
    if (!a.contains(b)) {
        std::cerr << "FAIL flush-right inner box rejected\n";
        return 1;
    }
    if (a.contains(c)) {
        std::cerr << "FAIL protruding box wrongly contained\n";
        return 1;
    }
    std::cout << "WAVE36_PASS\n";
    return 0;
}
"""),
        bug_file="include/Box.h",
        bug_old="        return left <= box.left && box.getRight() <= getRight() &&\n            top <= box.top && box.getBottom() <= getBottom();",
        bug_new="        return left <= box.left && box.getRight() < getRight() &&\n            top <= box.top && box.getBottom() <= getBottom();",
        run_config=qt_cfg,
        subtopic="cpp_quadtree_box_contains_bugfix",
    ))

    # B-cpp-05 (bugfix): Broken Box::intersects overlap condition in include/Box.h
    _safe_add(train, errors, "w36_b_cpp_qt_bf02", lambda: build_bugfix_row(
        task_id="w36_b_cpp_qt_bf02",
        split="train",
        track=TRACK_B_NAME,
        language="cpp",
        oss_repo=repo1,
        oss_files=qt_oss,
        clean_workspace_files=qt_ws(r"""#include <iostream>
#include <vector>
#include "Quadtree.h"

struct Item { int id; quadtree::Box<float> box; };

int main() {
    auto getBox = [](const Item* it) { return it->box; };
    quadtree::Quadtree<Item*, decltype(getBox)> qt(quadtree::Box<float>(0, 0, 100, 100), getBox);
    std::vector<Item> items = {
        {1, {10, 10, 10, 10}},
        {2, {15, 15, 10, 10}},
        {3, {60, 60, 10, 10}},
    };
    for (auto& it : items) qt.add(&it);
    auto pairs = qt.findAllIntersections();
    if (pairs.size() != 1) {
        std::cerr << "FAIL expected 1 intersecting pair, got " << pairs.size() << "\n";
        return 1;
    }
    std::cout << "WAVE36_PASS\n";
    return 0;
}
"""),
        bug_file="include/Box.h",
        bug_old="        return !(left >= box.getRight() || getRight() <= box.left ||\n            top >= box.getBottom() || getBottom() <= box.top);",
        bug_new="        return !(left >= box.getRight() || getRight() <= box.left ||\n            top >= box.getBottom() || getBottom() >= box.top);",
        run_config=qt_cfg,
        subtopic="cpp_quadtree_box_intersects_bugfix",
    ))

    # --- Train Repo 2: jbegaint/delaunay-cpp (MIT) ---
    repo2 = "jbegaint/delaunay-cpp"
    del_hpp = read_repo_file("cpp", repo2, "delaunay.hpp")
    del_cfg = {"cpp_sources": ["main.cpp"], "cpp_std": "c++17", "entry": "main.cpp"}

    def del_ws(main_cpp: str) -> dict[str, str]:
        return {"delaunay.hpp": del_hpp, "main.cpp": main_cpp}

    # B-cpp-06 (exec): Bowyer-Watson Delaunay triangulation triangle count, area sum, & empty-circumcircle invariant
    _safe_add(train, errors, "w36_b_cpp_delaunay_01", lambda: build_exec_row(
        task_id="w36_b_cpp_delaunay_01",
        split="train",
        track=TRACK_B_NAME,
        language="cpp",
        oss_repo=repo2,
        oss_files=["delaunay.hpp"],
        workspace_files=del_ws(r"""#include <cmath>
#include <iostream>
#include <vector>
#include "delaunay.hpp"

int main() {
    std::vector<delaunay::Point<double>> pts = {
        {0.0, 0.0}, {4.0, 0.0}, {4.0, 4.0}, {0.0, 4.0},
        {2.0, 1.5}, {1.2, 2.7}, {2.9, 2.8}
    };
    auto res = delaunay::triangulate(pts);
    double total_area = 0.0;
    bool delaunay_ok = true;
    for (const auto& t : res.triangles) {
        double a = 0.5 * std::fabs(
            (t.p1.x - t.p0.x) * (t.p2.y - t.p0.y) - (t.p2.x - t.p0.x) * (t.p1.y - t.p0.y)
        );
        total_area += a;
        for (const auto& p : pts) {
            if (p == t.p0 || p == t.p1 || p == t.p2) continue;
            double d2 = (t.circle.x - p.x) * (t.circle.x - p.x) + (t.circle.y - p.y) * (t.circle.y - p.y);
            if (d2 < t.circle.radius - 1e-4) delaunay_ok = false;
        }
    }
    std::cout << "{\"num_triangles\":" << res.triangles.size()
              << ",\"total_area\":" << total_area
              << ",\"empty_circumcircle_ok\":" << (delaunay_ok ? "true" : "false") << "}\n";
    return 0;
}
"""),
        run_config=del_cfg,
        schema_description='JSON object with `num_triangles` (int), `total_area` (float), `empty_circumcircle_ok` (bool).',
        subtopic="cpp_delaunay_bowyer_watson",
    ))

    # B-cpp-07 (exec): Euler formula check (T = 2*n - h - 2) on convex pentagon + interior points & <3 degenerate case
    _safe_add(train, errors, "w36_b_cpp_delaunay_02", lambda: build_exec_row(
        task_id="w36_b_cpp_delaunay_02",
        split="train",
        track=TRACK_B_NAME,
        language="cpp",
        oss_repo=repo2,
        oss_files=["delaunay.hpp"],
        workspace_files=del_ws(r"""#include <iostream>
#include <vector>
#include "delaunay.hpp"

int main() {
    std::vector<delaunay::Point<double>> two = {{0.0, 0.0}, {1.0, 1.0}};
    auto r_deg = delaunay::triangulate(two);

    std::vector<delaunay::Point<double>> pent = {
        {0.0, 0.0}, {5.0, 0.0}, {6.0, 4.0}, {2.5, 6.5}, {-1.0, 4.0},
        {2.5, 2.5}, {3.5, 3.0}
    };
    auto r_pent = delaunay::triangulate(pent);
    // 5 hull vertices, 2 interior points => T = 2*7 - 5 - 2 = 7
    std::cout << "{\"deg_tris\":" << r_deg.triangles.size()
              << ",\"pent_tris\":" << r_pent.triangles.size()
              << ",\"euler_ok\":" << (r_pent.triangles.size() == 7 ? "true" : "false") << "}\n";
    return 0;
}
"""),
        run_config=del_cfg,
        schema_description='JSON object with `deg_tris` (int), `pent_tris` (int), `euler_ok` (bool).',
        subtopic="cpp_delaunay_euler_invariant",
    ))

    # B-cpp-08 (bugfix): Broken circumcircle inclusion inequality in delaunay.hpp
    _safe_add(train, errors, "w36_b_cpp_delaunay_bf01", lambda: build_bugfix_row(
        task_id="w36_b_cpp_delaunay_bf01",
        split="train",
        track=TRACK_B_NAME,
        language="cpp",
        oss_repo=repo2,
        oss_files=["delaunay.hpp"],
        clean_workspace_files=del_ws(r"""#include <cmath>
#include <iostream>
#include <vector>
#include "delaunay.hpp"

int main() {
    std::vector<delaunay::Point<double>> pts = {
        {0.0, 0.0}, {4.0, 0.0}, {4.0, 4.0}, {0.0, 4.0}, {2.0, 2.0}
    };
    auto res = delaunay::triangulate(pts);
    if (res.triangles.size() != 4) {
        std::cerr << "FAIL expected 4 triangles got " << res.triangles.size() << "\n";
        return 1;
    }
    double area = 0.0;
    for (const auto& t : res.triangles) {
        area += 0.5 * std::fabs((t.p1.x - t.p0.x) * (t.p2.y - t.p0.y) - (t.p2.x - t.p0.x) * (t.p1.y - t.p0.y));
    }
    if (std::fabs(area - 16.0) > 1e-4) {
        std::cerr << "FAIL expected area 16.0 got " << area << "\n";
        return 1;
    }
    std::cout << "WAVE36_PASS\n";
    return 0;
}
"""),
        bug_file="delaunay.hpp",
        bug_old="      if ((dist - tri.circle.radius) <= eps) {",
        bug_new="      if ((dist - tri.circle.radius) > eps) {",
        run_config=del_cfg,
        subtopic="cpp_delaunay_circumcircle_sign_bugfix",
    ))

    # B-cpp-09 (bugfix): Broken undirected edge equality in delaunay.hpp
    _safe_add(train, errors, "w36_b_cpp_delaunay_bf02", lambda: build_bugfix_row(
        task_id="w36_b_cpp_delaunay_bf02",
        split="train",
        track=TRACK_B_NAME,
        language="cpp",
        oss_repo=repo2,
        oss_files=["delaunay.hpp"],
        clean_workspace_files=del_ws(r"""#include <iostream>
#include <vector>
#include "delaunay.hpp"

int main() {
    std::vector<delaunay::Point<double>> pts = {
        {0.0, 0.0}, {6.0, 0.0}, {6.0, 6.0}, {0.0, 6.0},
        {2.0, 2.0}, {4.0, 3.0}, {3.0, 5.0}
    };
    auto res = delaunay::triangulate(pts);
    // 4 hull + 3 interior => T = 2*7 - 4 - 2 = 8
    if (res.triangles.size() != 8) {
        std::cerr << "FAIL expected 8 triangles got " << res.triangles.size() << "\n";
        return 1;
    }
    std::cout << "WAVE36_PASS\n";
    return 0;
}
"""),
        bug_file="delaunay.hpp",
        bug_old="    circle.radius = dx * dx + dy * dy;",
        bug_new="    circle.radius = dx * dx - dy * dy;",
        run_config=del_cfg,
        subtopic="cpp_delaunay_circumradius_bugfix",
    ))

    # --- Eval Repo: MiguelVieira/ConvexHull2D (MIT) ---
    repo_ev = "MiguelVieira/ConvexHull2D"
    ch_cpp = read_repo_file("cpp", repo_ev, "ConvexHull.cpp")
    ch_cfg = {"cpp_sources": ["driver.cpp"], "cpp_std": "c++17", "entry": "driver.cpp"}

    def ch_ws(driver_cpp: str) -> dict[str, str]:
        return {"ConvexHull.cpp": ch_cpp, "driver.cpp": driver_cpp}

    # B-cpp-eval-01 (exec): Cross-verification of GrahamScan, monotoneChain, and quickHull
    _safe_add(eval_, errors, "w36_b_cpp_hull_ev01", lambda: build_exec_row(
        task_id="w36_b_cpp_hull_ev01",
        split="eval",
        track=TRACK_B_NAME,
        language="cpp",
        oss_repo=repo_ev,
        oss_files=["ConvexHull.cpp"],
        workspace_files=ch_ws(r"""#include <cmath>
#define main convexhull_orig_main
#include "ConvexHull.cpp"
#undef main

static double poly_area(const vector<point>& h) {
    double a = 0.0;
    for (size_t i = 0; i < h.size(); i++) {
        const auto& p = h[i];
        const auto& q = h[(i + 1) % h.size()];
        a += (double)p.x * q.y - (double)q.x * p.y;
    }
    return std::fabs(a) * 0.5;
}

int main() {
    vector<point> pts = {
        {0, 0}, {5, 1}, {8, 0}, {9, 4}, {7, 8}, {2, 9}, {-1, 5},
        {3, 3}, {4, 5}, {5, 4}, {2, 2}, {6, 2}
    };
    auto h_graham = GrahamScan(pts);
    auto h_mono = monotoneChain(pts);
    auto h_quick = quickHull(pts);
    double a_g = poly_area(h_graham);
    double a_m = poly_area(h_mono);
    double a_q = poly_area(h_quick);
    bool agree = (h_graham.size() == h_mono.size() && h_mono.size() == h_quick.size()
                  && std::fabs(a_g - a_m) < 1e-4 && std::fabs(a_m - a_q) < 1e-4);
    cout << "{\"hull_size\":" << h_mono.size()
         << ",\"area\":" << a_m
         << ",\"all_3_agree\":" << (agree ? "true" : "false") << "}\n";
    return 0;
}
"""),
        run_config=ch_cfg,
        schema_description='JSON object with `hull_size` (int), `area` (float), `all_3_agree` (bool).',
        subtopic="cpp_convex_hull_3_algorithms",
    ))

    # B-cpp-eval-02 (bugfix): Broken cross-product orientation sign in ccw() in ConvexHull.cpp
    _safe_add(eval_, errors, "w36_b_cpp_hull_ev02", lambda: build_bugfix_row(
        task_id="w36_b_cpp_hull_ev02",
        split="eval",
        track=TRACK_B_NAME,
        language="cpp",
        oss_repo=repo_ev,
        oss_files=["ConvexHull.cpp"],
        clean_workspace_files=ch_ws(r"""#include <cmath>
#define main convexhull_orig_main
#include "ConvexHull.cpp"
#undef main

int main() {
    vector<point> pts = {
        {0, 0}, {6, 0}, {6, 6}, {0, 6}, {3, 3}, {2, 4}, {4, 2}
    };
    auto h = monotoneChain(pts);
    if (h.size() != 4) {
        cerr << "FAIL monotoneChain expected 4 hull vertices got " << h.size() << "\n";
        return 1;
    }
    auto q = quickHull(pts);
    if (q.size() != 4) {
        cerr << "FAIL quickHull expected 4 hull vertices got " << q.size() << "\n";
        return 1;
    }
    cout << "WAVE36_PASS\n";
    return 0;
}
"""),
        bug_file="ConvexHull.cpp",
        bug_old="float ccw(const point& a, const point& b, const point& c) {\n\treturn (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);\n}",
        bug_new="float ccw(const point& a, const point& b, const point& c) {\n\treturn (b.x - a.x) * (c.y - a.y) + (b.y - a.y) * (c.x - a.x);\n}",
        run_config=ch_cfg,
        subtopic="cpp_convex_hull_ccw_bugfix",
    ))


# ===========================================================================
# GO (9 train + 2 eval):
#   Train 1: rclancey/go-earcut (ISC) — Earcut polygon triangulation with holes
#   Train 2: s0rg/quadtree (MIT) — Generic zero-alloc Quadtree with KNearest
#   Eval:    iwpnd/piper (MIT) — Point-in-Polygon with holes & extent pruning
# ===========================================================================

def _build_go_track_b(
    train: list[dict[str, Any]],
    eval_: list[dict[str, Any]],
    errors: list[dict[str, str]],
) -> None:
    # --- Train Repo 1: rclancey/go-earcut (ISC) ---
    repo1 = "rclancey/go-earcut"
    earcut_go = read_repo_file("go", repo1, "earcut.go")
    ear_cfg = {"go_pkg": "./cmd", "entry": "cmd/main.go"}

    def ear_ws(main_go: str) -> dict[str, str]:
        return {
            "go.mod": "module wave36earcut\n\ngo 1.24\n",
            "earcut/earcut.go": earcut_go,
            "cmd/main.go": main_go,
        }

    # B-go-01 (exec): Concave L-shape polygon triangulation & exact area preservation
    _safe_add(train, errors, "w36_b_go_earcut_01", lambda: build_exec_row(
        task_id="w36_b_go_earcut_01",
        split="train",
        track=TRACK_B_NAME,
        language="go",
        oss_repo=repo1,
        oss_files=["earcut.go"],
        workspace_files=ear_ws(r"""package main

import (
	"encoding/json"
	"fmt"
	"math"
	"wave36earcut/earcut"
)

func main() {
	// Concave L-shaped polygon: area = 16 - 4 = 12
	coords := []float64{
		0, 0,
		4, 0,
		4, 2,
		2, 2,
		2, 4,
		0, 4,
	}
	tris, err := earcut.Earcut(coords, nil, 2)
	if err != nil {
		panic(err)
	}
	dev := earcut.Deviation(coords, nil, 2, tris)
	area := 0.0
	for i := 0; i < len(tris); i += 3 {
		a, b, c := tris[i]*2, tris[i+1]*2, tris[i+2]*2
		area += 0.5 * math.Abs((coords[b]-coords[a])*(coords[c+1]-coords[a+1])-(coords[c]-coords[a])*(coords[b+1]-coords[a+1]))
	}
	out := map[string]any{
		"num_triangles": len(tris) / 3,
		"area":          area,
		"dev_zero":      dev < 1e-9,
	}
	b, _ := json.Marshal(out)
	fmt.Println(string(b))
}
"""),
        run_config=ear_cfg,
        schema_description='JSON object with `num_triangles` (int), `area` (float), `dev_zero` (bool).',
        subtopic="go_earcut_concave_lshape",
    ))

    # B-go-02 (exec): Polygon with square hole triangulation & zero area deviation
    _safe_add(train, errors, "w36_b_go_earcut_02", lambda: build_exec_row(
        task_id="w36_b_go_earcut_02",
        split="train",
        track=TRACK_B_NAME,
        language="go",
        oss_repo=repo1,
        oss_files=["earcut.go"],
        workspace_files=ear_ws(r"""package main

import (
	"encoding/json"
	"fmt"
	"math"
	"wave36earcut/earcut"
)

func main() {
	// 10x10 outer square minus 4x4 inner hole => net area = 84
	coords := []float64{
		0, 0, 10, 0, 10, 10, 0, 10,
		3, 3, 7, 3, 7, 7, 3, 7,
	}
	holes := []int{4}
	tris, err := earcut.Earcut(coords, holes, 2)
	if err != nil {
		panic(err)
	}
	dev := earcut.Deviation(coords, holes, 2, tris)
	area := 0.0
	for i := 0; i < len(tris); i += 3 {
		a, b, c := tris[i]*2, tris[i+1]*2, tris[i+2]*2
		area += 0.5 * math.Abs((coords[b]-coords[a])*(coords[c+1]-coords[a+1])-(coords[c]-coords[a])*(coords[b+1]-coords[a+1]))
	}
	out := map[string]any{
		"num_triangles": len(tris) / 3,
		"area":          area,
		"dev_zero":      dev < 1e-9,
	}
	b, _ := json.Marshal(out)
	fmt.Println(string(b))
}
"""),
        run_config=ear_cfg,
        schema_description='JSON object with `num_triangles` (int), `area` (float), `dev_zero` (bool).',
        subtopic="go_earcut_polygon_with_hole",
    ))

    # B-go-03 (exec): Collinear vertices & closed-ring deduplication in Earcut
    _safe_add(train, errors, "w36_b_go_earcut_03", lambda: build_exec_row(
        task_id="w36_b_go_earcut_03",
        split="train",
        track=TRACK_B_NAME,
        language="go",
        oss_repo=repo1,
        oss_files=["earcut.go"],
        workspace_files=ear_ws(r"""package main

import (
	"encoding/json"
	"fmt"
	"wave36earcut/earcut"
)

func main() {
	// Square with extra collinear points along edges + repeated closing vertex
	coords := []float64{
		0, 0, 2, 0, 4, 0,
		4, 2, 4, 4,
		2, 4, 0, 4,
		0, 2, 0, 0,
	}
	tris, err := earcut.Earcut(coords, nil, 2)
	if err != nil {
		panic(err)
	}
	dev := earcut.Deviation(coords, nil, 2, tris)
	out := map[string]any{
		"num_indices":   len(tris),
		"num_triangles": len(tris) / 3,
		"dev_zero":      dev < 1e-9,
	}
	b, _ := json.Marshal(out)
	fmt.Println(string(b))
}
"""),
        run_config=ear_cfg,
        schema_description='JSON object with `num_indices` (int), `num_triangles` (int), `dev_zero` (bool).',
        subtopic="go_earcut_collinear_dedup",
    ))

    # B-go-04 (bugfix): Broken signed-area cross product in earcut/earcut.go
    _safe_add(train, errors, "w36_b_go_earcut_bf01", lambda: build_bugfix_row(
        task_id="w36_b_go_earcut_bf01",
        split="train",
        track=TRACK_B_NAME,
        language="go",
        oss_repo=repo1,
        oss_files=["earcut.go"],
        clean_workspace_files=ear_ws(r"""package main

import (
	"fmt"
	"os"
	"wave36earcut/earcut"
)

func main() {
	coords := []float64{0, 0, 10, 0, 10, 10, 5, 1, 0, 10}
	tris, err := earcut.Earcut(coords, nil, 2)
	if err != nil || len(tris) != 9 {
		fmt.Fprintf(os.Stderr, "FAIL expected 9 indices got %d err=%v\n", len(tris), err)
		os.Exit(1)
	}
	if dev := earcut.Deviation(coords, nil, 2, tris); dev > 1e-9 {
		fmt.Fprintf(os.Stderr, "FAIL area deviation=%g\n", dev)
		os.Exit(1)
	}
	fmt.Println("WAVE36_PASS")
}
"""),
        bug_file="earcut/earcut.go",
        bug_old="func pointInTriangle(ax, ay, bx, by, cx, cy, px, py float64) bool {\n\treturn (cx-px)*(ay-py)-(ax-px)*(cy-py) >= 0.0 &&\n\t\t(ax-px)*(by-py)-(bx-px)*(ay-py) >= 0.0 &&\n\t\t(bx-px)*(cy-py)-(cx-px)*(by-py) >= 0.0\n}",
        bug_new="func pointInTriangle(ax, ay, bx, by, cx, cy, px, py float64) bool {\n\treturn false\n}",
        run_config=ear_cfg,
        subtopic="go_earcut_point_in_tri_bugfix",
    ))

    # B-go-05 (bugfix): Broken dimension validation guard in earcut/earcut.go
    _safe_add(train, errors, "w36_b_go_earcut_bf02", lambda: build_bugfix_row(
        task_id="w36_b_go_earcut_bf02",
        split="train",
        track=TRACK_B_NAME,
        language="go",
        oss_repo=repo1,
        oss_files=["earcut.go"],
        clean_workspace_files=ear_ws(r"""package main

import (
	"fmt"
	"os"
	"wave36earcut/earcut"
)

func main() {
	coords := []float64{0, 0, 10, 0, 10, 10, 0, 10, 3, 3, 7, 3, 7, 7, 3, 7}
	tris, err := earcut.Earcut(coords, []int{4}, 2)
	if err != nil || len(tris) != 24 {
		fmt.Fprintf(os.Stderr, "FAIL hole triangulation got %d err=%v\n", len(tris), err)
		os.Exit(1)
	}
	if dev := earcut.Deviation(coords, []int{4}, 2, tris); dev > 1e-9 {
		fmt.Fprintf(os.Stderr, "FAIL deviation=%g\n", dev)
		os.Exit(1)
	}
	fmt.Println("WAVE36_PASS")
}
"""),
        bug_file="earcut/earcut.go",
        bug_old="\thasHoles := len(holeIndices) > 0\n\tvar outerLen int\n\tif hasHoles {\n\t\touterLen = holeIndices[0] * dim\n\t} else {",
        bug_new="\thasHoles := len(holeIndices) > 0\n\tvar outerLen int\n\tif hasHoles {\n\t\touterLen = holeIndices[0]\n\t} else {",
        run_config=ear_cfg,
        subtopic="go_earcut_hole_stride_bugfix",
    ))

    # --- Train Repo 2: s0rg/quadtree (MIT) ---
    repo2 = "s0rg/quadtree"
    s0_node = read_repo_file("go", repo2, "node.go")
    s0_rect = read_repo_file("go", repo2, "rect.go")
    s0_tree = read_repo_file("go", repo2, "tree.go")
    s0_oss = ["node.go", "rect.go", "tree.go"]
    s0_cfg = {"go_pkg": "./cmd", "entry": "cmd/main.go"}

    def s0_ws(main_go: str) -> dict[str, str]:
        return {
            "go.mod": "module wave36s0qt\n\ngo 1.24\n",
            "quadtree/node.go": s0_node,
            "quadtree/rect.go": s0_rect,
            "quadtree/tree.go": s0_tree,
            "cmd/main.go": main_go,
        }

    # B-go-06 (exec): Generic Quadtree Add, ForEach region query, Move, and Del
    _safe_add(train, errors, "w36_b_go_s0qt_01", lambda: build_exec_row(
        task_id="w36_b_go_s0qt_01",
        split="train",
        track=TRACK_B_NAME,
        language="go",
        oss_repo=repo2,
        oss_files=s0_oss,
        workspace_files=s0_ws(r"""package main

import (
	"encoding/json"
	"fmt"
	"sort"
	"wave36s0qt/quadtree"
)

func main() {
	qt := quadtree.New[string](100, 100, 4)
	qt.Add(5, 5, 4, 4, "A")
	qt.Add(15, 15, 4, 4, "B")
	qt.Add(80, 80, 4, 4, "C")
	qt.Add(40, 40, 4, 4, "D")

	sizeBefore := qt.Size()
	moved := qt.Move(81, 81, 10, 10)
	deleted := qt.Del(41, 41)

	var found []string
	qt.ForEach(0, 0, 30, 30, func(x, y, w, h float64, v string) {
		found = append(found, v)
	})
	sort.Strings(found)

	out := map[string]any{
		"size_before": sizeBefore,
		"size_after":  qt.Size(),
		"moved":       moved,
		"deleted":     deleted,
		"found":       found,
	}
	b, _ := json.Marshal(out)
	fmt.Println(string(b))
}
"""),
        run_config=s0_cfg,
        schema_description='JSON object with `size_before` (int), `size_after` (int), `moved` (bool), `deleted` (bool), `found` (sorted list of strings).',
        subtopic="go_quadtree_crud_and_range",
    ))

    # B-go-07 (exec): Quadtree KNearest radius & k-cap query
    _safe_add(train, errors, "w36_b_go_s0qt_02", lambda: build_exec_row(
        task_id="w36_b_go_s0qt_02",
        split="train",
        track=TRACK_B_NAME,
        language="go",
        oss_repo=repo2,
        oss_files=s0_oss,
        workspace_files=s0_ws(r"""package main

import (
	"encoding/json"
	"fmt"
	"sort"
	"wave36s0qt/quadtree"
)

func main() {
	qt := quadtree.New[int](100, 100, 4)
	qt.Add(10, 10, 2, 2, 1)
	qt.Add(13, 14, 2, 2, 2)
	qt.Add(18, 10, 2, 2, 3)
	qt.Add(60, 60, 2, 2, 4)

	var near []int
	qt.KNearest(11, 11, 10.0, 2, func(x, y, w, h float64, v int) {
		near = append(near, v)
	})
	sort.Ints(near)
	val, ok := qt.Get(60, 60, 2, 2)
	out := map[string]any{
		"k_count": len(near),
		"near":    near,
		"get_val": val,
		"get_ok":  ok,
	}
	b, _ := json.Marshal(out)
	fmt.Println(string(b))
}
"""),
        run_config=s0_cfg,
        schema_description='JSON object with `k_count` (int), `near` (sorted list of ints), `get_val` (int), `get_ok` (bool).',
        subtopic="go_quadtree_knearest",
    ))

    # B-go-08 (bugfix): Broken ContainsPoint upper-bound check in quadtree/rect.go
    _safe_add(train, errors, "w36_b_go_s0qt_bf01", lambda: build_bugfix_row(
        task_id="w36_b_go_s0qt_bf01",
        split="train",
        track=TRACK_B_NAME,
        language="go",
        oss_repo=repo2,
        oss_files=s0_oss,
        clean_workspace_files=s0_ws(r"""package main

import (
	"fmt"
	"os"
	"wave36s0qt/quadtree"
)

func main() {
	qt := quadtree.New[string](100, 100, 4)
	qt.Add(10, 10, 10, 10, "box1")
	qt.Add(70, 70, 10, 10, "box2")
	if !qt.Del(15, 15) {
		fmt.Fprintln(os.Stderr, "FAIL Del(15,15) did not find box1")
		os.Exit(1)
	}
	if qt.Size() != 1 {
		fmt.Fprintf(os.Stderr, "FAIL expected size 1 got %d\n", qt.Size())
		os.Exit(1)
	}
	fmt.Println("WAVE36_PASS")
}
"""),
        bug_file="quadtree/rect.go",
        bug_old="\tif x > r.X1 || y > r.Y1 {\n\t\treturn\n\t}",
        bug_new="\tif x < r.X1 || y > r.Y1 {\n\t\treturn\n\t}",
        run_config=s0_cfg,
        subtopic="go_quadtree_contains_point_bugfix",
    ))

    # B-go-09 (bugfix): Broken rect.Pad expansion sign in quadtree/rect.go
    _safe_add(train, errors, "w36_b_go_s0qt_bf02", lambda: build_bugfix_row(
        task_id="w36_b_go_s0qt_bf02",
        split="train",
        track=TRACK_B_NAME,
        language="go",
        oss_repo=repo2,
        oss_files=s0_oss,
        clean_workspace_files=s0_ws(r"""package main

import (
	"fmt"
	"os"
	"wave36s0qt/quadtree"
)

func main() {
	qt := quadtree.New[int](100, 100, 4)
	qt.Add(20, 20, 2, 2, 1)
	qt.Add(24, 24, 2, 2, 2)
	qt.Add(80, 80, 2, 2, 3)
	count := 0
	qt.KNearest(22, 22, 10.0, 5, func(x, y, w, h float64, v int) {
		count++
	})
	if count != 2 {
		fmt.Fprintf(os.Stderr, "FAIL KNearest expected 2 got %d\n", count)
		os.Exit(1)
	}
	fmt.Println("WAVE36_PASS")
}
"""),
        bug_file="quadtree/rect.go",
        bug_old="\t\tX0: r.X0 - d,\n\t\tY0: r.Y0 - d,\n\t\tX1: r.X1 + d,\n\t\tY1: r.Y1 + d,",
        bug_new="\t\tX0: r.X0 + d,\n\t\tY0: r.Y0 + d,\n\t\tX1: r.X1 - d,\n\t\tY1: r.Y1 - d,",
        run_config=s0_cfg,
        subtopic="go_quadtree_pad_bounds_bugfix",
    ))

    # --- Eval Repo: iwpnd/piper (MIT) ---
    repo_ev = "iwpnd/piper"
    piper_go = read_repo_file("go", repo_ev, "piper.go")
    piper_cfg = {"go_pkg": "./cmd", "entry": "cmd/main.go"}

    def piper_ws(main_go: str) -> dict[str, str]:
        return {
            "go.mod": "module wave36piper\n\ngo 1.24\n",
            "piper/piper.go": piper_go,
            "cmd/main.go": main_go,
        }

    # B-go-eval-01 (exec): Point-in-Polygon with concave polygon + interior hole exclusion
    _safe_add(eval_, errors, "w36_b_go_piper_ev01", lambda: build_exec_row(
        task_id="w36_b_go_piper_ev01",
        split="eval",
        track=TRACK_B_NAME,
        language="go",
        oss_repo=repo_ev,
        oss_files=["piper.go"],
        workspace_files=piper_ws(r"""package main

import (
	"encoding/json"
	"fmt"
	"wave36piper/piper"
)

func main() {
	// Outer 10x10 square with a 4x4 hole at [3..7, 3..7]
	poly := [][][]float64{
		{{0, 0}, {10, 0}, {10, 10}, {0, 10}, {0, 0}},
		{{3, 3}, {7, 3}, {7, 7}, {3, 7}, {3, 3}},
	}
	// Non-convex C-shape
	cshape := [][][]float64{
		{{0, 0}, {10, 0}, {10, 3}, {3, 3}, {3, 7}, {10, 7}, {10, 10}, {0, 10}, {0, 0}},
	}
	out := map[string]any{
		"in_ring_ok":     piper.Pip([]float64{1.5, 5.0}, poly),
		"in_hole_false":  piper.Pip([]float64{5.0, 5.0}, poly),
		"outside_false":  piper.Pip([]float64{12.0, 5.0}, poly),
		"c_bay_false":    piper.Pip([]float64{6.0, 5.0}, cshape),
		"c_arm_true":     piper.Pip([]float64{8.0, 8.5}, cshape),
	}
	b, _ := json.Marshal(out)
	fmt.Println(string(b))
}
"""),
        run_config=piper_cfg,
        schema_description='JSON object with boolean keys `in_ring_ok`, `in_hole_false`, `outside_false`, `c_bay_false`, `c_arm_true`.',
        subtopic="go_piper_holes_and_concave",
    ))

    # B-go-eval-02 (bugfix): Broken ray-casting parity check in piper/piper.go
    _safe_add(eval_, errors, "w36_b_go_piper_ev02", lambda: build_bugfix_row(
        task_id="w36_b_go_piper_ev02",
        split="eval",
        track=TRACK_B_NAME,
        language="go",
        oss_repo=repo_ev,
        oss_files=["piper.go"],
        clean_workspace_files=piper_ws(r"""package main

import (
	"fmt"
	"os"
	"wave36piper/piper"
)

func main() {
	poly := [][][]float64{
		{{0, 0}, {10, 0}, {10, 10}, {0, 10}, {0, 0}},
		{{3, 3}, {7, 3}, {7, 7}, {3, 7}, {3, 3}},
	}
	if !piper.Pip([]float64{1.5, 5.0}, poly) {
		fmt.Fprintln(os.Stderr, "FAIL point inside outer ring rejected")
		os.Exit(1)
	}
	if piper.Pip([]float64{5.0, 5.0}, poly) {
		fmt.Fprintln(os.Stderr, "FAIL point inside hole accepted")
		os.Exit(1)
	}
	if piper.Pip([]float64{15.0, 5.0}, poly) {
		fmt.Fprintln(os.Stderr, "FAIL outside point accepted")
		os.Exit(1)
	}
	fmt.Println("WAVE36_PASS")
}
"""),
        bug_file="piper/piper.go",
        bug_old="\treturn counter%2 != 0",
        bug_new="\treturn counter%2 == 0",
        run_config=piper_cfg,
        subtopic="go_piper_raycast_parity_bugfix",
    ))


# ===========================================================================
# TYPESCRIPT (9 train + 2 eval):
#   Train 1: SADYX/kd-tree (MIT) — KD-tree with maxVariance, KNN, radius, remove
#   Train 2: MicahFulton/TypedQuadTree (MIT) — Typed QuadTree + BoundingBox
#   Eval:    alrico88/geohash-minify (MIT) — Geohash spatial prefix compression
# ===========================================================================

def _build_ts_track_b(
    train: list[dict[str, Any]],
    eval_: list[dict[str, Any]],
    errors: list[dict[str, str]],
) -> None:
    # --- Train Repo 1: SADYX/kd-tree (MIT) ---
    repo1 = "SADYX/kd-tree"
    kd_node = read_repo_file("typescript", repo1, "src/KdNode.ts")
    kd_pq = read_repo_file("typescript", repo1, "src/PriorityQueue.ts")
    kd_tree = read_repo_file("typescript", repo1, "src/KdTree.ts")
    kd_oss = ["src/KdNode.ts", "src/PriorityQueue.ts", "src/KdTree.ts"]

    def kdts_ws(driver_ts: str) -> dict[str, str]:
        return {
            "src/KdNode.ts": kd_node,
            "src/PriorityQueue.ts": kd_pq,
            "src/KdTree.ts": kd_tree,
            "driver.ts": driver_ts,
        }

    # B-ts-01 (exec): KD-tree k-nearest search (`getNearestByCount`) and radius search (`getNearestByDistance`)
    _safe_add(train, errors, "w36_b_ts_kdtree_01", lambda: build_exec_row(
        task_id="w36_b_ts_kdtree_01",
        split="train",
        track=TRACK_B_NAME,
        language="typescript",
        oss_repo=repo1,
        oss_files=kd_oss,
        workspace_files=kdts_ws(r"""import { KdTree } from "./src/KdTree";

interface Pt { x: number; y: number; name: string }
const dist = (a: Pt, b: Pt) => Math.hypot(a.x - b.x, a.y - b.y);
const pts: Pt[] = [
  { x: 0, y: 0, name: "origin" },
  { x: 3, y: 4, name: "p34" },
  { x: 1, y: 1, name: "p11" },
  { x: 10, y: 2, name: "p102" },
  { x: -2, y: 1, name: "pm21" },
  { x: 6, y: 8, name: "p68" },
];
const tree = new KdTree<Pt>(pts, dist, ["x", "y"], { maxVariance: true });
const knn = tree.getNearestByCount({ x: 0.5, y: 0.5, name: "q" }, 3);
const byDist = tree.getNearestByDistance({ x: 0, y: 0, name: "q" }, 5.1);
console.log(JSON.stringify({
  top3: knn.map((r) => r.data.name).sort(),
  within5_count: byDist.length,
  within5_names: byDist.map((r) => r.data.name).sort(),
}));
"""),
        run_config={"entry": "driver.ts"},
        schema_description='JSON object with `top3` (sorted list of 3 strings), `within5_count` (int), `within5_names` (sorted list of strings).',
        subtopic="ts_kdtree_knn_and_radius",
    ))

    # B-ts-02 (exec): Dynamic insert, remove, rebuild, and re-query
    _safe_add(train, errors, "w36_b_ts_kdtree_02", lambda: build_exec_row(
        task_id="w36_b_ts_kdtree_02",
        split="train",
        track=TRACK_B_NAME,
        language="typescript",
        oss_repo=repo1,
        oss_files=kd_oss,
        workspace_files=kdts_ws(r"""import { KdTree } from "./src/KdTree";

interface Pt { x: number; y: number; id: number }
const dist = (a: Pt, b: Pt) => Math.hypot(a.x - b.x, a.y - b.y);
const pts: Pt[] = [
  { x: 0, y: 0, id: 1 },
  { x: 5, y: 5, id: 2 },
  { x: 10, y: 10, id: 3 },
  { x: 20, y: 20, id: 4 },
];
const tree = new KdTree<Pt>(pts, dist, ["x", "y"]);
tree.insert({ x: 4, y: 4, id: 5 });
const nearBefore = tree.getNearestByCount({ x: 4.9, y: 4.9, id: 0 }, 1)[0].data.id;
tree.remove({ x: 5, y: 5, id: 2 });
tree.rebuild({ maxVariance: true });
const nearAfter = tree.getNearestByCount({ x: 4.9, y: 4.9, id: 0 }, 1)[0].data.id;
console.log(JSON.stringify({
  near_before: nearBefore,
  near_after: nearAfter,
  remaining: tree.points.length,
}));
"""),
        run_config={"entry": "driver.ts"},
        schema_description='JSON object with integer keys `near_before`, `near_after`, `remaining`.',
        subtopic="ts_kdtree_insert_remove_rebuild",
    ))

    # B-ts-03 (exec): 3D KD-tree nearest search with asymmetric axis variance
    _safe_add(train, errors, "w36_b_ts_kdtree_03", lambda: build_exec_row(
        task_id="w36_b_ts_kdtree_03",
        split="train",
        track=TRACK_B_NAME,
        language="typescript",
        oss_repo=repo1,
        oss_files=kd_oss,
        workspace_files=kdts_ws(r"""import { KdTree } from "./src/KdTree";

interface P3 { x: number; y: number; z: number; tag: string }
const dist3 = (a: P3, b: P3) => Math.hypot(a.x - b.x, a.y - b.y, a.z - b.z);
const pts: P3[] = [
  { x: 100, y: 1, z: 2, tag: "far" },
  { x: 1, y: 2, z: 3, tag: "a" },
  { x: 1, y: 2, z: 4, tag: "b" },
  { x: -50, y: 0, z: 0, tag: "neg" },
  { x: 2, y: 2, z: 3, tag: "c" },
];
const tree = new KdTree<P3>(pts, dist3, ["x", "y", "z"], { maxVariance: true });
const top2 = tree.getNearestByCount({ x: 1.1, y: 2.0, z: 3.1, tag: "q" }, 2);
console.log(JSON.stringify({
  closest: top2[0].data.tag,
  top2_tags: top2.map((r) => r.data.tag).sort(),
  min_dist_lt_0_2: Math.min(...top2.map((r) => r.distance)) < 0.2,
}));
"""),
        run_config={"entry": "driver.ts"},
        schema_description='JSON object with `closest` (string), `top2_tags` (sorted list of 2 strings), `min_dist_lt_0_2` (bool).',
        subtopic="ts_kdtree_3d_variance_split",
    ))

    # B-ts-04 (bugfix): Broken max-heap priority comparison in PriorityQueue.ts
    _safe_add(train, errors, "w36_b_ts_kdtree_bf01", lambda: build_bugfix_row(
        task_id="w36_b_ts_kdtree_bf01",
        split="train",
        track=TRACK_B_NAME,
        language="typescript",
        oss_repo=repo1,
        oss_files=kd_oss,
        clean_workspace_files=kdts_ws(r"""import { KdTree } from "./src/KdTree";

interface Pt { x: number; y: number; id: number }
const dist = (a: Pt, b: Pt) => Math.hypot(a.x - b.x, a.y - b.y);
const pts: Pt[] = [
  { x: 0, y: 0, id: 1 },
  { x: 1, y: 0, id: 2 },
  { x: 2, y: 0, id: 3 },
  { x: 10, y: 10, id: 4 },
  { x: 50, y: 50, id: 5 },
  { x: 100, y: 100, id: 6 },
];
const tree = new KdTree<Pt>(pts, dist, ["x", "y"]);
const top2 = tree.getNearestByCount({ x: 0.2, y: 0.1, id: 0 }, 2).map((r) => r.data.id).sort();
if (top2.length !== 2 || top2[0] !== 1 || top2[1] !== 2) {
  console.error("FAIL expected nearest [1,2] got", top2);
  process.exit(1);
}
console.log("WAVE36_PASS");
"""),
        bug_file="src/PriorityQueue.ts",
        bug_old="      if (\n        partentIndex < 0\n        || this.compareFn(this.queue[currentIndex], this.queue[partentIndex]) >= 0\n      ) break;",
        bug_new="      if (\n        partentIndex < 0\n        || this.compareFn(this.queue[currentIndex], this.queue[partentIndex]) <= 0\n      ) break;",
        run_config={"entry": "driver.ts"},
        subtopic="ts_kdtree_pq_heap_order_bugfix",
    ))

    # B-ts-05 (bugfix): Broken inclusive radius boundary check in getNearestByDistance
    _safe_add(train, errors, "w36_b_ts_kdtree_bf02", lambda: build_bugfix_row(
        task_id="w36_b_ts_kdtree_bf02",
        split="train",
        track=TRACK_B_NAME,
        language="typescript",
        oss_repo=repo1,
        oss_files=kd_oss,
        clean_workspace_files=kdts_ws(r"""import { KdTree } from "./src/KdTree";

interface Pt { x: number; y: number; id: number }
const dist = (a: Pt, b: Pt) => Math.hypot(a.x - b.x, a.y - b.y);
const pts: Pt[] = [
  { x: 0, y: 0, id: 1 },
  { x: 3, y: 4, id: 2 },
  { x: 6, y: 8, id: 3 },
  { x: -3, y: 4, id: 4 },
];
const tree = new KdTree<Pt>(pts, dist, ["x", "y"]);
const got = tree.getNearestByDistance({ x: 0, y: 0, id: 0 }, 5.0).map((r) => r.data.id).sort();
if (JSON.stringify(got) !== JSON.stringify([1, 2, 4])) {
  console.error("FAIL exact boundary radius=5.0 got", got);
  process.exit(1);
}
console.log("WAVE36_PASS");
"""),
        bug_file="src/KdTree.ts",
        bug_old="      if (dist <= maxDistance) {\n        result.push({ data: node.data, distance: dist });\n      }",
        bug_new="      if (dist < maxDistance) {\n        result.push({ data: node.data, distance: dist });\n      }",
        run_config={"entry": "driver.ts"},
        subtopic="ts_kdtree_radius_boundary_bugfix",
    ))

    # --- Train Repo 2: MicahFulton/TypedQuadTree (MIT) ---
    repo2 = "MicahFulton/TypedQuadTree"
    tqt_pt = read_repo_file("typescript", repo2, "src/Point.ts")
    tqt_bb = read_repo_file("typescript", repo2, "src/BoundingBox.ts")
    tqt_qt = read_repo_file("typescript", repo2, "src/QuadTree.ts")
    tqt_oss = ["src/Point.ts", "src/BoundingBox.ts", "src/QuadTree.ts"]

    def tqt_ws(driver_ts: str) -> dict[str, str]:
        return {
            "src/Point.ts": tqt_pt,
            "src/BoundingBox.ts": tqt_bb,
            "src/QuadTree.ts": tqt_qt,
            "driver.ts": driver_ts,
        }

    # B-ts-06 (exec): QuadTree multi-level subdivision and AABB range queries
    _safe_add(train, errors, "w36_b_ts_tqt_01", lambda: build_exec_row(
        task_id="w36_b_ts_tqt_01",
        split="train",
        track=TRACK_B_NAME,
        language="typescript",
        oss_repo=repo2,
        oss_files=tqt_oss,
        workspace_files=tqt_ws(r"""import { BoundingBox } from "./src/BoundingBox";
import { QuadTree } from "./src/QuadTree";

const qt = new QuadTree(new BoundingBox({ x: 0, y: 0 }, 100));
const pts = [
  { x: -80, y: 80 }, { x: -70, y: 70 }, { x: -60, y: 60 },
  { x: -50, y: 50 }, { x: -40, y: 40 },
  { x: 10, y: 10 }, { x: 20, y: -20 }, { x: 90, y: -90 },
  { x: 150, y: 150 }, // out of bounds
];
let inserted = 0;
for (const p of pts) {
  if (qt.insert(p)) inserted++;
}
const nwRes = qt.queryRange(new BoundingBox({ x: -60, y: 60 }, 25));
const centerRes = qt.queryRange(new BoundingBox({ x: 0, y: 0 }, 25));
console.log(JSON.stringify({
  inserted,
  is_leaf: qt.isLeaf(),
  nw_count: nwRes.length,
  center_count: centerRes.length,
}));
"""),
        run_config={"entry": "driver.ts"},
        schema_description='JSON object with `inserted` (int), `is_leaf` (bool), `nw_count` (int), `center_count` (int).',
        subtopic="ts_typed_quadtree_subdivide_query",
    ))

    # B-ts-07 (exec): Boundary edge inclusion & disjoint range query returning empty
    _safe_add(train, errors, "w36_b_ts_tqt_02", lambda: build_exec_row(
        task_id="w36_b_ts_tqt_02",
        split="train",
        track=TRACK_B_NAME,
        language="typescript",
        oss_repo=repo2,
        oss_files=tqt_oss,
        workspace_files=tqt_ws(r"""import { BoundingBox } from "./src/BoundingBox";
import { QuadTree } from "./src/QuadTree";

const bb = new BoundingBox({ x: 10, y: 10 }, 5); // [5..15, 5..15]
const qt = new QuadTree(bb);
const ok1 = qt.insert({ x: 5, y: 5 });
const ok2 = qt.insert({ x: 15, y: 15 });
const ok3 = qt.insert({ x: 10, y: 10 });
const ok4 = qt.insert({ x: 15.1, y: 10 });
const emptyQ = qt.queryRange(new BoundingBox({ x: 30, y: 30 }, 5));
const fullQ = qt.queryRange(bb);
console.log(JSON.stringify({
  edge_min_ok: ok1,
  edge_max_ok: ok2,
  center_ok: ok3,
  outside_ok: ok4,
  empty_len: emptyQ.length,
  full_len: fullQ.length,
}));
"""),
        run_config={"entry": "driver.ts"},
        schema_description='JSON object with booleans `edge_min_ok`, `edge_max_ok`, `center_ok`, `outside_ok` and ints `empty_len`, `full_len`.',
        subtopic="ts_typed_quadtree_boundaries",
    ))

    # B-ts-08 (bugfix): Broken subdivide halfDimension calculation in QuadTree.ts
    _safe_add(train, errors, "w36_b_ts_tqt_bf01", lambda: build_bugfix_row(
        task_id="w36_b_ts_tqt_bf01",
        split="train",
        track=TRACK_B_NAME,
        language="typescript",
        oss_repo=repo2,
        oss_files=tqt_oss,
        clean_workspace_files=tqt_ws(r"""import { BoundingBox } from "./src/BoundingBox";
import { QuadTree } from "./src/QuadTree";

const qt = new QuadTree(new BoundingBox({ x: 0, y: 0 }, 100));
const pts = [
  { x: -90, y: 90 }, { x: 90, y: 90 }, { x: -90, y: -90 },
  { x: 90, y: -90 }, { x: 10, y: 10 }, { x: -10, y: -10 },
];
for (const p of pts) {
  if (!qt.insert(p)) {
    console.error("FAIL insert rejected valid point", p);
    process.exit(1);
  }
}
const all = qt.queryRange(new BoundingBox({ x: 0, y: 0 }, 100));
if (all.length !== pts.length) {
  console.error("FAIL queryRange lost points: got", all.length, "expected", pts.length);
  process.exit(1);
}
console.log("WAVE36_PASS");
"""),
        bug_file="src/QuadTree.ts",
        bug_old="        var newBoundary: number = this.boundary.halfDimension / 2;",
        bug_new="        var newBoundary: number = this.boundary.halfDimension / 4;",
        run_config={"entry": "driver.ts"},
        subtopic="ts_typed_quadtree_subdivide_size_bugfix",
    ))

    # B-ts-09 (bugfix): Missing southEast recursion in queryRange in QuadTree.ts
    _safe_add(train, errors, "w36_b_ts_tqt_bf02", lambda: build_bugfix_row(
        task_id="w36_b_ts_tqt_bf02",
        split="train",
        track=TRACK_B_NAME,
        language="typescript",
        oss_repo=repo2,
        oss_files=tqt_oss,
        clean_workspace_files=tqt_ws(r"""import { BoundingBox } from "./src/BoundingBox";
import { QuadTree } from "./src/QuadTree";

const qt = new QuadTree(new BoundingBox({ x: 0, y: 0 }, 100));
const pts = [
  { x: -20, y: 20 }, { x: 20, y: 20 }, { x: -20, y: -20 },
  { x: 20, y: -20 }, { x: 50, y: -50 }, { x: 60, y: -60 },
];
for (const p of pts) qt.insert(p);
const se = qt.queryRange(new BoundingBox({ x: 50, y: -50 }, 20));
if (se.length !== 2) {
  console.error("FAIL southEast query expected 2 got", se.length);
  process.exit(1);
}
console.log("WAVE36_PASS");
"""),
        bug_file="src/QuadTree.ts",
        bug_old="        pointsInRange.push(...this.southWest.queryRange(range));\n        pointsInRange.push(...this.southEast.queryRange(range));",
        bug_new="        pointsInRange.push(...this.southWest.queryRange(range));",
        run_config={"entry": "driver.ts"},
        subtopic="ts_typed_quadtree_query_quadrant_bugfix",
    ))

    # --- Eval Repo: alrico88/geohash-minify (MIT) ---
    repo_ev = "alrico88/geohash-minify"
    gh_b32 = read_repo_file("typescript", repo_ev, "src/helpers/base32.ts")
    gh_idx = read_repo_file("typescript", repo_ev, "src/index.ts")
    gh_oss = ["src/helpers/base32.ts", "src/index.ts"]

    def ghm_ws(driver_ts: str) -> dict[str, str]:
        return {
            "src/helpers/base32.ts": gh_b32,
            "src/index.ts": gh_idx,
            "driver.ts": driver_ts,
        }

    # B-ts-eval-01 (exec): Recursive multi-level geohash sibling compression with minLevel bound
    _safe_add(eval_, errors, "w36_b_ts_ghmin_ev01", lambda: build_exec_row(
        task_id="w36_b_ts_ghmin_ev01",
        split="eval",
        track=TRACK_B_NAME,
        language="typescript",
        oss_repo=repo_ev,
        oss_files=gh_oss,
        workspace_files=ghm_ws(r"""import { compressGeohashes, getCombinations } from "./src/index";

// Full 32 children of "ezs4" + 31 children of "ezs5" (incomplete) + 1 extra
const fullEz4 = getCombinations("ezs4");
const partialEz5 = getCombinations("ezs5").slice(0, 31);
const mixed = [...fullEz4, ...partialEz5, "u4pr"];
const comp = compressGeohashes(mixed, 3);

// Two-level collapse: all 32 children of every child of "dp" (1024 cells -> 1 cell at minLevel=2, 32 cells at minLevel=3)
const level2All = getCombinations("dp").flatMap((c) => getCombinations(c));
const cMin2 = compressGeohashes(level2All, 2);
const cMin3 = compressGeohashes(level2All, 3);

console.log(JSON.stringify({
  mixed_in: mixed.length,
  mixed_out: comp.length,
  has_ezs4: comp.includes("ezs4"),
  has_ezs5: comp.includes("ezs5"),
  c_min2: cMin2,
  c_min3_len: cMin3.length,
}));
"""),
        run_config={"entry": "driver.ts"},
        schema_description='JSON object with `mixed_in` (int), `mixed_out` (int), `has_ezs4` (bool), `has_ezs5` (bool), `c_min2` (list of strings), `c_min3_len` (int).',
        subtopic="ts_geohash_minify_hierarchy",
    ))

    # B-ts-eval-02 (bugfix): Broken minLevel guard in compressGeohashes in src/index.ts
    _safe_add(eval_, errors, "w36_b_ts_ghmin_ev02", lambda: build_bugfix_row(
        task_id="w36_b_ts_ghmin_ev02",
        split="eval",
        track=TRACK_B_NAME,
        language="typescript",
        oss_repo=repo_ev,
        oss_files=gh_oss,
        clean_workspace_files=ghm_ws(r"""import { compressGeohashes, getCombinations } from "./src/index";

const all = getCombinations("dp").flatMap((c) => getCombinations(c));
const at3 = compressGeohashes(all, 3);
if (at3.length !== 32 || at3.some((g) => g.length !== 3)) {
  console.error("FAIL minLevel=3 produced len=", at3.length, "sample=", at3[0]);
  process.exit(1);
}
const at2 = compressGeohashes(all, 2);
if (at2.length !== 1 || at2[0] !== "dp") {
  console.error("FAIL minLevel=2 produced", at2);
  process.exit(1);
}
console.log("WAVE36_PASS");
"""),
        bug_file="src/index.ts",
        bug_old="      if (parent.length < Math.max(minLevel, 1)) {",
        bug_new="      if (parent.length <= Math.max(minLevel, 1)) {",
        run_config={"entry": "driver.ts"},
        subtopic="ts_geohash_minlevel_bugfix",
    ))


# ===========================================================================
# PYTHON (9 train + 2 eval):
#   Train 1: trevorprater/pymorton (MIT) — 2D/3D Morton Z-order & geo-hashing
#   Train 2: toastdriven/quads (BSD-3-Clause) — Pure Python Quadtree + KNN
#   Eval:    transitland/mapzen-geohash (MIT) — Geohash encode/decode/neighbors
# ===========================================================================

def _build_python_track_b(
    train: list[dict[str, Any]],
    eval_: list[dict[str, Any]],
    errors: list[dict[str, str]],
) -> None:
    # --- Train Repo 1: trevorprater/pymorton (MIT) ---
    repo1 = "trevorprater/pymorton"
    pm_py = read_repo_file("python", repo1, "pymorton/pymorton.py")

    def pm_ws(driver_py: str) -> dict[str, str]:
        return {"pymorton.py": pm_py, "driver.py": driver_py}

    # B-py-01 (exec): 2D and 3D Morton Z-order interleaving/deinterleaving
    _safe_add(train, errors, "w36_b_py_morton_01", lambda: build_exec_row(
        task_id="w36_b_py_morton_01",
        split="train",
        track=TRACK_B_NAME,
        language="python",
        oss_repo=repo1,
        oss_files=["pymorton/pymorton.py"],
        workspace_files=pm_ws(r"""import json
import pymorton

z2 = pymorton.interleave2(13, 27)
x2, y2 = pymorton.deinterleave2(z2)
z3 = pymorton.interleave3(5, 9, 14)
x3, y3, w3 = pymorton.deinterleave3(z3)
print(json.dumps({
    "z2": z2,
    "de2": [x2, y2],
    "z3": z3,
    "de3": [x3, y3, w3],
    "rt_ok": (x2, y2) == (13, 27) and (x3, y3, w3) == (5, 9, 14),
}))
"""),
        run_config={"entry": "driver.py"},
        schema_description='JSON object with `z2` (int), `de2` (list of 2 ints), `z3` (int), `de3` (list of 3 ints), `rt_ok` (bool).',
        subtopic="py_morton_2d_3d_interleave",
    ))

    # B-py-02 (exec): Geographic lat/lng Morton encoding and roundtrip accuracy
    _safe_add(train, errors, "w36_b_py_morton_02", lambda: build_exec_row(
        task_id="w36_b_py_morton_02",
        split="train",
        track=TRACK_B_NAME,
        language="python",
        oss_repo=repo1,
        oss_files=["pymorton/pymorton.py"],
        workspace_files=pm_ws(r"""import json
import pymorton

lat, lng = 37.7749, -122.4194
h = pymorton.interleave_latlng(lat, lng)
rlat, rlng = pymorton.deinterleave_latlng(h)
h_zero = pymorton.interleave_latlng(0.0, 0.0)
print(json.dumps({
    "sf_hash": h,
    "hash_len": len(h),
    "lat_close": abs(rlat - lat) < 1e-4,
    "lng_close": abs(rlng - lng) < 1e-4,
    "origin_hash_prefix": h_zero[:8],
}))
"""),
        run_config={"entry": "driver.py"},
        schema_description='JSON object with `sf_hash` (string), `hash_len` (int), `lat_close` (bool), `lng_close` (bool), `origin_hash_prefix` (string).',
        subtopic="py_morton_latlng_geohash",
    ))

    # B-py-03 (exec): Z-order 2D tile ordering across 4x4 grid quadrants
    _safe_add(train, errors, "w36_b_py_morton_03", lambda: build_exec_row(
        task_id="w36_b_py_morton_03",
        split="train",
        track=TRACK_B_NAME,
        language="python",
        oss_repo=repo1,
        oss_files=["pymorton/pymorton.py"],
        workspace_files=pm_ws(r"""import json
import pymorton

codes = [pymorton.interleave2(x, y) for y in range(4) for x in range(4)]
sorted_coords = [list(pymorton.deinterleave2(c)) for c in range(16)]
print(json.dumps({
    "grid_codes": codes,
    "z_curve_first6": sorted_coords[:6],
    "bijection_ok": sorted(codes) == list(range(16)),
}))
"""),
        run_config={"entry": "driver.py"},
        schema_description='JSON object with `grid_codes` (list of 16 ints), `z_curve_first6` (list of 6 [x,y] pairs), `bijection_ok` (bool).',
        subtopic="py_morton_4x4_zcurve",
    ))

    # B-py-04 (bugfix): Broken bit-mask in __part1by2_32 in pymorton.py
    _safe_add(train, errors, "w36_b_py_morton_bf01", lambda: build_bugfix_row(
        task_id="w36_b_py_morton_bf01",
        split="train",
        track=TRACK_B_NAME,
        language="python",
        oss_repo=repo1,
        oss_files=["pymorton/pymorton.py"],
        clean_workspace_files=pm_ws(r"""import sys
import pymorton

for triple in [(1, 2, 3), (7, 15, 31), (100, 200, 300), (511, 1023, 0)]:
    z = pymorton.interleave3(*triple)
    got = pymorton.deinterleave3(z)
    if got != triple:
        print(f"FAIL {triple} -> {z} -> {got}", file=sys.stderr)
        sys.exit(1)
print("WAVE36_PASS")
"""),
        bug_file="pymorton.py",
        bug_old="    n = (n | (n << 2))  & 0x1249249249249249 # binary: 1001001001001001001001001001001001001001001001001001001",
        bug_new="    n = (n | (n << 2))  & 0x1249249249249248 # binary: 1001001001001001001001001001001001001001001001001001001",
        run_config={"entry": "driver.py"},
        subtopic="py_morton_3d_mask_bugfix",
    ))

    # B-py-05 (bugfix): Broken 2D unpart shift in __unpart1by1_32 in pymorton.py
    _safe_add(train, errors, "w36_b_py_morton_bf02", lambda: build_bugfix_row(
        task_id="w36_b_py_morton_bf02",
        split="train",
        track=TRACK_B_NAME,
        language="python",
        oss_repo=repo1,
        oss_files=["pymorton/pymorton.py"],
        clean_workspace_files=pm_ws(r"""import sys
import pymorton

for pair in [(0, 1), (13, 27), (255, 128), (1024, 2049), (65535, 32768)]:
    z = pymorton.interleave2(*pair)
    got = pymorton.deinterleave2(z)
    if got != pair:
        print(f"FAIL {pair} -> {z} -> {got}", file=sys.stderr)
        sys.exit(1)
print("WAVE36_PASS")
"""),
        bug_file="pymorton.py",
        bug_old="    n = (n ^ (n >> 4))  & 0x00ff00ff00ff00ff # binary: 1111111100000000111111110000000011111111000000001111111",
        bug_new="    n = (n ^ (n >> 3))  & 0x00ff00ff00ff00ff # binary: 1111111100000000111111110000000011111111000000001111111",
        run_config={"entry": "driver.py"},
        subtopic="py_morton_2d_unpart_bugfix",
    ))

    # --- Train Repo 2: toastdriven/quads (BSD-3-Clause) ---
    repo2 = "toastdriven/quads"
    quads_py = read_repo_file("python", repo2, "quads.py")

    def quads_ws(driver_py: str) -> dict[str, str]:
        return {"quads.py": quads_py, "driver.py": driver_py}

    # B-py-06 (exec): QuadTree insertion, subdivision, within_bb, and nearest_neighbors
    _safe_add(train, errors, "w36_b_py_quads_01", lambda: build_exec_row(
        task_id="w36_b_py_quads_01",
        split="train",
        track=TRACK_B_NAME,
        language="python",
        oss_repo=repo2,
        oss_files=["quads.py"],
        workspace_files=quads_ws(r"""import json
import quads

tree = quads.QuadTree((0, 0), 20, 20, capacity=2)
pts = [
    (1, 1, "a"), (2, 2, "b"), (-3, 4, "c"), (-4, -4, "d"),
    (5, -5, "e"), (8, 8, "f"), (-8, 8, "g"), (0, 1, "h"),
]
for x, y, d in pts:
    tree.insert((x, y), data=d)

bb = quads.BoundingBox(min_x=-5, min_y=0, max_x=3, max_y=5)
in_bb = sorted(p.data for p in tree.within_bb(bb))
nn = [p.data for p in tree.nearest_neighbors((0.5, 0.5), count=3)]
print(json.dumps({
    "total_len": len(tree),
    "in_bb": in_bb,
    "nearest3": nn,
    "found_c": tree.find((-3, 4)).data,
}))
"""),
        run_config={"entry": "driver.py"},
        schema_description='JSON object with `total_len` (int), `in_bb` (sorted list of strings), `nearest3` (list of 3 strings), `found_c` (string).',
        subtopic="py_quads_bb_and_knn",
    ))

    # B-py-07 (exec): QuadTree quadrant edge behavior & exact duplicate coordinate overwrite
    _safe_add(train, errors, "w36_b_py_quads_02", lambda: build_exec_row(
        task_id="w36_b_py_quads_02",
        split="train",
        track=TRACK_B_NAME,
        language="python",
        oss_repo=repo2,
        oss_files=["quads.py"],
        workspace_files=quads_ws(r"""import json
import quads

tree = quads.QuadTree((0, 0), 10, 10, capacity=2)
tree.insert((0, 0), data="orig")
tree.insert((0, 0), data="updated")
tree.insert((-5, 5), data="tl")
tree.insert((5, -5), data="br")
tree.insert((2, 3), data="q1")
out_of_bounds = False
try:
    tree.insert((6, 0), data="oob")
except ValueError:
    out_of_bounds = True
print(json.dumps({
    "len": len(tree),
    "origin_data": tree.find((0, 0)).data,
    "oob_raised": out_of_bounds,
    "missing_none": tree.find((1, 1)) is None,
}))
"""),
        run_config={"entry": "driver.py"},
        schema_description='JSON object with `len` (int), `origin_data` (string), `oob_raised` (bool), `missing_none` (bool).',
        subtopic="py_quads_overwrite_and_bounds",
    ))

    # B-py-08 (bugfix): Broken BoundingBox.intersects overlap test in quads.py
    _safe_add(train, errors, "w36_b_py_quads_bf01", lambda: build_bugfix_row(
        task_id="w36_b_py_quads_bf01",
        split="train",
        track=TRACK_B_NAME,
        language="python",
        oss_repo=repo2,
        oss_files=["quads.py"],
        clean_workspace_files=quads_ws(r"""import sys
import quads

tree = quads.QuadTree((0, 0), 20, 20, capacity=2)
for p in [(-8, 8), (-6, 6), (6, 6), (8, -8), (-8, -8), (1, 1)]:
    tree.insert(p)
bb = quads.BoundingBox(min_x=-9, min_y=5, max_x=-5, max_y=9)
got = sorted((p.x, p.y) for p in tree.within_bb(bb))
if got != [(-8, 8), (-6, 6)]:
    print(f"FAIL within_bb got {got}", file=sys.stderr)
    sys.exit(1)
print("WAVE36_PASS")
"""),
        bug_file="quads.py",
        bug_old="        return not (\n            other_bb.min_x > self.max_x\n            or other_bb.max_x < self.min_x\n            or other_bb.max_y < self.min_y\n            or other_bb.min_y > self.max_y\n        )",
        bug_new="        return not (\n            other_bb.min_x > self.max_x\n            or other_bb.max_x < self.min_x\n            or other_bb.max_y < self.min_y\n            or other_bb.min_y < self.max_y\n        )",
        run_config={"entry": "driver.py"},
        subtopic="py_quads_bb_intersects_bugfix",
    ))

    # B-py-09 (bugfix): Broken Euclidean distance in euclidean_distance() in quads.py
    _safe_add(train, errors, "w36_b_py_quads_bf02", lambda: build_bugfix_row(
        task_id="w36_b_py_quads_bf02",
        split="train",
        track=TRACK_B_NAME,
        language="python",
        oss_repo=repo2,
        oss_files=["quads.py"],
        clean_workspace_files=quads_ws(r"""import sys
import quads

tree = quads.QuadTree((0, 0), 20, 20, capacity=2)
tree.insert((0, 0), data="origin")
tree.insert((0, 3), data="near_y")
tree.insert((4, 0), data="mid_x")
tree.insert((7, 7), data="far")
nn = [p.data for p in tree.nearest_neighbors((0, 0), count=3)]
if nn != ["origin", "near_y", "mid_x"]:
    print(f"FAIL nearest_neighbors got {nn}", file=sys.stderr)
    sys.exit(1)
print("WAVE36_PASS")
"""),
        bug_file="quads.py",
        bug_old="    return math.sqrt(euclidean_compare(ref_point, check_point))",
        bug_new="    return -math.sqrt(euclidean_compare(ref_point, check_point))",
        run_config={"entry": "driver.py"},
        subtopic="py_quads_distance_bugfix",
    ))

    # --- Eval Repo: transitland/mapzen-geohash (MIT) ---
    repo_ev = "transitland/mapzen-geohash"
    mz_py = read_repo_file("python", repo_ev, "mzgeohash/geohash.py")

    def mz_ws(driver_py: str) -> dict[str, str]:
        return {"geohash.py": mz_py, "driver.py": driver_py}

    # B-py-eval-01 (exec): Geohash encode/decode roundtrip + 8-directional neighbor traversal
    _safe_add(eval_, errors, "w36_b_py_mzgh_ev01", lambda: build_exec_row(
        task_id="w36_b_py_mzgh_ev01",
        split="eval",
        track=TRACK_B_NAME,
        language="python",
        oss_repo=repo_ev,
        oss_files=["mzgeohash/geohash.py"],
        workspace_files=mz_ws(r"""import json
import geohash

gh = geohash.encode((-122.4194, 37.7749), length=7)
lon, lat = geohash.decode(gh)
nbrs = geohash.neighbors(gh)
# North then South must return original cell
ns_rt = geohash.adjacent(nbrs["n"], "s") == gh
ew_rt = geohash.adjacent(nbrs["e"], "w") == gh
print(json.dumps({
    "geohash": gh,
    "north": nbrs["n"],
    "east": nbrs["e"],
    "sw": nbrs["sw"],
    "decode_close": abs(lon - (-122.4194)) < 1e-3 and abs(lat - 37.7749) < 1e-3,
    "adj_rt_ok": ns_rt and ew_rt,
}))
"""),
        run_config={"entry": "driver.py"},
        schema_description='JSON object with strings `geohash`, `north`, `east`, `sw` and booleans `decode_close`, `adj_rt_ok`.',
        subtopic="py_geohash_encode_neighbors",
    ))

    # B-py-eval-02 (bugfix): Broken recursive border-carry in adjacent() in geohash.py
    _safe_add(eval_, errors, "w36_b_py_mzgh_ev02", lambda: build_bugfix_row(
        task_id="w36_b_py_mzgh_ev02",
        split="eval",
        track=TRACK_B_NAME,
        language="python",
        oss_repo=repo_ev,
        oss_files=["mzgeohash/geohash.py"],
        clean_workspace_files=mz_ws(r"""import sys
import geohash

# 'u4pruydqqvj' -> 'ezs42' border cell 'ezs4r' crosses parent north border
for cell in ["ezs4r", "9q8yy", "u4pru", "dr5regw"]:
    n = geohash.adjacent(cell, "n")
    back = geohash.adjacent(n, "s")
    if back != cell:
        print(f"FAIL N/S roundtrip on {cell}: n={n} back={back}", file=sys.stderr)
        sys.exit(1)
if geohash.adjacent("ezs4z", "n") != "ezs5p":
    print(f"FAIL border carry ezs4z north got {geohash.adjacent('ezs4z', 'n')}", file=sys.stderr)
    sys.exit(1)
print("WAVE36_PASS")
"""),
        bug_file="geohash.py",
        bug_old="  if (last in border[direction][t]) and (parent):\n    parent = adjacent(parent, direction)",
        bug_new="  if (last in border[direction][1 - t]) and (parent):\n    parent = adjacent(parent, direction)",
        run_config={"entry": "driver.py"},
        subtopic="py_geohash_border_carry_bugfix",
    ))


# ===========================================================================
# OCAML (9 train + 2 eval):
#   Train 1: UnixJunkie/okdt (BSD-3-Clause) — Functorial KD-tree range search
#   Train 2: javimanotas/computational-geometry (MIT) — Convex Hull + Sweep-line
#   Eval:    monadius/ocaml_simple_interval (MIT) — IEEE-754 interval bounding
# ===========================================================================

def _build_ocaml_track_b(
    train: list[dict[str, Any]],
    eval_: list[dict[str, Any]],
    errors: list[dict[str, str]],
) -> None:
    # --- Train Repo 1: narcisseuuh/geometricon (MIT) ---
    repo1 = "narcisseuuh/geometricon"
    geo_ast = read_repo_file("ocaml", repo1, "src/frontend/lib/ast.ml")
    geo_dom = read_repo_file("ocaml", repo1, "src/analyzer/lib/domain.ml")
    geo_ef = read_repo_file("ocaml", repo1, "src/analyzer/lib/extended_float.ml")
    geo_iv = read_repo_file("ocaml", repo1, "src/analyzer/lib/interval_domain.ml")
    geo_oss = [
        "src/frontend/lib/ast.ml",
        "src/analyzer/lib/domain.ml",
        "src/analyzer/lib/extended_float.ml",
        "src/analyzer/lib/interval_domain.ml",
    ]
    geo_cfg = {
        "ocaml_mode": "ocamlc",
        "compile_sources": [
            "ast.ml",
            "frontend.ml",
            "domain.ml",
            "extended_float.ml",
            "interval_domain.ml",
            "driver.ml",
        ],
        "entry": "driver.ml",
    }

    def geo_ws(driver_ml: str) -> dict[str, str]:
        return {
            "ast.ml": geo_ast,
            "frontend.ml": "module Ast = Ast\n",
            "domain.ml": geo_dom,
            "extended_float.ml": geo_ef,
            "interval_domain.ml": geo_iv,
            "driver.ml": driver_ml,
        }

    # B-ml-01 (exec): 2D bounding-box translation, join (union hull), and meet (intersection)
    _safe_add(train, errors, "w36_b_ml_geo_01", lambda: build_exec_row(
        task_id="w36_b_ml_geo_01",
        split="train",
        track=TRACK_B_NAME,
        language="ocaml",
        oss_repo=repo1,
        oss_files=geo_oss,
        workspace_files=geo_ws(r"""open Ast
open Interval_domain

let to_str box =
  Format.asprintf "%a" Interval.print box

let () =
  let b1 = Interval.init (Init (AbstractSet ("0", "4"), AbstractSet ("0", "4"))) in
  let b2 = Interval.translate ~u:2.0 ~v:2.0 b1 in
  let j = Interval.join b1 b2 in
  let m = Interval.meet b1 b2 in
  let disjoint = Interval.meet b1 (Interval.translate ~u:10.0 ~v:0.0 b1) in
  Printf.printf "{\"joined\":\"%s\",\"met\":\"%s\",\"disjoint_bottom\":%b,\"m_sub_b1\":%b}\n"
    (to_str j) (to_str m) (Interval.is_bottom disjoint) (Interval.subset m b1)
"""),
        run_config=geo_cfg,
        schema_description='JSON object with strings `joined`, `met` and booleans `disjoint_bottom`, `m_sub_b1`.',
        subtopic="ocaml_2d_aabb_translate_join_meet",
    ))

    # B-ml-02 (exec): 2D bounding-box rotation around pivot & extended-float widening
    _safe_add(train, errors, "w36_b_ml_geo_02", lambda: build_exec_row(
        task_id="w36_b_ml_geo_02",
        split="train",
        track=TRACK_B_NAME,
        language="ocaml",
        oss_repo=repo1,
        oss_files=geo_oss,
        workspace_files=geo_ws(r"""open Ast
open Interval_domain

let () =
  let b1 = Interval.init (Init (AbstractSet ("1", "3"), AbstractSet ("0", "2"))) in
  let b2 = Interval.init (Init (AbstractSet ("0", "5"), AbstractSet ("0", "2"))) in
  let w = Interval.widen b1 b2 in
  let pi = 4.0 *. atan 1.0 in
  let (rx, ry) = rotate_point 0.0 0.0 (pi /. 2.0) (Extended_float.F 1.0, Extended_float.F 0.0) in
  let rot_ok = match rx, ry with
    | Extended_float.F x, Extended_float.F y -> abs_float x < 1e-6 && abs_float (y -. 1.0) < 1e-6
    | _ -> false
  in
  let w_str = Format.asprintf "%a" Interval.print w in
  Printf.printf "{\"widened\":\"%s\",\"rot90_ok\":%b,\"b2_sub_w\":%b}\n"
    w_str rot_ok (Interval.subset b2 w)
"""),
        run_config=geo_cfg,
        schema_description='JSON object with `widened` (string), `rot90_ok` (bool), `b2_sub_w` (bool).',
        subtopic="ocaml_2d_aabb_rotate_and_widen",
    ))

    # B-ml-03 (exec): Subset containment lattice across nested and disjoint 2D boxes
    _safe_add(train, errors, "w36_b_ml_geo_03", lambda: build_exec_row(
        task_id="w36_b_ml_geo_03",
        split="train",
        track=TRACK_B_NAME,
        language="ocaml",
        oss_repo=repo1,
        oss_files=geo_oss,
        workspace_files=geo_ws(r"""open Ast
open Interval_domain

let () =
  let big = Interval.init (Init (AbstractSet ("-5", "5"), AbstractSet ("-5", "5"))) in
  let small = Interval.init (Init (AbstractSet ("-1", "2"), AbstractSet ("0", "3"))) in
  let shifted = Interval.translate ~u:4.0 ~v:0.0 small in
  let bot = Interval.bottom () in
  Printf.printf "{\"small_in_big\":%b,\"big_in_small\":%b,\"shifted_in_big\":%b,\"bot_in_small\":%b,\"bot_is_bot\":%b}\n"
    (Interval.subset small big)
    (Interval.subset big small)
    (Interval.subset shifted big)
    (Interval.subset bot small)
    (Interval.is_bottom bot)
"""),
        run_config=geo_cfg,
        schema_description='JSON object with boolean keys `small_in_big`, `big_in_small`, `shifted_in_big`, `bot_in_small`, `bot_is_bot`.',
        subtopic="ocaml_2d_aabb_subset_lattice",
    ))

    # B-ml-04 (bugfix): Broken 2D rotation matrix sign in rotate_point in interval_domain.ml
    _safe_add(train, errors, "w36_b_ml_geo_bf01", lambda: build_bugfix_row(
        task_id="w36_b_ml_geo_bf01",
        split="train",
        track=TRACK_B_NAME,
        language="ocaml",
        oss_repo=repo1,
        oss_files=geo_oss,
        clean_workspace_files=geo_ws(r"""open Interval_domain

let () =
  let pi = 4.0 *. atan 1.0 in
  let (rx, ry) = rotate_point 0.0 0.0 (pi /. 2.0) (Extended_float.F 3.0, Extended_float.F 4.0) in
  match rx, ry with
  | Extended_float.F x, Extended_float.F y ->
    if abs_float (x -. (-4.0)) > 1e-6 || abs_float (y -. 3.0) > 1e-6 then (
      Printf.eprintf "FAIL rot90(3,4) got (%.4f, %.4f) expected (-4, 3)\n" x y;
      exit 1
    );
    print_endline "WAVE36_PASS"
  | _ -> exit 1
"""),
        bug_file="interval_domain.ml",
        bug_old="    let x'' = x' *. cos_t -. y' *. sin_t in",
        bug_new="    let x'' = x' *. cos_t +. y' *. sin_t in",
        run_config=geo_cfg,
        subtopic="ocaml_2d_rotation_sign_bugfix",
    ))

    # B-ml-05 (bugfix): Broken interval intersection overlap condition in interval_domain.ml
    _safe_add(train, errors, "w36_b_ml_geo_bf02", lambda: build_bugfix_row(
        task_id="w36_b_ml_geo_bf02",
        split="train",
        track=TRACK_B_NAME,
        language="ocaml",
        oss_repo=repo1,
        oss_files=geo_oss,
        clean_workspace_files=geo_ws(r"""open Ast
open Interval_domain

let () =
  let a = Interval.init (Init (AbstractSet ("0", "5"), AbstractSet ("0", "5"))) in
  let b = Interval.init (Init (AbstractSet ("3", "8"), AbstractSet ("2", "6"))) in
  let c = Interval.init (Init (AbstractSet ("10", "12"), AbstractSet ("10", "12"))) in
  let mab = Interval.meet a b in
  let mac = Interval.meet a c in
  if Interval.is_bottom mab then (
    Printf.eprintf "FAIL overlapping boxes gave BOTTOM\n";
    exit 1
  );
  if not (Interval.is_bottom mac) then (
    Printf.eprintf "FAIL disjoint boxes did not give BOTTOM\n";
    exit 1
  );
  print_endline "WAVE36_PASS"
"""),
        bug_file="interval_domain.ml",
        bug_old="    if max x1 y1 <= min x2 y2 then\n      ConcreteSet (max x1 y1, min x2 y2)",
        bug_new="    if max x1 y1 >= min x2 y2 then\n      ConcreteSet (max x1 y1, min x2 y2)",
        run_config=geo_cfg,
        subtopic="ocaml_2d_aabb_meet_bugfix",
    ))

    # --- Train Repo 2: javimanotas/computational-geometry (MIT) ---
    repo2 = "javimanotas/computational-geometry"
    ch_ml = read_repo_file("ocaml", repo2, "lib/algorithms/convex_hull.ml")
    si_ml = read_repo_file("ocaml", repo2, "lib/algorithms/segments_intersections.ml")
    cg_oss = ["lib/algorithms/convex_hull.ml", "lib/algorithms/segments_intersections.ml"]
    cg_cfg = {
        "ocaml_mode": "ocamlc",
        "compile_sources": ["convex_hull.ml", "segments_intersections.ml", "driver.ml"],
        "entry": "driver.ml",
    }

    def cg_ws(driver_ml: str) -> dict[str, str]:
        return {
            "convex_hull.ml": ch_ml,
            "segments_intersections.ml": si_ml,
            "driver.ml": driver_ml,
        }

    # B-ml-06 (exec): Monotone-chain 2D Convex Hull on polygon with interior & collinear points
    _safe_add(train, errors, "w36_b_ml_cg_01", lambda: build_exec_row(
        task_id="w36_b_ml_cg_01",
        split="train",
        track=TRACK_B_NAME,
        language="ocaml",
        oss_repo=repo2,
        oss_files=cg_oss,
        workspace_files=cg_ws(r"""let poly_area pts =
  let n = Array.length pts in
  let acc = ref 0.0 in
  for i = 0 to n - 1 do
    let (x1, y1) = pts.(i) in
    let (x2, y2) = pts.((i + 1) mod n) in
    acc := !acc +. (x1 *. y2 -. x2 *. y1)
  done;
  abs_float !acc *. 0.5

let () =
  let pts = [|
    (0., 0.); (4., 0.); (8., 0.); (8., 6.); (4., 6.); (0., 6.);
    (2., 3.); (5., 2.); (6., 4.); (3., 5.)
  |] in
  let hull = Convex_hull.compute pts in
  Printf.printf "{\"hull_len\":%d,\"area\":%.2f}\n" (Array.length hull) (poly_area hull)
"""),
        run_config=cg_cfg,
        schema_description='JSON object with `hull_len` (int) and `area` (float).',
        subtopic="ocaml_convex_hull_collinear",
    ))

    # B-ml-07 (exec): Sweep-line segment intersections with crossing, parallel, and touching segments
    _safe_add(train, errors, "w36_b_ml_cg_02", lambda: build_exec_row(
        task_id="w36_b_ml_cg_02",
        split="train",
        track=TRACK_B_NAME,
        language="ocaml",
        oss_repo=repo2,
        oss_files=cg_oss,
        workspace_files=cg_ws(r"""let () =
  let segs = [|
    (0., 0., 6., 6.);
    (0., 6., 6., 0.);
    (1., 3., 5., 3.);
    (0., 1., 6., 7.);  (* parallel to seg 0 *)
    (10., 10., 12., 12.); (* isolated *)
  |] in
  let pts = Segments_intersections.compute segs in
  let sum_x = Array.fold_left (fun a (x, _) -> a +. x) 0.0 pts in
  let sum_y = Array.fold_left (fun a (_, y) -> a +. y) 0.0 pts in
  Printf.printf "{\"num_intersections\":%d,\"sum_x\":%.2f,\"sum_y\":%.2f}\n"
    (Array.length pts) sum_x sum_y
"""),
        run_config=cg_cfg,
        schema_description='JSON object with `num_intersections` (int), `sum_x` (float), `sum_y` (float).',
        subtopic="ocaml_sweepline_intersections",
    ))

    # B-ml-08 (bugfix): Broken right-turn cross-product sign in convex_hull.ml
    _safe_add(train, errors, "w36_b_ml_cg_bf01", lambda: build_bugfix_row(
        task_id="w36_b_ml_cg_bf01",
        split="train",
        track=TRACK_B_NAME,
        language="ocaml",
        oss_repo=repo2,
        oss_files=cg_oss,
        clean_workspace_files=cg_ws(r"""let () =
  let pts = [| (0.,0.); (6.,0.); (8.,4.); (4.,8.); (-1.,5.); (3.,3.); (4.,2.); (2.,4.) |] in
  let hull = Convex_hull.compute pts in
  let has_interior = Array.exists (fun (x, y) -> x = 3. && y = 3.) hull in
  if Array.length hull <> 5 || has_interior then (
    Printf.eprintf "FAIL hull expected 5 outer vertices got %d (interior=%b)\n" (Array.length hull) has_interior;
    exit 1
  );
  print_endline "WAVE36_PASS"
"""),
        bug_file="convex_hull.ml",
        bug_old="    (qx -. px) *. (ry -. qy) -. (qy -. py) *. (rx -. qx) < 0. in",
        bug_new="    (qx -. px) *. (ry -. qy) +. (qy -. py) *. (rx -. qx) < 0. in",
        run_config=cg_cfg,
        subtopic="ocaml_convex_hull_turn_bugfix",
    ))

    # B-ml-09 (bugfix): Broken parameter range [0,1] check in segments_intersections.ml
    _safe_add(train, errors, "w36_b_ml_cg_bf02", lambda: build_bugfix_row(
        task_id="w36_b_ml_cg_bf02",
        split="train",
        track=TRACK_B_NAME,
        language="ocaml",
        oss_repo=repo2,
        oss_files=cg_oss,
        clean_workspace_files=cg_ws(r"""let () =
  let segs = [|
    (0., 0., 4., 4.);
    (0., 4., 4., 0.);
    (5., 0., 9., 2.);  (* line extensions would cross, segments do not *)
  |] in
  let pts = Segments_intersections.compute segs in
  if Array.length pts <> 1 then (
    Printf.eprintf "FAIL expected 1 intersection got %d\n" (Array.length pts);
    exit 1
  );
  print_endline "WAVE36_PASS"
"""),
        bug_file="segments_intersections.ml",
        bug_old="      if alpha < 0. || alpha > 1. || beta < 0. || beta > 1. then",
        bug_new="      if alpha < 0. || beta < 0. then",
        run_config=cg_cfg,
        subtopic="ocaml_sweepline_param_bounds_bugfix",
    ))

    # --- Eval Repo: monadius/ocaml_simple_interval (MIT) ---
    repo_ev = "monadius/ocaml_simple_interval"
    iv_mli = read_repo_file("ocaml", repo_ev, "interval1.mli")
    iv_ml = read_repo_file("ocaml", repo_ev, "interval1.ml")
    iv_oss = ["interval1.mli", "interval1.ml"]
    iv_cfg = {
        "ocaml_mode": "ocamlc",
        "compile_sources": ["interval1.mli", "interval1.ml", "driver.ml"],
        "entry": "driver.ml",
    }

    def iv_ws(driver_ml: str) -> dict[str, str]:
        return {"interval1.mli": iv_mli, "interval1.ml": iv_ml, "driver.ml": driver_ml}

    # B-ml-eval-01 (exec): Rigorous IEEE-754 interval bounding arithmetic for 2D orientation determinant
    _safe_add(eval_, errors, "w36_b_ml_interval_ev01", lambda: build_exec_row(
        task_id="w36_b_ml_interval_ev01",
        split="eval",
        track=TRACK_B_NAME,
        language="ocaml",
        oss_repo=repo_ev,
        oss_files=iv_oss,
        workspace_files=iv_ws(r"""open Interval1

let () =
  let a = make_interval 1.0 2.0 in
  let b = make_interval (-3.0) 4.0 in
  let prod = mul_ii a b in
  let sq = sqr_i b in
  let r_sqrt = sqrt_i (make_interval 2.0 2.0) in
  let contains_sqrt2 = r_sqrt.low <= sqrt 2.0 && sqrt 2.0 <= r_sqrt.high in
  let strictly_encloses = r_sqrt.low < r_sqrt.high in
  Printf.printf "{\"prod_low_le_m6\":%b,\"prod_high_ge_8\":%b,\"sq_low_zero\":%b,\"sq_high_ge_16\":%b,\"contains_sqrt2\":%b,\"strict_enclosure\":%b}\n"
    (prod.low <= -6.0) (prod.high >= 8.0) (sq.low = 0.0) (sq.high >= 16.0) contains_sqrt2 strictly_encloses
"""),
        run_config=iv_cfg,
        schema_description='JSON object with boolean keys `prod_low_le_m6`, `prod_high_ge_8`, `sq_low_zero`, `sq_high_ge_16`, `contains_sqrt2`, `strict_enclosure`.',
        subtopic="ocaml_interval_rigorous_enclosure",
    ))

    # B-ml-eval-02 (bugfix): Broken fsqrt_low downward rounding in interval1.ml
    _safe_add(eval_, errors, "w36_b_ml_interval_ev02", lambda: build_bugfix_row(
        task_id="w36_b_ml_interval_ev02",
        split="eval",
        track=TRACK_B_NAME,
        language="ocaml",
        oss_repo=repo_ev,
        oss_files=iv_oss,
        clean_workspace_files=iv_ws(r"""open Interval1

let () =
  let r = sqrt_i (make_interval 2.0 2.0) in
  let exact = sqrt 2.0 in
  if not (r.low <= exact && exact <= r.high && r.low < r.high) then (
    Printf.eprintf "FAIL sqrt_i(2) enclosure violated: [%.17g, %.17g]\n" r.low r.high;
    exit 1
  );
  print_endline "WAVE36_PASS"
"""),
        bug_file="interval1.ml",
        bug_old="let fsqrt_low x =\n  if x = 0. then 0.\n  else\n    let r = sqrt x in\n    if r = infinity then max_float\n    else fpred r",
        bug_new="let fsqrt_low x =\n  if x = 0. then 0.\n  else\n    let r = sqrt x in\n    if r = infinity then max_float\n    else fsucc r",
        run_config=iv_cfg,
        subtopic="ocaml_interval_sqrt_round_bugfix",
    ))


def build_track_b_rows() -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, str]]]:
    train: list[dict[str, Any]] = []
    eval_: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    for fn in (
        _build_rust_track_b,
        _build_cpp_track_b,
        _build_go_track_b,
        _build_ts_track_b,
        _build_python_track_b,
        _build_ocaml_track_b,
    ):
        fn(train, eval_, errors)
    return train, eval_, errors
