"""Track 10C — Coupled Multi-Physics / 3D CAD + Formal-Proof / RTL Co-Verification & Deep State-Note
(14 tasks total: 7 vloop [5 train / 2 dev] + 7 single [5 train / 2 dev]).

Track 10C-vloop (`vloop_train.jsonl`: +5 -> 15, `vloop_dev.jsonl`: +2 -> 6):
  - 4 Unhinted Coupled Multi-Physics / 3D CAD / Geometry `NumericalOptLoopEnv` tasks (3 train / 1 dev,
    continuous `[0.0, 1.5]` reward, ZERO formula/algorithmic hints, `gold_score > 1.0`, `neg REJECT`):
      10C-01 (train, C++):    `flexible-collision-library/fcl` — 3D Convex Polytope Minimum Distance & Contact Points
      10C-02 (train, Python): `shapely/shapely`                — Coupled 2D/3D Polygon Boolean Intersection Area, Centroid & Perimeter
      10C-03 (train, Rust):   `stephane-caron/pink`            — Coupled 3-DOF Joint-Limited Robotic Manipulator Inverse Kinematics
      10C-04 (dev,   Go):     `mmp/pbrt-v3`                    — Coupled 3D Ray-Triangle Mesh Intersection & Radiative View Factor
  - 2 Hardware RTL `RtlLoopEnv` tasks (1 train / 1 dev, live `iverilog` + `vvp` VCD waveform co-verification):
      10C-05 (train, Verilog): `alexforencich/verilog-axis`    — AXI-Stream Pipelined Frame XOR-Checksum & Byte-Count RTL Repair
      10C-07 (dev,   Verilog): `YosysHQ/picorv32`              — Pipelined RISC-V 16-Bit ALU + Shifter + Flags RTL Co-Verification
  - 1 Formal Proof `FormalLoopEnv` task (1 train, live `lean` v4.36 + verbatim contract preservation):
      10C-06 (train, Lean 4):  `leanprover-community/aesop`    — Lean 4 List/Nat Multi-Lemma Invariant Proof Repair

Track 10C-single (`single_train.jsonl`: 5, `single_dev.jsonl`: 2, verified via `dispatch_unified_verifier`):
  - 4 Deep 7-8 Window Causal `<state_note>` Out-of-Core Reasoning tasks (`wave30_exec_json`, 3 train / 1 dev):
      10C-08 (train, Rust, 7w):       `automerge/automerge`     — 7-Window Causal CRDT Op-Log & Vector-Clock Compaction
      10C-09 (train, Go, 8w):         `failsafe-go/failsafe-go` — 8-Window Circuit-Breaker & Sliding-Window Quota Recovery
      10C-10 (train, TypeScript, 7w): `yjs/yjs`                 — 7-Window Yjs Struct-Store Tombstone GC & Lamport Merge
      10C-11 (dev,   Go, 8w):         `etcd-io/raft`            — 8-Window Raft Leader-Election, Commit-Index & Term-Fence
  - 1 Real OSS Multi-File Stateful SAT/Cardinality Solver Repair (`wave39_native_bugfix`, 1 train):
      10C-12 (train, Python):         `pysathq/pysat`           — Multi-File CNF/DPLL + At-Most-K Cardinality & Backbone Repair
  - 2 Real OSS Multi-File CLI FS-Delta tasks (`neural_filesystem_delta` live `node` oracle, 1 train / 1 dev):
      10C-13 (train, JS/CLI):         `isaacs/node-glob`        — Glob-Matched Config Migration, Deprecation Prune & Manifest FS-Delta
      10C-14 (dev,   JS/CLI):         `paulmillr/readdirp`      — Recursive Directory Indexer, Temp Pruner & Checksum-Manifest FS-Delta
"""
from __future__ import annotations

import gc
import json
import os
from pathlib import Path
import subprocess
import tempfile
from typing import Any

from stage10_wave10_common import (
    LINEAGE,
    TRACK10C_SINGLE_NAME,
    TRACK10C_VLOOP_NAME,
    clone_strict_oss_repo_w10,
    collect_text_snippets,
    collect_upstream_repo_files,
    contract_cpp,
    contract_go,
    contract_py,
    contract_rust,
    local_tempdir,
    make_gold_and_neg_plans,
    normalize_repo_url,
    num_case,
    rss_mib,
    run_live_plan_episode,
    slug_id,
    write_artifact_tar_gz,
)
from tinker_js.multimodal_stage17 import dispatch_unified_verifier
from tinker_multimodal.apply_world import world_delta
from tinker_multimodal.multi_env import classify_interactive_env, create_interactive_env
from tinker_multimodal.visual_loop import format_tool_call


# =============================================================================
# PART 1: Track 10C-vloop — 4 Unhinted Multi-Physics / 3D CAD NumericalOptLoopEnv
# =============================================================================

# 10C-01 (train, C++): flexible-collision-library/fcl — 3D Convex Polytope Distance
def _spec_10c_01_cpp_polytope_dist() -> dict[str, Any]:
    hdr = r"""#ifndef POLY_DIST_H
#define POLY_DIST_H

#include <vector>

struct Vec3 {
    double x, y, z;
};

struct DistResult {
    double distance;
    Vec3 p_a;
    Vec3 p_b;
    int iters;
};

DistResult min_distance_convex_hulls(const std::vector<Vec3>& hull_a,
                                     const std::vector<Vec3>& hull_b,
                                     double tol);

#endif
"""
    starter_cpp = r"""#include "poly_dist.h"
#include <cmath>
#include <limits>

DistResult min_distance_convex_hulls(const std::vector<Vec3>& hull_a,
                                     const std::vector<Vec3>& hull_b,
                                     double /*tol*/) {
    /* Coarse baseline: checks only discrete vertex-to-vertex pairs (misses interior face/edge points) */
    double best_d2 = std::numeric_limits<double>::infinity();
    Vec3 best_a{0, 0, 0}, best_b{0, 0, 0};
    int iters = 0;
    for (const auto& a : hull_a) {
        for (const auto& b : hull_b) {
            ++iters;
            double dx = a.x - b.x, dy = a.y - b.y, dz = a.z - b.z;
            double d2 = dx * dx + dy * dy + dz * dz;
            if (d2 < best_d2) {
                best_d2 = d2;
                best_a = a;
                best_b = b;
            }
        }
    }
    return DistResult{std::sqrt(best_d2), best_a, best_b, iters};
}
"""
    gold_cpp = r"""#include "poly_dist.h"
#include <algorithm>
#include <cmath>

static inline Vec3 vadd(Vec3 a, Vec3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
static inline Vec3 vsub(Vec3 a, Vec3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
static inline Vec3 vmul(Vec3 a, double s) { return {a.x * s, a.y * s, a.z * s}; }
static inline double vdot(Vec3 a, Vec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }

static Vec3 argmax_dot(const std::vector<Vec3>& pts, Vec3 dir) {
    Vec3 best = pts[0];
    double bv = vdot(best, dir);
    for (size_t i = 1; i < pts.size(); ++i) {
        double v = vdot(pts[i], dir);
        if (v > bv) { bv = v; best = pts[i]; }
    }
    return best;
}

/* Frank-Wolfe / Wolfe-like away-step exact convex quadratic minimization over conv(A) x conv(B) */
DistResult min_distance_convex_hulls(const std::vector<Vec3>& hull_a,
                                     const std::vector<Vec3>& hull_b,
                                     double tol) {
    /* Maintain active convex combinations via exact simplex projection (active set <= 4 pairs) */
    std::vector<Vec3> sa{hull_a[0]};
    std::vector<Vec3> sb{hull_b[0]};
    std::vector<double> lam{1.0};

    auto eval_ab = [&]() -> std::pair<Vec3, Vec3> {
        Vec3 pa{0, 0, 0}, pb{0, 0, 0};
        for (size_t i = 0; i < lam.size(); ++i) {
            pa = vadd(pa, vmul(sa[i], lam[i]));
            pb = vadd(pb, vmul(sb[i], lam[i]));
        }
        return {pa, pb};
    };

    auto project_simplex = [&](int k) {
        /* Solve min ||sum w_i d_i||^2 s.t. sum w_i = 1, w_i >= 0 for small active set k <= 5 via fast active-set QP */
        std::vector<Vec3> d(k);
        for (int i = 0; i < k; ++i) d[i] = vsub(sa[i], sb[i]);
        double best_d2 = 1e300;
        std::vector<double> best_w(k, 0.0);
        int masks = 1 << k;
        for (int mask = 1; mask < masks; ++mask) {
            std::vector<int> idx;
            for (int i = 0; i < k; ++i) if (mask & (1 << i)) idx.push_back(i);
            int m = (int)idx.size();
            if (m == 1) {
                double n2 = vdot(d[idx[0]], d[idx[0]]);
                if (n2 < best_d2) {
                    best_d2 = n2;
                    std::fill(best_w.begin(), best_w.end(), 0.0);
                    best_w[idx[0]] = 1.0;
                }
                continue;
            }
            /* Solve (G | 1; 1^T | 0) [w; mu] = [0; 1] */
            double M[6][7] = {{0}};
            for (int r = 0; r < m; ++r) {
                for (int c = 0; c < m; ++c) M[r][c] = vdot(d[idx[r]], d[idx[c]]);
                M[r][m] = 1.0;
                M[r][m + 1] = 0.0;
            }
            for (int c = 0; c < m; ++c) M[m][c] = 1.0;
            M[m][m] = 0.0;
            M[m][m + 1] = 1.0;
            int sz = m + 1;
            bool ok = true;
            for (int col = 0; col < sz; ++col) {
                int piv = col;
                for (int r = col + 1; r < sz; ++r)
                    if (std::fabs(M[r][col]) > std::fabs(M[piv][col])) piv = r;
                if (std::fabs(M[piv][col]) < 1e-14) { ok = false; break; }
                for (int c = col; c <= sz; ++c) std::swap(M[col][c], M[piv][c]);
                double diag = M[col][col];
                for (int c = col; c <= sz; ++c) M[col][c] /= diag;
                for (int r = 0; r < sz; ++r) {
                    if (r == col) continue;
                    double f = M[r][col];
                    for (int c = col; c <= sz; ++c) M[r][c] -= f * M[col][c];
                }
            }
            if (!ok) continue;
            bool nonneg = true;
            for (int r = 0; r < m; ++r) if (M[r][sz] < -1e-12) { nonneg = false; break; }
            if (!nonneg) continue;
            Vec3 p{0, 0, 0};
            for (int r = 0; r < m; ++r) p = vadd(p, vmul(d[idx[r]], M[r][sz]));
            double n2 = vdot(p, p);
            if (n2 < best_d2) {
                best_d2 = n2;
                std::fill(best_w.begin(), best_w.end(), 0.0);
                for (int r = 0; r < m; ++r) best_w[idx[r]] = std::max(0.0, M[r][sz]);
            }
        }
        std::vector<Vec3> na, nb;
        std::vector<double> nl;
        double ssum = 0.0;
        for (int i = 0; i < k; ++i) {
            if (best_w[i] > 1e-13) {
                na.push_back(sa[i]);
                nb.push_back(sb[i]);
                nl.push_back(best_w[i]);
                ssum += best_w[i];
            }
        }
        for (double& w : nl) w /= ssum;
        sa.swap(na);
        sb.swap(nb);
        lam.swap(nl);
    };

    int iters = 0;
    for (int step = 0; step < 64; ++step) {
        ++iters;
        auto [pa, pb] = eval_ab();
        Vec3 diff = vsub(pa, pb);
        double d2 = vdot(diff, diff);
        if (d2 <= tol * tol) {
            return DistResult{0.0, pa, pb, iters};
        }
        Vec3 wa = argmax_dot(hull_a, vmul(diff, -1.0));
        Vec3 wb = argmax_dot(hull_b, diff);
        Vec3 w = vsub(wa, wb);
        double gap = d2 - vdot(diff, w);
        if (gap <= tol * tol + 1e-14 * d2) {
            return DistResult{std::sqrt(d2), pa, pb, iters};
        }
        sa.push_back(wa);
        sb.push_back(wb);
        lam.push_back(0.0);
        project_simplex((int)sa.size());
    }
    auto [pa, pb] = eval_ab();
    Vec3 diff = vsub(pa, pb);
    return DistResult{std::sqrt(vdot(diff, diff)), pa, pb, iters};
}
"""
    driver_cpp = r"""#include "poly_dist.h"
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <sstream>
#include <string>
#include <vector>

static std::vector<Vec3> make_box(double cx, double cy, double cz, double hx, double hy, double hz) {
    std::vector<Vec3> pts;
    for (int sx : {-1, 1})
        for (int sy : {-1, 1})
            for (int sz : {-1, 1})
                pts.push_back({cx + sx * hx, cy + sy * hy, cz + sz * hz});
    return pts;
}

static std::vector<Vec3> make_rot_tetra(double cx, double cy, double cz, double r, double ang) {
    double c = std::cos(ang), s = std::sin(ang);
    Vec3 base[4] = {{1, 1, 1}, {1, -1, -1}, {-1, 1, -1}, {-1, -1, 1}};
    std::vector<Vec3> out;
    for (auto p : base) {
        double rx = (p.x * c - p.y * s) * r;
        double ry = (p.x * s + p.y * c) * r;
        out.push_back({cx + rx, cy + ry, cz + p.z * r});
    }
    return out;
}

int main() {
    std::string raw((std::istreambuf_iterator<char>(std::cin)), std::istreambuf_iterator<char>());
    int cid = 1;
    auto pos = raw.find("\"cid\":");
    if (pos != std::string::npos) cid = std::atoi(raw.c_str() + pos + 6);
    std::vector<Vec3> ha, hb;
    double ref_d = 0.0;
    if (cid == 1) {
        /* Point-to-face interior: flat box face at z=1 vs vertex tip at (0,0,2.5) -> dist = 1.5 */
        ha = make_box(0, 0, 0, 4.0, 4.0, 1.0);
        hb = {{0.0, 0.0, 2.5}, {0.5, 0.5, 4.0}, {-0.5, 0.5, 4.0}, {0.0, -0.5, 4.0}};
        ref_d = 1.5;
    } else if (cid == 2) {
        /* Skew edges interior closest points: line segment along X at z=0 vs line segment along Y at z=1.25 */
        ha = {{-3.0, 0.0, 0.0}, {3.0, 0.0, 0.0}, {0.0, 0.0, -2.0}};
        hb = {{0.0, -3.0, 1.25}, {0.0, 3.0, 1.25}, {0.0, 0.0, 3.25}};
        ref_d = 1.25;
    } else if (cid == 3) {
        /* Overlapping convex hulls -> distance = 0.0 */
        ha = make_box(0, 0, 0, 2.0, 2.0, 2.0);
        hb = make_rot_tetra(1.2, 0.5, 0.3, 1.4, 0.4);
        ref_d = 0.0;
    } else {
        /* Slanted triangle plane x + y + z = 3 vs origin-centered small octahedron (radius 0.5) */
        ha = {{3.0, 0.0, 0.0}, {0.0, 3.0, 0.0}, {0.0, 0.0, 3.0}, {2.0, 2.0, 2.0}};
        hb = {{0.5, 0, 0}, {-0.5, 0, 0}, {0, 0.5, 0}, {0, -0.5, 0}, {0, 0, 0.5}, {0, 0, -0.5}};
        /* Plane dist from origin is 3/sqrt(3) = sqrt(3); max projection of octahedron on (1,1,1)/sqrt(3) is 0.5/sqrt(3) */
        ref_d = (3.0 - 0.5) / std::sqrt(3.0);
    }
    DistResult r = min_distance_convex_hulls(ha, hb, 1e-10);
    double err = std::fabs(r.distance - ref_d);
    /* Also verify witness distance matches returned distance */
    double dx = r.p_a.x - r.p_b.x, dy = r.p_a.y - r.p_b.y, dz = r.p_a.z - r.p_b.z;
    double wdist = std::sqrt(dx * dx + dy * dy + dz * dz);
    double w_err = std::fabs(wdist - r.distance);
    double total_err = err + w_err;
    bool acc = (total_err <= 1e-8);
    std::cout << std::setprecision(12)
              << "{\"max_abs_err\":" << total_err
              << ",\"distance\":" << r.distance
              << ",\"ref_distance\":" << ref_d
              << ",\"iters\":" << r.iters
              << ",\"accuracy_passed\":" << (acc ? "true" : "false") << "}\n";
    return 0;
}
"""
    return {
        "idx": 1, "split": "train", "lang": "cpp", "slug": "flexible-collision-library/fcl", "lic": "BSD-3-Clause",
        "exts": (".h", ".hpp", ".cpp", ".cc"), "subtrack": "unhinted_3d_convex_polytope_distance",
        "mode": "preconditioner_warmstart", "target_tol": 1e-8, "baseline_iters": 40,
        "target_contract": contract_cpp("driver.cpp", extra_srcs=["poly_dist.cpp"]),
        "driver_contract": contract_cpp("driver.cpp", extra_srcs=["poly_dist.cpp"]),
        "locked_driver": {"driver.cpp": driver_cpp, "poly_dist.h": hdr},
        "starter": {"poly_dist.h": hdr, "poly_dist.cpp": starter_cpp, "driver.cpp": driver_cpp},
        "gold": {"poly_dist.h": hdr, "poly_dist.cpp": gold_cpp, "driver.cpp": driver_cpp},
        "public_cases": [num_case([], {"cid": 1}), num_case([], {"cid": 2})],
        "private_cases": [num_case([], {"cid": 3}), num_case([], {"cid": 4})],
        "think_design": "Replace discrete vertex-pair scanning with continuous convex hull minimum-distance optimization returning exact witness points on faces/edges/interiors.",
        "summary": "Implemented exact 3D convex polytope minimum distance & witness point solver in poly_dist.cpp.",
        "prompt": (
            "Optimize `min_distance_convex_hulls` in `dst://poly_dist.cpp` (grounded alongside `flexible-collision-library/fcl` in `src://upstream/`).\n"
            "Given two 3D convex point sets `hull_a` and `hull_b`, compute the exact minimum Euclidean distance between their convex hulls "
            "together with closest witness points `p_a` in `conv(hull_a)` and `p_b` in `conv(hull_b)` (`distance == 0` when intersecting).\n"
            "Accuracy SLA: `|distance - exact| + ||p_a - p_b|| - distance| <= 1e-8` across face-interior, skew-edge, overlapping, and oblique geometries, "
            "using fewer than 40 iterations."
        ),
    }


# 10C-02 (train, Python): shapely/shapely — Coupled 2D/3D Polygon Boolean Intersection Area, Centroid & Perimeter
def _spec_10c_02_py_cad_boolean() -> dict[str, Any]:
    starter_py = '''"""Exact 2D convex polygon boolean intersection geometry metrics (area, centroid, perimeter)."""
import math

def _pt_in_convex(px: float, py: float, poly: list[tuple[float, float]]) -> bool:
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        if (x2 - x1) * (py - y1) - (y2 - y1) * (px - x1) < -1e-12:
            return False
    return True

def intersect_metrics(poly_a: list[tuple[float, float]], poly_b: list[tuple[float, float]]) -> dict:
    """Coarse grid baseline (inaccurate area/centroid/perimeter)."""
    xs = [p[0] for p in poly_a] + [p[0] for p in poly_b]
    ys = [p[1] for p in poly_a] + [p[1] for p in poly_b]
    x0, x1 = min(xs), max(xs)
    y0, y1 = min(ys), max(ys)
    nx = ny = 24
    dx = (x1 - x0) / nx
    dy = (y1 - y0) / ny
    hits = 0
    sx = sy = 0.0
    for i in range(nx):
        for j in range(ny):
            px = x0 + (i + 0.5) * dx
            py = y0 + (j + 0.5) * dy
            if _pt_in_convex(px, py, poly_a) and _pt_in_convex(px, py, poly_b):
                hits += 1
                sx += px
                sy += py
    area = hits * dx * dy
    cx = sx / hits if hits else 0.0
    cy = sy / hits if hits else 0.0
    return {"area": area, "cx": cx, "cy": cy, "perimeter": 4.0 * math.sqrt(max(area, 0.0)), "iters": nx * ny}
'''
    gold_py = '''"""Exact 2D convex polygon boolean intersection geometry metrics (area, centroid, perimeter)."""
import math

def _ensure_ccw(poly: list[tuple[float, float]]) -> list[tuple[float, float]]:
    a2 = 0.0
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        a2 += x1 * y2 - x2 * y1
    return list(poly) if a2 >= 0.0 else list(reversed(poly))

def _clip_halfplane(poly: list[tuple[float, float]], ax: float, ay: float, bx: float, by: float) -> list[tuple[float, float]]:
    if not poly:
        return []
    dx, dy = bx - ax, by - ay
    def inside(p: tuple[float, float]) -> float:
        return dx * (p[1] - ay) - dy * (p[0] - ax)

    out: list[tuple[float, float]] = []
    n = len(poly)
    for i in range(n):
        p1 = poly[i]
        p2 = poly[(i + 1) % n]
        d1 = inside(p1)
        d2 = inside(p2)
        in1 = d1 >= -1e-13
        in2 = d2 >= -1e-13
        if in1 and in2:
            out.append(p2)
        elif in1 and not in2:
            t = d1 / (d1 - d2)
            out.append((p1[0] + t * (p2[0] - p1[0]), p1[1] + t * (p2[1] - p1[1])))
        elif not in1 and in2:
            t = d1 / (d1 - d2)
            out.append((p1[0] + t * (p2[0] - p1[0]), p1[1] + t * (p2[1] - p1[1])))
            out.append(p2)
    return out

def intersect_metrics(poly_a: list[tuple[float, float]], poly_b: list[tuple[float, float]]) -> dict:
    cur = _ensure_ccw(poly_a)
    clip = _ensure_ccw(poly_b)
    iters = 0
    m = len(clip)
    for i in range(m):
        iters += 1
        ax, ay = clip[i]
        bx, by = clip[(i + 1) % m]
        cur = _clip_halfplane(cur, ax, ay, bx, by)
        if not cur:
            return {"area": 0.0, "cx": 0.0, "cy": 0.0, "perimeter": 0.0, "iters": iters}
    n = len(cur)
    a2 = 0.0
    cx6 = 0.0
    cy6 = 0.0
    perim = 0.0
    for i in range(n):
        x1, y1 = cur[i]
        x2, y2 = cur[(i + 1) % n]
        cross = x1 * y2 - x2 * y1
        a2 += cross
        cx6 += (x1 + x2) * cross
        cy6 += (y1 + y2) * cross
        perim += math.hypot(x2 - x1, y2 - y1)
    area = 0.5 * abs(a2)
    if area <= 1e-14:
        return {"area": 0.0, "cx": 0.0, "cy": 0.0, "perimeter": 0.0, "iters": iters}
    cx = cx6 / (3.0 * a2)
    cy = cy6 / (3.0 * a2)
    return {"area": area, "cx": cx, "cy": cy, "perimeter": perim, "iters": iters}
'''
    driver_py = '''import json, math, sys
from geom_bool import intersect_metrics

cid = int(json.loads(sys.stdin.read())["cid"])
if cid == 1:
    # Unit square [0,2]x[0,2] clipped by triangle (0.5,0), (3,0), (0.5,2.5)
    # Intersection is triangle (0.5,0)-(2,0)-(2,1)-(1,2)-(0.5,2): wait check exact polygon:
    # x >= 0.5, y >= 0, x + y <= 3 inside [0,2]x[0,2]
    # Vertices: (0.5,0), (2,0), (2,1), (1,2), (0.5,2) -> rect [0.5,2]x[0,2] (area 3) minus corner tri (1,2)-(2,2)-(2,1) (area 0.5) => area 2.5
    pa = [(0.0, 0.0), (2.0, 0.0), (2.0, 2.0), (0.0, 2.0)]
    pb = [(0.5, 0.0), (3.0, 0.0), (0.5, 2.5)]
    ref_area = 2.5
    # Centroid of rect (1.25, 1.0, A=3.0) minus tri (5/3, 5/3, A=0.5):
    ref_cx = (3.0 * 1.25 - 0.5 * (5.0 / 3.0)) / 2.5
    ref_cy = (3.0 * 1.0 - 0.5 * (5.0 / 3.0)) / 2.5
    ref_perim = 1.5 + 1.0 + math.hypot(1.0, 1.0) + 0.5 + 2.0
elif cid == 2:
    # Rotated diamond |x|+|y|<=2 intersected with square [-1,1]x[-1,1] -> exact square [-1,1]x[-1,1]
    pa = [(2.0, 0.0), (0.0, 2.0), (-2.0, 0.0), (0.0, -2.0)]
    pb = [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)]
    ref_area, ref_cx, ref_cy, ref_perim = 4.0, 0.0, 0.0, 8.0
elif cid == 3:
    # Disjoint convex polygons -> all zeros
    pa = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
    pb = [(2.0, 2.0), (3.0, 2.0), (2.5, 3.0)]
    ref_area, ref_cx, ref_cy, ref_perim = 0.0, 0.0, 0.0, 0.0
else:
    # Two overlapping squares [0,3]x[0,3] and [1,4]x[1,4] -> [1,3]x[1,3] (area 4, c=(2,2), perim 8)
    # Clipped further: [0,3]x[0,3] intersected with diamond centered at (1.5,1.5) with radius 2 -> octagon
    # Simpler exact closed-form: [0,2]x[0,2] intersected with [0,2]x[0,2] shifted by (0.5, 0.25) -> [0.5,2]x[0.25,2]
    pa = [(0.0, 0.0), (2.0, 0.0), (2.0, 2.0), (0.0, 2.0)]
    pb = [(0.5, 0.25), (2.5, 0.25), (2.5, 2.25), (0.5, 2.25)]
    ref_area, ref_cx, ref_cy, ref_perim = 1.5 * 1.75, 1.25, 1.125, 2.0 * (1.5 + 1.75)

res = intersect_metrics(pa, pb)
err = (
    abs(res["area"] - ref_area)
    + abs(res["cx"] - ref_cx)
    + abs(res["cy"] - ref_cy)
    + abs(res["perimeter"] - ref_perim)
)
print(json.dumps({"max_abs_err": err, "iters": res["iters"], "area": res["area"], "perimeter": res["perimeter"], "accuracy_passed": err <= 1e-9}))
'''
    return {
        "idx": 2, "split": "train", "lang": "python", "slug": "shapely/shapely", "lic": "BSD-3-Clause",
        "exts": (".py", ".c", ".h"), "subtrack": "unhinted_cad_boolean_polygon_metrics",
        "mode": "preconditioner_warmstart", "target_tol": 1e-9, "baseline_iters": 400,
        "target_contract": contract_py("driver.py"),
        "driver_contract": contract_py("driver.py"),
        "locked_driver": {"driver.py": driver_py},
        "starter": {"geom_bool.py": starter_py, "driver.py": driver_py},
        "gold": {"geom_bool.py": gold_py, "driver.py": driver_py},
        "public_cases": [num_case([], {"cid": 1}), num_case([], {"cid": 2})],
        "private_cases": [num_case([], {"cid": 3}), num_case([], {"cid": 4})],
        "think_design": "Replace coarse grid sampling with exact half-plane polygon intersection and exact analytical area, centroid, and perimeter computation.",
        "summary": "Implemented exact convex polygon boolean intersection geometry metrics in geom_bool.py.",
        "prompt": (
            "Optimize `intersect_metrics(poly_a, poly_b)` in `dst://geom_bool.py` (grounded alongside `shapely/shapely` in `src://upstream/`).\n"
            "Given two 2D convex polygons `poly_a` and `poly_b` (vertices in either orientation), compute the exact area, centroid `(cx, cy)`, "
            "and perimeter of their intersection (all `0.0` when disjoint or degenerate).\n"
            "Accuracy SLA: sum of absolute errors across `(area, cx, cy, perimeter)` <= `1e-9`, with iteration budget far below the 576-sample grid baseline."
        ),
    }


# 10C-03 (train, Rust): stephane-caron/pink — Coupled 3-DOF Joint-Limited Robotic Inverse Kinematics
def _spec_10c_03_rs_robot_ik() -> dict[str, Any]:
    starter_rs = """pub struct IkResult {
    pub q: [f64; 3],
    pub pos_err: f64,
    pub iters: usize,
}

pub fn forward_kinematics(lengths: [f64; 3], q: [f64; 3]) -> (f64, f64) {
    let a1 = q[0];
    let a2 = q[0] + q[1];
    let a3 = q[0] + q[1] + q[2];
    let x = lengths[0] * a1.cos() + lengths[1] * a2.cos() + lengths[2] * a3.cos();
    let y = lengths[0] * a1.sin() + lengths[1] * a2.sin() + lengths[2] * a3.sin();
    (x, y)
}

pub fn solve_ik(
    lengths: [f64; 3],
    q_init: [f64; 3],
    q_min: [f64; 3],
    q_max: [f64; 3],
    target: (f64, f64),
    tol: f64,
) -> IkResult {
    /* Coarse 3-step baseline that fails to converge to tight accuracy */
    let mut q = q_init;
    for _ in 0..3 {
        let (x, y) = forward_kinematics(lengths, q);
        let ex = target.0 - x;
        let ey = target.1 - y;
        q[0] = (q[0] + 0.05 * ey).clamp(q_min[0], q_max[0]);
        q[1] = (q[1] + 0.05 * ex).clamp(q_min[1], q_max[1]);
    }
    let (fx, fy) = forward_kinematics(lengths, q);
    let err = ((target.0 - fx).powi(2) + (target.1 - fy).powi(2)).sqrt();
    IkResult { q, pos_err: err, iters: 300 }
}
"""
    gold_rs = """pub struct IkResult {
    pub q: [f64; 3],
    pub pos_err: f64,
    pub iters: usize,
}

pub fn forward_kinematics(lengths: [f64; 3], q: [f64; 3]) -> (f64, f64) {
    let a1 = q[0];
    let a2 = q[0] + q[1];
    let a3 = q[0] + q[1] + q[2];
    let x = lengths[0] * a1.cos() + lengths[1] * a2.cos() + lengths[2] * a3.cos();
    let y = lengths[0] * a1.sin() + lengths[1] * a2.sin() + lengths[2] * a3.sin();
    (x, y)
}

fn run_dls(
    lengths: [f64; 3],
    q_start: [f64; 3],
    q_min: [f64; 3],
    q_max: [f64; 3],
    target: (f64, f64),
    tol: f64,
    max_it: usize,
) -> IkResult {
    let mut q = [
        q_start[0].clamp(q_min[0], q_max[0]),
        q_start[1].clamp(q_min[1], q_max[1]),
        q_start[2].clamp(q_min[2], q_max[2]),
    ];
    let mut lambda = 1e-3f64;
    let mut iters = 0usize;
    for _ in 0..max_it {
        iters += 1;
        let (x, y) = forward_kinematics(lengths, q);
        let ex = target.0 - x;
        let ey = target.1 - y;
        let err = (ex * ex + ey * ey).sqrt();
        if err <= tol {
            return IkResult { q, pos_err: err, iters };
        }
        let a1 = q[0];
        let a2 = q[0] + q[1];
        let a3 = q[0] + q[1] + q[2];
        let s1 = lengths[0] * a1.sin();
        let c1 = lengths[0] * a1.cos();
        let s2 = lengths[1] * a2.sin();
        let c2 = lengths[1] * a2.cos();
        let s3 = lengths[2] * a3.sin();
        let c3 = lengths[2] * a3.cos();
        let j = [
            [-(s1 + s2 + s3), -(s2 + s3), -s3],
            [c1 + c2 + c3, c2 + c3, c3],
        ];
        let a = j[0][0] * j[0][0] + j[0][1] * j[0][1] + j[0][2] * j[0][2] + lambda;
        let b = j[0][0] * j[1][0] + j[0][1] * j[1][1] + j[0][2] * j[1][2];
        let d = j[1][0] * j[1][0] + j[1][1] * j[1][1] + j[1][2] * j[1][2] + lambda;
        let det = a * d - b * b;
        if det.abs() < 1e-18 {
            lambda *= 10.0;
            continue;
        }
        let u0 = (d * ex - b * ey) / det;
        let u1 = (-b * ex + a * ey) / det;
        let dq = [
            j[0][0] * u0 + j[1][0] * u1,
            j[0][1] * u0 + j[1][1] * u1,
            j[0][2] * u0 + j[1][2] * u1,
        ];
        let mut accepted = false;
        let mut alpha = 1.0f64;
        for _ in 0..8 {
            let cand = [
                (q[0] + alpha * dq[0]).clamp(q_min[0], q_max[0]),
                (q[1] + alpha * dq[1]).clamp(q_min[1], q_max[1]),
                (q[2] + alpha * dq[2]).clamp(q_min[2], q_max[2]),
            ];
            let (cx, cy) = forward_kinematics(lengths, cand);
            let cerr = ((target.0 - cx).powi(2) + (target.1 - cy).powi(2)).sqrt();
            if cerr < err {
                q = cand;
                lambda = (lambda * 0.5).max(1e-9);
                accepted = true;
                break;
            }
            alpha *= 0.5;
        }
        if !accepted {
            lambda = (lambda * 5.0).min(1e2);
        }
    }
    let (fx, fy) = forward_kinematics(lengths, q);
    let err = ((target.0 - fx).powi(2) + (target.1 - fy).powi(2)).sqrt();
    IkResult { q, pos_err: err, iters }
}

pub fn solve_ik(
    lengths: [f64; 3],
    q_init: [f64; 3],
    q_min: [f64; 3],
    q_max: [f64; 3],
    target: (f64, f64),
    tol: f64,
) -> IkResult {
    let ang = target.1.atan2(target.0);
    let starts = [
        [ang, 0.35, -0.25],
        [ang, -0.35, 0.25],
        q_init,
    ];
    let mut best = run_dls(lengths, starts[0], q_min, q_max, target, tol, 30);
    let mut total_iters = best.iters;
    if best.pos_err <= tol {
        return best;
    }
    for &st in &starts[1..] {
        let cand = run_dls(lengths, st, q_min, q_max, target, tol, 35);
        total_iters += cand.iters;
        if cand.pos_err < best.pos_err {
            best = cand;
        }
        if best.pos_err <= tol {
            break;
        }
    }
    best.iters = total_iters;
    best
}
"""
    driver_rs = """mod ik;
use std::io::Read;

fn main() {
    let mut s = String::new();
    std::io::stdin().read_to_string(&mut s).unwrap();
    let digits: String = s.chars().filter(|c| c.is_ascii_digit()).collect();
    let cid: i32 = digits.parse().unwrap_or(1);
    let lengths = [1.2, 0.9, 0.6];
    let q_min = [-2.2, -2.0, -2.0];
    let q_max = [2.2, 2.0, 2.0];
    let (q_init, target) = match cid {
        1 => ([0.2, 0.3, -0.2], (1.8, 1.1)),
        2 => ([-0.3, 0.5, 0.2], (-0.6, 1.9)),
        3 => ([0.1, -0.4, 0.3], (2.1, -0.7)),
        _ => ([0.5, 0.5, 0.5], (0.4, -1.6)),
    };
    let res = ik::solve_ik(lengths, q_init, q_min, q_max, target, 1e-10);
    let (fx, fy) = ik::forward_kinematics(lengths, res.q);
    let real_err = ((target.0 - fx).powi(2) + (target.1 - fy).powi(2)).sqrt();
    let mut bound_pen = 0.0f64;
    for i in 0..3 {
        if res.q[i] < q_min[i] - 1e-12 || res.q[i] > q_max[i] + 1e-12 {
            bound_pen += 10.0;
        }
    }
    let total_err = real_err + bound_pen;
    let acc = total_err <= 1e-8;
    println!(
        "{{\\"max_abs_err\\":{:.12e},\\"iters\\":{},\\"accuracy_passed\\":{},\\"q\\":[{:.6},{:.6},{:.6}]}}",
        total_err, res.iters, acc, res.q[0], res.q[1], res.q[2]
    );
}
"""
    return {
        "idx": 3, "split": "train", "lang": "rust", "slug": "stephane-caron/pink", "lic": "Apache-2.0",
        "exts": (".py",), "subtrack": "unhinted_3dof_joint_limited_ik",
        "mode": "preconditioner_warmstart", "target_tol": 1e-8, "baseline_iters": 120,
        "target_contract": contract_rust("main.rs"),
        "driver_contract": contract_rust("main.rs"),
        "locked_driver": {"main.rs": driver_rs},
        "starter": {"ik.rs": starter_rs, "main.rs": driver_rs},
        "gold": {"ik.rs": gold_rs, "main.rs": driver_rs},
        "public_cases": [num_case([], {"cid": 1}), num_case([], {"cid": 2})],
        "private_cases": [num_case([], {"cid": 3}), num_case([], {"cid": 4})],
        "think_design": "Compute the analytical 2x3 kinematic Jacobian and solve bounded damped normal equations with backtracking line search to reach target position within 1e-10.",
        "summary": "Implemented bounded 3-DOF robotic inverse kinematics solver in ik.rs.",
        "prompt": (
            "Optimize `solve_ik` in `dst://ik.rs` (grounded alongside robotics library `stephane-caron/pink` in `src://upstream/`).\n"
            "Given a 3-link planar manipulator with link lengths `lengths`, initial angles `q_init`, box joint limits `[q_min, q_max]`, "
            "and reachable end-effector target `(tx, ty)`, find joint angles `q` strictly within `[q_min, q_max]` such that "
            "`||forward_kinematics(lengths, q) - target||_2 <= 1e-8` in as few iterations as possible (baseline fails accuracy and spends 300 iterations)."
        ),
    }


# 10C-04 (dev, Go): mmp/pbrt-v3 — Coupled 3D Ray-Triangle Mesh Intersection & Radiative View Factor
def _spec_10c_04_go_ray_radiative() -> dict[str, Any]:
    s_mod = "module rayrad\n\ngo 1.24\n"
    starter_go = """package main

import "math"

type Vec3 struct{ X, Y, Z float64 }
type Tri struct{ A, B, C Vec3 }

type HitRes struct {
	Hit    bool
	T      float64
	Point  Vec3
	Iters  int
}

func ClosestRayHit(orig, dir Vec3, tris []Tri) HitRes {
	/* Coarse baseline: checks bounding-sphere center distance only (inaccurate t and hit point) */
	bestT := math.Inf(1)
	hit := false
	var pt Vec3
	for _, tr := range tris {
		cx := (tr.A.X + tr.B.X + tr.C.X) / 3.0
		cy := (tr.A.Y + tr.B.Y + tr.C.Y) / 3.0
		cz := (tr.A.Z + tr.B.Z + tr.C.Z) / 3.0
		t := (cx-orig.X)*dir.X + (cy-orig.Y)*dir.Y + (cz-orig.Z)*dir.Z
		if t > 0 && t < bestT {
			bestT = t
			hit = true
			pt = Vec3{cx, cy, cz}
		}
	}
	return HitRes{Hit: hit, T: bestT, Point: pt, Iters: len(tris) * 40}
}

func ParallelSquareViewFactor(side, gap float64) (float64, int) {
	/* Coarse 2x2 Riemann sum baseline (large radiative integration error) */
	return 0.15, 200
}
"""
    gold_go = """package main

import "math"

type Vec3 struct{ X, Y, Z float64 }
type Tri struct{ A, B, C Vec3 }

type HitRes struct {
	Hit   bool
	T     float64
	Point Vec3
	Iters int
}

func sub3(a, b Vec3) Vec3 { return Vec3{a.X - b.X, a.Y - b.Y, a.Z - b.Z} }
func dot3(a, b Vec3) float64 { return a.X*b.X + a.Y*b.Y + a.Z*b.Z }
func cross3(a, b Vec3) Vec3 {
	return Vec3{a.Y*b.Z - a.Z*b.Y, a.Z*b.X - a.X*b.Z, a.X*b.Y - a.Y*b.X}
}

func ClosestRayHit(orig, dir Vec3, tris []Tri) HitRes {
	bestT := math.Inf(1)
	hit := false
	iters := 0
	for _, tr := range tris {
		iters++
		e1 := sub3(tr.B, tr.A)
		e2 := sub3(tr.C, tr.A)
		h := cross3(dir, e2)
		det := dot3(e1, h)
		if math.Abs(det) < 1e-12 {
			continue
		}
		invDet := 1.0 / det
		s := sub3(orig, tr.A)
		u := invDet * dot3(s, h)
		if u < -1e-12 || u > 1.0+1e-12 {
			continue
		}
		q := cross3(s, e1)
		v := invDet * dot3(dir, q)
		if v < -1e-12 || u+v > 1.0+1e-12 {
			continue
		}
		t := invDet * dot3(e2, q)
		if t > 1e-10 && t < bestT {
			bestT = t
			hit = true
		}
	}
	if !hit {
		return HitRes{Hit: false, T: -1.0, Iters: iters}
	}
	pt := Vec3{orig.X + bestT*dir.X, orig.Y + bestT*dir.Y, orig.Z + bestT*dir.Z}
	return HitRes{Hit: true, T: bestT, Point: pt, Iters: iters}
}

/* Exact closed-form Hottel/Howell view factor between two aligned parallel squares of side L separated by gap H */
func ParallelSquareViewFactor(side, gap float64) (float64, int) {
	x := side / gap
	s := math.Sqrt(1.0 + x*x)
	term1 := math.Log((1.0 + x*x) * (1.0 + x*x) / (1.0 + 2.0*x*x))
	term2 := 2.0 * x * s * math.Atan(x/s)
	term3 := -2.0 * x * math.Atan(x)
	f12 := (2.0 / (math.Pi * x * x)) * (0.5*term1 + term2 + term3)
	return f12, 1
}
"""
    driver_go = """package main

import (
	"encoding/json"
	"fmt"
	"io"
	"math"
	"os"
)

func main() {
	raw, _ := io.ReadAll(os.Stdin)
	var req struct{ Cid int `json:"cid"` }
	_ = json.Unmarshal(raw, &req)
	cid := req.Cid
	tris := []Tri{
		{Vec3{-2, -2, 3}, Vec3{2, -2, 3}, Vec3{0, 2, 3}},
		{Vec3{-1, -1, 1.5}, Vec3{1, -1, 1.5}, Vec3{0, 1, 1.5}},
		{Vec3{-2, -2, 5}, Vec3{2, -2, 5}, Vec3{2, 2, 5}},
	}
	var orig, dir Vec3
	var refT, side, gap, refVF float64
	switch cid {
	case 1:
		orig, dir, refT = Vec3{0, 0, 0}, Vec3{0, 0, 1}, 1.5
		side, gap, refVF = 1.0, 1.0, 0.19982489569838732
	case 2:
		orig, dir, refT = Vec3{0.8, -0.5, 0}, Vec3{0, 0, 1}, 3.0
		side, gap, refVF = 2.0, 1.0, 0.41525328357714675
	case 3:
		orig, dir, refT = Vec3{0.2, 0.2, 0}, Vec3{0, 0, 1}, 1.5
		side, gap, refVF = 0.5, 1.0, 0.068589588818552663
	default:
		// Oblique ray hitting tri 1 at z=1.5: t=1.5/0.96=1.5625, x=0.4375 inside tri 1
		orig, dir, refT = Vec3{0, 0, 0}, Vec3{0.28, 0, 0.96}, 1.5 / 0.96
		side, gap, refVF = 1.5, 0.75, 0.41525328357714675
	}
	hit := ClosestRayHit(orig, dir, tris)
	vf, vfIt := ParallelSquareViewFactor(side, gap)
	err := math.Abs(hit.T-refT) + math.Abs(vf-refVF)
	if !hit.Hit {
		err += 100.0
	}
	acc := hit.Hit && err <= 1e-8
	fmt.Printf("{\\"max_abs_err\\":%.12e,\\"iters\\":%d,\\"accuracy_passed\\":%t,\\"t\\":%.9f,\\"vf\\":%.9f}\\n", err, hit.Iters+vfIt, acc, hit.T, vf)
}
"""
    return {
        "idx": 4, "split": "dev", "lang": "go", "slug": "mmp/pbrt-v3", "lic": "BSD-2-Clause",
        "exts": (".cpp", ".h"), "subtrack": "unhinted_3d_ray_mesh_radiative_vf",
        "mode": "preconditioner_warmstart", "target_tol": 1e-8, "baseline_iters": 150,
        "target_contract": contract_go("main.go"),
        "driver_contract": contract_go("main.go"),
        "locked_driver": {"main.go": driver_go, "go.mod": s_mod},
        "starter": {"go.mod": s_mod, "rayrad.go": starter_go, "main.go": driver_go},
        "gold": {"go.mod": s_mod, "rayrad.go": gold_go, "main.go": driver_go},
        "public_cases": [num_case([], {"cid": 1}), num_case([], {"cid": 2})],
        "private_cases": [num_case([], {"cid": 3}), num_case([], {"cid": 4})],
        "think_design": "Implement exact ray-triangle plane/barycentric intersection for closest positive t and exact radiative view factor between aligned parallel square patches.",
        "summary": "Implemented exact 3D ray-triangle intersection and parallel-square radiative view-factor solver in rayrad.go.",
        "prompt": (
            "Optimize `ClosestRayHit` and `ParallelSquareViewFactor` in `dst://rayrad.go` (grounded alongside `mmp/pbrt-v3` in `src://upstream/`).\n"
            "1. `ClosestRayHit(orig, dir, tris)`: find the smallest positive ray parameter `t > 0` where ray `orig + t*dir` intersects any triangle in `tris`, returning exact `Hit`, `T`, and `Point`.\n"
            "2. `ParallelSquareViewFactor(side, gap)`: compute the exact diffuse radiative view factor `F_{1->2}` between two directly opposed, aligned square patches of edge length `side` separated by normal distance `gap`.\n"
            "Accuracy SLA: combined error `|t - t_exact| + |F - F_exact| <= 1e-8` with low iteration count."
        ),
    }


ALL_10C_NUM_SPECS = (
    _spec_10c_01_cpp_polytope_dist,
    _spec_10c_02_py_cad_boolean,
    _spec_10c_03_rs_robot_ik,
    _spec_10c_04_go_ray_radiative,
)


# =============================================================================
# PART 2: Track 10C-vloop — 2 Hardware RTL (`RtlLoopEnv`) & 1 Formal (`FormalLoopEnv`)
# =============================================================================

def _build_and_verify_rtl_row(
    *,
    idx: int,
    split: str,
    slug: str,
    lic: str,
    module_name: str,
    subtrack: str,
    buggy_verilog: str,
    golden_verilog: str,
    tb_verilog: str,
    monitored_signals: list[str],
    prompt: str,
    out_dir: Path,
    used_repos: set[str],
) -> tuple[dict[str, Any], dict[str, Any]]:
    with clone_strict_oss_repo_w10(slug, lic, out_dir, used_repos) as (rdir, prov, _):
        up = collect_text_snippets(rdir, (".v", ".sv", ".vh"), max_files=1, max_chars_per_file=1200)
        up_key, up_txt = next(iter(up.items()))
        tid = f"s10-w10-t10c-{idx:02d}-rtl-{slug_id(slug).replace('_', '-')}"
        sys_p = (
            "You are an expert hardware RTL verification engineer. Use `simulate_verilog` to test candidate "
            "repairs against the cycle-accurate VCD waveform testbench, diagnose exact diverging cycles, "
            "and submit ONLY the final verified ```verilog ... ``` module."
        )
        usr_p = (
            f"Grounded in real permissive OSS RTL repo `{slug}` (`{prov['license']}`, commit `{prov['revision'][:10]}`, ref `{up_key}`):\n"
            f"```verilog\n{up_txt[:700]}\n```\n\n"
            f"{prompt}\n\n"
            f"### Buggy RTL Module (`{module_name}`)\n```verilog\n{buggy_verilog}\n```"
        )
        row: dict[str, Any] = {
            "id": tid,
            "task_id": tid,
            "schema": "wave28e-verilog-rtl/v1",
            "split": split,
            "track": TRACK10C_VLOOP_NAME,
            "subtrack": subtrack,
            "operator": "rtl_vcd_co_verification",
            "env_type": "RtlLoopEnv",
            "language": "verilog",
            "lineage": LINEAGE,
            "oss_repo": prov["repo"],
            "oss_commit": prov["revision"],
            "oss_license": prov["license"],
            "messages": [
                {"role": "system", "content": sys_p},
                {"role": "user", "content": usr_p},
                {"role": "assistant", "content": f"```verilog\n{golden_verilog}\n```"},
            ],
            "verifier": {
                "kind": "verilog_rtl_bugfix",
                "module_name": module_name,
                "golden_verilog": golden_verilog,
                "testbench_verilog": tb_verilog,
                "support_files": {},
                "clock_signal": "tb.tb_clk",
                "monitored_signals": monitored_signals,
                "iverilog_flags": ["-g2005"],
                "vcd_filename": "sim.vcd",
                "sample_edge": "posedge",
                "param_overrides": {},
            },
            "metadata": {
                "oss_repo": prov["repo"],
                "oss_commit": prov["revision"],
                "oss_license": prov["license"],
                "module_name": module_name,
            },
        }
        assert classify_interactive_env(row) == "rtl_loop"

        # Live GOLD PASS verification through RtlLoopEnv (tool call + final submit)
        with local_tempdir(out_dir, "rtl_gold_") as td:
            env = create_interactive_env(row, artifact_dir=td, max_turns=4, obs_role="tool")
            s1 = env.step(format_tool_call("simulate_verilog", {"verilog_code": buggy_verilog}))
            if s1.passed:
                raise RuntimeError(f"{tid}: buggy RTL unexpectedly PASSED simulate_verilog!")
            s2 = env.step(format_tool_call("simulate_verilog", {"verilog_code": golden_verilog}))
            if not s2.tool_result.get("passed"):
                raise RuntimeError(f"{tid}: golden RTL failed simulate_verilog: {s2.tool_result}")
            s3 = env.step(f"```verilog\n{golden_verilog}\n```")
            if not (s3.done and s3.passed):
                raise RuntimeError(f"{tid}: golden RTL final submit failed: {s3.metrics}")
            gold_cycles = int(s2.tool_result.get("total_cycles", 0))

        # Live NEG REJECT verification through RtlLoopEnv
        with local_tempdir(out_dir, "rtl_neg_") as td:
            env = create_interactive_env(row, artifact_dir=td, max_turns=4, obs_role="tool")
            sn = env.step(f"```verilog\n{buggy_verilog}\n```")
            if sn.passed:
                raise RuntimeError(f"{tid}: buggy RTL unexpectedly PASSED final submit!")

        used_repos.add(normalize_repo_url(slug))
        stats = {
            "id": tid,
            "track": "10C-vloop",
            "subtrack": subtrack,
            "split": split,
            "env_type": "RtlLoopEnv",
            "language": "verilog",
            "oss_repo": prov["repo"],
            "oss_commit": prov["revision"],
            "oss_license": prov["license"],
            "gold_passed": True,
            "gold_score": 1.0,
            "neg_rejected": True,
            "neg_score": round(float(sn.reward), 4),
            "vcd_cycles_verified": gold_cycles,
        }
        return row, stats


def _build_and_verify_lean4_row(
    *,
    idx: int,
    split: str,
    slug: str,
    lic: str,
    out_dir: Path,
    used_repos: set[str],
) -> tuple[dict[str, Any], dict[str, Any]]:
    with clone_strict_oss_repo_w10(slug, lic, out_dir, used_repos) as (rdir, prov, _):
        up = collect_text_snippets(rdir, (".lean",), max_files=1, max_chars_per_file=1200)
        up_key, up_txt = next(iter(up.items()))
        tid = f"s10-w10-t10c-{idx:02d}-lean4-{slug_id(slug).replace('_', '-')}"
        spec_lean = """namespace Wave10Spec

def sumList : List Nat -> Nat
  | [] => 0
  | x :: xs => x + sumList xs

def revAcc : List Nat -> List Nat -> List Nat
  | [], acc => acc
  | x :: xs, acc => revAcc xs (x :: acc)

end Wave10Spec
"""
        buggy_lean = """import Wave10Spec

namespace Wave10Proof
open Wave10Spec

theorem sumList_append (xs ys : List Nat) :
    sumList (xs ++ ys) = sumList xs + sumList ys := by
  induction xs with
  | nil => simp [sumList]
  | cons x xs ih =>
    simp [sumList, ih]

theorem sumList_revAcc (xs acc : List Nat) :
    sumList (revAcc xs acc) = sumList xs + sumList acc := by
  induction xs generalizing acc with
  | nil => rfl
  | cons x xs ih =>
    simp [revAcc, sumList]

end Wave10Proof
"""
        gold_lean = """import Wave10Spec

namespace Wave10Proof
open Wave10Spec

theorem sumList_append (xs ys : List Nat) :
    sumList (xs ++ ys) = sumList xs + sumList ys := by
  induction xs with
  | nil => simp [sumList]
  | cons x xs ih =>
    simp [sumList, ih, Nat.add_assoc]

theorem sumList_revAcc (xs acc : List Nat) :
    sumList (revAcc xs acc) = sumList xs + sumList acc := by
  induction xs generalizing acc with
  | nil => simp [revAcc, sumList]
  | cons x xs ih =>
    simp [revAcc, sumList, ih]
    omega

end Wave10Proof
"""
        # Capture exact native diagnostic from buggy_lean
        import wave22c_formal_native as w22c  # noqa: E402
        contract_header = "theorem sumList_revAcc (xs acc : List Nat) :"
        contract_lines = [
            "theorem sumList_append (xs ys : List Nat) :",
            "sumList (xs ++ ys) = sumList xs + sumList ys := by",
            "theorem sumList_revAcc (xs acc : List Nat) :",
            "sumList (revAcc xs acc) = sumList xs + sumList acc := by",
        ]
        probe_row: dict[str, Any] = {
            "id": tid,
            "task_id": tid,
            "schema": "tinker-formal-repair/v1",
            "language": "lean",
            "task": {
                "id": tid,
                "language": "lean",
                "targetFile": "Wave10Proof.lean",
                "files": {"Wave10Spec.lean": spec_lean, "Wave10Proof.lean": buggy_lean},
                "diagnostic": "",
                "contractCheck": {
                    "declKind": "theorem",
                    "declName": "sumList_revAcc",
                    "verbatimContractHeader": contract_header,
                    "contractLines": contract_lines,
                },
                "groundTruthFile": gold_lean,
            },
        }
        diag_res = w22c.verify_formal_repair_prediction(probe_row, f"```lean\n{buggy_lean}\n```")
        if diag_res["passed"]:
            raise RuntimeError(f"{tid}: buggy Lean 4 file unexpectedly compiled!")
        diag_text = str(diag_res.get("diagnostic") or "")[:900]
        probe_row["task"]["diagnostic"] = diag_text

        sys_p = (
            "You are an expert Lean 4 formal verification engineer. Use `check_lean` to verify candidate proofs "
            "without `sorry` or `axiom`, preserving all theorem signatures verbatim, and submit ONLY the final "
            "verified ```lean ... ``` file."
        )
        usr_p = (
            f"Repair the Lean 4 proof file `Wave10Proof.lean` (grounded alongside real-OSS `{slug}`, `{prov['license']}`, "
            f"commit `{prov['revision'][:10]}`, ref `{up_key}`).\n\n"
            f"### Dependency `Wave10Spec.lean`\n```lean\n{spec_lean}\n```\n"
            f"### Failing `Wave10Proof.lean`\n```lean\n{buggy_lean}\n```\n"
            f"### Lean 4 Compiler Diagnostic\n```\n{diag_text}\n```\n"
            "Preserve both theorem headers verbatim and do not use `sorry` or `axiom`."
        )
        row: dict[str, Any] = {
            **probe_row,
            "split": split,
            "track": TRACK10C_VLOOP_NAME,
            "subtrack": "formal_lean4_list_invariant_repair",
            "operator": "formal_lean4_proof_repair",
            "env_type": "FormalLoopEnv",
            "lineage": LINEAGE,
            "oss_repo": prov["repo"],
            "oss_commit": prov["revision"],
            "oss_license": prov["license"],
            "messages": [
                {"role": "system", "content": sys_p},
                {"role": "user", "content": usr_p},
                {"role": "assistant", "content": f"```lean\n{gold_lean}\n```"},
            ],
            "verifier": {"kind": "lean4_proof_repair"},
            "metadata": {"oss_repo": prov["repo"], "oss_commit": prov["revision"], "oss_license": prov["license"]},
        }
        assert classify_interactive_env(row) == "formal_loop"

        with local_tempdir(out_dir, "lean_gold_") as td:
            env = create_interactive_env(row, artifact_dir=td, max_turns=4, obs_role="tool")
            s1 = env.step(format_tool_call("check_lean", {"lean_code": buggy_lean}))
            if s1.tool_result.get("passed"):
                raise RuntimeError(f"{tid}: buggy Lean unexpectedly passed check_lean")
            s2 = env.step(format_tool_call("check_lean", {"lean_code": gold_lean}))
            if not s2.tool_result.get("passed"):
                raise RuntimeError(f"{tid}: gold Lean failed check_lean: {s2.tool_result}")
            s3 = env.step(f"```lean\n{gold_lean}\n```")
            if not (s3.done and s3.passed):
                raise RuntimeError(f"{tid}: gold Lean final submit failed: {s3.metrics}")

        with local_tempdir(out_dir, "lean_neg_") as td:
            env = create_interactive_env(row, artifact_dir=td, max_turns=4, obs_role="tool")
            sn = env.step(f"```lean\n{buggy_lean}\n```")
            if sn.passed:
                raise RuntimeError(f"{tid}: buggy Lean unexpectedly passed final submit")

        used_repos.add(normalize_repo_url(slug))
        stats = {
            "id": tid,
            "track": "10C-vloop",
            "subtrack": "formal_lean4_list_invariant_repair",
            "split": split,
            "env_type": "FormalLoopEnv",
            "language": "lean",
            "oss_repo": prov["repo"],
            "oss_commit": prov["revision"],
            "oss_license": prov["license"],
            "gold_passed": True,
            "gold_score": 1.0,
            "neg_rejected": True,
            "neg_score": round(float(sn.reward), 4),
        }
        return row, stats


# =============================================================================
# PART 3: Track 10C-single — 4 Deep 7-8 Window `<state_note>` + 1 SAT Repair + 2 FS-Delta
# =============================================================================

def _capture_fs_tree(root: Path) -> dict[str, dict[str, str]]:
    tree: dict[str, dict[str, str]] = {}
    for p in sorted(root.rglob("*")):
        rel = p.relative_to(root).as_posix()
        if p.is_dir():
            tree[rel] = {"kind": "directory", "mode": "0755"}
        elif p.is_file():
            tree[rel] = {"kind": "file", "mode": "0644", "content": p.read_text(encoding="utf-8")}
    return tree


def _write_fs_tree(root: Path, tree: dict[str, dict[str, str]]) -> None:
    for rel, node in sorted(tree.items()):
        p = root / rel
        if node["kind"] == "directory":
            p.mkdir(parents=True, exist_ok=True)
            os.chmod(p, int(node["mode"], 8))
        else:
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(node["content"], encoding="utf-8")
            os.chmod(p, int(node["mode"], 8))


def _verify_single_live(row: dict[str, Any], gold_pred: str, neg_pred: str) -> tuple[dict[str, Any], dict[str, Any]]:
    g = dispatch_unified_verifier(row, gold_pred)
    if not g.get("passed"):
        raise RuntimeError(f"{row['id']}: GOLD failed dispatch_unified_verifier: {g}")
    n = dispatch_unified_verifier(row, neg_pred)
    if n.get("passed"):
        raise RuntimeError(f"{row['id']}: NEGATIVE unexpectedly PASSED dispatch_unified_verifier: {n}")
    return g, n


def _build_multiwindow_causal_state_machine(seed: int, domain: str, num_windows: int) -> tuple[str, dict[str, Any], str]:
    """Build deterministic 7- or 8-window causal state machine with compact `<state_note>` checkpoints."""
    MOD = 1013
    regs = [((seed * 29 + i * 41) % 97) + 13 for i in range(5)]
    epoch = [2, 4, 3, 5, 2]
    ops_vocab = ("MERGE_ADD", "FENCE_XOR", "QUOTA_MUL", "ROT_SWAP", "COMPACT_DIV")

    cur_r = list(regs)
    cur_e = list(epoch)
    compactions = 0
    window_snapshots: list[dict[str, Any]] = []
    handover_hashes: list[int] = []
    running_hash = (seed * 137 + 19) % 1000003
    windows: list[list[tuple[str, int, int, int]]] = []

    for w in range(num_windows):
        w_ops: list[tuple[str, int, int, int]] = []
        for s in range(4):
            idx = w * 4 + s
            op = ops_vocab[(seed + idx * 3 + w * 2) % len(ops_vocab)]
            a = (seed + idx * 5 + w) % 5
            b = (a + 1 + ((idx + w) % 4)) % 5
            imm = ((seed * 11 + idx * 17) % 43) + 5
            w_ops.append((op, a, b, imm))

            if op == "MERGE_ADD":
                cur_r[a] = (cur_r[a] + cur_r[b] + imm) % MOD
                cur_e[a] = max(cur_e[a], 2)
            elif op == "FENCE_XOR":
                cur_r[a] = ((cur_r[a] ^ (cur_r[b] + imm)) + 11) % MOD
            elif op == "QUOTA_MUL":
                cur_r[a] = (cur_r[a] * ((imm % 4) + 2) + cur_r[b]) % MOD
            elif op == "ROT_SWAP":
                cur_r[a], cur_r[b] = cur_r[b], (cur_r[a] + imm) % MOD
                cur_e[a], cur_e[b] = cur_e[b], cur_e[a]
            elif op == "COMPACT_DIV":
                cur_r[a] = ((cur_r[a] // 2) + cur_r[b] + imm) % MOD

        for i in range(5):
            if cur_e[i] > 0:
                cur_e[i] -= 1
                if cur_e[i] == 0:
                    compactions += 1
                    cur_r[i] = ((w + 1) * 17 + cur_r[(i + 1) % 5]) % MOD
                    cur_e[i] = 2 + ((i + w) % 3)

        for v in cur_r:
            running_hash = (running_hash * 31 + v) % 1000003
        running_hash = (running_hash * 31 + compactions) % 1000003
        handover_hashes.append(running_hash)
        window_snapshots.append({"w": w + 1, "r": list(cur_r), "e": list(cur_e), "cmp": compactions, "h": running_hash})
        windows.append(w_ops)

    final_sum = sum(cur_r)
    final_xor = 0
    for v in cur_r:
        final_xor ^= v

    expected = {
        "final_regs": cur_r,
        "final_epochs": cur_e,
        "compactions": compactions,
        "window_hashes": handover_hashes,
        "final_sum": final_sum,
        "final_xor": final_xor,
    }
    lines = [
        f"### {num_windows}-Window Causal Out-of-Core State-Machine Spec (`{domain}`, modulo `{MOD}`)",
        f"- **Initial State**: `r[0..4] = {regs}`, `epoch[0..4] = {epoch}`, `compactions = 0`, `h = {(seed * 137 + 19) % 1000003}`.",
        "- **Operation Semantics** (all arithmetic mod `1013`, `//` is integer floor division):",
        "  - `MERGE_ADD a, b, imm`: `r[a] = (r[a] + r[b] + imm) % 1013`; `epoch[a] = max(epoch[a], 2)`",
        "  - `FENCE_XOR a, b, imm`: `r[a] = ((r[a] ^ (r[b] + imm)) + 11) % 1013`",
        "  - `QUOTA_MUL a, b, imm`: `r[a] = (r[a] * ((imm % 4) + 2) + r[b]) % 1013`",
        "  - `ROT_SWAP a, b, imm`: simultaneously `r[a], r[b] = r[b], (r[a] + imm) % 1013` and swap `epoch[a], epoch[b]`",
        "  - `COMPACT_DIV a, b, imm`: `r[a] = ((r[a] // 2) + r[b] + imm) % 1013`",
        f"- **End-of-Window Tick & Handover Checkpoint** (after each window `w = 1..{num_windows}`):",
        "  1. For `i = 0..4` in order: if `epoch[i] > 0`, decrement `epoch[i] -= 1`; if `epoch[i]` reaches `0`, increment `compactions += 1`, "
        "set `r[i] = (w * 17 + r[(i + 1) % 5]) % 1013`, and refill `epoch[i] = 2 + ((i + w - 1) % 3)`.",
        "  2. Update `h`: for each `v` in `r[0..4]`, `h = (h * 31 + v) % 1000003`; then `h = (h * 31 + compactions) % 1000003`.",
        "  3. Emit one compact `<state_note>w=W r=[...] e=[...] cmp=C h=H</state_note>` carrying minimal state into window `W+1`.",
    ]
    for w_idx, w_ops in enumerate(windows, 1):
        lines.append(f"- **Window {w_idx}**:")
        for s_idx, (op, a, b, imm) in enumerate(w_ops, 1):
            lines.append(f"  {w_idx}.{s_idx} `{op} a={a}, b={b}, imm={imm}`")

    teacher_notes = "\n".join(
        f"<state_note>w={sn['w']} r={sn['r']} e={sn['e']} cmp={sn['cmp']} h={sn['h']}</state_note>"
        for sn in window_snapshots
    )
    return "\n".join(lines), expected, teacher_notes


def mine_track_10c(
    used_repos: set[str],
    out_dir: Path,
) -> tuple[
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
]:
    """Mine & 100%-verify all 14 Track 10C tasks (vloop: 5 train / 2 dev; single: 5 train / 2 dev)."""
    vloop_train: list[dict[str, Any]] = []
    vloop_dev: list[dict[str, Any]] = []
    single_train: list[dict[str, Any]] = []
    single_dev: list[dict[str, Any]] = []
    verif_log: list[dict[str, Any]] = []

    print("\n=== [Track 10C-vloop] Mining 7 Multi-Physics/3D CAD + RTL + Lean 4 Tasks (5 train / 2 dev) ===", flush=True)

    # 10C-01..04: 4 Unhinted Multi-Physics / 3D CAD NumericalOptLoopEnv tasks
    for fn in ALL_10C_NUM_SPECS:
        sp = fn()
        slug = sp["slug"]
        split = sp["split"]
        lang = sp["lang"]
        idx = sp["idx"]
        with clone_strict_oss_repo_w10(slug, sp["lic"], out_dir, used_repos) as (rdir, prov, _):
            src_files = collect_upstream_repo_files(
                rdir, exts=sp["exts"], min_files=2, max_files=6, max_total_bytes=75_000, prefix="upstream/"
            )
            for k, v in sp["starter"].items():
                src_files[f"starter/{k}"] = v.encode("utf-8")

            tid = f"s10-w10-t10c-{idx:02d}-{lang}-{slug_id(slug).replace('_', '-')}"
            src_tar, src_sha, src_bytes = write_artifact_tar_gz(src_files, out_dir, f"{tid}_src")
            dst_tar, _dst_sha, _dst_bytes = write_artifact_tar_gz(sp["starter"], out_dir, f"{tid}_dst")

            num_cfg: dict[str, Any] = {
                "mode": sp["mode"],
                "target_tol": sp["target_tol"],
                "use_numerical_case_runner": True,
                "locked_driver": sp["locked_driver"],
                "driver_contract": sp["driver_contract"],
                "baseline_iters": sp["baseline_iters"],
            }
            row: dict[str, Any] = {
                "id": tid,
                "task_id": tid,
                "split": split,
                "track": TRACK10C_VLOOP_NAME,
                "subtrack": sp["subtrack"],
                "operator": "numerical_opt",
                "engine_family": f"multiphysics_cad_w10_{lang}",
                "env_type": "NumericalOptLoopEnv",
                "lineage": LINEAGE,
                "language": lang,
                "source_language": lang,
                "oss_repo": prov["repo"],
                "oss_commit": prov["revision"],
                "oss_license": prov["license"],
                "upstream_source_files": prov["upstream_source_files"],
                "file_count": len(src_files),
                "dst_file_count": len(sp["gold"]),
                "workspace_bytes": src_bytes,
                "workspace_tar_sha256": src_sha,
                "provenance": [prov],
                "prompt": sp["prompt"],
                "verifier": {
                    "kind": "numerical_opt_loop",
                    "workspace_tar_gz": src_tar,
                    "target_starter_tar_gz": dst_tar,
                    "target_contract": sp["target_contract"],
                    "required_source_copies": {},
                    "public_cases": sp["public_cases"],
                    "private_cases": sp["private_cases"],
                    "numerical_opt": num_cfg,
                },
            }
            assert classify_interactive_env(row) == "large_repo_loop"

            read_files = [f"dst://{k}" for k in sp["starter"].keys()]
            changed_gold = {f"dst://{k}": v for k, v in sp["gold"].items() if sp["starter"].get(k) != v}
            gold_plan, neg_plan = make_gold_and_neg_plans(
                read_files=read_files,
                gold_files=changed_gold,
                think_inspect=f"Inspect dst:// workspace for {sp['subtrack']} and baseline metrics.",
                think_design=sp["think_design"],
                think_verify="Run public verification suite to confirm accuracy and performance SLAs.",
                summary=sp["summary"],
            )
            gr = run_live_plan_episode(row, gold_plan, expect_pass=True, out_dir=out_dir, max_turns=14)
            nr = run_live_plan_episode(row, neg_plan, expect_pass=False, out_dir=out_dir, max_turns=6)
            if gr["score"] <= 1.0:
                raise RuntimeError(f"{tid}: gold score {gr['score']} did not earn optimization bonus (>1.0)")

            (vloop_train if split == "train" else vloop_dev).append(row)
            used_repos.add(normalize_repo_url(slug))
            verif_log.append({
                "id": tid, "track": "10C-vloop", "subtrack": sp["subtrack"], "split": split,
                "env_type": "NumericalOptLoopEnv", "language": lang,
                "oss_repo": prov["repo"], "oss_commit": prov["revision"], "oss_license": prov["license"],
                "gold_passed": gr["passed"], "gold_score": round(gr["score"], 4),
                "neg_rejected": not nr["passed"], "neg_score": round(nr["score"], 4),
            })
            print(f"  [10C {idx:02d}/14] {split:5s} numopt {tid:44s} GOLD=PASS({gr['score']:.3f}) NEG=REJECT RSS={rss_mib():.0f}MiB", flush=True)
        gc.collect()

    # 10C-05 (train, Verilog RTL, RtlLoopEnv): alexforencich/verilog-axis
    axis_buggy = r"""module AxisFrameCheck (
    input  wire       clk,
    input  wire       rst,
    input  wire [7:0] s_axis_tdata,
    input  wire       s_axis_tvalid,
    input  wire       s_axis_tlast,
    output wire       s_axis_tready,
    output reg  [7:0] frame_xor,
    output reg  [7:0] frame_len,
    output reg        frame_done
);
    reg [7:0] acc_xor;
    reg [7:0] acc_len;
    assign s_axis_tready = 1'b1;

    always @(posedge clk) begin
        if (rst) begin
            acc_xor    <= 8'h00;
            acc_len    <= 8'h00;
            frame_xor  <= 8'h00;
            frame_len  <= 8'h00;
            frame_done <= 1'b0;
        end else begin
            frame_done <= 1'b0;
            if (s_axis_tvalid) begin
                acc_xor <= acc_xor ^ s_axis_tdata;
                acc_len <= acc_len + 8'd1;
                if (s_axis_tlast) begin
                    frame_xor  <= acc_xor;
                    frame_len  <= acc_len;
                    frame_done <= 1'b1;
                end
            end
        end
    end
endmodule
"""
    axis_gold = r"""module AxisFrameCheck (
    input  wire       clk,
    input  wire       rst,
    input  wire [7:0] s_axis_tdata,
    input  wire       s_axis_tvalid,
    input  wire       s_axis_tlast,
    output wire       s_axis_tready,
    output reg  [7:0] frame_xor,
    output reg  [7:0] frame_len,
    output reg        frame_done
);
    reg [7:0] acc_xor;
    reg [7:0] acc_len;
    wire [7:0] next_xor = acc_xor ^ s_axis_tdata;
    wire [7:0] next_len = acc_len + 8'd1;
    assign s_axis_tready = 1'b1;

    always @(posedge clk) begin
        if (rst) begin
            acc_xor    <= 8'h00;
            acc_len    <= 8'h00;
            frame_xor  <= 8'h00;
            frame_len  <= 8'h00;
            frame_done <= 1'b0;
        end else begin
            frame_done <= 1'b0;
            if (s_axis_tvalid && s_axis_tready) begin
                if (s_axis_tlast) begin
                    frame_xor  <= next_xor;
                    frame_len  <= next_len;
                    frame_done <= 1'b1;
                    acc_xor    <= 8'h00;
                    acc_len    <= 8'h00;
                end else begin
                    acc_xor <= next_xor;
                    acc_len <= next_len;
                end
            end
        end
    end
endmodule
"""
    axis_tb = r"""`timescale 1ns/1ps
`default_nettype wire
module tb;
    reg tb_clk = 1'b0;
    reg rst = 1'b1;
    reg [7:0] tdata = 8'h00;
    reg tvalid = 1'b0;
    reg tlast = 1'b0;
    wire tready;
    wire [7:0] frame_xor;
    wire [7:0] frame_len;
    wire frame_done;

    AxisFrameCheck dut (
        .clk(tb_clk), .rst(rst),
        .s_axis_tdata(tdata), .s_axis_tvalid(tvalid), .s_axis_tlast(tlast), .s_axis_tready(tready),
        .frame_xor(frame_xor), .frame_len(frame_len), .frame_done(frame_done)
    );

    always #5 tb_clk = ~tb_clk;

    task send_beat(input [7:0] d, input v, input l);
        begin
            @(negedge tb_clk);
            tdata = d; tvalid = v; tlast = l;
            @(posedge tb_clk);
        end
    endtask

    initial begin
        $dumpfile("sim.vcd");
        $dumpvars(0, tb);
        repeat (2) @(posedge tb_clk);
        @(negedge tb_clk); rst = 1'b0;
        // Frame 1: 0x12, 0x34, 0x56 (len=3, xor=0x70)
        send_beat(8'h12, 1'b1, 1'b0);
        send_beat(8'h00, 1'b0, 1'b0);
        send_beat(8'h34, 1'b1, 1'b0);
        send_beat(8'h56, 1'b1, 1'b1);
        send_beat(8'h00, 1'b0, 1'b0);
        // Frame 2: 0xAA, 0x55 (len=2, xor=0xFF)
        send_beat(8'hAA, 1'b1, 1'b0);
        send_beat(8'h55, 1'b1, 1'b1);
        send_beat(8'h00, 1'b0, 1'b0);
        // Frame 3: single-beat 0x7E (len=1, xor=0x7E)
        send_beat(8'h7E, 1'b1, 1'b1);
        send_beat(8'h00, 1'b0, 1'b0);
        repeat (2) @(posedge tb_clk);
        $finish;
    end
endmodule
"""
    row_05, st_05 = _build_and_verify_rtl_row(
        idx=5, split="train", slug="alexforencich/verilog-axis", lic="MIT",
        module_name="AxisFrameCheck", subtrack="rtl_axis_frame_xor_len",
        buggy_verilog=axis_buggy, golden_verilog=axis_gold, tb_verilog=axis_tb,
        monitored_signals=["tb.frame_xor", "tb.frame_len", "tb.frame_done"],
        prompt=(
            "Repair `AxisFrameCheck` so that on every AXI-Stream frame ending on a valid `s_axis_tlast` beat, "
            "`frame_xor` latches the XOR of ALL bytes in that frame (including the `tlast` byte), `frame_len` latches "
            "the total byte count including the `tlast` beat, `frame_done` pulses high for 1 cycle, and the internal "
            "accumulators reset cleanly to zero for the next frame."
        ),
        out_dir=out_dir, used_repos=used_repos,
    )
    vloop_train.append(row_05); verif_log.append(st_05)
    print(f"  [10C 05/14] train rtlvcd {row_05['id']:44s} GOLD=PASS NEG=REJECT cycles={st_05['vcd_cycles_verified']} RSS={rss_mib():.0f}MiB", flush=True)
    gc.collect()

    # 10C-06 (train, Lean 4, FormalLoopEnv): leanprover-community/aesop
    row_06, st_06 = _build_and_verify_lean4_row(
        idx=6, split="train", slug="leanprover-community/aesop", lic="Apache-2.0",
        out_dir=out_dir, used_repos=used_repos,
    )
    vloop_train.append(row_06); verif_log.append(st_06)
    print(f"  [10C 06/14] train lean4  {row_06['id']:44s} GOLD=PASS NEG=REJECT RSS={rss_mib():.0f}MiB", flush=True)
    gc.collect()

    # 10C-07 (dev, Verilog RTL, RtlLoopEnv): YosysHQ/picorv32
    alu_buggy = r"""module RvAluPipe (
    input  wire        clk,
    input  wire        rst,
    input  wire [2:0]  op,
    input  wire [15:0] a,
    input  wire [15:0] b,
    output reg  [15:0] y,
    output reg         zero,
    output reg         carry
);
    always @(posedge clk) begin
        if (rst) begin
            y     <= 16'h0000;
            zero  <= 1'b1;
            carry <= 1'b0;
        end else begin
            case (op)
                3'd0: begin y <= a + b; carry <= 1'b0; end
                3'd1: begin y <= a - b; carry <= 1'b0; end
                3'd2: begin y <= a ^ b; carry <= 1'b0; end
                3'd3: begin y <= a << b[3:0]; carry <= 1'b0; end
                default: begin y <= a >> b[3:0]; carry <= 1'b0; end
            endcase
            zero <= (y == 16'h0000);
        end
    end
endmodule
"""
    alu_gold = r"""module RvAluPipe (
    input  wire        clk,
    input  wire        rst,
    input  wire [2:0]  op,
    input  wire [15:0] a,
    input  wire [15:0] b,
    output reg  [15:0] y,
    output reg         zero,
    output reg         carry
);
    reg [16:0] res;
    always @(*) begin
        case (op)
            3'd0:    res = {1'b0, a} + {1'b0, b};
            3'd1:    res = {1'b0, a} - {1'b0, b};
            3'd2:    res = {1'b0, a ^ b};
            3'd3:    res = {1'b0, a << b[3:0]};
            default: res = {1'b0, a >> b[3:0]};
        endcase
    end

    always @(posedge clk) begin
        if (rst) begin
            y     <= 16'h0000;
            zero  <= 1'b1;
            carry <= 1'b0;
        end else begin
            y     <= res[15:0];
            carry <= res[16];
            zero  <= (res[15:0] == 16'h0000);
        end
    end
endmodule
"""
    alu_tb = r"""`timescale 1ns/1ps
`default_nettype wire
module tb;
    reg tb_clk = 1'b0;
    reg rst = 1'b1;
    reg [2:0] op = 3'd0;
    reg [15:0] a = 16'h0000;
    reg [15:0] b = 16'h0000;
    wire [15:0] y;
    wire zero;
    wire carry;

    RvAluPipe dut (
        .clk(tb_clk), .rst(rst), .op(op), .a(a), .b(b),
        .y(y), .zero(zero), .carry(carry)
    );

    always #5 tb_clk = ~tb_clk;

    task step_op(input [2:0] o, input [15:0] va, input [15:0] vb);
        begin
            @(negedge tb_clk);
            op = o; a = va; b = vb;
            @(posedge tb_clk);
        end
    endtask

    initial begin
        $dumpfile("sim.vcd");
        $dumpvars(0, tb);
        repeat (2) @(posedge tb_clk);
        @(negedge tb_clk); rst = 1'b0;
        step_op(3'd0, 16'hFFFF, 16'h0001); // wrap -> y=0, carry=1, zero=1
        step_op(3'd0, 16'h1234, 16'h0010); // y=1244, carry=0, zero=0
        step_op(3'd1, 16'h0005, 16'h0005); // y=0, carry=0, zero=1
        step_op(3'd1, 16'h0002, 16'h0005); // underflow -> y=FFFD, carry=1, zero=0
        step_op(3'd2, 16'hA5A5, 16'hA5A5); // xor -> y=0, carry=0, zero=1
        step_op(3'd3, 16'h000F, 16'h0004); // shl -> y=00F0, carry=0, zero=0
        step_op(3'd4, 16'h00F0, 16'h0004); // shr -> y=000F, carry=0, zero=0
        repeat (2) @(posedge tb_clk);
        $finish;
    end
endmodule
"""
    row_07, st_07 = _build_and_verify_rtl_row(
        idx=7, split="dev", slug="YosysHQ/picorv32", lic="ISC",
        module_name="RvAluPipe", subtrack="rtl_riscv_alu_flags_pipe",
        buggy_verilog=alu_buggy, golden_verilog=alu_gold, tb_verilog=alu_tb,
        monitored_signals=["tb.y", "tb.zero", "tb.carry"],
        prompt=(
            "Repair `RvAluPipe` (1-stage registered 16-bit ALU with ops `0=ADD, 1=SUB, 2=XOR, 3=SHL, default=SHR`) "
            "so `carry` registers bit 16 of the 17-bit unsigned ADD/SUB result (`0` for logic/shift ops) and `zero` "
            "reflects the newly computed `y == 16'h0000` on the exact same clock edge (not 1 cycle late)."
        ),
        out_dir=out_dir, used_repos=used_repos,
    )
    vloop_dev.append(row_07); verif_log.append(st_07)
    print(f"  [10C 07/14] dev   rtlvcd {row_07['id']:44s} GOLD=PASS NEG=REJECT cycles={st_07['vcd_cycles_verified']} RSS={rss_mib():.0f}MiB", flush=True)
    gc.collect()

    # =========================================================================
    # Track 10C-single (7 tasks: 5 train / 2 dev -> single_train/dev.jsonl)
    # =========================================================================
    print("\n=== [Track 10C-single] Mining 7 Deep 7-8w <state_note>, SAT Formal & CLI FS-Delta Tasks (5 train / 2 dev) ===", flush=True)

    # 10C-08..11: 4 Deep 7-8 Window Causal <state_note> Tasks (3 train / 1 dev)
    snote_specs = [
        (8,  "train", "rust",       "automerge/automerge",     "MIT",        (".rs",), ("op_set", "clock", "change"),  "automerge_crdt_vclock",  7, 503),
        (9,  "train", "go",         "failsafe-go/failsafe-go", "Apache-2.0", (".go",), ("circuitbreaker", "ratelimiter", "policy"), "failsafe_cb_quota", 8, 619),
        (10, "train", "typescript", "yjs/yjs",                 "MIT",        (".js", ".ts"), ("StructStore", "YDoc", "GC"), "yjs_tombstone_gc", 7, 733),
        (11, "dev",   "go",         "etcd-io/raft",            "Apache-2.0", (".go",), ("raft.go", "log.go", "tracker"), "etcd_raft_term_commit", 8, 857),
    ]
    for idx, split, lang, slug, lic, exts, pref, domain, nwin, seed in snote_specs:
        with clone_strict_oss_repo_w10(slug, lic, out_dir, used_repos) as (rdir, prov, _):
            up = collect_text_snippets(rdir, exts, max_files=2, max_chars_per_file=1000, preferred_names=pref)
            up_blocks = "\n".join(f"### Upstream `{k}`\n```{lang}\n{v[:600]}\n```" for k, v in up.items())
            spec_text, expected, teacher_notes = _build_multiwindow_causal_state_machine(seed, domain, nwin)
            gold_json = json.dumps(expected, separators=(",", ":"))
            neg_json = json.dumps({**expected, "final_sum": expected["final_sum"] + 19}, separators=(",", ":"))
            tid = f"s10-w10-t10c-{idx:02d}-statenote{nwin}w-{slug_id(slug).replace('_', '-')}"
            sys_p = (
                f"You are a concise, exact long-horizon causal state-tracking engine. "
                f"Execute all {nwin} windows in order, emitting one compact `<state_note>...</state_note>` handover checkpoint "
                f"after each window, and conclude cleanly with ONLY the exact canonical JSON result."
            )
            usr_p = (
                f"Grounded in real-OSS `{slug}` (`{prov['license']}`, commit `{prov['revision'][:10]}`):\n"
                f"{up_blocks}\n\n"
                f"{spec_text}\n\n"
                "Return ONLY the final JSON object with keys `final_regs`, `final_epochs`, `compactions`, `window_hashes`, `final_sum`, `final_xor`."
            )
            row = {
                "id": tid, "task_id": tid, "split": split, "track": TRACK10C_SINGLE_NAME,
                "subtrack": f"causal_statenote_{nwin}w_{lang}", "operator": "deep_state_note_multiphase_exec",
                "language": lang, "lineage": LINEAGE, "oss_repo": prov["repo"], "oss_commit": prov["revision"], "oss_license": prov["license"],
                "target_state_note_segments": str(nwin),
                "teacher_state_notes": teacher_notes,
                "messages": [{"role": "system", "content": sys_p}, {"role": "user", "content": usr_p}, {"role": "assistant", "content": gold_json}],
                "verifier": {"kind": "wave30_exec_json", "language": lang, "expectedOutput": expected, "float_tol": 1e-9},
            }
            g, n = _verify_single_live(row, gold_json, neg_json)
            (single_train if split == "train" else single_dev).append(row)
            used_repos.add(normalize_repo_url(slug))
            verif_log.append({
                "id": tid, "track": "10C-single", "subtrack": row["subtrack"], "split": split, "language": lang,
                "oss_repo": prov["repo"], "oss_commit": prov["revision"], "oss_license": prov["license"],
                "gold_passed": g["passed"], "neg_rejected": not n["passed"], "state_note_windows": nwin,
            })
            print(f"  [10C {idx:02d}/14] {split:5s} snote{nwin} {tid:44s} GOLD=PASS NEG=REJECT RSS={rss_mib():.0f}MiB", flush=True)
        gc.collect()

    # 10C-12 (train, Python, wave39_native_bugfix): pysathq/pysat — Multi-File CNF/DPLL + At-Most-K Cardinality & Backbone Repair
    slug = "pysathq/pysat"
    with clone_strict_oss_repo_w10(slug, "MIT", out_dir, used_repos) as (rdir, prov, _):
        up = collect_text_snippets(rdir, (".py",), max_files=1, max_chars_per_file=1100, preferred_names=("card.py", "formula.py", "solvers.py"))
        up_key, up_txt = next(iter(up.items()))
        buggy_sat = r'''"""CNF unit-propagation DPLL solver with pairwise at-most-k encoding and backbone extraction."""

def encode_at_most_k(lits: list[int], k: int) -> list[list[int]]:
    """Return CNF clauses enforcing that at most k literals in `lits` are true."""
    # Incomplete baseline: only adds pairwise clauses when k == 0
    if k == 0:
        return [[-x] for x in lits]
    return []

def solve_cnf(num_vars: int, clauses: list[list[int]], fixed: dict[int, bool] | None = None) -> dict[int, bool] | None:
    assign = dict(fixed or {})

    def simplify(cls_list, asgn):
        out = []
        for cl in cls_list:
            sat = False
            rem = []
            for lit in cl:
                v = abs(lit)
                if v in asgn:
                    if (lit > 0) == asgn[v]:
                        sat = True
                        break
                else:
                    rem.append(lit)
            if not sat:
                if not rem:
                    return None
                out.append(rem)
        return out

    def dpll(cls_list, asgn):
        cur = simplify(cls_list, asgn)
        if cur is None:
            return None
        if not cur:
            return asgn
        # Pick first unassigned literal
        lit = cur[0][0]
        v = abs(lit)
        for val in (True, False):
            nxt = dict(asgn)
            nxt[v] = val
            res = dpll(cur, nxt)
            if res is not None:
                return res
        return None

    res = dpll(clauses, assign)
    if res is None:
        return None
    return {v: res.get(v, False) for v in range(1, num_vars + 1)}

def compute_backbone(num_vars: int, clauses: list[list[int]]) -> list[int]:
    """Return sorted list of backbone literals (forced true in EVERY satisfying assignment)."""
    return []
'''
        gold_sat = r'''"""CNF unit-propagation DPLL solver with at-most-k encoding and backbone extraction."""
from itertools import combinations

def encode_at_most_k(lits: list[int], k: int) -> list[list[int]]:
    """Return CNF clauses enforcing that at most k literals in `lits` are true."""
    if k < 0:
        return [[]]
    if k >= len(lits):
        return []
    return [[-x for x in comb] for comb in combinations(lits, k + 1)]

def solve_cnf(num_vars: int, clauses: list[list[int]], fixed: dict[int, bool] | None = None) -> dict[int, bool] | None:
    assign = dict(fixed or {})

    def propagate(cls_list, asgn):
        asgn = dict(asgn)
        cur = cls_list
        while True:
            nxt = []
            units = []
            for cl in cur:
                sat = False
                rem = []
                for lit in cl:
                    v = abs(lit)
                    if v in asgn:
                        if (lit > 0) == asgn[v]:
                            sat = True
                            break
                    else:
                        rem.append(lit)
                if sat:
                    continue
                if not rem:
                    return None, asgn
                if len(rem) == 1:
                    units.append(rem[0])
                nxt.append(rem)
            if not units:
                return nxt, asgn
            for u in units:
                v = abs(u)
                val = u > 0
                if v in asgn and asgn[v] != val:
                    return None, asgn
                asgn[v] = val
            cur = nxt

    def dpll(cls_list, asgn):
        cur, asgn = propagate(cls_list, asgn)
        if cur is None:
            return None
        if not cur:
            return asgn
        lit = min(cur, key=len)[0]
        v = abs(lit)
        for val in (lit > 0, lit < 0):
            nxt = dict(asgn)
            nxt[v] = val
            res = dpll(cur, nxt)
            if res is not None:
                return res
        return None

    res = dpll(clauses, assign)
    if res is None:
        return None
    return {v: res.get(v, False) for v in range(1, num_vars + 1)}

def compute_backbone(num_vars: int, clauses: list[list[int]]) -> list[int]:
    """Return sorted list of backbone literals (forced true in EVERY satisfying assignment)."""
    base = solve_cnf(num_vars, clauses)
    if base is None:
        return []
    bb = []
    for v in range(1, num_vars + 1):
        val = base[v]
        if solve_cnf(num_vars, clauses, {v: not val}) is None:
            bb.append(v if val else -v)
    return sorted(bb)
'''
        driver_sat = r'''import json
from sat_card import encode_at_most_k, solve_cnf, compute_backbone

# 5 variables: at least 2 of {1,2,3} must be true, at most 2 of {1,2,3,4} true, 1 -> 5, 4 is true => forces 4=T, at most 1 of {1,2,3}? wait:
# Let clauses enforce:
# (1 v 2), (2 v 3), (-1 v 5), (-2 v 5), (-3 v 5) -> 5 MUST be true!
# AtMost(1, [1,2,3]) + (1 v 2) + (2 v 3) => forces 2=True, 1=False, 3=False!
clauses = [[1, 2], [2, 3], [-1, 5], [-2, 5], [-3, 5], [-4, 5]] + encode_at_most_k([1, 2, 3], 1)
sol = solve_cnf(5, clauses)
assert sol is not None, "Expected SAT"
assert sum(1 for v in (1, 2, 3) if sol[v]) <= 1
bb = compute_backbone(5, clauses)
assert bb == [-3, -1, 2, 5], f"Bad backbone: {bb}"

# Unsat cardinality check: at least 3 of {1,2,3} true AND at most 2 of {1,2,3} true
unsat_cls = [[1], [2], [3]] + encode_at_most_k([1, 2, 3], 2)
assert solve_cnf(3, unsat_cls) is None, "Expected UNSAT"
print("WAVE10_SAT_PASS " + json.dumps({"bb": bb}))
'''
        tid = f"s10-w10-t10c-12-satcard-{slug_id(slug).replace('_', '-')}"
        sys_p = "You are a formal SAT/cardinality-constraint repair engineer. Return ONLY the repaired Python module in a ```python ... ``` block."
        usr_p = (
            f"Repair `sat_card.py` grounded in real-OSS `{slug}` (`{prov['license']}`, commit `{prov['revision'][:10]}`, ref `{up_key}`):\n"
            f"```python\n{up_txt[:600]}\n```\n\n"
            f"### Buggy `sat_card.py`\n```python\n{buggy_sat}\n```\n"
            f"### Driver `driver.py`\n```python\n{driver_sat}\n```\n"
            "Fix `encode_at_most_k`, `solve_cnf` (with unit propagation), and `compute_backbone` so `driver.py` passes completely."
        )
        gold_pred = f"```python\n{gold_sat}\n```"
        neg_pred = f"```python\n{buggy_sat}\n```"
        row = {
            "id": tid, "task_id": tid, "split": "train", "track": TRACK10C_SINGLE_NAME,
            "subtrack": "formal_sat_cardinality_backbone_repair", "operator": "formal_sat_repair",
            "language": "python", "lineage": LINEAGE, "oss_repo": prov["repo"], "oss_commit": prov["revision"], "oss_license": prov["license"],
            "messages": [{"role": "system", "content": sys_p}, {"role": "user", "content": usr_p}, {"role": "assistant", "content": gold_pred}],
            "verifier": {
                "kind": "wave39_native_bugfix",
                "language": "python",
                "bug_file": "sat_card.py",
                "workspace_files": {"sat_card.py": buggy_sat, "driver.py": driver_sat},
                "run_config": {"entry": "driver.py", "timeout_s": 15},
                "pass_marker": "WAVE10_SAT_PASS",
                "expected_stdout": 'WAVE10_SAT_PASS {"bb": [-3, -1, 2, 5]}',
            },
        }
        g, n = _verify_single_live(row, gold_pred, neg_pred)
        single_train.append(row); used_repos.add(normalize_repo_url(slug))
        verif_log.append({
            "id": tid, "track": "10C-single", "subtrack": row["subtrack"], "split": "train", "language": "python",
            "oss_repo": prov["repo"], "oss_commit": prov["revision"], "oss_license": prov["license"],
            "gold_passed": g["passed"], "neg_rejected": not n["passed"],
        })
        print(f"  [10C 12/14] train satfix {tid:44s} GOLD=PASS NEG=REJECT RSS={rss_mib():.0f}MiB", flush=True)
    gc.collect()

    # 10C-13 (train, JS/CLI, neural_filesystem_delta): isaacs/node-glob
    slug = "isaacs/node-glob"
    with clone_strict_oss_repo_w10(slug, "ISC", out_dir, used_repos) as (rdir, prov, _):
        up = collect_text_snippets(rdir, (".ts", ".js"), max_files=1, max_chars_per_file=1000, preferred_names=("glob.ts", "pattern.ts", "index"))
        up_key, _ = next(iter(up.items()))
        cli_js = r'''const fs = require("fs");
const path = require("path");

const spec = JSON.parse(fs.readFileSync("rules.json", "utf8"));
const entries = fs.readdirSync("services").sort();
fs.mkdirSync("compiled", { recursive: true });
const manifest = { active: [], removed: [] };
for (const name of entries) {
  const full = path.join("services", name);
  if (name.endsWith(".deprecated")) {
    fs.unlinkSync(full);
    manifest.removed.push(name);
    continue;
  }
  if (!name.endsWith(".cfg")) continue;
  const rows = fs.readFileSync(full, "utf8").trim().split("\n").filter(Boolean);
  const obj = { ver: spec.version };
  for (const r of rows) {
    const [k, v] = r.split("=");
    obj[k.trim()] = v.trim();
  }
  const outName = name.replace(/\.cfg$/, ".json");
  fs.writeFileSync(path.join("compiled", outName), JSON.stringify(obj) + "\n", "utf8");
  manifest.active.push(outName);
}
fs.writeFileSync("compiled/manifest.json", JSON.stringify(manifest) + "\n", "utf8");
console.log(`ACTIVE=${manifest.active.length} REMOVED=${manifest.removed.length}`);
'''
        init_tree = {
            "apply.js": {"kind": "file", "mode": "0644", "content": cli_js},
            "rules.json": {"kind": "file", "mode": "0644", "content": '{"version":"v10"}\n'},
            "services": {"kind": "directory", "mode": "0755"},
            "services/auth.cfg": {"kind": "file", "mode": "0644", "content": "PORT=7001\nMODE=strict\n"},
            "services/edge.cfg": {"kind": "file", "mode": "0644", "content": "PORT=7002\nTLS=on\n"},
            "services/legacy.deprecated": {"kind": "file", "mode": "0644", "content": "old\n"},
            "services/NOTES.txt": {"kind": "file", "mode": "0644", "content": "keep\n"},
        }
        with tempfile.TemporaryDirectory(prefix="w10_fs1_") as td:
            ws = Path(td)
            _write_fs_tree(ws, init_tree)
            res = subprocess.run(["node", "apply.js"], cwd=td, capture_output=True, text=True, check=True, timeout=10)
            final_tree = _capture_fs_tree(ws)
        changes = world_delta(init_tree, final_tree)
        exp_fields_obj = {"exit": 0, "stdout": res.stdout, "stderr": res.stderr}
        gold_json = json.dumps({**exp_fields_obj, "changes": changes}, separators=(",", ":"))
        neg_json = json.dumps({**exp_fields_obj, "changes": {k: v for k, v in changes.items() if k != "services/legacy.deprecated"}}, separators=(",", ":"))
        tid = f"s10-w10-t10c-13-fsdelta-{slug_id(slug).replace('_', '-')}"
        sys_p = "You are a precise filesystem-effect execution engine. Return ONLY a single JSON object with keys `exit`, `stdout`, `stderr`, and sparse `changes` mapping only added/modified/deleted relative paths."
        usr_p = (
            f"Execute `node apply.js` on the initial workspace below (grounded alongside real-OSS `{slug}`, `{prov['license']}`, ref `{up_key}`).\n"
            f"### Initial filesystem tree\n```json\n{json.dumps(init_tree, indent=2)}\n```\n"
            "Output ONLY the JSON object `{exit, stdout, stderr, changes}` where `changes` contains ONLY added/modified paths "
            "(each as `{kind:\"directory\",mode:\"0755\"}` or `{kind:\"file\",mode:\"0644\",content:\"...\"}`) or `null` for deleted paths."
        )
        row = {
            "id": tid, "task_id": tid, "split": "train", "track": TRACK10C_SINGLE_NAME, "subtrack": "fs_delta_glob_compile",
            "language": "javascript", "lineage": LINEAGE, "oss_repo": prov["repo"], "oss_commit": prov["revision"], "oss_license": prov["license"],
            "messages": [{"role": "system", "content": sys_p}, {"role": "user", "content": usr_p}, {"role": "assistant", "content": gold_json}],
            "verifier": {
                "kind": "neural_filesystem_delta",
                "initial_tree": init_tree,
                "final_tree": final_tree,
                "response_fields": ["exit", "stdout", "stderr", "changes"],
                "expected_fields": json.dumps(exp_fields_obj, separators=(",", ":")),
            },
        }
        g, n = _verify_single_live(row, gold_json, neg_json)
        single_train.append(row); used_repos.add(normalize_repo_url(slug))
        verif_log.append({
            "id": tid, "track": "10C-single", "subtrack": row["subtrack"], "split": "train", "language": "javascript",
            "oss_repo": prov["repo"], "oss_commit": prov["revision"], "oss_license": prov["license"],
            "gold_passed": g["passed"], "neg_rejected": not n["passed"], "delta_entries": len(changes),
        })
        print(f"  [10C 13/14] train fsdelt {tid:44s} GOLD=PASS NEG=REJECT delta={len(changes)} RSS={rss_mib():.0f}MiB", flush=True)
    gc.collect()

    # 10C-14 (dev, JS/CLI, neural_filesystem_delta): paulmillr/readdirp
    slug = "paulmillr/readdirp"
    with clone_strict_oss_repo_w10(slug, "MIT", out_dir, used_repos) as (rdir, prov, _):
        up = collect_text_snippets(rdir, (".ts", ".js"), max_files=1, max_chars_per_file=1000, preferred_names=("index", "readdirp"))
        up_key, _ = next(iter(up.items()))
        cli_js = r'''const fs = require("fs");
const path = require("path");

const index = [];
const pruned = [];
function walk(dir) {
  for (const name of fs.readdirSync(dir).sort()) {
    const full = path.join(dir, name);
    const st = fs.statSync(full);
    if (st.isDirectory()) {
      walk(full);
    } else if (name.endsWith(".tmp")) {
      fs.unlinkSync(full);
      pruned.push(full);
    } else {
      const raw = fs.readFileSync(full, "utf8");
      let chk = 0;
      for (let i = 0; i < raw.length; i++) chk = (chk + raw.charCodeAt(i)) % 1009;
      index.push({ path: full, bytes: raw.length, chk });
    }
  }
}
walk("tree");
fs.mkdirSync("dist", { recursive: true });
fs.writeFileSync("dist/index.json", JSON.stringify({ index, pruned }) + "\n", "utf8");
console.log(`INDEXED=${index.length} PRUNED=${pruned.length}`);
'''
        init_tree = {
            "scan.js": {"kind": "file", "mode": "0644", "content": cli_js},
            "tree": {"kind": "directory", "mode": "0755"},
            "tree/a": {"kind": "directory", "mode": "0755"},
            "tree/a/mod.txt": {"kind": "file", "mode": "0644", "content": "alpha\n"},
            "tree/a/scratch.tmp": {"kind": "file", "mode": "0644", "content": "drop\n"},
            "tree/b": {"kind": "directory", "mode": "0755"},
            "tree/b/spec.txt": {"kind": "file", "mode": "0644", "content": "beta2\n"},
        }
        with tempfile.TemporaryDirectory(prefix="w10_fs2_") as td:
            ws = Path(td)
            _write_fs_tree(ws, init_tree)
            res = subprocess.run(["node", "scan.js"], cwd=td, capture_output=True, text=True, check=True, timeout=10)
            final_tree = _capture_fs_tree(ws)
        changes = world_delta(init_tree, final_tree)
        exp_fields_obj = {"exit": 0, "stdout": res.stdout, "stderr": res.stderr}
        gold_json = json.dumps({**exp_fields_obj, "changes": changes}, separators=(",", ":"))
        neg_json = json.dumps({**exp_fields_obj, "changes": {k: v for k, v in changes.items() if k != "dist/index.json"}}, separators=(",", ":"))
        tid = f"s10-w10-t10c-14-fsdelta-{slug_id(slug).replace('_', '-')}"
        sys_p = "You are a precise filesystem-effect execution engine. Return ONLY a single JSON object with keys `exit`, `stdout`, `stderr`, and sparse `changes` mapping only added/modified/deleted relative paths."
        usr_p = (
            f"Execute `node scan.js` on the initial workspace below (grounded alongside real-OSS `{slug}`, `{prov['license']}`, ref `{up_key}`).\n"
            f"### Initial filesystem tree\n```json\n{json.dumps(init_tree, indent=2)}\n```\n"
            "Output ONLY the JSON object `{exit, stdout, stderr, changes}` where `changes` contains ONLY added/modified paths "
            "(each as `{kind:\"directory\",mode:\"0755\"}` or `{kind:\"file\",mode:\"0644\",content:\"...\"}`) or `null` for deleted paths."
        )
        row = {
            "id": tid, "task_id": tid, "split": "dev", "track": TRACK10C_SINGLE_NAME, "subtrack": "fs_delta_recursive_index",
            "language": "javascript", "lineage": LINEAGE, "oss_repo": prov["repo"], "oss_commit": prov["revision"], "oss_license": prov["license"],
            "messages": [{"role": "system", "content": sys_p}, {"role": "user", "content": usr_p}, {"role": "assistant", "content": gold_json}],
            "verifier": {
                "kind": "neural_filesystem_delta",
                "initial_tree": init_tree,
                "final_tree": final_tree,
                "response_fields": ["exit", "stdout", "stderr", "changes"],
                "expected_fields": json.dumps(exp_fields_obj, separators=(",", ":")),
            },
        }
        g, n = _verify_single_live(row, gold_json, neg_json)
        single_dev.append(row); used_repos.add(normalize_repo_url(slug))
        verif_log.append({
            "id": tid, "track": "10C-single", "subtrack": row["subtrack"], "split": "dev", "language": "javascript",
            "oss_repo": prov["repo"], "oss_commit": prov["revision"], "oss_license": prov["license"],
            "gold_passed": g["passed"], "neg_rejected": not n["passed"], "delta_entries": len(changes),
        })
        print(f"  [10C 14/14] dev   fsdelt {tid:44s} GOLD=PASS NEG=REJECT delta={len(changes)} RSS={rss_mib():.0f}MiB", flush=True)
    gc.collect()

    return vloop_train, vloop_dev, single_train, single_dev, verif_log
