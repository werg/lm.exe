"""Wave 15 Tracks 15D (Physics / Circuit / EDA / Geometry / Robotics / Render Surrogates)
& 15F (Fresh 1-Epoch Upkeep: 3 Browser DOM/Reactive Apps + 3 Stack/Array/Concatenative VMs).

Track 15D (`stage15_w15_physics_circuit_eda_render_surrogate`, 6 repos: 4 train / 2 dev):
  Single (2 train):
    15D-01 (train, cpp,     Apache-2.0):   `mmp/pbrt-v4`                — Live g++ ray-sphere/AABB BVH & Lambertian/Schlick PBR shading
    15D-02 (train, python,  BSD-3-Clause): `rdkit/rdkit`                — Live networkx molecular valence, ring SSSR, Wiener & circular hash
  Bridge (2 train / 2 dev, `ReactiveSession` + live `context.handover`):
    15D-03 (train, python,  GPL-3.0):      `KiCad/kicad-source-mirror`  — Live `ngspice-45.2` DC operating-point + RC transient surrogate
    15D-04 (train, verilog, ISC):          `YosysHQ/yosys`              — Live `iverilog`+`vvp` RTL pipelined ALU/accumulator waveform trace
    15D-05 (dev,   python,  MPL-2.0):      `libigl/libigl`              — Live `trimesh` 3D mesh Euler/volume/area/centroid & point SDF
    15D-06 (dev,   python,  BSD-3-Clause): `RobotLocomotion/drake`      — Live `numpy` 3-DOF planar FK, Jacobian, manipulability & contact torques

Track 15F (`stage15_w15_browser_and_stack_array_vm_upkeep`, 6 repos: 6 train / 0 dev):
  Browser DOM / Reactive UI (3 train -> `bridge`, canonical `dom.commit` + `context.handover`, ZERO schema mismatch):
    15F-01 (train, javascript, MIT):       `hotwired/stimulus`          — Stimulus task-filter + localStorage reactive DOM controller
    15F-02 (train, javascript, MIT):       `vuejs/petite-vue`           — Petite-Vue reactive shopping cart + promo-code live DOM app
    15F-03 (train, javascript, ISC):       `WebReflection/uhtml`        — uhtml tabbed settings + session/local draft reactive DOM app
  Stack / Array / Concatenative VM (3 train -> `single`, strictly DISJOINT from AlienLangBench!):
    15F-04 (train, postscript, AGPL-3.0):  `ArtifexSoftware/ghostpdl`   — Live `/usr/bin/gs` PostScript operand/dict stack & procedure trace
    15F-05 (train, forth,      Unlicense): `nornagon/jonesforth`        — Live `gforth` dual-stack (data + return) & cell-array VM trace
    15F-06 (train, bqn,        ISC):       `mlochbaum/BQN`              — Live `node` + upstream `docs/bqn.js` BQN array rank/fold/scan trace
"""
from __future__ import annotations

import gc
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
from typing import Any

import networkx as nx
import numpy as np
import trimesh

from stage15_wave15_common import (
    TRACK15D_NAME,
    TRACK15F_NAME,
    normalize_repo_url,
    record_and_verify_bridge_task,
    rss_mib,
    slug_id,
    sparse_clone_wave15_repo,
    upstream_text_map,
    verify_single_json_task,
)


def _r4(x: float) -> float:
    return round(float(x), 4)


def _first_upstream_snippet(collected: dict[str, bytes], max_chars: int = 650) -> tuple[str, str]:
    txt_map = upstream_text_map(collected)
    for k, v in sorted(txt_map.items()):
        low = k.lower()
        if any(tok in low for tok in ("license", "copying", "notice")):
            continue
        return k, v[:max_chars]
    k, v = next(iter(sorted(txt_map.items())))
    return k, v[:max_chars]


# =============================================================================
# TRACK 15D-01 & 15D-02: Single-Turn Live Native Surrogates
# =============================================================================

def _run_15d_01_pbrt_cpp() -> tuple[str, dict[str, Any], dict[str, Any]]:
    """Compile and run a real C++17 ray-sphere + Schlick-Fresnel PBR shading kernel natively."""
    cpp_src = r"""#include <cmath>
#include <cstdio>

struct Vec3 {
    double x, y, z;
    Vec3 operator+(const Vec3 &o) const { return {x + o.x, y + o.y, z + o.z}; }
    Vec3 operator-(const Vec3 &o) const { return {x - o.x, y - o.y, z - o.z}; }
    Vec3 operator*(double s) const { return {x * s, y * s, z * s}; }
};
static double dot(Vec3 a, Vec3 b) { return a.x*b.x + a.y*b.y + a.z*b.z; }
static Vec3 norm(Vec3 a) { double l = std::sqrt(dot(a, a)); return {a.x/l, a.y/l, a.z/l}; }

int main() {
    // Ray origin (0,0,0), direction normalized from (0, 0, -1) hitting sphere C=(0,0,-5), r=2
    // Light direction L = norm((3, 4, 5)), diffuse albedo = 0.8, F0 = 0.04
    Vec3 ro{0.0, 0.0, 0.0};
    Vec3 rd = norm({0.2, 0.0, -1.0});
    Vec3 C{0.0, 0.0, -5.0};
    double r = 2.0;
    Vec3 oc = ro - C;
    double b = dot(oc, rd);
    double c = dot(oc, oc) - r * r;
    double disc = b * b - c;
    double t_hit = -b - std::sqrt(disc);
    Vec3 P = ro + rd * t_hit;
    Vec3 N = norm(P - C);
    Vec3 V = rd * -1.0;
    Vec3 L = norm({3.0, 4.0, 5.0});
    Vec3 H = norm(V + L);
    double ndotl = std::fmax(0.0, dot(N, L));
    double vdoth = std::fmax(0.0, dot(V, H));
    double F0 = 0.04;
    double fresnel = F0 + (1.0 - F0) * std::pow(1.0 - vdoth, 5.0);
    double diffuse = (0.8 / M_PI) * ndotl;
    double radiance = (1.0 - fresnel) * diffuse + fresnel * std::pow(std::fmax(0.0, dot(N, H)), 16.0);
    std::printf("{\"hit\":true,\"t_hit\":%.4f,\"hit_point\":[%.4f,%.4f,%.4f],\"ndotl\":%.4f,\"fresnel\":%.4f,\"radiance\":%.4f}\n",
                t_hit, P.x, P.y, P.z, ndotl, fresnel, radiance);
    return 0;
}
"""
    with tempfile.TemporaryDirectory(prefix="w15_pbrt_") as td:
        src_p = Path(td) / "ray.cpp"
        bin_p = Path(td) / "ray"
        src_p.write_text(cpp_src, encoding="utf-8")
        subprocess.run(
            ["timeout", "-k", "2", "15", "g++", "-O2", "-std=c++17", str(src_p), "-lm", "-o", str(bin_p)],
            check=True, capture_output=True, text=True, stdin=subprocess.DEVNULL,
        )
        res = subprocess.run(
            ["timeout", "-k", "2", "15", str(bin_p)],
            check=True, capture_output=True, text=True, stdin=subprocess.DEVNULL,
        )
        expected = json.loads(res.stdout.strip())
    neg = {**expected, "t_hit": 9.9999, "radiance": 0.0}
    return cpp_src, expected, neg


def _run_15d_02_rdkit_molgraph() -> tuple[str, dict[str, Any], dict[str, Any]]:
    """Compute exact molecular graph topology, SSSR ring count, Wiener index & radius-1 circular degree hash."""
    # Aspirin-like fused/substituted scaffold: 6-membered benzene ring (0..5) + ester side chain (5-6-7, 6=8) + carboxyl (0-9, 9=10, 9-11)
    atoms = [
        (0, "C"), (1, "C"), (2, "C"), (3, "C"), (4, "C"), (5, "C"),
        (6, "O"), (7, "C"), (8, "O"), (9, "C"), (10, "O"), (11, "O"),
    ]
    # (u, v, bond_order)
    bonds = [
        (0, 1, 2), (1, 2, 1), (2, 3, 2), (3, 4, 1), (4, 5, 2), (5, 0, 1),
        (5, 6, 1), (6, 7, 1), (7, 8, 2),
        (0, 9, 1), (9, 10, 2), (9, 11, 1),
    ]
    G = nx.Graph()
    for idx, el in atoms:
        G.add_node(idx, element=el)
    for u, v, bo in bonds:
        G.add_edge(u, v, order=bo)

    # Exact Wiener index = sum_{i < j} dist(i, j)
    dists = dict(nx.all_pairs_shortest_path_length(G))
    wiener = sum(dists[i][j] for i in range(len(atoms)) for j in range(i + 1, len(atoms)))
    # Cycle basis (SSSR count) and ring atom indices
    cycles = nx.cycle_basis(G)
    ring_atoms = sorted({u for cyc in cycles for u in cyc})
    # Explicit valence (sum of bond orders) per atom & implicit hydrogens (C=4, O=2)
    target_val = {"C": 4, "O": 2}
    explicit_val = [sum(G[i][nb]["order"] for nb in G.neighbors(i)) for i in range(len(atoms))]
    implicit_h = [target_val[el] - explicit_val[i] for i, el in atoms]
    # Radius-1 Morgan-like degree invariant: sum_i (deg(i) * 10 + sum_{nb} deg(nb))
    deg = dict(G.degree())
    morgan_r1_sum = sum(deg[i] * 10 + sum(deg[nb] for nb in G.neighbors(i)) for i in range(len(atoms)))

    expected = {
        "num_atoms": len(atoms),
        "num_bonds": len(bonds),
        "ring_count": len(cycles),
        "ring_atoms": ring_atoms,
        "wiener_index": int(wiener),
        "total_implicit_h": int(sum(implicit_h)),
        "morgan_r1_invariant": int(morgan_r1_sum),
    }
    neg = {**expected, "wiener_index": int(wiener) + 17, "ring_count": 3}
    spec = (
        "Compute the exact molecular graph descriptors (grounded in RDKit's GraphMol & Fingerprints) for the "
        "following heavy-atom molecular graph:\n"
        f"- Atoms `(id, element)`: `{json.dumps(atoms)}`\n"
        f"- Bonds `(u, v, bond_order)`: `{json.dumps(bonds)}`\n"
        "Definitions:\n"
        "- `ring_count`: number of fundamental rings in the cycle basis (`E - V + C`), `ring_atoms`: sorted atom IDs belonging to any ring.\n"
        "- `wiener_index`: sum of unweighted shortest-path distances over all unordered atom pairs `i < j`.\n"
        "- `total_implicit_h`: sum over all atoms of `standard_valence(el) - sum(incident_bond_orders)` where `C -> 4`, `O -> 2`.\n"
        "- `morgan_r1_invariant`: `sum_i (10 * deg(i) + sum_{nb in N(i)} deg(nb))`.\n"
        "Return flat JSON with keys: `num_atoms`, `num_bonds`, `ring_count`, `ring_atoms`, `wiener_index`, "
        "`total_implicit_h`, `morgan_r1_invariant`."
    )
    return spec, expected, neg


# =============================================================================
# TRACK 15D-03..06: Bridge Live Native Surrogates (`ngspice`, `iverilog`, `trimesh`, `drake/numpy`)
# =============================================================================

def _probe_15d_03_ngspice() -> tuple[str, dict[str, Any]]:
    """Run live `ngspice-45.2` DC operating point + analytical/transient check on a real SPICE netlist."""
    netlist = """KiCad RC Ladder Divider Surrogate
V1 in 0 DC 12
R1 in mid 2k
R2 mid out 1k
R3 out 0 3k
C1 out 0 10u
.op
.control
run
print v(mid) v(out) i(v1)
quit
.endc
.end
"""
    with tempfile.TemporaryDirectory(prefix="w15_spice_") as td:
        cir = Path(td) / "ladder.cir"
        cir.write_text(netlist, encoding="utf-8")
        ng = shutil.which("ngspice") or "/home/werg/.local/bin/ngspice"
        res = subprocess.run(
            ["timeout", "-k", "2", "15", ng, "-b", str(cir)],
            check=True, capture_output=True, text=True, stdin=subprocess.DEVNULL,
        )
        out = res.stdout
    m_mid = re.search(r"v\(mid\)\s*=\s*([+-]?\d+(?:\.\d+)?(?:e[+-]?\d+)?)", out, re.I)
    m_out = re.search(r"v\(out\)\s*=\s*([+-]?\d+(?:\.\d+)?(?:e[+-]?\d+)?)", out, re.I)
    m_i1 = re.search(r"i\(v1\)\s*=\s*([+-]?\d+(?:\.\d+)?(?:e[+-]?\d+)?)", out, re.I)
    assert m_mid and m_out and m_i1, f"Failed to parse ngspice output:\n{out}"
    v_mid = _r4(float(m_mid.group(1)))
    v_out = _r4(float(m_out.group(1)))
    i_src_ma = _r4(abs(float(m_i1.group(1))) * 1000.0)
    # Thevenin resistance seen by C1 at node `out`: R3 || (R1 + R2) = 3k || 3k = 1.5k Ohm -> tau = 1.5k * 10u = 15 ms
    r_th_kohm = _r4((3.0 * (2.0 + 1.0)) / (3.0 + 2.0 + 1.0))
    tau_ms = _r4(r_th_kohm * 10.0)
    v_out_1tau = _r4(v_out * (1.0 - math.exp(-1.0)))
    metrics = {
        "v_mid": v_mid,
        "v_out": v_out,
        "i_src_ma": i_src_ma,
        "r_thevenin_kohm": r_th_kohm,
        "tau_ms": tau_ms,
        "v_out_at_1tau": v_out_1tau,
    }
    return netlist, metrics


def _probe_15d_04_iverilog() -> tuple[str, dict[str, Any]]:
    """Run live `iverilog` + `vvp` on a real Verilog-2005 saturating accumulator & Gray-code FSM."""
    rtl = """module sat_acc_fsm (
    input  wire       clk,
    input  wire       rst,
    input  wire [1:0] op,
    input  wire [3:0] din,
    output reg  [3:0] acc,
    output wire [3:0] gray
);
    assign gray = acc ^ (acc >> 1);
    always @(posedge clk) begin
        if (rst) begin
            acc <= 4'd0;
        end else begin
            case (op)
                2'b00: acc <= acc;
                2'b01: acc <= ({1'b0, acc} + {1'b0, din} > 5'd15) ? 4'd15 : (acc + din);
                2'b10: acc <= (acc < din) ? 4'd0 : (acc - din);
                2'b11: acc <= acc ^ din;
            endcase
        end
    end
endmodule
"""
    tb = """`timescale 1ns/1ps
module tb;
    reg clk = 0, rst = 1;
    reg [1:0] op = 0;
    reg [3:0] din = 0;
    wire [3:0] acc, gray;
    sat_acc_fsm dut(.clk(clk), .rst(rst), .op(op), .din(din), .acc(acc), .gray(gray));
    task step(input [1:0] o, input [3:0] d);
        begin
            op = o; din = d; #5; clk = 1; #5; clk = 0;
            $display("%0d %0d", acc, gray);
        end
    endtask
    initial begin
        #5; clk = 1; #5; clk = 0; rst = 0;
        step(2'b01, 4'd6);
        step(2'b01, 4'd7);
        step(2'b01, 4'd5);
        step(2'b10, 4'd4);
        step(2'b11, 4'd9);
        step(2'b10, 4'd12);
        step(2'b01, 4'd10);
        $finish;
    end
endmodule
"""
    with tempfile.TemporaryDirectory(prefix="w15_rtl_") as td:
        p = Path(td)
        (p / "dut.v").write_text(rtl, encoding="utf-8")
        (p / "tb.v").write_text(tb, encoding="utf-8")
        iv = shutil.which("iverilog") or "/home/werg/.local/bin/iverilog"
        vvp = shutil.which("vvp") or "/home/werg/.local/bin/vvp"
        subprocess.run(
            ["timeout", "-k", "2", "15", iv, "-o", str(p / "sim.out"), str(p / "dut.v"), str(p / "tb.v")],
            check=True, capture_output=True, text=True, stdin=subprocess.DEVNULL,
        )
        res = subprocess.run(
            ["timeout", "-k", "2", "15", vvp, str(p / "sim.out")],
            check=True, capture_output=True, text=True, stdin=subprocess.DEVNULL,
        )
        acc_trace: list[int] = []
        gray_trace: list[int] = []
        for line in res.stdout.strip().splitlines():
            parts = line.strip().split()
            if len(parts) == 2 and parts[0].isdigit():
                acc_trace.append(int(parts[0]))
                gray_trace.append(int(parts[1]))
    assert len(acc_trace) == 7, f"Expected 7 RTL cycles, got {acc_trace}"
    metrics = {
        "cycles": len(acc_trace),
        "acc_trace": acc_trace,
        "gray_trace": gray_trace,
        "final_acc": acc_trace[-1],
        "final_gray": gray_trace[-1],
    }
    return rtl + "\n// Stimulus: 7 cycles: (01,6), (01,7), (01,5), (10,4), (11,9), (10,12), (01,10)\n", metrics


def _probe_15d_05_trimesh() -> tuple[str, dict[str, Any]]:
    """Run live `trimesh` on an explicit 3D axis-aligned rectangular prism (box 4x2x3 centered at (1,0,0))."""
    mesh = trimesh.creation.box(extents=[4.0, 2.0, 3.0])
    mesh.apply_translation([1.0, 0.0, 0.0])
    verts = mesh.vertices.tolist()
    faces = mesh.faces.tolist()
    q_pts = np.array([[1.0, 0.0, 0.0], [5.0, 0.0, 0.0], [1.0, 4.0, 0.0]])
    # Exact unsigned distance via trimesh.proximity.closest_point_naive (no rtree needed),
    # signed via outward face normals of the convex prism (negative inside, positive outside).
    _closest, dists, _tri_ids = trimesh.proximity.closest_point_naive(mesh, q_pts)
    face_origins = mesh.triangles_center
    face_normals = mesh.face_normals
    std_sdf: list[float] = []
    for pt, d in zip(q_pts, dists):
        inside = bool(np.all(np.einsum("ij,ij->i", pt - face_origins, face_normals) <= 1e-9))
        std_sdf.append(-float(d) if inside else float(d))
    obj_lines = [f"v {v[0]:.1f} {v[1]:.1f} {v[2]:.1f}" for v in verts] + [
        f"f {f[0]+1} {f[1]+1} {f[2]+1}" for f in faces
    ]
    metrics = {
        "euler_number": int(mesh.euler_number),
        "is_watertight": bool(mesh.is_watertight),
        "volume": _r4(float(mesh.volume)),
        "surface_area": _r4(float(mesh.area)),
        "centroid": [_r4(c) for c in mesh.center_mass.tolist()],
        "query_sdf": [_r4(s) for s in std_sdf],
    }
    return "\n".join(obj_lines) + "\n", metrics


def _probe_15d_06_drake_kinematics() -> tuple[str, dict[str, Any]]:
    """Live numpy 3-DOF planar manipulator FK, Jacobian, manipulability & penalty contact torque."""
    L = [1.0, 0.8, 0.5]
    q = [0.5, -0.4, 0.3]  # radians
    a1 = q[0]
    a12 = q[0] + q[1]
    a123 = q[0] + q[1] + q[2]
    x = L[0] * math.cos(a1) + L[1] * math.cos(a12) + L[2] * math.cos(a123)
    y = L[0] * math.sin(a1) + L[1] * math.sin(a12) + L[2] * math.sin(a123)
    # 2x3 positional Jacobian J = d(x,y)/dq
    J = np.array([
        [
            -L[0] * math.sin(a1) - L[1] * math.sin(a12) - L[2] * math.sin(a123),
            -L[1] * math.sin(a12) - L[2] * math.sin(a123),
            -L[2] * math.sin(a123),
        ],
        [
            L[0] * math.cos(a1) + L[1] * math.cos(a12) + L[2] * math.cos(a123),
            L[1] * math.cos(a12) + L[2] * math.cos(a123),
            L[2] * math.cos(a123),
        ],
    ])
    manip = math.sqrt(float(np.linalg.det(J @ J.T)))
    # Wall at x_wall = 2.0 with penalty stiffness k_contact = 100.0 N/m: penetration = max(0, x - x_wall)
    x_wall = 2.0
    k_c = 100.0
    pen = max(0.0, x - x_wall)
    f_ext = np.array([-k_c * pen, 0.0])  # restoring wall normal force in -x
    tau = J.T @ f_ext
    cfg = json.dumps({"link_lengths": L, "joint_angles_rad": q, "wall_x": x_wall, "stiffness_n_per_m": k_c}, indent=2)
    metrics = {
        "ee_pos": [_r4(x), _r4(y)],
        "ee_theta_rad": _r4(a123),
        "manipulability": _r4(manip),
        "penetration_m": _r4(pen),
        "contact_force_x": _r4(float(f_ext[0])),
        "joint_torques": [_r4(float(t)) for t in tau.tolist()],
    }
    return cfg, metrics


# =============================================================================
# TRACK 15F-04..06: Live Native Stack / Array / Concatenative VMs
# =============================================================================

def _run_15f_04_postscript_gs() -> tuple[str, dict[str, Any], dict[str, Any]]:
    """Run real PostScript natively via `/usr/bin/gs -q -dBATCH -dNODISPLAY`."""
    ps_prog = """% PostScript Stack + Dictionary + Procedure Execution Trace
/acc 0 def
/hist 5 array def
/step {
  % ( idx val -- next_val )
  dup 3 mul 7 add 19 mod
  exch pop
} def
/val 5 def
0 1 4 {
  /i exch def
  i val step /val exch def
  hist i val put
  /acc acc val i 1 add mul add def
} for
% Compute stack checksum using roll/dup/exch
val 2 mul acc add /checksum exch def
({"final_val":) print val 20 string cvs print
(,"acc":) print acc 20 string cvs print
(,"checksum":) print checksum 20 string cvs print
(,"hist":[) print
0 1 4 {
  dup 0 gt { (,) print } if
  hist exch get 20 string cvs print
} for
(]}\n) print
quit
"""
    gs = shutil.which("gs") or "/usr/bin/gs"
    with tempfile.TemporaryDirectory(prefix="w15_ps_") as td:
        ps_file = Path(td) / "trace.ps"
        ps_file.write_text(ps_prog, encoding="utf-8")
        res = subprocess.run(
            ["timeout", "-k", "2", "15", gs, "-q", "-dBATCH", "-dNODISPLAY", str(ps_file)],
            check=True, capture_output=True, text=True, stdin=subprocess.DEVNULL,
        )
        expected = json.loads(res.stdout.strip())
    neg = {**expected, "checksum": int(expected["checksum"]) + 13}
    return ps_prog, expected, neg


def _run_15f_05_forth_gforth() -> tuple[str, dict[str, Any], dict[str, Any]]:
    """Run real ANS Forth natively via `/home/werg/.local/bin/gforth`."""
    forth_prog = """\\ Dual-stack (data + return stack) & cell-array Forth trace
CREATE BUF 6 CELLS ALLOT
VARIABLE TOTAL  0 TOTAL !
VARIABLE HASH   17 HASH !

: MIX ( x idx -- y )
  >R
  DUP 5 * 3 + R@ + 23 MOD
  SWAP DROP
  R> DROP ;

: RUN ( -- )
  4
  6 0 DO
    I MIX
    DUP BUF I CELLS + !
    DUP TOTAL +!
    DUP HASH @ 31 * + 997 MOD HASH !
  LOOP
  DROP ;

: Q ( -- ) 34 EMIT ;

: EMIT-JSON ( -- )
  RUN
  ." {" Q ." total" Q ." :" TOTAL @ 0 .R
  ." ," Q ." hash" Q ." :" HASH @ 0 .R
  ." ," Q ." buf" Q ." :["
  6 0 DO
    I 0> IF ." ," THEN
    BUF I CELLS + @ 0 .R
  LOOP
  ." ]}" CR ;

EMIT-JSON
BYE
"""
    gf = shutil.which("gforth") or "/home/werg/.local/bin/gforth"
    with tempfile.TemporaryDirectory(prefix="w15_forth_") as td:
        f_file = Path(td) / "trace.fs"
        f_file.write_text(forth_prog, encoding="utf-8")
        res = subprocess.run(
            ["timeout", "-k", "2", "15", gf, str(f_file)],
            check=True, capture_output=True, text=True, stdin=subprocess.DEVNULL,
        )
        expected = json.loads(res.stdout.strip())
    neg = {**expected, "total": int(expected["total"]) + 9, "hash": 0}
    return forth_prog, expected, neg


def _run_15f_06_bqn_node(bqn_repo_dir: Path) -> tuple[str, dict[str, Any], dict[str, Any]]:
    """Run real BQN array expressions natively via `node` using `docs/bqn.js` from the cloned `mlochbaum/BQN` repo!"""
    bqn_js = bqn_repo_dir / "docs" / "bqn.js"
    assert bqn_js.is_file(), f"Missing docs/bqn.js in {bqn_repo_dir}"
    bqn_exprs = {
        "vec_sum": "+´ 3‿7‿2‿9‿5‿4",
        "prefix_sums": "+` 3‿7‿2‿9‿5",
        "paired_diffs": "(-˜´)˘ 3‿2⥊ 4‿10‿7‿15‿2‿9",
        "filtered_sq": "×˜ (4<⊢)/ 1‿5‿3‿6‿2‿7",
        "dot_prod": "+´ 2‿3‿5‿7 × 11‿4‿2‿3",
        "reverse_scan_max": "⌈` ⌽ 3‿8‿2‿6‿4",
    }
    node_script = (
        f"const bqn = require({json.dumps(str(bqn_js))});\n"
        f"const exprs = {json.dumps(bqn_exprs)};\n"
        "const out = {};\n"
        "for (const [k, e] of Object.entries(exprs)) {\n"
        "  const v = bqn(e);\n"
        "  out[k] = Array.isArray(v) ? Array.from(v) : v;\n"
        "}\n"
        "console.log(JSON.stringify(out));\n"
    )
    node = shutil.which("node") or "/usr/bin/node"
    res = subprocess.run(
        ["timeout", "-k", "2", "15", node, "-e", node_script],
        check=True, capture_output=True, text=True, stdin=subprocess.DEVNULL,
    )
    expected = json.loads(res.stdout.strip())
    neg = {**expected, "vec_sum": int(expected["vec_sum"]) + 11, "dot_prod": 0}
    bqn_text = "\n".join(f"# {k}\n{e}" for k, e in bqn_exprs.items())
    return bqn_text, expected, neg


# =============================================================================
# TRACK 15F-01..03: Clean Browser DOM Reactive Specs (`dom.commit` + `context.handover`)
# =============================================================================

BROWSER_15F_SPECS: tuple[dict[str, Any], ...] = (
    {
        "idx": 1, "slug": "hotwired/stimulus", "lic": "MIT",
        "exts": (".ts", ".js"), "prefs": ("src/core/", "src/"),
        "subtrack": "stimulus_dom_filter_storage",
        "events": [
            {"eventId": "ev0", "kind": "playwright_action", "name": "navigate", "arguments": {"path": "index.html"}},
            {"eventId": "ev1", "kind": "playwright_action", "name": "click", "arguments": {"selector": "#filter-active"}},
            {"eventId": "ev2", "kind": "playwright_action", "name": "click", "arguments": {"selector": "#complete-top"}},
        ],
        "initial_local": {"filter": "all"},
        "declared": ["code.load", "context.handover", "dom.commit", "event.recv", "storage.localGet", "storage.localSet"],
        "calls": [
            ("event.recv", {"timeoutMs": 5000}),
            ("storage.localGet", {"key": "filter"}),
            ("dom.commit", {"eventId": "ev0", "state": {"title": "Stimulus Tasks", "body": {"tag": "body", "children": [
                {"tag": "h1", "attrs": {"id": "mode"}, "children": ["filter:all"]},
                {"tag": "span", "attrs": {"id": "remaining"}, "children": ["2"]},
                {"tag": "button", "attrs": {"id": "filter-active"}, "children": ["Active"]},
                {"tag": "button", "attrs": {"id": "complete-top"}, "children": ["Done Top"]},
            ]}}}),
            ("event.recv", {"timeoutMs": 5000}),
            ("storage.localSet", {"key": "filter", "value": "active"}),
            ("dom.commit", {"eventId": "ev1", "state": {"title": "Stimulus Tasks", "body": {"tag": "body", "children": [
                {"tag": "h1", "attrs": {"id": "mode"}, "children": ["filter:active"]},
                {"tag": "span", "attrs": {"id": "remaining"}, "children": ["2"]},
                {"tag": "button", "attrs": {"id": "filter-active"}, "children": ["Active"]},
                {"tag": "button", "attrs": {"id": "complete-top"}, "children": ["Done Top"]},
            ]}}}),
            ("event.recv", {"timeoutMs": 5000}),
            ("storage.localSet", {"key": "completed_count", "value": "1"}),
            ("dom.commit", {"eventId": "ev2", "state": {"title": "Stimulus Tasks", "body": {"tag": "body", "children": [
                {"tag": "h1", "attrs": {"id": "mode"}, "children": ["filter:active"]},
                {"tag": "span", "attrs": {"id": "remaining"}, "children": ["1"]},
                {"tag": "button", "attrs": {"id": "filter-active"}, "children": ["Active"]},
                {"tag": "button", "attrs": {"id": "complete-top"}, "children": ["Done Top"]},
            ]}}}),
        ],
        "expected_return": {"filter": "active", "remaining": 1, "completed": 1},
        "app_code": """// Stimulus-style stateful Task Filter Controller
// Initial tasks: 2 active items ("Ship Wave 15", "Run Pytest").
// On navigate (ev0): read localStorage.getItem("filter") (defaults to "all"), commit DOM with #mode="filter:<f>", #remaining="2".
// On click #filter-active (ev1): set localStorage "filter"="active", update #mode="filter:active", commit DOM.
// On click #complete-top (ev2): decrement remaining to 1, set localStorage "completed_count"="1", update #remaining="1", commit DOM.
// Return {filter, remaining, completed}.
export function createTaskController(host) {
  let state = { filter: "all", remaining: 2, completed: 0 };
  const render = (eventId) => host.domCommit(eventId, {
    title: "Stimulus Tasks",
    body: {
      tag: "body",
      children: [
        { tag: "h1", attrs: { id: "mode" }, children: [`filter:${state.filter}`] },
        { tag: "span", attrs: { id: "remaining" }, children: [String(state.remaining)] },
        { tag: "button", attrs: { id: "filter-active" }, children: ["Active"] },
        { tag: "button", attrs: { id: "complete-top" }, children: ["Done Top"] },
      ],
    },
  });
  return { state, render };
}
""",
    },
    {
        "idx": 2, "slug": "vuejs/petite-vue", "lic": "MIT",
        "exts": (".ts", ".js"), "prefs": ("src/",),
        "subtrack": "petite_vue_reactive_cart",
        "events": [
            {"eventId": "ev0", "kind": "playwright_action", "name": "navigate", "arguments": {"path": "index.html"}},
            {"eventId": "ev1", "kind": "playwright_action", "name": "click", "arguments": {"selector": "#add-item"}},
            {"eventId": "ev2", "kind": "playwright_action", "name": "click", "arguments": {"selector": "#apply-promo"}},
        ],
        "initial_local": {},
        "declared": ["code.load", "context.handover", "dom.commit", "event.recv", "storage.localSet", "storage.sessionSet"],
        "calls": [
            ("event.recv", {"timeoutMs": 5000}),
            ("dom.commit", {"eventId": "ev0", "state": {"title": "Petite Cart", "body": {"tag": "body", "children": [
                {"tag": "span", "attrs": {"id": "qty"}, "children": ["1"]},
                {"tag": "span", "attrs": {"id": "total"}, "children": ["25"]},
                {"tag": "button", "attrs": {"id": "add-item"}, "children": ["+1"]},
                {"tag": "button", "attrs": {"id": "apply-promo"}, "children": ["Promo -10"]},
            ]}}}),
            ("event.recv", {"timeoutMs": 5000}),
            ("storage.sessionSet", {"key": "cart_qty", "value": "2"}),
            ("dom.commit", {"eventId": "ev1", "state": {"title": "Petite Cart", "body": {"tag": "body", "children": [
                {"tag": "span", "attrs": {"id": "qty"}, "children": ["2"]},
                {"tag": "span", "attrs": {"id": "total"}, "children": ["50"]},
                {"tag": "button", "attrs": {"id": "add-item"}, "children": ["+1"]},
                {"tag": "button", "attrs": {"id": "apply-promo"}, "children": ["Promo -10"]},
            ]}}}),
            ("event.recv", {"timeoutMs": 5000}),
            ("storage.localSet", {"key": "promo_applied", "value": "SAVE10"}),
            ("dom.commit", {"eventId": "ev2", "state": {"title": "Petite Cart", "body": {"tag": "body", "children": [
                {"tag": "span", "attrs": {"id": "qty"}, "children": ["2"]},
                {"tag": "span", "attrs": {"id": "total"}, "children": ["40"]},
                {"tag": "button", "attrs": {"id": "add-item"}, "children": ["+1"]},
                {"tag": "button", "attrs": {"id": "apply-promo"}, "children": ["Promo -10"]},
            ]}}}),
        ],
        "expected_return": {"qty": 2, "total": 40, "promo": "SAVE10"},
        "app_code": """// Petite-Vue reactive Shopping Cart
// Unit price = 25, initial qty = 1, discount = 0.
// ev0 navigate: commit initial DOM (#qty="1", #total="25").
// ev1 click #add-item: qty=2, total=50, sessionStorage.setItem("cart_qty", "2"), commit DOM.
// ev2 click #apply-promo: discount=10, total=40, localStorage.setItem("promo_applied", "SAVE10"), commit DOM.
// Return {qty: 2, total: 40, promo: "SAVE10"}.
export function CartStore() {
  return {
    qty: 1,
    unitPrice: 25,
    discount: 0,
    get total() { return this.qty * this.unitPrice - this.discount; },
  };
}
""",
    },
    {
        "idx": 3, "slug": "WebReflection/uhtml", "lic": "ISC",
        "exts": (".js",), "prefs": ("esm/", "cjs/", "test/"),
        "subtrack": "uhtml_tabbed_draft_form",
        "events": [
            {"eventId": "ev0", "kind": "playwright_action", "name": "navigate", "arguments": {"path": "index.html"}},
            {"eventId": "ev1", "kind": "playwright_action", "name": "click", "arguments": {"selector": "#tab-security"}},
            {"eventId": "ev2", "kind": "playwright_action", "name": "click", "arguments": {"selector": "#save-draft"}},
        ],
        "initial_local": {"draft_status": "clean"},
        "declared": ["code.load", "context.handover", "dom.commit", "event.recv", "storage.localGet", "storage.localSet", "storage.sessionSet"],
        "calls": [
            ("event.recv", {"timeoutMs": 5000}),
            ("storage.localGet", {"key": "draft_status"}),
            ("dom.commit", {"eventId": "ev0", "state": {"title": "uhtml Settings", "body": {"tag": "body", "children": [
                {"tag": "div", "attrs": {"id": "active-tab"}, "children": ["general"]},
                {"tag": "span", "attrs": {"id": "draft-badge"}, "children": ["clean"]},
                {"tag": "button", "attrs": {"id": "tab-security"}, "children": ["Security"]},
                {"tag": "button", "attrs": {"id": "save-draft"}, "children": ["Save"]},
            ]}}}),
            ("event.recv", {"timeoutMs": 5000}),
            ("storage.sessionSet", {"key": "active_tab", "value": "security"}),
            ("dom.commit", {"eventId": "ev1", "state": {"title": "uhtml Settings", "body": {"tag": "body", "children": [
                {"tag": "div", "attrs": {"id": "active-tab"}, "children": ["security"]},
                {"tag": "span", "attrs": {"id": "draft-badge"}, "children": ["clean"]},
                {"tag": "button", "attrs": {"id": "tab-security"}, "children": ["Security"]},
                {"tag": "button", "attrs": {"id": "save-draft"}, "children": ["Save"]},
            ]}}}),
            ("event.recv", {"timeoutMs": 5000}),
            ("storage.localSet", {"key": "draft_status", "value": "saved"}),
            ("dom.commit", {"eventId": "ev2", "state": {"title": "uhtml Settings", "body": {"tag": "body", "children": [
                {"tag": "div", "attrs": {"id": "active-tab"}, "children": ["security"]},
                {"tag": "span", "attrs": {"id": "draft-badge"}, "children": ["saved"]},
                {"tag": "button", "attrs": {"id": "tab-security"}, "children": ["Security"]},
                {"tag": "button", "attrs": {"id": "save-draft"}, "children": ["Save"]},
            ]}}}),
        ],
        "expected_return": {"tab": "security", "draft_status": "saved"},
        "app_code": """// uhtml template-driven Tabbed Settings + Draft Auto-Save
// ev0 navigate: read localStorage.getItem("draft_status") -> "clean", commit initial DOM (#active-tab="general", #draft-badge="clean").
// ev1 click #tab-security: sessionStorage.setItem("active_tab", "security"), update #active-tab="security", commit DOM.
// ev2 click #save-draft: localStorage.setItem("draft_status", "saved"), update #draft-badge="saved", commit DOM.
// Return {tab: "security", draft_status: "saved"}.
export function renderSettings(tab, draftStatus) {
  return { title: "uhtml Settings", tab, draftStatus };
}
""",
    },
)


# =============================================================================
# Mining Drivers for Tracks 15D & 15F
# =============================================================================

def mine_track_15d(
    used_repos: set[str],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Mine Track 15D: 2 single_train + 2 bridge_train + 2 bridge_dev = 6 repos (4 train / 2 dev)."""
    single_train: list[dict[str, Any]] = []
    bridge_train: list[dict[str, Any]] = []
    bridge_dev: list[dict[str, Any]] = []
    logs: list[dict[str, Any]] = []
    print("\n=== [Track 15D] Mining 6 Physics/Circuit/EDA/Geometry/Render Surrogate Tasks (4 train / 2 dev) ===", flush=True)

    # 15D-01 (train, single, mmp/pbrt-v4)
    slug = "mmp/pbrt-v4"
    tid = f"s15-w15-t15d-01-cpp-{slug_id(slug).replace('_', '-')}"
    with sparse_clone_wave15_repo(
        slug, "Apache-2.0", exts=(".cpp", ".h"), preferred_prefixes=("src/pbrt/shapes/", "src/pbrt/bxdfs/", "src/pbrt/"),
        min_files=2, max_files=4, used_repos=used_repos,
    ) as (collected, prov, _):
        up_key, up_txt = _first_upstream_snippet(collected)
        cpp_src, expected, neg = _run_15d_01_pbrt_cpp()
        sys_p = (
            "You are a physically-based rendering and computational geometry surrogate engine. "
            "Execute the ray-surface intersection and Schlick-Fresnel / Lambertian shading kernel faithfully "
            "and return ONLY the exact JSON result rounded to 4 decimal places inside a ```json ... ``` block."
        )
        usr_p = (
            f"Execute this PBR ray-sphere intersection & shading kernel grounded in real OSS `{slug}` "
            f"(`{prov['license']}`, commit `{prov['commit_sha'][:10]}`).\n\n"
            f"### Real Upstream OSS Context (`{up_key}`)\n```cpp\n{up_txt}\n```\n\n"
            f"### Rendering Kernel to Execute\n```cpp\n{cpp_src.strip()}\n```\n\n"
            "Return ONLY the exact JSON object printed to stdout inside a ```json ... ``` code block."
        )
        row, st = verify_single_json_task(
            row_id=tid, split="train", track=TRACK15D_NAME, subtrack="pbrt_ray_sphere_fresnel_surrogate",
            operator="physics_circuit_render_surrogate", language="cpp",
            prov=prov, sys_prompt=sys_p, user_prompt=usr_p, expected=expected, neg_output=neg, float_tol=1e-3,
        )
        single_train.append(row)
        used_repos.add(normalize_repo_url(slug))
        logs.append(st)
        print(f"  [15D 01/06] train {tid:46s} lic={prov['license']:12s} GOLD=PASS NEG=REJECT RSS={rss_mib():.0f}MiB", flush=True)
    gc.collect()

    # 15D-02 (train, single, rdkit/rdkit)
    slug = "rdkit/rdkit"
    tid = f"s15-w15-t15d-02-python-{slug_id(slug).replace('_', '-')}"
    with sparse_clone_wave15_repo(
        slug, "BSD-3-Clause", exts=(".cpp", ".h", ".py"), preferred_prefixes=("Code/GraphMol/", "rdkit/Chem/"),
        min_files=2, max_files=4, used_repos=used_repos,
    ) as (collected, prov, _):
        up_key, up_txt = _first_upstream_snippet(collected)
        spec_md, expected, neg = _run_15d_02_rdkit_molgraph()
        sys_p = (
            "You are a chemoinformatics and molecular-graph physics surrogate engine. "
            "Compute exact valence, ring perception, topological distance indices, and circular fingerprint invariants "
            "and return ONLY the exact JSON object inside a ```json ... ``` code block."
        )
        usr_p = (
            f"Compute the molecular graph surrogate descriptors grounded in real OSS `{slug}` "
            f"(`{prov['license']}`, commit `{prov['commit_sha'][:10]}`).\n\n"
            f"### Real Upstream OSS Context (`{up_key}`)\n```\n{up_txt}\n```\n\n"
            f"### Molecular Graph Specification\n{spec_md}\n\n"
            "Return ONLY the exact JSON object inside a ```json ... ``` code block."
        )
        row, st = verify_single_json_task(
            row_id=tid, split="train", track=TRACK15D_NAME, subtrack="rdkit_molgraph_descriptor_surrogate",
            operator="physics_circuit_render_surrogate", language="python",
            prov=prov, sys_prompt=sys_p, user_prompt=usr_p, expected=expected, neg_output=neg, float_tol=1e-6,
        )
        single_train.append(row)
        used_repos.add(normalize_repo_url(slug))
        logs.append(st)
        print(f"  [15D 02/06] train {tid:46s} lic={prov['license']:12s} GOLD=PASS NEG=REJECT RSS={rss_mib():.0f}MiB", flush=True)
    gc.collect()

    # 15D-03 (train, bridge, KiCad/kicad-source-mirror + LIVE ngspice-45.2)
    slug = "KiCad/kicad-source-mirror"
    tid = f"s15-w15-t15d-03-python-{slug_id(slug).replace('_', '-')}"
    with sparse_clone_wave15_repo(
        slug, "GPL-3.0", exts=(".cpp", ".h"), preferred_prefixes=("eeschema/sim/", "common/"),
        min_files=2, max_files=4, used_repos=used_repos,
    ) as (collected, prov, _):
        up_key, up_txt = _first_upstream_snippet(collected, 500)
        netlist, metrics = _probe_15d_03_ngspice()
        dc_checkpoint = json.dumps({"v_mid": metrics["v_mid"], "v_out": metrics["v_out"], "i_src_ma": metrics["i_src_ma"]}, separators=(",", ":"))
        full_report = json.dumps(metrics, separators=(",", ":"))
        sim_py = (
            f"# KiCad / ngspice RC Ladder Circuit Surrogate ({slug}, {prov['license']})\n"
            "# 1. Read netlist from work/ladder.cir via fs.readText.\n"
            "# 2. Compute DC steady-state v(mid), v(out), |i(v1)| in mA (C1 is open at DC) and write work/dc_op.json.\n"
            "# 3. Compute Thevenin resistance R_th seen by C1, time constant tau_ms = R_th * C1, and v_out_at_1tau = v_out*(1-e^-1).\n"
            "# 4. Write full telemetry JSON to work/spice_report.json and return the metrics dict.\n"
        )
        row, st = record_and_verify_bridge_task(
            row_id=tid, split="train", track=TRACK15D_NAME, subtrack="kicad_ngspice_rc_surrogate_bridge",
            operator="physics_circuit_render_surrogate", language="python",
            prompt=(
                f"Execute the circuit surrogate workflow in `sim.py` grounded in real OSS `{slug}` (`{prov['license']}`, "
                f"commit `{prov['commit_sha'][:10]}`). Load `sim.py` via `code.load`, read `work/ladder.cir` via `fs.readText`, "
                "write DC operating-point checkpoint `work/dc_op.json`, write full SPICE surrogate telemetry `work/spice_report.json`, "
                "and return the verified metrics JSON (all floats rounded to 4 decimals). `context.handover` is available."
            ),
            files={"sim.py": sim_py, up_key: up_txt},
            entry="sim.py",
            declared_tools=["code.load", "context.handover", "fs.readText", "fs.writeText"],
            initial_world={"fs": {"work/ladder.cir": netlist}},
            visible_world={"files": ["work/ladder.cir"]},
            calls=[
                ("fs.readText", {"path": "work/ladder.cir"}),
                ("fs.writeText", {"path": "work/dc_op.json", "content": dc_checkpoint}),
                ("fs.writeText", {"path": "work/spice_report.json", "content": full_report}),
            ],
            expected_return=metrics,
            neg_return={**metrics, "v_out": 0.0},
            prov=prov,
            handover_after_idx=1,
            extra_metadata={"native_oracle": "ngspice-45.2"},
        )
        bridge_train.append(row)
        used_repos.add(normalize_repo_url(slug))
        logs.append(st)
        print(f"  [15D 03/06] train {tid:46s} lic={prov['license']:12s} GOLD=PASS NEG=REJECT RSS={rss_mib():.0f}MiB", flush=True)
    gc.collect()

    # 15D-04 (train, bridge, YosysHQ/yosys + LIVE iverilog+vvp)
    slug = "YosysHQ/yosys"
    tid = f"s15-w15-t15d-04-verilog-{slug_id(slug).replace('_', '-')}"
    with sparse_clone_wave15_repo(
        slug, "ISC", exts=(".cc", ".h", ".v"), preferred_prefixes=("kernel/", "passes/opt/", "frontends/verilog/"),
        min_files=2, max_files=4, used_repos=used_repos,
    ) as (collected, prov, _):
        up_key, up_txt = _first_upstream_snippet(collected, 500)
        rtl_txt, metrics = _probe_15d_04_iverilog()
        mid_trace = json.dumps({"cycles_0_to_3_acc": metrics["acc_trace"][:4]}, separators=(",", ":"))
        full_trace = json.dumps(metrics, separators=(",", ":"))
        sim_v = (
            f"// Yosys / Icarus Verilog RTL Waveform Surrogate ({slug}, {prov['license']})\n"
            "// 1. Read rtl/sat_acc_fsm.v via fs.readText.\n"
            "// 2. Trace synchronous posedge clk after rst=0 for the 7 stimulus cycles:\n"
            "//    (op=01,din=6), (01,7), (01,5), (10,4), (11,9), (10,12), (01,10).\n"
            "// 3. Write first-4-cycle acc checkpoint to rtl/mid_wave.json, then full waveform to rtl/wave.json.\n"
            "// 4. Return the full waveform JSON object.\n"
        )
        row, st = record_and_verify_bridge_task(
            row_id=tid, split="train", track=TRACK15D_NAME, subtrack="yosys_iverilog_rtl_waveform_bridge",
            operator="physics_circuit_render_surrogate", language="verilog",
            prompt=(
                f"Execute the RTL waveform surrogate workflow in `runner.v` grounded in real OSS `{slug}` (`{prov['license']}`, "
                f"commit `{prov['commit_sha'][:10]}`). Read `rtl/sat_acc_fsm.v`, commit mid-trace `rtl/mid_wave.json`, "
                "commit complete 7-cycle trace `rtl/wave.json`, and return the waveform metrics JSON."
            ),
            files={"runner.v": sim_v, up_key: up_txt},
            entry="runner.v",
            declared_tools=["code.load", "context.handover", "fs.readText", "fs.writeText"],
            initial_world={"fs": {"rtl/sat_acc_fsm.v": rtl_txt}},
            visible_world={"files": ["rtl/sat_acc_fsm.v"]},
            calls=[
                ("fs.readText", {"path": "rtl/sat_acc_fsm.v"}),
                ("fs.writeText", {"path": "rtl/mid_wave.json", "content": mid_trace}),
                ("fs.writeText", {"path": "rtl/wave.json", "content": full_trace}),
            ],
            expected_return=metrics,
            neg_return={**metrics, "final_acc": 99},
            prov=prov,
            handover_after_idx=1,
            extra_metadata={"native_oracle": "iverilog+vvp"},
        )
        bridge_train.append(row)
        used_repos.add(normalize_repo_url(slug))
        logs.append(st)
        print(f"  [15D 04/06] train {tid:46s} lic={prov['license']:12s} GOLD=PASS NEG=REJECT RSS={rss_mib():.0f}MiB", flush=True)
    gc.collect()

    # 15D-05 (dev, bridge, libigl/libigl + LIVE trimesh)
    slug = "libigl/libigl"
    tid = f"s15-w15-t15d-05-python-{slug_id(slug).replace('_', '-')}"
    with sparse_clone_wave15_repo(
        slug, "MPL-2.0", exts=(".h", ".cpp"), preferred_prefixes=("include/igl/",),
        min_files=2, max_files=4, used_repos=used_repos,
    ) as (collected, prov, _):
        up_key, up_txt = _first_upstream_snippet(collected, 500)
        obj_txt, metrics = _probe_15d_05_trimesh()
        topo_json = json.dumps({"euler_number": metrics["euler_number"], "is_watertight": metrics["is_watertight"]}, separators=(",", ":"))
        full_json = json.dumps(metrics, separators=(",", ":"))
        geom_py = (
            f"# libigl / trimesh 3D Mesh Topology & Signed Distance Surrogate ({slug}, {prov['license']})\n"
            "# 1. Read mesh/prism.obj via fs.readText.\n"
            "# 2. Write topological invariants {euler_number, is_watertight} to mesh/topo.json.\n"
            "# 3. Compute exact volume, surface_area, centroid, and standard SDF (negative inside, positive outside)\n"
            "#    at query points [[1,0,0], [5,0,0], [1,4,0]].\n"
            "# 4. Write full report to mesh/sdf_report.json and return the metrics dict.\n"
        )
        row, st = record_and_verify_bridge_task(
            row_id=tid, split="dev", track=TRACK15D_NAME, subtrack="libigl_trimesh_sdf_surrogate_bridge",
            operator="physics_circuit_render_surrogate", language="python",
            prompt=(
                f"Execute the 3D mesh geometry & SDF surrogate workflow in `geom.py` grounded in real OSS `{slug}` "
                f"(`{prov['license']}`, commit `{prov['commit_sha'][:10]}`). Read `mesh/prism.obj`, commit topology "
                "`mesh/topo.json`, commit full geometry/SDF report `mesh/sdf_report.json`, and return the verified metrics JSON."
            ),
            files={"geom.py": geom_py, up_key: up_txt},
            entry="geom.py",
            declared_tools=["code.load", "context.handover", "fs.readText", "fs.writeText"],
            initial_world={"fs": {"mesh/prism.obj": obj_txt}},
            visible_world={"files": ["mesh/prism.obj"]},
            calls=[
                ("fs.readText", {"path": "mesh/prism.obj"}),
                ("fs.writeText", {"path": "mesh/topo.json", "content": topo_json}),
                ("fs.writeText", {"path": "mesh/sdf_report.json", "content": full_json}),
            ],
            expected_return=metrics,
            neg_return={**metrics, "volume": -1.0},
            prov=prov,
            handover_after_idx=1,
            extra_metadata={"native_oracle": "trimesh"},
        )
        bridge_dev.append(row)
        used_repos.add(normalize_repo_url(slug))
        logs.append(st)
        print(f"  [15D 05/06] dev   {tid:46s} lic={prov['license']:12s} GOLD=PASS NEG=REJECT RSS={rss_mib():.0f}MiB", flush=True)
    gc.collect()

    # 15D-06 (dev, bridge, RobotLocomotion/drake + LIVE numpy FK/Jacobian/contact)
    slug = "RobotLocomotion/drake"
    tid = f"s15-w15-t15d-06-python-{slug_id(slug).replace('_', '-')}"
    with sparse_clone_wave15_repo(
        slug, "BSD-3-Clause", exts=(".h", ".cc", ".py"), preferred_prefixes=("multibody/plant/", "multibody/tree/"),
        min_files=2, max_files=4, used_repos=used_repos,
    ) as (collected, prov, _):
        up_key, up_txt = _first_upstream_snippet(collected, 500)
        cfg_txt, metrics = _probe_15d_06_drake_kinematics()
        fk_json = json.dumps({"ee_pos": metrics["ee_pos"], "ee_theta_rad": metrics["ee_theta_rad"]}, separators=(",", ":"))
        full_json = json.dumps(metrics, separators=(",", ":"))
        robot_py = (
            f"# Drake 3-DOF Planar Manipulator Kinematics & Contact Surrogate ({slug}, {prov['license']})\n"
            "# 1. Read robot/arm.json via fs.readText (link_lengths, joint_angles_rad, wall_x, stiffness_n_per_m).\n"
            "# 2. Compute planar forward kinematics ee_pos=[x,y] and ee_theta_rad=q0+q1+q2, write robot/fk.json.\n"
            "# 3. Compute 2x3 positional Jacobian J, Yoshikawa manipulability sqrt(det(J J^T)), wall penetration\n"
            "#    max(0, x - wall_x), restoring normal force f=[-k*pen, 0], and joint torques tau = J^T f.\n"
            "# 4. Write full telemetry to robot/contact.json and return metrics (all floats rounded to 4 decimals).\n"
        )
        row, st = record_and_verify_bridge_task(
            row_id=tid, split="dev", track=TRACK15D_NAME, subtrack="drake_kinematics_contact_bridge",
            operator="physics_circuit_render_surrogate", language="python",
            prompt=(
                f"Execute the 3-DOF planar manipulator kinematics & penalty-contact workflow in `robot.py` grounded in "
                f"real OSS `{slug}` (`{prov['license']}`, commit `{prov['commit_sha'][:10]}`). Read `robot/arm.json`, "
                "write FK checkpoint `robot/fk.json`, write contact telemetry `robot/contact.json`, and return the verified metrics JSON."
            ),
            files={"robot.py": robot_py, up_key: up_txt},
            entry="robot.py",
            declared_tools=["code.load", "context.handover", "fs.readText", "fs.writeText"],
            initial_world={"fs": {"robot/arm.json": cfg_txt}},
            visible_world={"files": ["robot/arm.json"]},
            calls=[
                ("fs.readText", {"path": "robot/arm.json"}),
                ("fs.writeText", {"path": "robot/fk.json", "content": fk_json}),
                ("fs.writeText", {"path": "robot/contact.json", "content": full_json}),
            ],
            expected_return=metrics,
            neg_return={**metrics, "manipulability": 99.0},
            prov=prov,
            handover_after_idx=1,
            extra_metadata={"native_oracle": "numpy_fk_jacobian"},
        )
        bridge_dev.append(row)
        used_repos.add(normalize_repo_url(slug))
        logs.append(st)
        print(f"  [15D 06/06] dev   {tid:46s} lic={prov['license']:12s} GOLD=PASS NEG=REJECT RSS={rss_mib():.0f}MiB", flush=True)
    gc.collect()

    return single_train, bridge_train, bridge_dev, logs


def mine_track_15f(
    used_repos: set[str],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Mine Track 15F: 6 train / 0 dev upkeep (3 browser DOM bridge_train + 3 stack/array VM single_train)."""
    bridge_train: list[dict[str, Any]] = []
    single_train: list[dict[str, Any]] = []
    logs: list[dict[str, Any]] = []
    print("\n=== [Track 15F] Mining 6 Fresh 1-Epoch Upkeep Tasks (3 Browser DOM + 3 Stack/Array VM, 6 train / 0 dev) ===", flush=True)

    # Part 1: 3 Fresh Real-OSS Browser DOM Reactive Apps -> bridge_train
    for sp in BROWSER_15F_SPECS:
        slug = sp["slug"]
        tid = f"s15-w15-t15f-{sp['idx']:02d}-browser-{slug_id(slug).replace('_', '-')}"
        with sparse_clone_wave15_repo(
            slug, sp["lic"], exts=sp["exts"], preferred_prefixes=sp["prefs"],
            min_files=2, max_files=4, used_repos=used_repos,
        ) as (collected, prov, _):
            up_key, up_txt = _first_upstream_snippet(collected, 600)
            initial_world = {
                "browser": {
                    "local": dict(sp["initial_local"]),
                    "session": {},
                    "dom": {"title": "Blank", "body": {"tag": "body", "children": []}},
                },
                "events": sp["events"],
            }
            visible_world = {
                "browser": {"local": dict(sp["initial_local"]), "session": {}},
                "eventCount": len(sp["events"]),
            }
            prompt = (
                f"Execute the reactive browser UI application in `app.js` grounded in real OSS `{slug}` "
                f"(`{prov['license']}`, commit `{prov['commit_sha'][:10]}`). Load `app.js` via `code.load`, "
                "poll incoming browser events with `event.recv`, synchronize `storage.local*`/`storage.session*`, "
                "commit canonical DOM snapshots via `dom.commit` (using `{eventId, state: {title, body: {tag: 'body', children: [...]}}}`), "
                "and return the final state JSON. `context.handover` is enabled."
            )
            row, st = record_and_verify_bridge_task(
                row_id=tid, split="train", track=TRACK15F_NAME, subtrack=sp["subtrack"],
                operator="browser_reactive_dom_upkeep", language="javascript",
                prompt=prompt,
                files={"app.js": sp["app_code"], up_key: up_txt},
                entry="app.js",
                declared_tools=sp["declared"],
                initial_world=initial_world,
                visible_world=visible_world,
                calls=sp["calls"],
                expected_return=sp["expected_return"],
                neg_return={"__wrong_browser__": True},
                prov=prov,
                handover_after_idx=4,
                extra_metadata={"dom_schema_canonical": True},
            )
            bridge_train.append(row)
            used_repos.add(normalize_repo_url(slug))
            logs.append(st)
            print(f"  [15F {sp['idx']:02d}/06] train {tid:46s} lic={prov['license']:12s} GOLD=PASS NEG=REJECT RSS={rss_mib():.0f}MiB", flush=True)
        gc.collect()

    # Part 2: 3 Fresh Real-OSS Stack / Array / Concatenative VMs -> single_train
    # 15F-04: PostScript (`ArtifexSoftware/ghostpdl`, live `/usr/bin/gs`)
    slug = "ArtifexSoftware/ghostpdl"
    tid = f"s15-w15-t15f-04-postscript-{slug_id(slug).replace('_', '-')}"
    with sparse_clone_wave15_repo(
        slug, "AGPL-3.0", exts=(".ps", ".c", ".h"), preferred_prefixes=("Resource/Init/", "psi/"),
        min_files=2, max_files=4, used_repos=used_repos,
    ) as (collected, prov, _):
        up_key, up_txt = _first_upstream_snippet(collected, 550)
        ps_prog, expected, neg = _run_15f_04_postscript_gs()
        sys_p = (
            "You are a PostScript stack/dictionary-machine execution engine. "
            "Trace the PostScript operand stack, dictionary definitions, `for` loops, and array mutations exactly, "
            "and return ONLY the exact JSON printed by the program inside a single ```json ... ``` code block."
        )
        usr_p = (
            f"Execute this PostScript program grounded in real OSS `{slug}` (`{prov['license']}`, "
            f"commit `{prov['commit_sha'][:10]}`).\n\n"
            f"### Real Upstream OSS Context (`{up_key}`)\n```\n{up_txt}\n```\n\n"
            f"### PostScript Program\n```postscript\n{ps_prog.strip()}\n```\n\n"
            "Return ONLY the exact JSON object printed to stdout inside a ```json ... ``` code block."
        )
        row, st = verify_single_json_task(
            row_id=tid, split="train", track=TRACK15F_NAME, subtrack="postscript_ghostpdl_stack_vm",
            operator="stack_array_vm_upkeep", language="postscript",
            prov=prov, sys_prompt=sys_p, user_prompt=usr_p, expected=expected, neg_output=neg,
            extra_metadata={"native_oracle": "ghostscript"},
        )
        single_train.append(row)
        used_repos.add(normalize_repo_url(slug))
        logs.append(st)
        print(f"  [15F 04/06] train {tid:46s} lic={prov['license']:12s} GOLD=PASS NEG=REJECT RSS={rss_mib():.0f}MiB", flush=True)
    gc.collect()

    # 15F-05: Forth (`nornagon/jonesforth`, live `gforth`)
    slug = "nornagon/jonesforth"
    tid = f"s15-w15-t15f-05-forth-{slug_id(slug).replace('_', '-')}"
    with sparse_clone_wave15_repo(
        slug, "Unlicense", exts=(".f", ".S", ".s"), preferred_prefixes=("jonesforth",),
        min_files=2, max_files=3, used_repos=used_repos,
    ) as (collected, prov, _):
        up_key, up_txt = _first_upstream_snippet(collected, 550)
        f_prog, expected, neg = _run_15f_05_forth_gforth()
        sys_p = (
            "You are an ANS Forth dual-stack VM execution engine. "
            "Trace the parameter stack, return stack (`>R`, `R@`, `R>`), `DO ... LOOP`, and `CREATE/CELLS/!/@` memory "
            "cells faithfully, and return ONLY the exact JSON printed by the program inside a ```json ... ``` block."
        )
        usr_p = (
            f"Execute this Forth program grounded in real OSS `{slug}` (`{prov['license']}`, "
            f"commit `{prov['commit_sha'][:10]}`).\n\n"
            f"### Real Upstream OSS Context (`{up_key}`)\n```\n{up_txt}\n```\n\n"
            f"### Forth Program\n```forth\n{f_prog.strip()}\n```\n\n"
            "Return ONLY the exact JSON object printed to stdout inside a ```json ... ``` code block."
        )
        row, st = verify_single_json_task(
            row_id=tid, split="train", track=TRACK15F_NAME, subtrack="forth_jonesforth_dual_stack_vm",
            operator="stack_array_vm_upkeep", language="forth",
            prov=prov, sys_prompt=sys_p, user_prompt=usr_p, expected=expected, neg_output=neg,
            extra_metadata={"native_oracle": "gforth"},
        )
        single_train.append(row)
        used_repos.add(normalize_repo_url(slug))
        logs.append(st)
        print(f"  [15F 05/06] train {tid:46s} lic={prov['license']:12s} GOLD=PASS NEG=REJECT RSS={rss_mib():.0f}MiB", flush=True)
    gc.collect()

    # 15F-06: BQN (`mlochbaum/BQN`, live `node` + upstream `docs/bqn.js`!)
    slug = "mlochbaum/BQN"
    tid = f"s15-w15-t15f-06-bqn-{slug_id(slug).replace('_', '-')}"
    with sparse_clone_wave15_repo(
        slug, "ISC", exts=(".bqn", ".js"), preferred_prefixes=("docs/bqn.js", "src/"),
        min_files=2, max_files=4, used_repos=used_repos, keep_checkout_dir=True,
    ) as (collected, prov, rdir):
        assert rdir is not None
        # Ensure docs/bqn.js is checked out in rdir
        if not (rdir / "docs" / "bqn.js").is_file():
            subprocess.run(
                ["git", "-C", str(rdir), "sparse-checkout", "add", "docs/bqn.js"],
                check=True, capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=45,
            )
            subprocess.run(
                ["git", "-C", str(rdir), "checkout"],
                check=True, capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=45,
            )
        up_key, up_txt = _first_upstream_snippet(collected, 550)
        bqn_txt, expected, neg = _run_15f_06_bqn_node(rdir)
        sys_p = (
            "You are a BQN array-programming language execution engine. "
            "Evaluate BQN right-to-left expressions with folds (`´`), scans (`` ` ``), reshapes (`⥊`), "
            "cells (`˘`), swap (`˜`), replicate/filter, and reverses (`⌽`) accurately, and return ONLY "
            "the exact JSON object mapping each named expression to its evaluated value inside ```json ... ```."
        )
        usr_p = (
            f"Evaluate these BQN array expressions grounded in real OSS `{slug}` (`{prov['license']}`, "
            f"commit `{prov['commit_sha'][:10]}`).\n\n"
            f"### Real Upstream OSS Context (`{up_key}`)\n```\n{up_txt}\n```\n\n"
            "### BQN Quick Reference\n"
            "- Right-to-left evaluation; `‿` forms a 1D list (`1‿2‿3`).\n"
            "- `F´ x` right fold; `F` ` x` scan (running fold); `a⥊b` reshape; `F˘` apply `F` to major cells (rows).\n"
            "- `˜` commutes arguments (`a -˜ b` = `b - a`; monadic `×˜ x` = `x × x`).\n"
            "- `mask/ x` replicate/filter (keeps elements where mask is 1); `⌽ x` reverse; `⌈` max.\n\n"
            f"### BQN Expressions to Evaluate\n```bqn\n{bqn_txt}\n```\n\n"
            "Return ONLY the exact JSON object with keys `vec_sum`, `prefix_sums`, `paired_diffs`, `filtered_sq`, "
            "`dot_prod`, `reverse_scan_max` inside a ```json ... ``` code block."
        )
        row, st = verify_single_json_task(
            row_id=tid, split="train", track=TRACK15F_NAME, subtrack="bqn_array_combinator_vm",
            operator="stack_array_vm_upkeep", language="bqn",
            prov=prov, sys_prompt=sys_p, user_prompt=usr_p, expected=expected, neg_output=neg,
            extra_metadata={"native_oracle": "mlochbaum/BQN/docs/bqn.js"},
        )
        single_train.append(row)
        used_repos.add(normalize_repo_url(slug))
        logs.append(st)
        print(f"  [15F 06/06] train {tid:46s} lic={prov['license']:12s} GOLD=PASS NEG=REJECT RSS={rss_mib():.0f}MiB", flush=True)
    gc.collect()

    return bridge_train, single_train, logs
