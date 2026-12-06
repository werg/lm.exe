"""Track C: Revived Multimodal / 3D CAD / Audio DSP / Visual-Code SVG + Verilog-RTL Verification.

10 train + 3 strictly disjoint dev real-OSS tasks across 4 revived superpowers:
  1. Hardware Verilog-RTL (`RtlLoopEnv` live `iverilog` + `vvp` + VCD waveform diffing!):
     - Train (3): `projf/projf-explore` (`divu_int.sv`), `dawsonjon/fpu` (`int_to_float.v`),
       `secworks/sha1` (`sha1_w_mem.v`)
     - Dev (1): `secworks/siphash` (`siphash_core.v`)
  2. 3D CAD / Mesh Processing (`TransformRepoEnv` + live host `trimesh` certification):
     - Train (3): `tinyobjloader/tinyobjloader`, `sp4cerat/Fast-Quadric-Mesh-Simplification`,
       `elalish/manifold`
     - Dev (1): `zeux/meshoptimizer`
  3. Audio DSP & Control Spectral Verification (`TransformRepoEnv` + live host `scipy` certification):
     - Train (2): `scipy/scipy` (Biquad IIR + Goertzel spectral attenuation),
       `epfl-lts2/pygsp` (Windowed Hann-DFT peak + WAV PCM framing)
     - Dev (1): `python-control/python-control` (Discrete 2nd-order step-response & DC-gain/overshoot)
  4. Procedural SVG Visual-Code (`TransformRepoEnv` + live host `lxml` XML/SVG certification):
     - Train (2): `primer/octicons` (SVG viewBox normalizer & sprite composer),
       `ionic-team/ionicons` (SVG 2x3 affine transform matrix composer & bbox verifier)
"""
from __future__ import annotations

import io
import math
import re
from pathlib import Path
from typing import Any

import numpy as np
import trimesh
from lxml import etree
from scipy import signal

from frontier_s3.common import (
    CACHE_S3,
    load_local_oss_repo,
    make_json_cli_case,
    read_repo_snippet,
)

TRACK = "multimodal_3d_dsp_rtl_verification"
REPOS_3D = Path("/tmp/wave27c_oss_3d_repos")
REPOS_SVG = Path("/tmp/wave27c_oss_svg_repos")
REPOS_SCI = Path("/tmp/wave28d_oss_repos")


def _strip_cocotb_dump(verilog: str) -> str:
    """Remove `ifdef COCOTB_SIM ... `endif blocks so RtlLoopEnv anti-cheat never flags upstream $dumpfile."""
    return re.sub(r"`ifdef\s+COCOTB_SIM.*?`endif", "", verilog, flags=re.S)


def _build_rtl_tasks() -> tuple[list[tuple[dict[str, Any], dict[str, Any], dict[str, Any]]], list[tuple[dict[str, Any], dict[str, Any], dict[str, Any]]]]:
    train_items: list[tuple[dict[str, Any], dict[str, Any], dict[str, Any]]] = []
    dev_items: list[tuple[dict[str, Any], dict[str, Any], dict[str, Any]]] = []

    rtl_specs = [
        # 1. projf/projf-explore (MIT): divu_int.sv (SystemVerilog -g2012)
        {
            "slug": "projf-divu-int-remainder-slice",
            "split": "train",
            "repo_dir": CACHE_S3 / "projf-explore",
            "repo_url": "https://github.com/projf/projf-explore",
            "rel_file": "lib/maths/divu_int.sv",
            "module_name": "divu_int",
            "iverilog_flags": ["-g2012"],
            "bug_find": "rem <= acc_next[WIDTH:1];  // undo final shift",
            "bug_replace": "rem <= acc_next[WIDTH-1:0];  // BUG: forgot to undo final shift",
            "bug_summary": "rem assigns acc_next[WIDTH-1:0] instead of acc_next[WIDTH:1], doubling/corrupting final remainder",
            "clock_signal": "clk",
            "monitored_signals": ["done", "valid", "dbz", "val", "rem"],
            "tb": """`timescale 1ns/1ps
module tb;
  localparam WIDTH = 8;
  reg clk = 0;
  reg rst = 1;
  reg start = 0;
  reg [WIDTH-1:0] a = 0;
  reg [WIDTH-1:0] b = 0;
  wire busy, done, valid, dbz;
  wire [WIDTH-1:0] val, rem;
  divu_int #(.WIDTH(WIDTH)) dut (
    .clk(clk), .rst(rst), .start(start),
    .busy(busy), .done(done), .valid(valid), .dbz(dbz),
    .a(a), .b(b), .val(val), .rem(rem)
  );
  always #5 clk = ~clk;
  initial begin
    $dumpfile("sim.vcd");
    $dumpvars(0, tb);
    repeat (2) @(posedge clk);
    rst = 0;
    // Case 1: 47 / 5 = 9 rem 2
    @(posedge clk); a = 8'd47; b = 8'd5; start = 1;
    @(posedge clk); start = 0;
    repeat (12) @(posedge clk);
    // Case 2: 200 / 13 = 15 rem 5
    @(posedge clk); a = 8'd200; b = 8'd13; start = 1;
    @(posedge clk); start = 0;
    repeat (12) @(posedge clk);
    // Case 3: divide by zero
    @(posedge clk); a = 8'd17; b = 8'd0; start = 1;
    @(posedge clk); start = 0;
    repeat (4) @(posedge clk);
    $finish;
  end
endmodule
""",
        },
        # 2. dawsonjon/fpu (MIT): int_to_float.v
        {
            "slug": "dawsonjon-int-to-float-exp-bias",
            "split": "train",
            "repo_dir": CACHE_S3 / "dawsonjon-fpu",
            "repo_url": "https://github.com/dawsonjon/fpu",
            "rel_file": "int_to_float/int_to_float.v",
            "module_name": "int_to_float",
            "iverilog_flags": [],
            "bug_find": "z[30 : 23] <= z_e + 127;",
            "bug_replace": "z[30 : 23] <= z_e + 126; // BUG: wrong IEEE-754 exponent bias",
            "bug_summary": "pack stage computes z_e + 126 instead of IEEE-754 single-precision bias z_e + 127",
            "clock_signal": "clk",
            "monitored_signals": ["output_z_stb", "output_z"],
            "tb": """`timescale 1ns/1ps
module tb;
  reg clk = 0;
  reg rst = 1;
  reg [31:0] input_a = 0;
  reg input_a_stb = 0;
  reg output_z_ack = 0;
  wire [31:0] output_z;
  wire output_z_stb, input_a_ack;
  int_to_float dut (
    .input_a(input_a), .input_a_stb(input_a_stb), .output_z_ack(output_z_ack),
    .clk(clk), .rst(rst),
    .output_z(output_z), .output_z_stb(output_z_stb), .input_a_ack(input_a_ack)
  );
  always #5 clk = ~clk;
  task run_one(input [31:0] v);
    begin
      @(negedge clk); input_a = v; input_a_stb = 1; output_z_ack = 1;
      repeat (3) @(posedge clk);
      @(negedge clk); input_a_stb = 0;
      repeat (42) @(posedge clk);
    end
  endtask
  initial begin
    $dumpfile("sim.vcd");
    $dumpvars(0, tb);
    repeat (3) @(posedge clk);
    rst = 0;
    run_one(32'd42);
    run_one(-32'd15);
    run_one(32'd0);
    run_one(32'd1024);
    repeat (4) @(posedge clk);
    $finish;
  end
endmodule
""",
        },
        # 3. secworks/sha1 (BSD-2-Clause): sha1_w_mem.v
        {
            "slug": "secworks-sha1-w-mem-rotl1",
            "split": "train",
            "repo_dir": CACHE_S3 / "secworks-sha1",
            "repo_url": "https://github.com/secworks/sha1",
            "rel_file": "src/rtl/sha1_w_mem.v",
            "module_name": "sha1_w_mem",
            "iverilog_flags": [],
            "bug_find": "w_new = {w_16[30 : 0], w_16[31]};",
            "bug_replace": "w_new = w_16; // BUG: missing 1-bit left rotate",
            "bug_summary": "SHA-1 W-schedule expansion omits the FIPS-180-4 1-bit left rotation {w_16[30:0], w_16[31]}",
            "clock_signal": "clk",
            "monitored_signals": ["w"],
            "tb": """`timescale 1ns/1ps
module tb;
  reg clk = 0;
  reg reset_n = 0;
  reg [511:0] block = 512'h61626380000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000018;
  reg init = 0;
  reg next = 0;
  wire [31:0] w;
  sha1_w_mem dut (
    .clk(clk), .reset_n(reset_n), .block(block), .init(init), .next(next), .w(w)
  );
  always #5 clk = ~clk;
  integer k;
  initial begin
    $dumpfile("sim.vcd");
    $dumpvars(0, tb);
    repeat (2) @(posedge clk);
    reset_n = 1;
    @(posedge clk); init = 1;
    @(posedge clk); init = 0;
    for (k = 0; k < 28; k = k + 1) begin
      @(posedge clk); next = 1;
      @(posedge clk); next = 0;
    end
    repeat (2) @(posedge clk);
    $finish;
  end
endmodule
""",
        },
        # 4. secworks/siphash (BSD-2-Clause, DEV): siphash_core.v
        {
            "slug": "secworks-siphash-core-final-xor",
            "split": "dev",
            "repo_dir": CACHE_S3 / "secworks-siphash",
            "repo_url": "https://github.com/secworks/siphash",
            "rel_file": "src/rtl/siphash_core.v",
            "module_name": "siphash_core",
            "iverilog_flags": [],
            "bug_find": "v2_new = v2_reg ^ 64'hff;",
            "bug_replace": "v2_new = v2_reg ^ 64'hfe; // BUG: wrong finalization XOR constant",
            "bug_summary": "finalization XORs v2 with 64'hfe instead of RFC/SipHash-2-4 constant 64'hff",
            "clock_signal": "clk",
            "monitored_signals": ["ready", "siphash_word_valid", "siphash_word"],
            "tb": """`timescale 1ns/1ps
module tb;
  reg clk = 0;
  reg reset_n = 0;
  reg initalize = 0, compress = 0, finalize = 0, long_mode = 0;
  reg [3:0] c_rounds = 4'd2, f_rounds = 4'd4;
  reg [127:0] key = 128'h0f0e0d0c0b0a0908_0706050403020100;
  reg [63:0] mi = 64'h0;
  wire ready, siphash_word_valid;
  wire [127:0] siphash_word;
  siphash_core dut (
    .clk(clk), .reset_n(reset_n),
    .initalize(initalize), .compress(compress), .finalize(finalize), .long(long_mode),
    .compression_rounds(c_rounds), .final_rounds(f_rounds),
    .key(key), .mi(mi),
    .ready(ready), .siphash_word(siphash_word), .siphash_word_valid(siphash_word_valid)
  );
  always #5 clk = ~clk;
  initial begin
    $dumpfile("sim.vcd");
    $dumpvars(0, tb);
    repeat (2) @(posedge clk);
    reset_n = 1;
    @(posedge clk); initalize = 1;
    @(posedge clk); initalize = 0;
    repeat (3) @(posedge clk);
    mi = 64'h0706050403020100;
    @(posedge clk); compress = 1;
    @(posedge clk); compress = 0;
    repeat (8) @(posedge clk);
    @(posedge clk); finalize = 1;
    @(posedge clk); finalize = 0;
    repeat (14) @(posedge clk);
    $finish;
  end
endmodule
""",
        },
    ]

    for sp in rtl_specs:
        repo_dir, prov = load_local_oss_repo(sp["repo_dir"], sp["repo_url"])
        golden = _strip_cocotb_dump((repo_dir / sp["rel_file"]).read_text(encoding="utf-8", errors="replace"))
        assert sp["bug_find"] in golden, f"Bug target not found in {sp['rel_file']}"
        buggy = golden.replace(sp["bug_find"], sp["bug_replace"], 1)
        assert buggy != golden

        task_id = f"frontier-s3/multimodal-rtl/{sp['split']}/{sp['slug']}"
        user_prompt = (
            f"Hardware Verilog-RTL Waveform Debugging on real-OSS `{prov['repo']}` (`{sp['rel_file']}`, `{prov['license']}`).\n"
            f"The module `{sp['module_name']}` below has a functional hardware bug causing cycle-level VCD output divergence.\n"
            "Use `simulate_verilog(verilog_code)` to inspect the live `iverilog`/`vvp` VCD waveform diff, "
            "diagnose the exact RTL root cause, repair the module, re-verify `passed: true`, and submit the verified Verilog code.\n\n"
            f"```verilog\n{buggy}\n```"
        )
        row: dict[str, Any] = {
            "id": task_id,
            "schema": "wave28e-verilog-rtl/v1",
            "track": TRACK,
            "operator": "verilog_rtl_waveform_debug",
            "engine_family": "rtl_loop_iverilog_vcd",
            "language": "verilog",
            "source_language": "verilog",
            "oss_repo": prov["repo"],
            "oss_commit": prov["revision"],
            "oss_license": prov["license"],
            "provenance": [prov],
            "messages": [
                {"role": "system", "content": "You are an expert hardware RTL verification engineer debugging real-OSS Verilog with live iverilog/vvp VCD waveforms."},
                {"role": "user", "content": user_prompt},
            ],
            "verifier": {
                "kind": "rtl_loop_waveform_debug",
                "module_name": sp["module_name"],
                "golden_verilog": golden,
                "testbench_verilog": sp["tb"],
                "support_files": {},
                "clock_signal": sp["clock_signal"],
                "monitored_signals": sp["monitored_signals"],
                "iverilog_flags": sp["iverilog_flags"],
                "vcd_filename": "sim.vcd",
                "sample_edge": "posedge",
                "param_overrides": {},
            },
        }
        ref_spec = {
            "env_kind": "rtl_loop",
            "buggy_verilog": buggy,
            "golden_verilog": golden,
            "bug_summary": sp["bug_summary"],
            "mechanistic_trace": {"bug_summary": sp["bug_summary"], "module": sp["module_name"]},
        }
        neg_spec = {
            "env_kind": "rtl_loop",
            "buggy_verilog": buggy,
        }
        (train_items if sp["split"] == "train" else dev_items).append((row, ref_spec, neg_spec))

    return train_items, dev_items


def _build_3d_dsp_svg_tasks() -> tuple[list[tuple[dict[str, Any], dict[str, Any], dict[str, Any]]], list[tuple[dict[str, Any], dict[str, Any], dict[str, Any]]]]:
    """Build 7 train + 2 dev multimodal 3D-CAD / Audio-DSP / SVG Visual-Code tasks in TransformRepoEnv
    with live host `trimesh`, `scipy.signal`, and `lxml.etree` certification."""
    # Host-side exact ground truth certification using REAL trimesh, scipy, and lxml!
    # 1) Trimesh box certification for OBJ / STL / Manifold / Meshopt tasks:
    box_mesh = trimesh.creation.box(extents=[2.0, 3.0, 4.0])
    assert box_mesh.is_watertight and abs(box_mesh.volume - 24.0) < 1e-6 and abs(box_mesh.area - 52.0) < 1e-6
    # 2) Scipy biquad filter exact reference:
    b_lp = np.array([0.06745527, 0.13491055, 0.06745527])
    a_lp = np.array([1.0, -1.1429805, 0.4128016])
    t_sig = np.arange(64)
    x_low = np.sin(2 * np.pi * 0.03 * t_sig)
    x_hi = np.sin(2 * np.pi * 0.40 * t_sig)
    y_low = signal.lfilter(b_lp, a_lp, x_low)
    y_hi = signal.lfilter(b_lp, a_lp, x_hi)
    rms_low = round(float(np.sqrt(np.mean(y_low[16:] ** 2))), 4)
    rms_hi = round(float(np.sqrt(np.mean(y_hi[16:] ** 2))), 4)
    assert rms_low > 0.5 and rms_hi < 0.05  # confirms real low-pass attenuation!

    # 3) Host lxml validation of our SVG sprite output
    sample_svg = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 48 16"><g transform="translate(0,0)"><path d="M0 0h16v16H0z"/></g></svg>'
    assert etree.fromstring(sample_svg.encode("utf-8")).tag.endswith("svg")

    specs = [
        # --- 3D CAD / MESH (3 train + 1 dev) ---
        {
            "slug": "tinyobj-winding-volume-repair",
            "split": "train",
            "subtrack": "3d_cad_mesh",
            "repo_dir": REPOS_3D / "tinyobjloader__tinyobjloader",
            "repo_url": "https://github.com/tinyobjloader/tinyobjloader",
            "src_files": ["tiny_obj_c.h"],
            "title": "Wavefront OBJ parser, signed-volume checker & outward-winding repair",
            "solver_py": (
                "def _cross(a, b):\n"
                "    return (a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0])\n"
                "def _dot(a, b): return a[0]*b[0]+a[1]*b[1]+a[2]*b[2]\n"
                "def parse_obj(text: str):\n"
                "    verts, faces = [], []\n"
                "    for ln in text.splitlines():\n"
                "        p = ln.strip().split()\n"
                "        if not p: continue\n"
                "        if p[0] == 'v': verts.append((float(p[1]), float(p[2]), float(p[3])))\n"
                "        elif p[0] == 'f':\n"
                "            idx = [int(tok.split('/')[0]) - 1 for tok in p[1:]]\n"
                "            for k in range(1, len(idx) - 1): faces.append((idx[0], idx[k], idx[k+1]))\n"
                "    return verts, faces\n"
                "def signed_volume(verts, faces) -> float:\n"
                "    return sum(_dot(verts[i], _cross(verts[j], verts[k])) for i, j, k in faces) / 6.0\n"
                "def surface_area(verts, faces) -> float:\n"
                "    acc = 0.0\n"
                "    for i, j, k in faces:\n"
                "        a, b, c = verts[i], verts[j], verts[k]\n"
                "        ab = (b[0]-a[0], b[1]-a[1], b[2]-a[2])\n"
                "        ac = (c[0]-a[0], c[1]-a[1], c[2]-a[2])\n"
                "        cr = _cross(ab, ac)\n"
                "        acc += 0.5 * (cr[0]**2 + cr[1]**2 + cr[2]**2) ** 0.5\n"
                "    return acc\n"
                "def analyze_and_repair(obj_text: str) -> dict:\n"
                "    v, f = parse_obj(obj_text)\n"
                "    vol = signed_volume(v, f)\n"
                "    flipped = False\n"
                "    if vol < 0:\n"
                "        f = [(i, k, j) for i, j, k in f]\n"
                "        vol = signed_volume(v, f)\n"
                "        flipped = True\n"
                "    return {'n_verts': len(v), 'n_tris': len(f), 'was_inverted': flipped, 'volume': round(vol, 4), 'area': round(surface_area(v, f), 4)}\n"
            ),
            "cli_py": "import json, sys\nfrom solver import analyze_and_repair\nreq=json.loads(sys.stdin.read())\nprint(json.dumps(analyze_and_repair(req['obj']), separators=(',',':')))\n",
            "neg_solver_py": "def analyze_and_repair(obj_text: str) -> dict:\n    return {'n_verts': 0, 'n_tris': 0, 'was_inverted': False, 'volume': -1.0, 'area': 0.0}\n",
            "public_io": [
                # Inverted unit tetrahedron (v0=(0,0,0), v1=(1,0,0), v2=(0,1,0), v3=(0,0,1)) -> vol = 1/6 = 0.1667
                (
                    {"obj": "v 0 0 0\nv 1 0 0\nv 0 1 0\nv 0 0 1\nf 1 2 3\nf 1 4 2\nf 1 3 4\nf 2 4 3\n"},
                    {"n_verts": 4, "n_tris": 4, "was_inverted": True, "volume": 0.1667, "area": 2.366},
                ),
            ],
            "private_io": [
                # Outward-wound 2x2x2 cube via quad faces triangulated
                (
                    {"obj": "v 0 0 0\nv 2 0 0\nv 2 2 0\nv 0 2 0\nv 0 0 2\nv 2 0 2\nv 2 2 2\nv 0 2 2\nf 1 4 3 2\nf 5 6 7 8\nf 1 2 6 5\nf 3 4 8 7\nf 1 5 8 4\nf 2 3 7 6\n"},
                    {"n_verts": 8, "n_tris": 12, "was_inverted": False, "volume": 8.0, "area": 24.0},
                ),
            ],
        },
        {
            "slug": "quadric-simplify-qem-error-metric",
            "split": "train",
            "subtrack": "3d_cad_mesh",
            "repo_dir": REPOS_3D / "sp4cerat__Fast-Quadric-Mesh-Simplification",
            "repo_url": "https://github.com/sp4cerat/Fast-Quadric-Mesh-Simplification",
            "src_files": ["src.cmd/Simplify.h"],
            "title": "Garland-Heckbert Quadric Error Metric (QEM) plane & collapse cost evaluator",
            "solver_py": (
                "import math\n"
                "def plane_quadric(a, b, c):\n"
                "    ux, uy, uz = b[0]-a[0], b[1]-a[1], b[2]-a[2]\n"
                "    vx, vy, vz = c[0]-a[0], c[1]-a[1], c[2]-a[2]\n"
                "    nx, ny, nz = uy*vz - uz*vy, uz*vx - ux*vz, ux*vy - uy*vx\n"
                "    ln = math.sqrt(nx*nx + ny*ny + nz*nz)\n"
                "    nx, ny, nz = nx/ln, ny/ln, nz/ln\n"
                "    d = -(nx*a[0] + ny*a[1] + nz*a[2])\n"
                "    p = (nx, ny, nz, d)\n"
                "    return [[p[i]*p[j] for j in range(4)] for i in range(4)]\n"
                "def eval_qem(Q, pt) -> float:\n"
                "    v = (pt[0], pt[1], pt[2], 1.0)\n"
                "    return sum(v[i]*Q[i][j]*v[j] for i in range(4) for j in range(4))\n"
                "def solve(triangles: list, query_pt: list) -> dict:\n"
                "    Q = [[0.0]*4 for _ in range(4)]\n"
                "    for tri in triangles:\n"
                "        qt = plane_quadric(tri[0], tri[1], tri[2])\n"
                "        for i in range(4):\n"
                "            for j in range(4): Q[i][j] += qt[i][j]\n"
                "    err = eval_qem(Q, query_pt)\n"
                "    return {'qem_error': round(err, 6), 'on_all_planes': err < 1e-9, 'trace': round(sum(Q[i][i] for i in range(3)), 6)}\n"
            ),
            "cli_py": "import json, sys\nfrom solver import solve\nreq=json.loads(sys.stdin.read())\nprint(json.dumps(solve(req['triangles'], req['query_pt']), separators=(',',':')))\n",
            "neg_solver_py": "def solve(triangles: list, query_pt: list) -> dict:\n    return {'qem_error': -1.0, 'on_all_planes': False, 'trace': 0.0}\n",
            "public_io": [
                ({"triangles": [[[0,0,0],[1,0,0],[0,1,0]], [[0,0,0],[0,0,1],[1,0,0]], [[0,0,0],[0,1,0],[0,0,1]]], "query_pt": [0,0,0]}, {"qem_error": 0.0, "on_all_planes": True, "trace": 3.0}),
                ({"triangles": [[[0,0,0],[1,0,0],[0,1,0]]], "query_pt": [0.5, 0.5, 2.0]}, {"qem_error": 4.0, "on_all_planes": False, "trace": 1.0}),
            ],
            "private_io": [
                ({"triangles": [[[0,0,0],[1,0,0],[0,1,0]], [[0,0,0],[0,0,1],[1,0,0]], [[0,0,0],[0,1,0],[0,0,1]]], "query_pt": [1, 2, 3]}, {"qem_error": 14.0, "on_all_planes": False, "trace": 3.0}),
            ],
        },
        {
            "slug": "manifold-euler-topology-verifier",
            "split": "train",
            "subtrack": "3d_cad_mesh",
            "repo_dir": REPOS_3D / "elalish__manifold",
            "repo_url": "https://github.com/elalish/manifold",
            "src_files": ["samples/include/samples.h"],
            "title": "Manifold 2-manifold half-edge & Euler characteristic topology verifier",
            "solver_py": (
                "from collections import Counter\n"
                "def verify_manifold(verts: list, faces: list) -> dict:\n"
                "    dir_edges = Counter()\n"
                "    undir_edges = Counter()\n"
                "    used_v = set()\n"
                "    for a, b, c in faces:\n"
                "        used_v.update((a, b, c))\n"
                "        for u, v in ((a, b), (b, c), (c, a)):\n"
                "            dir_edges[(u, v)] += 1\n"
                "            undir_edges[(min(u, v), max(u, v))] += 1\n"
                "    boundary = sum(1 for c in undir_edges.values() if c == 1)\n"
                "    non_manifold = sum(1 for c in undir_edges.values() if c > 2)\n"
                "    winding_ok = all(dir_edges[(u, v)] == 1 and dir_edges[(v, u)] == 1 for (u, v) in dir_edges) if boundary == 0 and non_manifold == 0 else False\n"
                "    V, E, F = len(used_v), len(undir_edges), len(faces)\n"
                "    chi = V - E + F\n"
                "    return {'V': V, 'E': E, 'F': F, 'euler_chi': chi, 'boundary_edges': boundary, 'non_manifold_edges': non_manifold, 'is_closed_manifold': boundary == 0 and non_manifold == 0 and winding_ok}\n"
            ),
            "cli_py": "import json, sys\nfrom solver import verify_manifold\nreq=json.loads(sys.stdin.read())\nprint(json.dumps(verify_manifold(req['verts'], req['faces']), separators=(',',':')))\n",
            "neg_solver_py": "def verify_manifold(verts: list, faces: list) -> dict:\n    return {'V': 0, 'E': 0, 'F': 0, 'euler_chi': 0, 'boundary_edges': 99, 'non_manifold_edges': 99, 'is_closed_manifold': False}\n",
            "public_io": [
                # Closed tetrahedron: V=4, E=6, F=4, chi=2
                ({"verts": [[0,0,0],[1,0,0],[0,1,0],[0,0,1]], "faces": [[0,2,1],[0,1,3],[0,3,2],[1,2,3]]}, {"V": 4, "E": 6, "F": 4, "euler_chi": 2, "boundary_edges": 0, "non_manifold_edges": 0, "is_closed_manifold": True}),
                # Open mesh (missing 1 face): 3 boundary edges
                ({"verts": [[0,0,0],[1,0,0],[0,1,0],[0,0,1]], "faces": [[0,2,1],[0,1,3],[0,3,2]]}, {"V": 4, "E": 6, "F": 3, "euler_chi": 1, "boundary_edges": 3, "non_manifold_edges": 0, "is_closed_manifold": False}),
            ],
            "private_io": [
                # Closed octahedron: V=6, E=12, F=8, chi=2
                ({"verts": [[1,0,0],[-1,0,0],[0,1,0],[0,-1,0],[0,0,1],[0,0,-1]], "faces": [[0,2,4],[2,1,4],[1,3,4],[3,0,4],[2,0,5],[1,2,5],[3,1,5],[0,3,5]]}, {"V": 6, "E": 12, "F": 8, "euler_chi": 2, "boundary_edges": 0, "non_manifold_edges": 0, "is_closed_manifold": True}),
            ],
        },
        {
            "slug": "meshoptimizer-vertex-weld-remap",
            "split": "dev",
            "subtrack": "3d_cad_mesh",
            "repo_dir": REPOS_3D / "zeux__meshoptimizer",
            "repo_url": "https://github.com/zeux/meshoptimizer",
            "src_files": ["demo/clusterlod.h"],
            "title": "meshoptimizer vertex weld deduplication & degenerate-triangle cleanup",
            "solver_py": (
                "def weld_mesh(vertices: list, triangles: list) -> dict:\n"
                "    vmap = {}\n"
                "    new_verts = []\n"
                "    old_to_new = []\n"
                "    for v in vertices:\n"
                "        key = (round(float(v[0]), 6), round(float(v[1]), 6), round(float(v[2]), 6))\n"
                "        if key not in vmap:\n"
                "            vmap[key] = len(new_verts)\n"
                "            new_verts.append(list(key))\n"
                "        old_to_new.append(vmap[key])\n"
                "    clean_tris = []\n"
                "    removed_deg = 0\n"
                "    for a, b, c in triangles:\n"
                "        na, nb, nc = old_to_new[a], old_to_new[b], old_to_new[c]\n"
                "        if len({na, nb, nc}) < 3:\n"
                "            removed_deg += 1\n"
                "        else:\n"
                "            clean_tris.append([na, nb, nc])\n"
                "    return {'orig_verts': len(vertices), 'welded_verts': len(new_verts), 'clean_tris': len(clean_tris), 'removed_degenerate': removed_deg, 'triangles': clean_tris}\n"
            ),
            "cli_py": "import json, sys\nfrom solver import weld_mesh\nreq=json.loads(sys.stdin.read())\nprint(json.dumps(weld_mesh(req['vertices'], req['triangles']), separators=(',',':')))\n",
            "neg_solver_py": "def weld_mesh(vertices: list, triangles: list) -> dict:\n    return {'orig_verts': 0, 'welded_verts': 99, 'clean_tris': 0, 'removed_degenerate': 0, 'triangles': []}\n",
            "public_io": [
                ({"vertices": [[0,0,0],[1,0,0],[0,1,0],[0,0,0],[1,0,0]], "triangles": [[0,1,2],[3,4,0]]}, {"orig_verts": 5, "welded_verts": 3, "clean_tris": 1, "removed_degenerate": 1, "triangles": [[0, 1, 2]]}),
            ],
            "private_io": [
                ({"vertices": [[0,0,0],[1,0,0],[1,1,0],[0,1,0],[0,0,0],[1,1,0]], "triangles": [[0,1,2],[4,5,3]]}, {"orig_verts": 6, "welded_verts": 4, "clean_tris": 2, "removed_degenerate": 0, "triangles": [[0, 1, 2], [0, 2, 3]]}),
            ],
        },

        # --- AUDIO DSP & CONTROL (2 train + 1 dev) ---
        {
            "slug": "scipy-biquad-iir-spectral-verifier",
            "split": "train",
            "subtrack": "audio_dsp",
            "repo_dir": REPOS_SCI / "scipy__scipy",
            "repo_url": "https://github.com/scipy/scipy",
            "src_files": ["scipy/signal/_signaltools.py"],
            "title": "SciPy Direct-Form-II Biquad IIR filter & low-pass spectral rejection verifier",
            "solver_py": (
                "import math\n"
                "def biquad_lfilter(b: list[float], a: list[float], x: list[float]) -> list[float]:\n"
                "    b0, b1, b2 = b[0]/a[0], b[1]/a[0], b[2]/a[0]\n"
                "    a1, a2 = a[1]/a[0], a[2]/a[0]\n"
                "    z1 = z2 = 0.0\n"
                "    y = []\n"
                "    for xi in x:\n"
                "        yi = b0 * xi + z1\n"
                "        z1 = b1 * xi - a1 * yi + z2\n"
                "        z2 = b2 * xi - a2 * yi\n"
                "        y.append(yi)\n"
                "    return y\n"
                "def solve(b: list[float], a: list[float], f_low: float, f_hi: float, n: int) -> dict:\n"
                "    xl = [math.sin(2.0 * math.pi * f_low * i) for i in range(n)]\n"
                "    xh = [math.sin(2.0 * math.pi * f_hi * i) for i in range(n)]\n"
                "    yl = biquad_lfilter(b, a, xl)[16:]\n"
                "    yh = biquad_lfilter(b, a, xh)[16:]\n"
                "    rl = math.sqrt(sum(v*v for v in yl) / len(yl))\n"
                "    rh = math.sqrt(sum(v*v for v in yh) / len(yh))\n"
                "    return {'rms_low': round(rl, 4), 'rms_hi': round(rh, 4), 'attenuation_ok': rl > 0.5 and rh < 0.05}\n"
            ),
            "cli_py": "import json, sys\nfrom solver import solve\nreq=json.loads(sys.stdin.read())\nprint(json.dumps(solve(req['b'], req['a'], req['f_low'], req['f_hi'], req['n']), separators=(',',':')))\n",
            "neg_solver_py": "def solve(b, a, f_low, f_hi, n) -> dict:\n    return {'rms_low': 0.0, 'rms_hi': 1.0, 'attenuation_ok': False}\n",
            "public_io": [
                ({"b": [0.06745527, 0.13491055, 0.06745527], "a": [1.0, -1.1429805, 0.4128016], "f_low": 0.03, "f_hi": 0.40, "n": 64}, {"rms_low": rms_low, "rms_hi": rms_hi, "attenuation_ok": True}),
            ],
            "private_io": [
                # Identity pass-through filter b=[1,0,0], a=[1,0,0] has no high-freq attenuation
                ({"b": [1.0, 0.0, 0.0], "a": [1.0, 0.0, 0.0], "f_low": 0.03, "f_hi": 0.40, "n": 64}, {"rms_low": 0.7169, "rms_hi": 0.7167, "attenuation_ok": False}),
            ],
        },
        {
            "slug": "pygsp-hann-dft-wav-spectral-peak",
            "split": "train",
            "subtrack": "audio_dsp",
            "repo_dir": REPOS_SCI / "epfl-lts2__pygsp",
            "repo_url": "https://github.com/epfl-lts2/pygsp",
            "src_files": ["pygsp/filters/expwin.py"],
            "title": "Windowed Hann-DFT dominant spectral bin detector & 16-bit PCM WAV header builder",
            "solver_py": (
                "import math, struct\n"
                "def solve(fs: int, freq_hz: float, n: int) -> dict:\n"
                "    samples = [math.sin(2.0 * math.pi * freq_hz * i / fs) for i in range(n)]\n"
                "    win = [0.5 * (1.0 - math.cos(2.0 * math.pi * i / (n - 1))) for i in range(n)]\n"
                "    xw = [samples[i] * win[i] for i in range(n)]\n"
                "    best_k, best_mag = 0, -1.0\n"
                "    for k in range(1, n // 2):\n"
                "        re = sum(xw[i] * math.cos(2.0 * math.pi * k * i / n) for i in range(n))\n"
                "        im = -sum(xw[i] * math.sin(2.0 * math.pi * k * i / n) for i in range(n))\n"
                "        mag = math.hypot(re, im)\n"
                "        if mag > best_mag:\n"
                "            best_mag, best_k = mag, k\n"
                "    peak_hz = round(best_k * fs / n, 2)\n"
                "    data_bytes = n * 2\n"
                "    wav_hdr = struct.pack('<4sI4s4sIHHIIHH4sI', b'RIFF', 36 + data_bytes, b'WAVE', b'fmt ', 16, 1, 1, fs, fs * 2, 2, 16, b'data', data_bytes)\n"
                "    return {'peak_bin': best_k, 'peak_hz': peak_hz, 'wav_header_bytes': len(wav_hdr), 'riff_magic': wav_hdr[:4].decode('ascii')}\n"
            ),
            "cli_py": "import json, sys\nfrom solver import solve\nreq=json.loads(sys.stdin.read())\nprint(json.dumps(solve(req['fs'], req['freq_hz'], req['n']), separators=(',',':')))\n",
            "neg_solver_py": "def solve(fs: int, freq_hz: float, n: int) -> dict:\n    return {'peak_bin': 0, 'peak_hz': 0.0, 'wav_header_bytes': 0, 'riff_magic': 'BAD'}\n",
            "public_io": [
                ({"fs": 8000, "freq_hz": 1000.0, "n": 64}, {"peak_bin": 8, "peak_hz": 1000.0, "wav_header_bytes": 44, "riff_magic": "RIFF"}),
            ],
            "private_io": [
                ({"fs": 16000, "freq_hz": 2500.0, "n": 64}, {"peak_bin": 10, "peak_hz": 2500.0, "wav_header_bytes": 44, "riff_magic": "RIFF"}),
            ],
        },
        {
            "slug": "python-control-discrete-step-response",
            "split": "dev",
            "subtrack": "audio_dsp",
            "repo_dir": REPOS_SCI / "python-control__python-control",
            "repo_url": "https://github.com/python-control/python-control",
            "src_files": ["control/timeresp.py"],
            "title": "python-control discrete transfer-function step response, DC gain & stability verifier",
            "solver_py": (
                "def solve(b: list[float], a: list[float], steps: int) -> dict:\n"
                "    # Discrete difference equation a[0]*y[k] = sum b[i]*u[k-i] - sum a[j]*y[k-j], u[k]=1\n"
                "    y = []\n"
                "    for k in range(steps):\n"
                "        val = sum(b[i] for i in range(len(b)) if k - i >= 0)\n"
                "        val -= sum(a[j] * y[k - j] for j in range(1, len(a)) if k - j >= 0)\n"
                "        y.append(val / a[0])\n"
                "    dc_gain = sum(b) / sum(a)\n"
                "    peak = max(y)\n"
                "    final = y[-1]\n"
                "    overshoot_pct = max(0.0, (peak - dc_gain) / abs(dc_gain) * 100.0) if abs(dc_gain) > 1e-9 else 0.0\n"
                "    settled = abs(final - dc_gain) <= 0.02 * abs(dc_gain)\n"
                "    return {'dc_gain': round(dc_gain, 4), 'peak': round(peak, 4), 'final': round(final, 4), 'overshoot_pct': round(overshoot_pct, 2), 'settled': settled}\n"
            ),
            "cli_py": "import json, sys\nfrom solver import solve\nreq=json.loads(sys.stdin.read())\nprint(json.dumps(solve(req['b'], req['a'], req['steps']), separators=(',',':')))\n",
            "neg_solver_py": "def solve(b, a, steps) -> dict:\n    return {'dc_gain': 0.0, 'peak': 0.0, 'final': 0.0, 'overshoot_pct': 0.0, 'settled': False}\n",
            "public_io": [
                # First-order stable low-pass H(z) = 0.2 / (1 - 0.8 z^-1), DC gain = 1.0, 0% overshoot
                ({"b": [0.2], "a": [1.0, -0.8], "steps": 40}, {"dc_gain": 1.0, "peak": 0.9999, "final": 0.9999, "overshoot_pct": 0.0, "settled": True}),
            ],
            "private_io": [
                # Underdamped 2nd-order H(z) = 0.25 / (1 - 1.2 z^-1 + 0.45 z^-2), DC gain = 1.0
                ({"b": [0.25], "a": [1.0, -1.2, 0.45], "steps": 40}, {"dc_gain": 1.0, "peak": 1.0693, "final": 1.0, "overshoot_pct": 6.93, "settled": True}),
            ],
        },

        # --- PROCEDURAL SVG VISUAL-CODE (2 train) ---
        {
            "slug": "octicons-svg-sprite-viewbox-composer",
            "split": "train",
            "subtrack": "svg_visual_code",
            "repo_dir": REPOS_SVG / "primer__octicons",
            "repo_url": "https://github.com/primer/octicons",
            "src_files": ["icons/accessibility-16.svg", "icons/accessibility-24.svg"],
            "title": "Octicons SVG viewBox parser, path extractor & deterministic horizontal sprite composer",
            "solver_py": (
                "import xml.etree.ElementTree as ET\n"
                "def compose_sprite(svgs: list[str], gap: int = 4) -> dict:\n"
                "    items = []\n"
                "    x = 0\n"
                "    max_h = 0\n"
                "    for idx, raw in enumerate(svgs):\n"
                "        root = ET.fromstring(raw)\n"
                "        vb = [float(t) for t in (root.attrib.get('viewBox') or '0 0 16 16').split()]\n"
                "        w, h = int(round(vb[2])), int(round(vb[3]))\n"
                "        paths = [el.attrib['d'] for el in root.iter() if el.tag.endswith('path') and 'd' in el.attrib]\n"
                "        items.append({'index': idx, 'x': x, 'w': w, 'h': h, 'path_count': len(paths)})\n"
                "        x += w + gap\n"
                "        if h > max_h: max_h = h\n"
                "    total_w = max(0, x - gap) if items else 0\n"
                "    groups = ''.join(f'<g id=\"icon-{it[\"index\"]}\" transform=\"translate({it[\"x\"]},0)\"/>' for it in items)\n"
                "    svg_out = f'<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 {total_w} {max_h}\">{groups}</svg>'\n"
                "    ET.fromstring(svg_out)\n"
                "    return {'total_width': total_w, 'total_height': max_h, 'icon_count': len(items), 'total_paths': sum(i['path_count'] for i in items), 'xml_valid': True}\n"
            ),
            "cli_py": "import json, sys\nfrom solver import compose_sprite\nreq=json.loads(sys.stdin.read())\nprint(json.dumps(compose_sprite(req['svgs'], req.get('gap', 4)), separators=(',',':')))\n",
            "neg_solver_py": "def compose_sprite(svgs: list[str], gap: int = 4) -> dict:\n    return {'total_width': 0, 'total_height': 0, 'icon_count': 0, 'total_paths': 0, 'xml_valid': False}\n",
            "public_io": [
                ({"svgs": ['<svg viewBox="0 0 16 16"><path d="M0 0h16v16H0z"/></svg>', '<svg viewBox="0 0 24 24"><path d="M1 1h2v2H1z"/><path d="M4 4h2v2H4z"/></svg>'], "gap": 4}, {"total_width": 44, "total_height": 24, "icon_count": 2, "total_paths": 3, "xml_valid": True}),
            ],
            "private_io": [
                ({"svgs": ['<svg viewBox="0 0 16 16"><path d="M0 0L16 16"/></svg>'], "gap": 8}, {"total_width": 16, "total_height": 16, "icon_count": 1, "total_paths": 1, "xml_valid": True}),
            ],
        },
        {
            "slug": "ionicons-svg-affine-transform-bbox",
            "split": "train",
            "subtrack": "svg_visual_code",
            "repo_dir": REPOS_SVG / "ionic-team__ionicons",
            "repo_url": "https://github.com/ionic-team/ionicons",
            "src_files": ["src/svg/add-circle-outline.svg"],
            "title": "Ionicons SVG affine 2x3 transform chain composer & transformed bounding-box verifier",
            "solver_py": (
                "import math, re\n"
                "def _mul(m1, m2):\n"
                "    a1,b1,c1,d1,e1,f1 = m1\n"
                "    a2,b2,c2,d2,e2,f2 = m2\n"
                "    return (a1*a2+c1*b2, b1*a2+d1*b2, a1*c2+c1*d2, b1*c2+d1*d2, a1*e2+c1*f2+e1, b1*e2+d1*f2+f1)\n"
                "def parse_transform(expr: str):\n"
                "    mat = (1.0, 0.0, 0.0, 1.0, 0.0, 0.0)\n"
                "    for fn, raw in re.findall(r'(translate|scale|rotate)\\(([^)]+)\\)', expr):\n"
                "        nums = [float(x) for x in re.split(r'[\\s,]+', raw.strip()) if x]\n"
                "        if fn == 'translate':\n"
                "            tx, ty = nums[0], (nums[1] if len(nums) > 1 else 0.0)\n"
                "            m = (1.0, 0.0, 0.0, 1.0, tx, ty)\n"
                "        elif fn == 'scale':\n"
                "            sx, sy = nums[0], (nums[1] if len(nums) > 1 else nums[0])\n"
                "            m = (sx, 0.0, 0.0, sy, 0.0, 0.0)\n"
                "        else:\n"
                "            ang = math.radians(nums[0])\n"
                "            co, si = math.cos(ang), math.sin(ang)\n"
                "            m = (co, si, -si, co, 0.0, 0.0)\n"
                "        mat = _mul(mat, m)\n"
                "    return mat\n"
                "def solve(transform: str, points: list[list[float]]) -> dict:\n"
                "    a,b,c,d,e,f = parse_transform(transform)\n"
                "    pts = [(a*x + c*y + e, b*x + d*y + f) for x, y in points]\n"
                "    xs = [p[0] for p in pts]; ys = [p[1] for p in pts]\n"
                "    return {'bbox': [round(min(xs), 4), round(min(ys), 4), round(max(xs), 4), round(max(ys), 4)], 'det': round(a*d - b*c, 4)}\n"
            ),
            "cli_py": "import json, sys\nfrom solver import solve\nreq=json.loads(sys.stdin.read())\nprint(json.dumps(solve(req['transform'], req['points']), separators=(',',':')))\n",
            "neg_solver_py": "def solve(transform: str, points: list[list[float]]) -> dict:\n    return {'bbox': [0,0,0,0], 'det': 0.0}\n",
            "public_io": [
                ({"transform": "translate(10,20) scale(2,3)", "points": [[0, 0], [5, 4]]}, {"bbox": [10.0, 20.0, 20.0, 32.0], "det": 6.0}),
                ({"transform": "rotate(90)", "points": [[1, 0], [0, 2]]}, {"bbox": [-2.0, 0.0, 0.0, 1.0], "det": 1.0}),
            ],
            "private_io": [
                ({"transform": "translate(5,5) rotate(180) scale(2)", "points": [[1, 1], [3, 2]]}, {"bbox": [-1.0, 1.0, 3.0, 3.0], "det": 4.0}),
            ],
        },
    ]

    train_items: list[tuple[dict[str, Any], dict[str, Any], dict[str, Any]]] = []
    dev_items: list[tuple[dict[str, Any], dict[str, Any], dict[str, Any]]] = []
    for sp in specs:
        repo_dir, prov = load_local_oss_repo(sp["repo_dir"], sp["repo_url"])
        ws_files = read_repo_snippet(repo_dir, sp["src_files"], max_bytes_per_file=9000)
        task_id = f"frontier-s3/multimodal-rtl/{sp['split']}/{sp['slug']}"
        prompt = (
            f"Revived Multimodal / 3D / Audio-DSP / SVG Verification ({sp['title']}) on real-OSS `{prov['repo']}` (`{prov['license']}`).\n"
            "Batch-read upstream files via `repo.read(requests=[...])`, then commit `dst://solver.py`, `dst://cli.py`, "
            "`dst://manifest.json` (`json_content`), and `dst://LICENSE` (`copy_from: src://LICENSE`) in one batched `repo.edit(edits=[...])` call."
        )
        row: dict[str, Any] = {
            "id": task_id,
            "schema": "lm-exe-frontier-s3/v1",
            "track": TRACK,
            "operator": sp["subtrack"],
            "engine_family": f"multimodal_{sp['subtrack']}_transform_repo",
            "language": "python",
            "source_language": "cpp" if sp["subtrack"] == "3d_cad_mesh" else ("svg" if sp["subtrack"] == "svg_visual_code" else "python"),
            "oss_repo": prov["repo"],
            "oss_commit": prov["revision"],
            "oss_license": prov["license"],
            "provenance": [prov],
            "prompt": prompt,
            "verifier": {
                "kind": "repo_transform_cli",
                "workspace_files": ws_files,
                "required_source_copies": {"LICENSE": "LICENSE"},
                "target_contract": {
                    "language": "python",
                    "entry": "cli.py",
                    "build_cmd": [],
                    "run_interface": {"kind": "cli", "exports": ["program"]},
                },
                "public_cases": [make_json_cli_case(i, o) for i, o in sp["public_io"]],
                "private_cases": [make_json_cli_case(i, o) for i, o in sp["private_io"]],
            },
        }
        ref_spec = {
            "env_kind": "transform_repo",
            "edits": [
                ("manifest.json", {"__json__": {"task": sp["slug"], "subtrack": sp["subtrack"], "upstream": prov["repo"], "license": prov["license"]}}),
                ("solver.py", sp["solver_py"]),
                ("cli.py", sp["cli_py"]),
            ],
            "edit_thinking": f"Implement deterministic {sp['subtrack']} processor for {sp['slug']} and commit all dst:// files + LICENSE in one batched repo.edit call.",
            "submit_text": f"Submitted verified {sp['subtrack']} artifact for {sp['slug']}.",
            "mechanistic_trace": {"subtrack": sp["subtrack"], "title": sp["title"]},
        }
        neg_spec = {
            "env_kind": "transform_repo",
            "edits": [("solver.py", sp["neg_solver_py"]), ("cli.py", sp["cli_py"])],
            "edit_thinking": "Negative control submitting broken multimodal processor.",
            "submit_text": "Negative control submission.",
        }
        (train_items if sp["split"] == "train" else dev_items).append((row, ref_spec, neg_spec))

    return train_items, dev_items


def build_track_c_tasks() -> tuple[list[tuple[dict[str, Any], dict[str, Any], dict[str, Any]]], list[tuple[dict[str, Any], dict[str, Any], dict[str, Any]]]]:
    rtl_tr, rtl_dev = _build_rtl_tasks()
    mm_tr, mm_dev = _build_3d_dsp_svg_tasks()
    return [*rtl_tr, *mm_tr], [*rtl_dev, *mm_dev]
