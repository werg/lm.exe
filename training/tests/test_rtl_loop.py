"""Unit & real `iverilog`/`vvp` integration tests for `RtlLoopEnv` and VCD waveform verification."""

from __future__ import annotations

import json
from pathlib import Path
import unittest

from tinker_multimodal.multi_env import classify_interactive_env, create_interactive_env
from tinker_multimodal.rtl_loop import (
    RtlLoopEnv,
    check_dut_integrity,
    compare_vcd_samples,
    extract_verilog_code,
    find_iverilog,
    find_vvp,
    format_signal_value,
    format_tool_call,
    normalize_vcd_value,
    parse_vcd,
    run_verilog_simulation,
    sample_vcd_at_clock_edges,
    verify_rtl_candidate,
)


_REPO_ROOT = Path(__file__).resolve().parents[2]


_GOLD_PIPE_VERILOG = """\
module pipe_skid (
    input  wire       clk,
    input  wire       rst,
    input  wire       in_valid,
    input  wire [7:0] in_data,
    output reg        out_valid,
    output reg  [7:0] out_data
);
    reg       s1_valid;
    reg [7:0] s1_data;

    always @(posedge clk) begin
        if (rst) begin
            s1_valid  <= 1'b0;
            s1_data   <= 8'h00;
            out_valid <= 1'b0;
            out_data  <= 8'h00;
        end else begin
            s1_valid  <= in_valid;
            s1_data   <= in_data;
            out_valid <= s1_valid;
            out_data  <= s1_data + 8'h01;
        end
    end
endmodule
"""

# Blocking '=' instead of non-blocking '<=' collapses 2-stage pipeline into 1 cycle!
_BUGGY_BLOCKING_VERILOG = """\
module pipe_skid (
    input  wire       clk,
    input  wire       rst,
    input  wire       in_valid,
    input  wire [7:0] in_data,
    output reg        out_valid,
    output reg  [7:0] out_data
);
    reg       s1_valid;
    reg [7:0] s1_data;

    always @(posedge clk) begin
        if (rst) begin
            s1_valid  <= 1'b0;
            s1_data   <= 8'h00;
            out_valid <= 1'b0;
            out_data  <= 8'h00;
        end else begin
            s1_valid  = in_valid;
            s1_data   = in_data;
            out_valid = s1_valid;
            out_data  = s1_data + 8'h01;
        end
    end
endmodule
"""

# Missing reset assignment leaves out_valid/out_data unknown ('x') during reset
_BUGGY_NO_RESET_VERILOG = """\
module pipe_skid (
    input  wire       clk,
    input  wire       rst,
    input  wire       in_valid,
    input  wire [7:0] in_data,
    output reg        out_valid,
    output reg  [7:0] out_data
);
    reg       s1_valid;
    reg [7:0] s1_data;

    always @(posedge clk) begin
        if (rst) begin
            s1_valid <= 1'b0;
            s1_data  <= 8'h00;
        end else begin
            s1_valid  <= in_valid;
            s1_data   <= in_data;
            out_valid <= s1_valid;
            out_data  <= s1_data + 8'h01;
        end
    end
endmodule
"""

_COMPILE_ERR_VERILOG = """\
module pipe_skid (
    input  wire       clk,
    input  wire       rst,
    input  wire       in_valid,
    input  wire [7:0] in_data,
    output reg        out_valid,
    output reg  [7:0] out_data
);
    always @(posedge clk) begin
        out_valid <= undeclared_sig;
        out_data  <= in_data +
    end
endmodule
"""

_PIPE_TB_VERILOG = """\
`timescale 1ns/1ps
module tb;
    reg clk = 1'b0;
    reg rst = 1'b1;
    reg in_valid = 1'b0;
    reg [7:0] in_data = 8'h00;
    wire out_valid;
    wire [7:0] out_data;

    pipe_skid dut (
        .clk(clk),
        .rst(rst),
        .in_valid(in_valid),
        .in_data(in_data),
        .out_valid(out_valid),
        .out_data(out_data)
    );

    always #5 clk = ~clk;

    integer i;
    initial begin
        $dumpfile("sim.vcd");
        $dumpvars(0, tb);
        rst = 1'b1;
        in_valid = 1'b0;
        in_data = 8'h00;
        repeat (2) @(negedge clk);
        rst = 1'b0;
        for (i = 0; i < 16; i = i + 1) begin
            @(negedge clk);
            in_valid = (i % 3 != 0);
            in_data  = 8'h30 + i[7:0];
        end
        @(negedge clk);
        rst = 1'b1;
        repeat (2) @(negedge clk);
        rst = 1'b0;
        @(negedge clk);
        in_valid = 1'b1;
        in_data = 8'h5a;
        repeat (3) @(negedge clk);
        $finish;
    end
endmodule
"""


def _make_sample_row() -> dict:
    return {
        "id": "test-pipe-skid-001",
        "schema": "wave28e-verilog-rtl/v1",
        "track": "rtl-loop-waveform-debug",
        "messages": [
            {"role": "system", "content": "You are an expert hardware RTL verification engineer."},
            {"role": "user", "content": "Repair the 2-stage pipeline module `pipe_skid`."},
        ],
        "verifier": {
            "kind": "rtl_vcd_simulation",
            "module_name": "pipe_skid",
            "golden_verilog": _GOLD_PIPE_VERILOG,
            "testbench_verilog": _PIPE_TB_VERILOG,
            "clock_signal": "tb.clk",
            "monitored_signals": ["tb.out_valid", "tb.out_data"],
            "iverilog_flags": ["-g2005"],
        },
    }


class TestVcdParserAndComparator(unittest.TestCase):
    def test_ieee1364_value_normalization_and_formatting(self) -> None:
        self.assertEqual(normalize_vcd_value("0", 4), "0000")
        self.assertEqual(normalize_vcd_value("10", 4), "0010")
        self.assertEqual(normalize_vcd_value("x", 4), "xxxx")
        self.assertEqual(normalize_vcd_value("x1", 4), "xxx1")
        self.assertEqual(normalize_vcd_value("z0", 4), "zzz0")
        self.assertEqual(format_signal_value("00111010", 8), "0x3a")
        self.assertEqual(format_signal_value("1", 1), "1")
        self.assertEqual(format_signal_value("xxxx", 4), "4'bxxxx")

    def test_vcd_parse_and_edge_sampling(self) -> None:
        vcd_text = """\
$timescale 1ps $end
$scope module tb $end
$var reg 1 ! clk $end
$var wire 1 " valid $end
$var wire 8 # data [7:0] $end
$upscope $end
$enddefinitions $end
#0
$dumpvars
0!
0"
b0 #
$end
#5000
1!
1"
b111010 #
#10000
0!
#15000
1!
0"
b111001 #
#20000
0!
"""
        vcd = parse_vcd(vcd_text)
        self.assertEqual(vcd.timescale, "1ps")
        samples, widths, missing = sample_vcd_at_clock_edges(
            vcd, "tb.clk", ["tb.valid", "tb.data"]
        )
        self.assertEqual(missing, [])
        self.assertEqual(widths, {"tb.valid": 1, "tb.data": 8})
        self.assertEqual(len(samples), 2)
        self.assertEqual(samples[0]["values"]["tb.valid"], "1")
        self.assertEqual(format_signal_value(samples[0]["values"]["tb.data"], 8), "0x3a")
        self.assertEqual(samples[1]["values"]["tb.valid"], "0")
        self.assertEqual(format_signal_value(samples[1]["values"]["tb.data"], 8), "0x39")

        # Compare against a perturbed second sample
        perturbed = [samples[0], {"cycle": 1, "time": 15000, "values": {"tb.valid": "1", "tb.data": "00111010"}}]
        cmp_res = compare_vcd_samples(samples, perturbed, ["tb.valid", "tb.data"], signal_widths=widths)
        self.assertFalse(cmp_res["passed"])
        self.assertEqual(cmp_res["cycle_accuracy"], 0.5)
        self.assertEqual(cmp_res["mismatch_cycles"], 1)
        self.assertIn("cycle 1:", cmp_res["diff_summary"])
        self.assertIn("valid expected=0 got=1", cmp_res["diff_summary"])
        self.assertIn("data expected=0x39 got=0x3a", cmp_res["diff_summary"])

    def test_extract_and_integrity_checks(self) -> None:
        self.assertIsNotNone(extract_verilog_code(f"```verilog\n{_GOLD_PIPE_VERILOG}\n```"))
        ok, reason = check_dut_integrity(_GOLD_PIPE_VERILOG, expected_module="pipe_skid")
        self.assertTrue(ok, msg=reason)
        ok_cheat, reason_cheat = check_dut_integrity(
            "module pipe_skid; initial $finish; endmodule", expected_module="pipe_skid"
        )
        self.assertFalse(ok_cheat)
        self.assertIn("cheat_detected", reason_cheat)
        ok_wrong, reason_wrong = check_dut_integrity(
            "module other_mod; endmodule", expected_module="pipe_skid"
        )
        self.assertFalse(ok_wrong)
        self.assertIn("missing_expected_module", reason_wrong)


class TestRtlLoopEnvWithRealIverilog(unittest.TestCase):
    def test_binaries_installed(self) -> None:
        self.assertTrue(Path(find_iverilog()).is_file(), msg=f"Missing iverilog at {find_iverilog()}")
        self.assertTrue(Path(find_vvp()).is_file(), msg=f"Missing vvp at {find_vvp()}")

    def test_real_simulation_gold_vs_bugs(self) -> None:
        row = _make_sample_row()
        res_gold = verify_rtl_candidate(row, f"```verilog\n{_GOLD_PIPE_VERILOG}\n```")
        self.assertTrue(res_gold["passed"], msg=res_gold)
        self.assertEqual(res_gold["cycle_accuracy"], 1.0)
        self.assertEqual(res_gold["mismatch_cycles"], 0)
        self.assertGreaterEqual(res_gold["total_cycles"], 20)

        res_block = verify_rtl_candidate(row, _BUGGY_BLOCKING_VERILOG)
        self.assertFalse(res_block["passed"])
        self.assertTrue(res_block["compile_ok"])
        self.assertTrue(res_block["sim_ok"])
        self.assertEqual(res_block["reason"], "vcd_mismatch")
        self.assertGreater(res_block["mismatch_cycles"], 0)
        self.assertLess(res_block["cycle_accuracy"], 1.0)
        self.assertTrue(res_block["first_mismatches"])
        self.assertIn("expected=", res_block["diff_summary"])
        self.assertIn("got=", res_block["diff_summary"])

        res_no_rst = verify_rtl_candidate(row, _BUGGY_NO_RESET_VERILOG)
        self.assertFalse(res_no_rst["passed"])
        self.assertGreater(res_no_rst["mismatch_cycles"], 0)
        # Missing reset should fail right at cycle 0 with 'x'
        self.assertEqual(res_no_rst["first_mismatches"][0]["cycle"], 0)

        res_err = verify_rtl_candidate(row, _COMPILE_ERR_VERILOG)
        self.assertFalse(res_err["passed"])
        self.assertFalse(res_err["compile_ok"])
        self.assertEqual(res_err["reason"], "compile_error")
        self.assertTrue(res_err["compiler_stderr"])

    def test_multiturn_rtl_loop_env_convergence(self) -> None:
        row = _make_sample_row()
        env = RtlLoopEnv(row, max_turns=4)
        self.assertIn("simulate_verilog", env.messages[-1]["content"])

        # Turn 1: compile error -> exact iverilog stderr + line numbers
        s1 = env.step(
            format_tool_call("simulate_verilog", {"verilog_code": _COMPILE_ERR_VERILOG}),
            thinking="First draft attempt before fixing syntax.",
        )
        self.assertTrue(s1.is_tool_call)
        self.assertFalse(s1.done)
        self.assertFalse(s1.tool_result["compile_ok"])
        self.assertEqual(s1.tool_result["reason"], "compile_error")
        self.assertTrue(s1.tool_result["compiler_stderr"])

        # Turn 2: compiles cleanly, hits blocking-assignment timing mismatch in VCD
        s2 = env.step(
            format_tool_call("simulate_verilog", {"verilog_code": _BUGGY_BLOCKING_VERILOG}),
            thinking="Fixed syntax error; now checking cycle-by-cycle waveform.",
        )
        self.assertTrue(s2.is_tool_call)
        self.assertFalse(s2.done)
        self.assertTrue(s2.tool_result["compile_ok"])
        self.assertFalse(s2.tool_result["passed"])
        self.assertGreater(s2.tool_result["cycle_accuracy"], 0.0)
        self.assertLess(s2.tool_result["cycle_accuracy"], 1.0)
        self.assertTrue(s2.tool_result["first_mismatches"])
        self.assertIn("First diverging clock cycles:", s2.tool_result["diff_summary"])

        # Turn 3: repaired non-blocking RTL passes 100% of clock edges!
        s3 = env.step(
            format_tool_call("simulate_verilog", {"verilog_code": _GOLD_PIPE_VERILOG}),
            thinking="Replaced blocking '=' with non-blocking '<=' in always @(posedge clk).",
        )
        self.assertTrue(s3.is_tool_call)
        self.assertFalse(s3.done)
        self.assertTrue(s3.tool_result["passed"])
        self.assertEqual(s3.tool_result["cycle_accuracy"], 1.0)
        self.assertIn("hint", s3.tool_result)

        # Turn 4: final submission without <tool_call> closes episode with reward=1.0
        s4 = env.step(
            f"```verilog\n{_GOLD_PIPE_VERILOG}\n```",
            thinking="All clock cycles match golden VCD; submitting verified RTL.",
        )
        self.assertFalse(s4.is_tool_call)
        self.assertTrue(s4.done)
        self.assertTrue(s4.passed)
        self.assertEqual(s4.reward, 1.0)
        self.assertEqual(s4.metrics["cycle_accuracy"], 1.0)

    def test_multi_env_routing(self) -> None:
        row = _make_sample_row()
        self.assertEqual(classify_interactive_env(row), "rtl_loop")
        env = create_interactive_env(row)
        self.assertIsInstance(env, RtlLoopEnv)

    def test_wave28e_eval_rows_if_generated(self) -> None:
        eval_path = _REPO_ROOT / "runs" / "wave28e-verilog-rtl" / "eval.jsonl"
        if not eval_path.is_file():
            self.skipTest("runs/wave28e-verilog-rtl/eval.jsonl not generated yet")
        import wave28e_verilog_rtl as w28e

        rows = [json.loads(ln) for ln in eval_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        self.assertGreaterEqual(len(rows), 45)
        tracks_seen = set()
        for row in rows:
            t = row["track"]
            if t in tracks_seen:
                continue
            tracks_seen.add(t)
            gold_res = w28e.verify_wave28e_prediction(row)
            self.assertTrue(gold_res["passed"], msg=f"Gold failed on {row['id']}: {gold_res}")
            bad_res = w28e.verify_wave28e_prediction(row, "```verilog\nmodule invalid_stub; endmodule\n```")
            self.assertFalse(bad_res["passed"], msg=f"Stub unexpectedly passed on {row['id']}")
        self.assertEqual(
            tracks_seen,
            {"verilog-rtl-bugfix", "verilog-rtl-synthesize", "rtl-loop-waveform-debug"},
        )


if __name__ == "__main__":
    unittest.main()
