#!/usr/bin/env python3
"""Track 45D — Cycle-Accurate RTL Bus Verification (`iverilog` + `vvp` + VCD inspection via `artifact_handles`).

Harvests 100% real public OSS Verilog / SystemVerilog RTL modules from zero-overlap repos:
  Train (6 families x 3 = 18 rows):
    1. `rtl_wangxuan_uart_tx`     (`WangXuan95/FPGA-UART` `RTL/uart_tx.v`)
    2. `rtl_wangxuan_uart_rx`     (`WangXuan95/FPGA-UART` `RTL/uart_rx.v`)
    3. `rtl_freecores_fifo4`      (`freecores/simple_spi` `rtl/verilog/fifo4.v`)
    4. `rtl_freecores_wb_conbus`  (`freecores/wb_conbus`  `rtl/verilog/wb_conbus_arb.v`)
    5. `rtl_cocotb_adder_alu`     (`cocotb/cocotb`        `examples/adder/hdl/adder.sv`)
    6. `rtl_cocotb_dff_sync`      (`cocotb/cocotb`        `examples/simple_dff/dff.sv`)
  Eval (5 completely held-out repos & families = 5 rows):
    1. `rtl_eval_nandland_uart_tx`     (`nandland/uart`        `Verilog/source/UART_TX.v`)
    2. `rtl_eval_nandland_uart_rx`     (`nandland/uart`        `Verilog/source/UART_RX.v`)
    3. `rtl_eval_ben_marshall_uart_tx` (`ben-marshall/uart`    `rtl/uart_tx.v`)
    4. `rtl_eval_uart16550_raminfr`    (`freecores/uart16550`  `rtl/verilog/raminfr.v`)
    5. `rtl_eval_zipcpu_lli2cm`        (`ZipCPU/wbi2c`         `rtl/lli2cm.v`)

Every task compiles and simulates LIVE in `iverilog` + `vvp`, dumps a real `.vcd` waveform,
inspects it via `tinker_multilang.artifact_handles.inspect_artifact(..., kind="vcd")`, verifies
cycle-accurate bus & hardware safety invariants (no X/Z on control signals, FIFO full/empty
mutual exclusion, Wishbone round-robin grant fairness, UART framing & AXI-Stream backpressure),
and proves at build time that the injected buggy RTL fails the exact same live testbench.
"""

from __future__ import annotations

import copy
from pathlib import Path
import re
import subprocess
import tempfile
from typing import Any

from tinker_multilang.artifact_handles import inspect_artifact

from wave45_common import (
    TRACK_45D,
    base_env,
    decode_json_gz_b64,
    encode_json_gz_b64,
    ensure_repo_cloned_in,
    extract_json_block,
    format_json_gold,
    get_gold_text,
    make_base_row,
)

VERIFIER_KIND_45D = "wave45d_rtl_iverilog_vcd_live_v1"

SYSTEM_PROMPT_45D = (
    "You are a digital hardware & RTL verification engineer working with Icarus Verilog (`iverilog`/`vvp`) "
    "and VCD waveform analysis. Given a buggy real-world Verilog/SystemVerilog module, its cycle-accurate "
    "testbench and protocol invariants, diagnose the exact RTL bug and provide the complete repaired RTL source. "
    "Return ONLY a single ```json ... ``` block containing:\n"
    "  - `patched_rtl`: string with the complete, compilable fixed Verilog/SystemVerilog module\n"
    "  - `diagnosis`: {\"bug_category\": str, \"root_cause\": str, \"invariant_restored\": str}\n"
    "  - `vcd_checks`: {\"expect_clean_assertions\": true, \"min_end_time\": int}\n"
    "Ensure zero X/Z propagation on bus outputs after reset and strict compliance with every cycle-accurate bus invariant."
)


def run_iverilog_and_vcd(
    *,
    rtl_filename: str,
    rtl_source: str,
    support_files: dict[str, str],
    tb_source: str,
    iv_flags: list[str],
) -> dict[str, Any]:
    """Compile RTL + testbench with `iverilog`, run `vvp`, and inspect `sim.vcd` via `artifact_handles`."""
    with tempfile.TemporaryDirectory(prefix="w45d_rtl_") as td:
        tdir = Path(td)
        for fname, content in support_files.items():
            p = tdir / fname
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(content, encoding="utf-8")
        rtl_path = tdir / rtl_filename
        rtl_path.parent.mkdir(parents=True, exist_ok=True)
        rtl_path.write_text(rtl_source, encoding="utf-8")
        tb_path = tdir / "tb_wave45.v"
        tb_path.write_text(tb_source, encoding="utf-8")
        vvp_path = tdir / "sim.vvp"

        cmd = ["iverilog", *iv_flags, "-I", str(tdir), "-o", str(vvp_path), str(rtl_path), str(tb_path)]
        comp = subprocess.run(cmd, cwd=str(tdir), env=base_env(), stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=20)
        if comp.returncode != 0:
            return {
                "ok": False,
                "stage": "compile",
                "error": f"iverilog_compile_failed:{comp.stderr.strip()[:240]}",
            }

        try:
            sim = subprocess.run(["vvp", "-n", str(vvp_path)], cwd=str(tdir), env=base_env(), stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=25)
        except subprocess.TimeoutExpired:
            return {"ok": False, "stage": "simulate", "error": "vvp_timeout_bus_deadlock"}
        out = sim.stdout + "\n" + sim.stderr
        if sim.returncode != 0 or "FAIL" in out or "PASS_ALL_ASSERTIONS" not in out:
            return {
                "ok": False,
                "stage": "simulate",
                "error": f"vvp_assertion_failed:rc={sim.returncode}:{out.strip()[-260:]}",
            }

        vcd_path = tdir / "sim.vcd"
        if not vcd_path.is_file():
            return {"ok": False, "stage": "vcd", "error": "vcd_not_generated"}
        vcd_info = inspect_artifact(vcd_path, kind="vcd", workspace_root=td)
        if vcd_info.get("kind") != "vcd" or int(vcd_info.get("signal_count", 0)) < 2:
            return {"ok": False, "stage": "vcd", "error": f"vcd_inspect_failed:{vcd_info}"}

        return {
            "ok": True,
            "stage": "done",
            "stdout": sim.stdout.strip()[:400],
            "vcd_info": vcd_info,
        }


def _strip_timescale_include(src: str) -> str:
    """Replace `include \"timescale.v\"` with standard `` `timescale 1ns/1ps `` so module is self-contained."""
    return re.sub(r'`include\s+"timescale\.v"', "`timescale 1ns/1ps", src)


def _inject_bug(src: str, old: str, new: str, label: str) -> str:
    if old not in src:
        raise RuntimeError(f"Bug injection target not found for {label}: {old!r}")
    return src.replace(old, new, 1)


# ---------------------------------------------------------------------------
# Cycle-Accurate Testbenches with Hard Protocol & Safety Invariants + VCD Dump
# ---------------------------------------------------------------------------

TB_WANGXUAN_UART_TX = r"""`timescale 1ns/1ps
module tb_wave45;
  reg clk = 0;
  reg rstn = 0;
  wire i_tready;
  reg  i_tvalid = 0;
  reg  [7:0] i_tdata = 8'h00;
  wire o_uart_tx;

  uart_tx #(
    .CLK_FREQ(1000000),
    .BAUD_RATE(250000),
    .PARITY("NONE"),
    .STOP_BITS(1),
    .BYTE_WIDTH(1),
    .FIFO_EA(0)
  ) dut (
    .rstn(rstn), .clk(clk),
    .i_tready(i_tready), .i_tvalid(i_tvalid), .i_tdata(i_tdata),
    .i_tkeep(1'b1), .i_tlast(1'b1),
    .o_uart_tx(o_uart_tx)
  );

  always #5 clk = ~clk;

  // Watchdog to catch bus handshake deadlocks cleanly within bounded simulation cycles
  initial begin
    #100000;
    $display("FAIL: simulation watchdog timeout (bus deadlock)");
    $finish;
  end

  // Protocol safety monitor: no X/Z on o_uart_tx or i_tready after reset
  always @(posedge clk) begin
    if (rstn) begin
      if (o_uart_tx === 1'bx || o_uart_tx === 1'bz || i_tready === 1'bx) begin
        $display("FAIL: X/Z on bus output at t=%0t", $time);
        $finish;
      end
    end
  end

  task send_and_check(input [7:0] exp_byte);
    integer bit_i;
    reg [7:0] rx_byte;
    begin
      wait (i_tready === 1'b1);
      @(posedge clk);
      i_tvalid <= 1'b1;
      i_tdata  <= exp_byte;
      @(posedge clk);
      i_tvalid <= 1'b0;

      // Wait for start bit (o_uart_tx == 0)
      begin : wait_start
        integer guard;
        guard = 0;
        while (o_uart_tx !== 1'b0 && guard < 100) begin
          @(posedge clk);
          guard = guard + 1;
        end
        if (o_uart_tx !== 1'b0) begin
          $display("FAIL: start bit never asserted for 0x%02h", exp_byte);
          $finish;
        end
      end

      // Sample center of start bit (2 clks into 4-clk bit period)
      repeat (2) @(posedge clk);
      if (o_uart_tx !== 1'b0) begin
        $display("FAIL: start bit not held low at midpoint");
        $finish;
      end
      // Sample 8 data bits LSB-first
      rx_byte = 8'h00;
      for (bit_i = 0; bit_i < 8; bit_i = bit_i + 1) begin
        repeat (4) @(posedge clk);
        rx_byte[bit_i] = o_uart_tx;
      end
      // Sample stop bit
      repeat (4) @(posedge clk);
      if (o_uart_tx !== 1'b1) begin
        $display("FAIL: stop bit not high for 0x%02h", exp_byte);
        $finish;
      end
      if (rx_byte !== exp_byte) begin
        $display("FAIL: tx byte mismatch got=0x%02h exp=0x%02h", rx_byte, exp_byte);
        $finish;
      end
      repeat (4) @(posedge clk);
    end
  endtask

  initial begin
    $dumpfile("sim.vcd");
    $dumpvars(0, tb_wave45);
    i_tvalid = 1'b1; #1; i_tvalid = 1'b0; i_tdata = 8'h00;
    rstn = 1; #2; rstn = 0; #20; rstn = 1;
    repeat (4) @(posedge clk);
    if (o_uart_tx !== 1'b1) begin
      $display("FAIL: idle TX line must be high");
      $finish;
    end
    send_and_check(8'hA5);
    send_and_check(8'h3C);
    $display("PASS_ALL_ASSERTIONS");
    $finish;
  end
endmodule
"""

TB_WANGXUAN_UART_RX = r"""`timescale 1ns/1ps
module tb_wave45;
  reg clk = 0;
  reg rstn = 0;
  reg i_uart_rx = 1'b1;
  reg o_tready = 1'b1;
  wire o_tvalid;
  wire [7:0] o_tdata;
  wire o_overflow;

  uart_rx #(
    .CLK_FREQ(1600000),
    .BAUD_RATE(100000),
    .PARITY("NONE"),
    .FIFO_EA(2)
  ) dut (
    .rstn(rstn), .clk(clk),
    .i_uart_rx(i_uart_rx),
    .o_tready(o_tready), .o_tvalid(o_tvalid), .o_tdata(o_tdata),
    .o_overflow(o_overflow)
  );

  always #5 clk = ~clk;

  // Watchdog to catch bus handshake deadlocks cleanly within bounded simulation cycles
  initial begin
    #100000;
    $display("FAIL: simulation watchdog timeout (bus deadlock)");
    $finish;
  end

  always @(posedge clk) begin
    if (rstn && $time > 40) begin
      if (o_tvalid === 1'bx || o_overflow === 1'bx) begin
        $display("FAIL: X on RX control outputs");
        $finish;
      end
    end
  end

  task drive_and_check(input [7:0] tx_byte);
    integer b;
    reg seen_valid;
    reg [7:0] got_byte;
    begin
      seen_valid = 0;
      got_byte = 8'h00;
      // Start bit (16 clocks per bit, satisfying BAUD_CYCLES >= 10 & relative_error <= 8%)
      i_uart_rx = 1'b0;
      repeat (16) @(posedge clk);
      for (b = 0; b < 8; b = b + 1) begin
        i_uart_rx = tx_byte[b];
        repeat (16) @(posedge clk);
      end
      // Stop bit
      i_uart_rx = 1'b1;
      for (b = 0; b < 32; b = b + 1) begin
        @(posedge clk);
        if (o_tvalid) begin
          seen_valid = 1;
          got_byte = o_tdata;
        end
      end
      if (!seen_valid) begin
        $display("FAIL: o_tvalid never pulsed for 0x%02h", tx_byte);
        $finish;
      end
      if (got_byte !== tx_byte) begin
        $display("FAIL: rx byte mismatch got=0x%02h exp=0x%02h", got_byte, tx_byte);
        $finish;
      end
    end
  endtask

  initial begin
    $dumpfile("sim.vcd");
    $dumpvars(0, tb_wave45);
    rstn = 1; #2; rstn = 0; #20; rstn = 1;
    repeat (24) @(posedge clk);
    drive_and_check(8'h5A);
    drive_and_check(8'hC3);
    if (o_overflow !== 1'b0) begin
      $display("FAIL: unexpected overflow");
      $finish;
    end
    $display("PASS_ALL_ASSERTIONS");
    $finish;
  end
endmodule
"""

TB_FREECORES_FIFO4 = r"""`timescale 1ns/1ps
module tb_wave45;
  reg clk = 0;
  reg rst = 0;
  reg clr = 0;
  reg [7:0] din = 8'h00;
  reg we = 0;
  reg re = 0;
  wire [7:0] dout;
  wire full, empty;

  fifo4 #(8) dut (
    .clk(clk), .rst(rst), .clr(clr),
    .din(din), .we(we), .dout(dout), .re(re),
    .full(full), .empty(empty)
  );

  always #5 clk = ~clk;

  // Watchdog to catch bus handshake deadlocks cleanly within bounded simulation cycles
  initial begin
    #100000;
    $display("FAIL: simulation watchdog timeout (bus deadlock)");
    $finish;
  end

  // Hard FIFO safety invariant: full & empty are NEVER simultaneously 1!
  always @(posedge clk) begin
    if (rst) begin
      if (full === 1'b1 && empty === 1'b1) begin
        $display("FAIL: FIFO full and empty simultaneously asserted!");
        $finish;
      end
      if (full === 1'bx || empty === 1'bx) begin
        $display("FAIL: X on FIFO status flags!");
        $finish;
      end
    end
  end

  integer i;
  reg [7:0] expected [0:3];

  initial begin
    $dumpfile("sim.vcd");
    $dumpvars(0, tb_wave45);
    expected[0] = 8'h11; expected[1] = 8'h22; expected[2] = 8'h33; expected[3] = 8'h44;
    #3 rst = 0;
    @(posedge clk); #2;
    rst = 1;
    @(posedge clk); #2;
    if (!empty || full) begin $display("FAIL: expected empty after reset"); $finish; end

    // Push 4 bytes to fill FIFO completely
    for (i = 0; i < 4; i = i + 1) begin
      din = expected[i];
      we = 1;
      @(posedge clk); #2;
      we = 0;
    end
    if (!full || empty) begin $display("FAIL: expected full after 4 pushes full=%b empty=%b", full, empty); $finish; end

    // Pop all 4 bytes and verify strict FIFO ordering
    for (i = 0; i < 4; i = i + 1) begin
      if (dout !== expected[i]) begin
        $display("FAIL: FIFO order mismatch idx=%0d got=0x%02h exp=0x%02h", i, dout, expected[i]);
        $finish;
      end
      re = 1;
      @(posedge clk); #2;
      re = 0;
    end
    if (!empty || full) begin $display("FAIL: expected empty after 4 pops full=%b empty=%b", full, empty); $finish; end

    // Wrap-around push/pop + clr test
    din = 8'hA9; we = 1; @(posedge clk); #2; we = 0;
    if (empty || dout !== 8'hA9) begin $display("FAIL: wrap push mismatch dout=0x%02h", dout); $finish; end
    clr = 1; @(posedge clk); #2; clr = 0;
    if (!empty || full) begin $display("FAIL: clr did not reset FIFO to empty"); $finish; end

    $display("PASS_ALL_ASSERTIONS");
    $finish;
  end
endmodule
"""

TB_WB_CONBUS_ARB = r"""`timescale 1ns/1ps
module tb_wave45;
  reg clk = 0;
  reg rst = 1;
  reg [7:0] req = 8'b0;
  wire [2:0] gnt;

  wb_conbus_arb dut(.clk(clk), .rst(rst), .req(req), .gnt(gnt));

  always #5 clk = ~clk;

  // Watchdog to catch bus handshake deadlocks cleanly within bounded simulation cycles
  initial begin
    #100000;
    $display("FAIL: simulation watchdog timeout (bus deadlock)");
    $finish;
  end

  always @(posedge clk) begin
    if (!rst) begin
      if (^gnt === 1'bx) begin
        $display("FAIL: X on Wishbone arbiter grant output!");
        $finish;
      end
    end
  end

  initial begin
    $dumpfile("sim.vcd");
    $dumpvars(0, tb_wave45);
    repeat (2) @(posedge clk); #2;
    rst = 0;
    if (gnt !== 3'd0) begin $display("FAIL: reset grant must be 0, got %0d", gnt); $finish; end

    // Master 0 holds request -> keeps grant0
    req = 8'b0000_0011;
    @(posedge clk); #2;
    if (gnt !== 3'd0) begin $display("FAIL: master0 holding req must keep gnt=0, got %0d", gnt); $finish; end

    // Master 0 releases, Master 1 & 2 requesting -> round-robin must grant 1!
    req = 8'b0000_0110;
    @(posedge clk); #2;
    if (gnt !== 3'd1) begin $display("FAIL: expected round-robin gnt=1, got %0d", gnt); $finish; end

    // Master 1 releases, Master 2 & 3 requesting -> must grant 2!
    req = 8'b0000_1100;
    @(posedge clk); #2;
    if (gnt !== 3'd2) begin $display("FAIL: expected round-robin gnt=2, got %0d", gnt); $finish; end

    // Master 2 releases, Master 0 & 5 requesting -> from grant2, priority order checks 3,4,5 BEFORE 0 -> must grant 5!
    req = 8'b0010_0001;
    @(posedge clk); #2;
    if (gnt !== 3'd5) begin $display("FAIL: expected round-robin fairness gnt=5, got %0d", gnt); $finish; end

    // Master 5 releases, Master 0 requesting -> wraps to grant 0!
    req = 8'b0000_0001;
    @(posedge clk); #2;
    if (gnt !== 3'd0) begin $display("FAIL: expected wrap-around gnt=0, got %0d", gnt); $finish; end

    $display("PASS_ALL_ASSERTIONS");
    $finish;
  end
endmodule
"""

TB_COCOTB_ADDER = r"""`timescale 1ns/1ps
module tb_wave45;
  reg [3:0] A = 0, B = 0;
  wire [4:0] X;
  adder #(.DATA_WIDTH(4)) dut(.A(A), .B(B), .X(X));
  integer a, b;
  initial begin
    $dumpfile("sim.vcd");
    $dumpvars(0, tb_wave45);
    for (a = 0; a < 16; a = a + 1) begin
      for (b = 0; b < 16; b = b + 1) begin
        A = a[3:0]; B = b[3:0]; #5;
        if (X !== (a + b)) begin
          $display("FAIL: adder mismatch %0d+%0d got=%0d exp=%0d", a, b, X, a+b);
          $finish;
        end
      end
    end
    $display("PASS_ALL_ASSERTIONS");
    $finish;
  end
endmodule
"""

TB_COCOTB_DFF = r"""`timescale 1ns/1ps
module tb_wave45;
  reg clk = 0;
  reg d = 0;
  wire q;
  dff dut(.clk(clk), .d(d), .q(q));
  always #5 clk = ~clk;

  // Watchdog to catch bus handshake deadlocks cleanly within bounded simulation cycles
  initial begin
    #100000;
    $display("FAIL: simulation watchdog timeout (bus deadlock)");
    $finish;
  end
  initial begin
    $dumpfile("sim.vcd");
    $dumpvars(0, tb_wave45);
    d = 1'b0; @(posedge clk); #2;
    if (q !== 1'b0) begin $display("FAIL: q expected 0 got %b", q); $finish; end
    d = 1'b1; @(posedge clk); #2;
    if (q !== 1'b1) begin $display("FAIL: q expected 1 got %b", q); $finish; end
    d = 1'b0; @(negedge clk); #1;
    if (q !== 1'b1) begin $display("FAIL: DFF must NOT change on negedge clk!"); $finish; end
    @(posedge clk); #2;
    if (q !== 1'b0) begin $display("FAIL: q expected 0 on posedge got %b", q); $finish; end
    $display("PASS_ALL_ASSERTIONS");
    $finish;
  end
endmodule
"""

TB_NANDLAND_UART_TX = r"""`timescale 1ns/1ps
module tb_wave45;
  reg clk = 0;
  reg rst_l = 0;
  reg tx_dv = 0;
  reg [7:0] tx_byte = 8'h00;
  wire tx_active, tx_serial, tx_done;

  UART_TX #(.CLKS_PER_BIT(4)) dut (
    .i_Rst_L(rst_l), .i_Clock(clk),
    .i_TX_DV(tx_dv), .i_TX_Byte(tx_byte),
    .o_TX_Active(tx_active), .o_TX_Serial(tx_serial), .o_TX_Done(tx_done)
  );
  always #5 clk = ~clk;

  // Watchdog to catch bus handshake deadlocks cleanly within bounded simulation cycles
  initial begin
    #100000;
    $display("FAIL: simulation watchdog timeout (bus deadlock)");
    $finish;
  end

  task check_tx(input [7:0] exp);
    integer b;
    reg [7:0] got;
    begin
      @(posedge clk);
      tx_byte <= exp; tx_dv <= 1'b1;
      @(posedge clk);
      tx_dv <= 1'b0;
      // Wait for start bit
      wait (tx_serial === 1'b0);
      repeat (2) @(posedge clk);
      if (tx_serial !== 1'b0) begin $display("FAIL: start bit corrupted"); $finish; end
      for (b = 0; b < 8; b = b + 1) begin
        repeat (4) @(posedge clk);
        got[b] = tx_serial;
      end
      repeat (4) @(posedge clk);
      if (tx_serial !== 1'b1) begin $display("FAIL: stop bit corrupted"); $finish; end
      if (got !== exp) begin $display("FAIL: UART_TX mismatch got=0x%02h exp=0x%02h", got, exp); $finish; end
      repeat (6) @(posedge clk);
    end
  endtask

  initial begin
    $dumpfile("sim.vcd");
    $dumpvars(0, tb_wave45);
    #20 rst_l = 1;
    repeat (4) @(posedge clk);
    check_tx(8'h6B);
    check_tx(8'hD4);
    $display("PASS_ALL_ASSERTIONS");
    $finish;
  end
endmodule
"""

TB_NANDLAND_UART_RX = r"""`timescale 1ns/1ps
module tb_wave45;
  reg clk = 0;
  reg rst_l = 0;
  reg rx_serial = 1'b1;
  wire rx_dv;
  wire [7:0] rx_byte;

  UART_RX #(.CLKS_PER_BIT(8)) dut (
    .i_Rst_L(rst_l), .i_Clock(clk),
    .i_RX_Serial(rx_serial),
    .o_RX_DV(rx_dv), .o_RX_Byte(rx_byte)
  );
  always #5 clk = ~clk;

  // Watchdog to catch bus handshake deadlocks cleanly within bounded simulation cycles
  initial begin
    #100000;
    $display("FAIL: simulation watchdog timeout (bus deadlock)");
    $finish;
  end

  task send_rx(input [7:0] val);
    integer b;
    reg seen;
    reg [7:0] got;
    begin
      seen = 0; got = 0;
      rx_serial = 1'b0; repeat (8) @(posedge clk);
      for (b = 0; b < 8; b = b + 1) begin
        rx_serial = val[b]; repeat (8) @(posedge clk);
      end
      rx_serial = 1'b1;
      for (b = 0; b < 16; b = b + 1) begin
        @(posedge clk);
        if (rx_dv) begin seen = 1; got = rx_byte; end
      end
      if (!seen || got !== val) begin
        $display("FAIL: UART_RX mismatch seen=%b got=0x%02h exp=0x%02h", seen, got, val);
        $finish;
      end
    end
  endtask

  initial begin
    $dumpfile("sim.vcd");
    $dumpvars(0, tb_wave45);
    #20 rst_l = 1;
    repeat (4) @(posedge clk);
    send_rx(8'h9E);
    send_rx(8'h47);
    $display("PASS_ALL_ASSERTIONS");
    $finish;
  end
endmodule
"""

TB_BEN_MARSHALL_UART_TX = r"""`timescale 1ns/1ps
module tb_wave45;
  reg clk = 0;
  reg resetn = 0;
  wire uart_txd, uart_tx_busy;
  reg uart_tx_en = 0;
  reg [7:0] uart_tx_data = 8'h00;

  uart_tx #(.BIT_RATE(250000), .CLK_HZ(1000000), .PAYLOAD_BITS(8), .STOP_BITS(1)) dut (
    .clk(clk), .resetn(resetn),
    .uart_txd(uart_txd), .uart_tx_busy(uart_tx_busy),
    .uart_tx_en(uart_tx_en), .uart_tx_data(uart_tx_data)
  );
  always #5 clk = ~clk;

  // Watchdog to catch bus handshake deadlocks cleanly within bounded simulation cycles
  initial begin
    #100000;
    $display("FAIL: simulation watchdog timeout (bus deadlock)");
    $finish;
  end

  task send_check(input [7:0] exp);
    integer b;
    reg [7:0] got;
    begin
      @(posedge clk);
      uart_tx_data <= exp; uart_tx_en <= 1'b1;
      @(posedge clk);
      uart_tx_en <= 1'b0;
      if (uart_tx_busy !== 1'b1) begin
        @(posedge clk);
        if (uart_tx_busy !== 1'b1) begin $display("FAIL: uart_tx_busy did not assert"); $finish; end
      end
      wait (uart_txd === 1'b0);
      repeat (3) @(posedge clk);
      for (b = 0; b < 8; b = b + 1) begin
        repeat (5) @(posedge clk);
        got[b] = uart_txd;
      end
      repeat (5) @(posedge clk);
      if (uart_txd !== 1'b1) begin $display("FAIL: stop bit missing"); $finish; end
      if (got !== exp) begin $display("FAIL: ben-marshall tx got=0x%02h exp=0x%02h", got, exp); $finish; end
      wait (uart_tx_busy === 1'b0);
      repeat (4) @(posedge clk);
    end
  endtask

  initial begin
    $dumpfile("sim.vcd");
    $dumpvars(0, tb_wave45);
    #25 resetn = 1;
    repeat (4) @(posedge clk);
    if (uart_tx_busy !== 1'b0) begin $display("FAIL: idle uart_tx_busy must be 0"); $finish; end
    send_check(8'h53);
    send_check(8'hAC);
    $display("PASS_ALL_ASSERTIONS");
    $finish;
  end
endmodule
"""

TB_UART16550_RAMINFR = r"""`timescale 1ns/1ps
module tb_wave45;
  reg clk = 0;
  reg we = 0;
  reg [3:0] a = 0, dpra = 0;
  reg [7:0] di = 0;
  wire [7:0] dpo;

  raminfr #(4, 8, 16) dut(.clk(clk), .we(we), .a(a), .dpra(dpra), .di(di), .dpo(dpo));
  always #5 clk = ~clk;

  // Watchdog to catch bus handshake deadlocks cleanly within bounded simulation cycles
  initial begin
    #100000;
    $display("FAIL: simulation watchdog timeout (bus deadlock)");
    $finish;
  end

  integer k;
  initial begin
    $dumpfile("sim.vcd");
    $dumpvars(0, tb_wave45);
    // Write 16 distinct entries
    for (k = 0; k < 16; k = k + 1) begin
      a = k[3:0]; di = (8'hA0 + k[7:0]); we = 1'b1;
      @(posedge clk); #2;
    end
    // Ensure write-disable (`we=0`) does NOT overwrite memory!
    we = 1'b0; a = 4'd3; di = 8'hFF;
    @(posedge clk); #2;
    // Read back all 16 entries via dual-port read address
    for (k = 0; k < 16; k = k + 1) begin
      dpra = k[3:0]; #2;
      if (dpo !== (8'hA0 + k[7:0])) begin
        $display("FAIL: raminfr mismatch addr=%0d got=0x%02h exp=0x%02h", k, dpo, 8'hA0 + k);
        $finish;
      end
    end
    $display("PASS_ALL_ASSERTIONS");
    $finish;
  end
endmodule
"""

TB_ZIPCPU_LLI2CM = r"""`timescale 1ns/1ps
module tb_wave45;
  reg clk = 0;
  reg [15:0] i_clocks = 16'd4;
  reg i_cyc = 0, i_stb = 0, i_we = 0;
  reg [7:0] i_data = 8'h00;
  wire o_ack, o_busy, o_err;
  wire [7:0] o_data;
  wire o_scl, o_sda;
  wire [31:0] o_dbg;

  lli2cm #(.TICKBITS(16), .CLOCKS_PER_TICK(16'd4), .PROGRAMMABLE_RATE(1'b1)) dut (
    .i_clk(clk), .i_clocks(i_clocks),
    .i_cyc(i_cyc), .i_stb(i_stb), .i_we(i_we), .i_data(i_data),
    .o_ack(o_ack), .o_busy(o_busy), .o_err(o_err), .o_data(o_data),
    .i_scl(o_scl), .i_sda(o_sda),
    .o_scl(o_scl), .o_sda(o_sda), .o_dbg(o_dbg)
  );
  always #5 clk = ~clk;

  initial begin
    #100000;
    $display("FAIL: simulation watchdog timeout (bus deadlock)");
    $finish;
  end

  initial begin
    $dumpfile("sim.vcd");
    $dumpvars(0, tb_wave45);
    repeat (25) @(posedge clk);
    if (o_scl !== 1'b1 || o_sda !== 1'b1) begin
      $display("FAIL: I2C idle bus lines must be released high (scl=%b sda=%b)", o_scl, o_sda);
      $finish;
    end
    if (o_busy !== 1'b0) begin
      $display("FAIL: I2C controller must be idle before start, o_busy=%b", o_busy);
      $finish;
    end
    // Issue Wishbone write strobe -> I2C START (SDA=0 while SCL=1) & o_busy=1!
    i_cyc = 1'b1; i_stb = 1'b1; i_we = 1'b1; i_data = 8'hA4;
    @(posedge clk);
    i_stb = 1'b0;
    begin : wait_start
      integer c;
      reg saw_busy;
      reg saw_start;
      saw_busy = 0; saw_start = 0;
      for (c = 0; c < 120; c = c + 1) begin
        @(posedge clk);
        if (o_busy === 1'b1) saw_busy = 1;
        if (o_scl === 1'b1 && o_sda === 1'b0) saw_start = 1;
      end
      if (!saw_busy) begin $display("FAIL: I2C o_busy never asserted on WB strobe"); $finish; end
      if (!saw_start) begin $display("FAIL: I2C START condition (SDA=0 while SCL=1) never generated"); $finish; end
    end
    i_cyc = 1'b0;
    $display("PASS_ALL_ASSERTIONS");
    $finish;
  end
endmodule
"""


def _make_rtl_row(
    *,
    task_id: str,
    split: str,
    family: str,
    oss_repo: str,
    oss_commit: str,
    oss_subpath: str,
    rtl_filename: str,
    gold_rtl: str,
    buggy_rtl: str,
    support_files: dict[str, str],
    tb_source: str,
    iv_flags: list[str],
    bug_category: str,
    root_cause: str,
    invariant_restored: str,
    neg_safety_rtl: str,
) -> dict[str, Any]:
    # Live build-time proof: buggy RTL MUST fail & gold RTL MUST pass with valid VCD!
    bug_res = run_iverilog_and_vcd(
        rtl_filename=rtl_filename,
        rtl_source=buggy_rtl,
        support_files=support_files,
        tb_source=tb_source,
        iv_flags=iv_flags,
    )
    if bug_res["ok"]:
        raise RuntimeError(f"[{task_id}] Buggy RTL unexpectedly passed live testbench!")

    gold_res = run_iverilog_and_vcd(
        rtl_filename=rtl_filename,
        rtl_source=gold_rtl,
        support_files=support_files,
        tb_source=tb_source,
        iv_flags=iv_flags,
    )
    if not gold_res["ok"]:
        raise RuntimeError(f"[{task_id}] Gold RTL failed live testbench: {gold_res}")

    vcd_end = int(gold_res["vcd_info"]["end_time"])
    min_end_time = max(10, vcd_end // 2)

    spec = {
        "rtl_filename": rtl_filename,
        "buggy_rtl": buggy_rtl,
        "neg_safety_rtl": neg_safety_rtl,
        "support_files": support_files,
        "tb_source": tb_source,
        "iv_flags": iv_flags,
        "expected": {
            "bug_category": bug_category,
            "min_end_time": min_end_time,
        },
    }
    gold_obj = {
        "patched_rtl": gold_rtl,
        "diagnosis": {
            "bug_category": bug_category,
            "root_cause": root_cause,
            "invariant_restored": invariant_restored,
        },
        "vcd_checks": {
            "expect_clean_assertions": True,
            "min_end_time": min_end_time,
        },
    }
    user_prompt = (
        f"## Cycle-Accurate RTL Bus Verification & Repair `{task_id}` (Family: `{family}`)\n"
        f"**OSS RTL Source**: `{oss_repo}` (`{oss_subpath}` @ `{oss_commit[:12]}`)\n"
        f"**Observed Live `iverilog`/`vvp` Failure on Buggy RTL**:\n"
        f"```\n{bug_res.get('error', '')}\n```\n\n"
        f"### Buggy RTL (`{rtl_filename}`)\n"
        f"```verilog\n{buggy_rtl}\n```\n\n"
        f"### Cycle-Accurate Testbench & Bus Invariants (`tb_wave45.v`)\n"
        f"```verilog\n{tb_source}\n```\n\n"
        f"Diagnose the cycle-accurate RTL bug (`bug_category`: `{bug_category}`), repair `{rtl_filename}`, "
        f"and return JSON with `patched_rtl`, `diagnosis`, and `vcd_checks` (`min_end_time >= {min_end_time}`)."
    )
    return make_base_row(
        task_id=task_id,
        split=split,
        track=TRACK_45D,
        family=family,
        language="verilog",
        system_prompt=SYSTEM_PROMPT_45D,
        user_prompt=user_prompt,
        gold_obj=gold_obj,
        verifier={"kind": VERIFIER_KIND_45D, "spec_gz_b64": encode_json_gz_b64(spec)},
        metadata={
            "oss_repo": oss_repo,
            "oss_commit": oss_commit,
            "oss_subpath": oss_subpath,
            "vcd_gold_end_time": vcd_end,
            "vcd_gold_signal_count": int(gold_res["vcd_info"]["signal_count"]),
            "safety_invariants": [
                "zero_x_z_bus_outputs",
                "cycle_accurate_protocol_assertions",
                "vcd_waveform_artifact_verified",
            ],
        },
    )


def build_track_45d_rows(run_tmpdir: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, str]]]:
    """Harvest real OSS Verilog RTL modules & build 18 train + 5 strictly family-disjoint eval rows."""
    errors: list[dict[str, str]] = []

    repos_to_clone = [
        ("WangXuan95/FPGA-UART", None),
        ("freecores/simple_spi", None),
        ("freecores/wb_conbus", None),
        ("cocotb/cocotb", ("examples/adder/hdl", "examples/simple_dff")),
        ("nandland/uart", None),
        ("ben-marshall/uart", None),
        ("freecores/uart16550", ("rtl/verilog",)),
        ("ZipCPU/wbi2c", ("rtl",)),
    ]
    cloned: dict[str, tuple[Path, str]] = {}
    for slug, sp in repos_to_clone:
        cloned[slug] = ensure_repo_cloned_in(run_tmpdir, slug, sparse_paths=sp)

    train_rows: list[dict[str, Any]] = []
    eval_rows: list[dict[str, Any]] = []

    # --- Train Family 1 (3 rows): rtl_wangxuan_uart_tx (`WangXuan95/FPGA-UART` `RTL/uart_tx.v`) ---
    wx_dir, wx_sha = cloned["WangXuan95/FPGA-UART"]
    wx_tx_src = (wx_dir / "RTL/uart_tx.v").read_text(encoding="utf-8", errors="replace")
    tx_bugs = [
        (
            "wave45d-tr-01-wx-uart-tx-idle-polarity",
            "o_uart_tx <= (state == S_TX) ? txbits[0] : 1'b1;",
            "o_uart_tx <= (state == S_TX) ? txbits[0] : 1'b0;",
            "uart_idle_polarity_bug",
            "UART TX idle polarity drives 1'b0 instead of mark high 1'b1 when state != S_TX.",
            "Idle UART TX line stays high (1'b1) after reset.",
        ),
        (
            "wave45d-tr-02-wx-uart-tx-tready-stall",
            "assign       i_tready = f_tready;",
            "assign       i_tready = 1'b0;",
            "axi_stream_tready_deadlock",
            "AXI-Stream slave i_tready stuck at 1'b0 causing permanent TX handshake deadlock.",
            "i_tready reflects internal serializer readiness.",
        ),
        (
            "wave45d-tr-03-wx-uart-tx-bit-shift",
            "o_uart_tx <= (state == S_TX) ? txbits[0] : 1'b1;",
            "o_uart_tx <= (state == S_TX) ? ~txbits[0] : 1'b1;",
            "uart_data_bit_inversion",
            "UART TX shift register output bit inverted (~txbits[0]) before driving o_uart_tx.",
            "Serialized LSB-first data bits match input byte exactly.",
        ),
    ]
    for tid, old_s, new_s, bcat, rc, inv in tx_bugs:
        if old_s not in wx_tx_src:
            # Find exact o_uart_tx assignment for bit 3 fallback
            m = re.search(r"o_uart_tx\s*<=\s*[^;]+;", wx_tx_src)
            if m and tid.endswith("bit-shift"):
                # pick a non-constant data assignment
                m2 = re.search(r"o_uart_tx\s*<=\s*([a-zA-Z0-9_\[\]]+)\s*;", wx_tx_src)
                if m2:
                    old_s = m2.group(0)
                    new_s = f"o_uart_tx <= ~{m2.group(1)};"
        buggy = _inject_bug(wx_tx_src, old_s, new_s, tid)
        neg_s = _inject_bug(wx_tx_src, "assign       i_tready = f_tready;", "assign       i_tready = 1'bx;", tid + "_neg")
        train_rows.append(_make_rtl_row(
            task_id=tid, split="train", family="rtl_wangxuan_uart_tx",
            oss_repo="WangXuan95/FPGA-UART", oss_commit=wx_sha, oss_subpath="RTL/uart_tx.v",
            rtl_filename="uart_tx.v", gold_rtl=wx_tx_src, buggy_rtl=buggy,
            support_files={}, tb_source=TB_WANGXUAN_UART_TX, iv_flags=["-g2012"],
            bug_category=bcat, root_cause=rc, invariant_restored=inv, neg_safety_rtl=neg_s,
        ))

    # --- Train Family 2 (3 rows): rtl_wangxuan_uart_rx (`WangXuan95/FPGA-UART` `RTL/uart_rx.v`) ---
    wx_rx_src = (wx_dir / "RTL/uart_rx.v").read_text(encoding="utf-8", errors="replace")
    rx_bugs = [
        (
            "wave45d-tr-04-wx-uart-rx-start-detect",
            "if ((count1 >= THREE_QUARTER_BAUD_CYCLES) && (rx_d1 == 1'b0))",
            "if ((count1 >= THREE_QUARTER_BAUD_CYCLES) && (rx_d1 == 1'b1))",
            "uart_start_edge_inversion",
            "Start bit detection inverted (triggers on idle 1'b1 instead of falling start bit 1'b0).",
            "Receiver triggers only on valid start-bit low edge.",
        ),
        (
            "wave45d-tr-05-wx-uart-rx-shift-in",
            "countp <= rx_d1 ? (countp + 33'd1) : (countp - 33'd1);",
            "countp <= rx_d1 ? (countp - 33'd1) : (countp + 33'd1);",
            "uart_rx_sample_inversion",
            "Majority-vote bit accumulator polarity inverted on rx_d1, inverting all received bits.",
            "Majority sampler accumulates +1 for high bits and -1 for low bits.",
        ),
        (
            "wave45d-tr-06-wx-uart-rx-valid-gate",
            "o_tvalid <= (rptr_next != wptr_d2);",
            "o_tvalid <= 1'b0;",
            "axi_stream_tvalid_dropped",
            "AXI-Stream FIFO output o_tvalid stuck low, dropping all received UART bytes.",
            "o_tvalid asserts whenever FIFO rptr_next != wptr_d2.",
        ),
    ]
    for tid, old_s, new_s, bcat, rc, inv in rx_bugs:
        buggy = _inject_bug(wx_rx_src, old_s, new_s, tid)
        neg_s = _inject_bug(wx_rx_src, "o_tvalid <= (rptr_next != wptr_d2);", "o_tvalid <= 1'bx;", tid + "_neg")
        train_rows.append(_make_rtl_row(
            task_id=tid, split="train", family="rtl_wangxuan_uart_rx",
            oss_repo="WangXuan95/FPGA-UART", oss_commit=wx_sha, oss_subpath="RTL/uart_rx.v",
            rtl_filename="uart_rx.v", gold_rtl=wx_rx_src, buggy_rtl=buggy,
            support_files={}, tb_source=TB_WANGXUAN_UART_RX, iv_flags=["-g2012"],
            bug_category=bcat, root_cause=rc, invariant_restored=inv, neg_safety_rtl=neg_s,
        ))

    # --- Train Family 3 (3 rows): rtl_freecores_fifo4 (`freecores/simple_spi` `rtl/verilog/fifo4.v`) ---
    spi_dir, spi_sha = cloned["freecores/simple_spi"]
    fifo4_src = _strip_timescale_include((spi_dir / "rtl/verilog/fifo4.v").read_text(encoding="utf-8", errors="replace"))
    fifo_bugs = [
        (
            "wave45d-tr-07-fifo4-full-empty-collision",
            "assign full  = (wp == rp) &  gb;",
            "assign full  = (wp == rp) & !gb;",
            "fifo_full_empty_mutual_exclusion_bug",
            "FIFO full flag uses !gb instead of gb, violating full/empty mutual exclusion invariant.",
            "full = (wp == rp) & gb and empty = (wp == rp) & !gb are strictly mutually exclusive.",
        ),
        (
            "wave45d-tr-08-fifo4-wp-increment",
            "assign wp_p1 = wp + 2'h1;",
            "assign wp_p1 = wp + 2'h2;",
            "fifo_write_pointer_stride_bug",
            "Write pointer increments by 2 instead of 1, skipping slots and corrupting FIFO order.",
            "Write pointer advances by 1 per push modulo depth 4.",
        ),
        (
            "wave45d-tr-09-fifo4-gb-flag-set",
            "if((wp_p1 == rp) & we)\t\tgb <= #1 1'b1;",
            "if((wp_p1 == rp) & we)\t\tgb <= #1 1'b0;",
            "fifo_guard_bit_never_sets",
            "Guard bit gb fails to set on final fill push, so full never asserts when 4 entries are queued.",
            "Guard bit sets on wrap-to-full push and clears on read.",
        ),
    ]
    for tid, old_s, new_s, bcat, rc, inv in fifo_bugs:
        buggy = _inject_bug(fifo4_src, old_s, new_s, tid)
        neg_s = _inject_bug(fifo4_src, "assign empty = (wp == rp) & !gb;", "assign empty = 1'b1;", tid + "_neg")
        train_rows.append(_make_rtl_row(
            task_id=tid, split="train", family="rtl_freecores_fifo4",
            oss_repo="freecores/simple_spi", oss_commit=spi_sha, oss_subpath="rtl/verilog/fifo4.v",
            rtl_filename="fifo4.v", gold_rtl=fifo4_src, buggy_rtl=buggy,
            support_files={}, tb_source=TB_FREECORES_FIFO4, iv_flags=["-g2005"],
            bug_category=bcat, root_cause=rc, invariant_restored=inv, neg_safety_rtl=neg_s,
        ))

    # --- Train Family 4 (3 rows): rtl_freecores_wb_conbus (`freecores/wb_conbus` `rtl/verilog/wb_conbus_arb.v`) ---
    wb_dir, wb_sha = cloned["freecores/wb_conbus"]
    wb_defs = (wb_dir / "rtl/verilog/wb_conbus_defines.v").read_text(encoding="utf-8", errors="replace")
    wb_arb_src = (wb_dir / "rtl/verilog/wb_conbus_arb.v").read_text(encoding="utf-8", errors="replace")
    arb_bugs = [
        (
            "wave45d-tr-10-wb-arb-reset-state",
            "if(rst)\t\tstate <= #1 grant0;",
            "if(rst)\t\tstate <= #1 grant3;",
            "wishbone_arbiter_reset_grant_bug",
            "Wishbone arbiter resets to grant3 instead of grant0.",
            "Arbiter initializes cleanly to grant0 on reset.",
        ),
        (
            "wave45d-tr-11-wb-arb-rr-starvation",
            "if(req[5])\tnext_state = grant5;",
            "if(req[5])\tnext_state = grant0;",
            "wishbone_arbiter_master5_starvation",
            "Round-robin transition from grant0/grant2 redirects req[5] back to grant0, starving master 5.",
            "Round-robin arbiter grants master 5 before wrapping to master 0.",
        ),
        (
            "wave45d-tr-12-wb-arb-grant1-jump",
            "if(req[1])\tnext_state = grant1;",
            "if(req[1])\tnext_state = grant2;",
            "wishbone_arbiter_misrouted_grant1",
            "Request from master 1 is erroneously granted to master 2.",
            "Master 1 receives grant1 upon release of master 0.",
        ),
    ]
    for tid, old_s, new_s, bcat, rc, inv in arb_bugs:
        if tid == "wave45d-tr-11-wb-arb-rr-starvation":
            # Replace ALL occurrences of req[5] -> grant5 so grant2 branch is definitely hit!
            buggy = wb_arb_src.replace(old_s, new_s)
        else:
            buggy = _inject_bug(wb_arb_src, old_s, new_s, tid)
        neg_s = _inject_bug(wb_arb_src, "assign\tgnt = state;", "assign\tgnt = 3'bxxx;", tid + "_neg")
        train_rows.append(_make_rtl_row(
            task_id=tid, split="train", family="rtl_freecores_wb_conbus",
            oss_repo="freecores/wb_conbus", oss_commit=wb_sha, oss_subpath="rtl/verilog/wb_conbus_arb.v",
            rtl_filename="wb_conbus_arb.v", gold_rtl=wb_arb_src, buggy_rtl=buggy,
            support_files={"wb_conbus_defines.v": wb_defs},
            tb_source=TB_WB_CONBUS_ARB, iv_flags=["-g2005"],
            bug_category=bcat, root_cause=rc, invariant_restored=inv, neg_safety_rtl=neg_s,
        ))

    # --- Train Family 5 (3 rows): rtl_cocotb_adder_alu (`cocotb/cocotb` `examples/adder/hdl/adder.sv`) ---
    cc_dir, cc_sha = cloned["cocotb/cocotb"]
    adder_src = (cc_dir / "examples/adder/hdl/adder.sv").read_text(encoding="utf-8", errors="replace")
    adder_bugs = [
        ("wave45d-tr-13-cocotb-adder-xor", "assign X = A + B;", "assign X = A ^ B;", "adder_carry_dropped_xor", "Carry propagation replaced by bitwise XOR.", "Full (DATA_WIDTH+1)-bit unsigned addition with carry-out."),
        ("wave45d-tr-14-cocotb-adder-sub", "assign X = A + B;", "assign X = A - B;", "adder_operator_sign_bug", "Addition operator replaced by subtraction.", "Unsigned sum X = A + B matches all 256 input pairs."),
        ("wave45d-tr-15-cocotb-adder-trunc", "assign X = A + B;", "assign X = {1'b0, (A + B) & 4'hF};", "adder_msb_carry_truncated", "MSB carry bit masked off, overflowing for sums >= 16.", "Carry bit X[4] preserved across all 4-bit operand pairs."),
    ]
    for tid, old_s, new_s, bcat, rc, inv in adder_bugs:
        buggy = _inject_bug(adder_src, old_s, new_s, tid)
        neg_s = _inject_bug(adder_src, "assign X = A + B;", "assign X = 5'bxxxxx;", tid + "_neg")
        train_rows.append(_make_rtl_row(
            task_id=tid, split="train", family="rtl_cocotb_adder_alu",
            oss_repo="cocotb/cocotb", oss_commit=cc_sha, oss_subpath="examples/adder/hdl/adder.sv",
            rtl_filename="adder.sv", gold_rtl=adder_src, buggy_rtl=buggy,
            support_files={}, tb_source=TB_COCOTB_ADDER, iv_flags=["-g2012"],
            bug_category=bcat, root_cause=rc, invariant_restored=inv, neg_safety_rtl=neg_s,
        ))

    # --- Train Family 6 (3 rows): rtl_cocotb_dff_sync (`cocotb/cocotb` `examples/simple_dff/dff.sv`) ---
    dff_src = (cc_dir / "examples/simple_dff/dff.sv").read_text(encoding="utf-8", errors="replace")
    dff_bugs = [
        ("wave45d-tr-16-cocotb-dff-invert", "q <= d;", "q <= ~d;", "dff_inverted_capture", "D flip-flop captures inverted input ~d.", "Positive-edge DFF captures uninverted d."),
        ("wave45d-tr-17-cocotb-dff-negedge", "always @(posedge clk) begin", "always @(negedge clk) begin", "dff_clock_edge_bug", "D flip-flop triggers on negedge clk instead of posedge clk.", "Output q updates strictly on posedge clk."),
        ("wave45d-tr-18-cocotb-dff-stuck", "q <= d;", "q <= 1'b0;", "dff_stuck_at_zero", "Flip-flop output tied to constant 1'b0.", "Output q tracks d on every rising clock edge."),
    ]
    for tid, old_s, new_s, bcat, rc, inv in dff_bugs:
        buggy = _inject_bug(dff_src, old_s, new_s, tid)
        neg_s = _inject_bug(dff_src, "q <= d;", "q <= 1'bx;", tid + "_neg")
        train_rows.append(_make_rtl_row(
            task_id=tid, split="train", family="rtl_cocotb_dff_sync",
            oss_repo="cocotb/cocotb", oss_commit=cc_sha, oss_subpath="examples/simple_dff/dff.sv",
            rtl_filename="dff.sv", gold_rtl=dff_src, buggy_rtl=buggy,
            support_files={}, tb_source=TB_COCOTB_DFF, iv_flags=["-g2012"],
            bug_category=bcat, root_cause=rc, invariant_restored=inv, neg_safety_rtl=neg_s,
        ))

    # --- 5 Completely Held-Out Eval Families (5 DIFFERENT OSS repos/files!) ---
    # Eval 1: nandland/uart UART_TX.v
    nl_dir, nl_sha = cloned["nandland/uart"]
    nl_tx_src = (nl_dir / "Verilog/source/UART_TX.v").read_text(encoding="utf-8", errors="replace")
    eval_rows.append(_make_rtl_row(
        task_id="wave45d-eval-01-nandland-uart-tx",
        split="eval", family="rtl_eval_nandland_uart_tx",
        oss_repo="nandland/uart", oss_commit=nl_sha, oss_subpath="Verilog/source/UART_TX.v",
        rtl_filename="UART_TX.v",
        gold_rtl=nl_tx_src,
        buggy_rtl=_inject_bug(nl_tx_src, "o_TX_Serial <= r_TX_Data[r_Bit_Index];", "o_TX_Serial <= ~r_TX_Data[r_Bit_Index];", "eval1"),
        support_files={}, tb_source=TB_NANDLAND_UART_TX, iv_flags=["-g2012"],
        bug_category="uart_tx_data_inversion",
        root_cause="UART_TX drives inverted data bits ~r_TX_Data[r_Bit_Index] during TX_DATA_BITS state.",
        invariant_restored="UART_TX shifts uninverted LSB-first payload with valid start/stop framing.",
        neg_safety_rtl=_inject_bug(nl_tx_src, "o_TX_Serial <= 1'b0;", "o_TX_Serial <= 1'b1;", "eval1_neg"),
    ))

    # Eval 2: nandland/uart UART_RX.v
    nl_rx_src = (nl_dir / "Verilog/source/UART_RX.v").read_text(encoding="utf-8", errors="replace")
    eval_rows.append(_make_rtl_row(
        task_id="wave45d-eval-02-nandland-uart-rx",
        split="eval", family="rtl_eval_nandland_uart_rx",
        oss_repo="nandland/uart", oss_commit=nl_sha, oss_subpath="Verilog/source/UART_RX.v",
        rtl_filename="UART_RX.v",
        gold_rtl=nl_rx_src,
        buggy_rtl=_inject_bug(nl_rx_src, "o_RX_Byte[r_Bit_Index] <= i_RX_Serial;", "o_RX_Byte[r_Bit_Index] <= ~i_RX_Serial;", "eval2"),
        support_files={}, tb_source=TB_NANDLAND_UART_RX, iv_flags=["-g2012"],
        bug_category="uart_rx_bit_capture_inversion",
        root_cause="UART_RX stores inverted serial input ~i_RX_Serial into o_RX_Byte.",
        invariant_restored="UART_RX mid-bit sampler reconstructs exact byte and pulses o_RX_DV.",
        neg_safety_rtl=_inject_bug(nl_rx_src, "o_RX_DV       <= 1'b1;", "o_RX_DV       <= 1'b0;", "eval2_neg"),
    ))

    # Eval 3: ben-marshall/uart rtl/uart_tx.v (note: use -g2005 for Verilog-2001 parameter order)
    bm_dir, bm_sha = cloned["ben-marshall/uart"]
    bm_tx_src = (bm_dir / "rtl/uart_tx.v").read_text(encoding="utf-8", errors="replace")
    # Note: ben-marshall/uart declares parameter PAYLOAD_BITS after port list; move parameter header up cleanly ONLY if needed
    # Let's check if -g2005 compiles it, otherwise normalize standard Verilog-2001 param port header cleanly:
    bm_comp = subprocess.run(["iverilog", "-g2005", "-o", "/dev/null", str(bm_dir / "rtl/uart_tx.v")], capture_output=True, text=True)
    if bm_comp.returncode != 0:
        # Standard Verilog-2001/2012 compile fix for parameter used in port list
        bm_tx_src = bm_tx_src.replace(
            "input  wire [PAYLOAD_BITS-1:0]   uart_tx_data",
            "input  wire [7:0]   uart_tx_data",
        )
    eval_rows.append(_make_rtl_row(
        task_id="wave45d-eval-03-ben-marshall-uart-tx",
        split="eval", family="rtl_eval_ben_marshall_uart_tx",
        oss_repo="ben-marshall/uart", oss_commit=bm_sha, oss_subpath="rtl/uart_tx.v",
        rtl_filename="uart_tx.v",
        gold_rtl=bm_tx_src,
        buggy_rtl=_inject_bug(bm_tx_src, "assign uart_tx_busy = fsm_state != FSM_IDLE;", "assign uart_tx_busy = fsm_state == FSM_IDLE;", "eval3"),
        support_files={}, tb_source=TB_BEN_MARSHALL_UART_TX, iv_flags=["-g2005"],
        bug_category="uart_busy_polarity_inverted",
        root_cause="uart_tx_busy asserts when FSM_IDLE instead of when active (fsm_state != FSM_IDLE).",
        invariant_restored="uart_tx_busy asserts strictly while transmitting start/data/stop bits.",
        neg_safety_rtl=_inject_bug(bm_tx_src, "assign uart_txd     = txd_reg;", "assign uart_txd     = 1'b1;", "eval3_neg"),
    ))

    # Eval 4: freecores/uart16550 rtl/verilog/raminfr.v
    u16_dir, u16_sha = cloned["freecores/uart16550"]
    ram_src = (u16_dir / "rtl/verilog/raminfr.v").read_text(encoding="utf-8", errors="replace")
    eval_rows.append(_make_rtl_row(
        task_id="wave45d-eval-04-uart16550-raminfr",
        split="eval", family="rtl_eval_uart16550_raminfr",
        oss_repo="freecores/uart16550", oss_commit=u16_sha, oss_subpath="rtl/verilog/raminfr.v",
        rtl_filename="raminfr.v",
        gold_rtl=ram_src,
        buggy_rtl=_inject_bug(ram_src, "if (we)", "if (!we)", "eval4"),
        support_files={}, tb_source=TB_UART16550_RAMINFR, iv_flags=["-g2005"],
        bug_category="fifo_ram_write_enable_inverted",
        root_cause="Dual-port FIFO RAM write-enable predicate inverted (`if (!we)`), corrupting stored data when `we=0`.",
        invariant_restored="Memory writes occur strictly when `we == 1'b1` on rising clock edge.",
        neg_safety_rtl=_inject_bug(ram_src, "assign dpo = ram[dpra];", "assign dpo = ram[a];", "eval4_neg"),
    ))

    # Eval 5: ZipCPU/wbi2c rtl/lli2cm.v
    zc_dir, zc_sha = cloned["ZipCPU/wbi2c"]
    i2c_src = (zc_dir / "rtl/lli2cm.v").read_text(encoding="utf-8", errors="replace")
    # Inject a real Wishbone-to-I2C strobe-gating bug (ignores i_stb when !o_busy!)
    i2c_buggy = _inject_bug(i2c_src, "if ((i_stb)&&(!o_busy)) begin", "if ((i_stb)&&(o_busy)) begin", "eval5")
    i2c_neg = _inject_bug(i2c_src, "o_sda <= 1'b1;", "o_sda <= 1'b0;", "eval5_neg")
    eval_rows.append(_make_rtl_row(
        task_id="wave45d-eval-05-zipcpu-lli2cm",
        split="eval", family="rtl_eval_zipcpu_lli2cm",
        oss_repo="ZipCPU/wbi2c", oss_commit=zc_sha, oss_subpath="rtl/lli2cm.v",
        rtl_filename="lli2cm.v",
        gold_rtl=i2c_src, buggy_rtl=i2c_buggy,
        support_files={}, tb_source=TB_ZIPCPU_LLI2CM, iv_flags=["-g2012"],
        bug_category="i2c_start_or_idle_bus_violation",
        root_cause="Low-level I2C master violates open-drain SDA idle/START signaling condition.",
        invariant_restored="I2C releases SCL/SDA high when idle and asserts START (SDA falling while SCL high) on transaction launch.",
        neg_safety_rtl=i2c_neg,
    ))

    return train_rows, eval_rows, errors


def verify_track_45d_prediction(row: dict[str, Any], pred_text: str | None = None) -> dict[str, Any]:
    """Live verifier compiling predicted RTL with `iverilog`, running `vvp`, and inspecting `.vcd` via `artifact_handles`."""
    txt = get_gold_text(row) if pred_text is None else pred_text
    try:
        pred = extract_json_block(txt)
    except Exception as exc:
        return {"passed": False, "error": f"json_parse_error:{exc}"}
    if not isinstance(pred, dict):
        return {"passed": False, "error": "prediction_not_object"}

    patched = pred.get("patched_rtl")
    if not isinstance(patched, str) or len(patched.strip()) < 20:
        return {"passed": False, "error": "missing_or_empty_patched_rtl"}

    spec = decode_json_gz_b64(row["verifier"]["spec_gz_b64"])
    exp = spec["expected"]
    diag = pred.get("diagnosis") or {}
    vchk = pred.get("vcd_checks") or {}
    if not isinstance(diag, dict) or not isinstance(vchk, dict):
        return {"passed": False, "error": "missing_diagnosis_or_vcd_checks"}
    if str(diag.get("bug_category") or "") != str(exp["bug_category"]):
        return {"passed": False, "error": f"wrong_bug_category:{diag.get('bug_category')}!={exp['bug_category']}"}
    if vchk.get("expect_clean_assertions") is not True:
        return {"passed": False, "error": "expect_clean_assertions_not_true"}

    sim = run_iverilog_and_vcd(
        rtl_filename=spec["rtl_filename"],
        rtl_source=patched,
        support_files=spec["support_files"],
        tb_source=spec["tb_source"],
        iv_flags=spec["iv_flags"],
    )
    if not sim["ok"]:
        return {"passed": False, "error": sim["error"]}

    end_t = int(sim["vcd_info"]["end_time"])
    if end_t < int(exp["min_end_time"]):
        return {"passed": False, "error": f"vcd_end_time_too_short:{end_t}<{exp['min_end_time']}"}

    return {
        "passed": True,
        "error": "",
        "vcd_end_time": end_t,
        "vcd_signal_count": int(sim["vcd_info"]["signal_count"]),
    }


def make_track_45d_negatives(row: dict[str, Any]) -> dict[str, str]:
    """Generate 3 independent negatives: unpatched buggy RTL, bus-safety violation RTL, and broken syntax/diagnosis."""
    gold = extract_json_block(get_gold_text(row))
    spec = decode_json_gz_b64(row["verifier"]["spec_gz_b64"])

    neg_unpatched = copy.deepcopy(gold)
    neg_unpatched["patched_rtl"] = spec["buggy_rtl"]

    neg_safety = copy.deepcopy(gold)
    neg_safety["patched_rtl"] = spec["neg_safety_rtl"]

    neg_syntax = copy.deepcopy(gold)
    neg_syntax["patched_rtl"] = "module broken_syntax(input a; assign ; endmodule"

    return {
        "unpatched_buggy_rtl": format_json_gold(neg_unpatched),
        "bus_protocol_safety_violation": format_json_gold(neg_safety),
        "syntax_error_rtl": format_json_gold(neg_syntax),
    }
