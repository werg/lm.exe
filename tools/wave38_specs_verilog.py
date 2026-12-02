#!/usr/bin/env python3
"""Wave 38 Verilog RTL (Icarus Verilog / vvp) real-OSS task specifications.

9 strictly disjoint permissive OSS Verilog RTL repositories (30 rows total):
  - Train (6 repos x 4 tasks = 24 rows: 2 exec_json + 2 native_bugfix per repo):
      1. nandland/getting-started-with-fpgas   (MIT)        — LFSR, Debounce filter, Dual-Port RAM FIFO
      2. teekamkhandelwal/asynchronous_fifo    (MIT)        — Gray-code CDC async FIFO
      3. nanamake/r22sdf                       (MIT)        — Radix-2^2 SDF FFT stage, butterfly & complex mul
      4. roo16kie/MAC_Verilog                  (MIT)        — 4-state handshaking signed MAC unit
      5. Divyajyotipatra10/APB_UART_SLAVE      (MIT)        — Modulo-depth FIFO, baud divider & UART TX
      6. splinedrive/i2c_oled_fpga_bresenham   (ISC)        — I2C master FSM & OLED framebuffer
  - Eval (3 repos x 2 tasks = 6 rows: 1 exec_json + 1 native_bugfix per repo):
      7. z3oya/fft_verilog                     (MIT)        — 4-point pipelined radix-2 fixed-point FFT
      8. ilyajob05/verilog_modules             (MIT)        — 100MHz RMII Ethernet dibit transmitter
      9. lucky-wfw/IC_System_Design            (Apache-2.0) — OpenMIPS execute unit & forwarding regfile
"""

from __future__ import annotations

from typing import Any

from wave38_prolog_functional_rtl_jq import (
    build_bugfix_row,
    build_exec_row,
    read_repo_file,
)


# ---------------------------------------------------------------------------
# Train Repo 1: nandland/getting-started-with-fpgas (MIT)
# ---------------------------------------------------------------------------

def _v_nandland_fpga_rows() -> list[dict[str, Any]]:
    repo = "nandland/getting-started-with-fpgas"
    lfsr_v = read_repo_file("verilog", repo, "chapter06/lfsr/Verilog/source/LFSR.v")
    deb_v = read_repo_file("verilog", repo, "chapter05/Debounce_Filter.v")
    ram_v = read_repo_file("verilog", repo, "chapter06/memory/Verilog/source/RAM_2Port.v")
    fifo_v = read_repo_file("verilog", repo, "chapter06/memory/Verilog/source/FIFO.v")

    # 1. exec_json: 5-bit maximal-length LFSR + Debounce_Filter glitch rejection
    tb_exec_1 = r"""`timescale 1ns/1ps
module tb;
    reg clk = 0, en = 1, seed_dv = 0;
    reg [4:0] seed_data = 5'b10110;
    wire [4:0] lfsr_data;
    wire lfsr_done;

    reg bouncy = 0;
    wire debounced;

    always #5 clk = ~clk;

    LFSR #(.NUM_BITS(5)) u_lfsr (
        .i_Clk(clk), .i_Enable(en), .i_Seed_DV(seed_dv),
        .i_Seed_Data(seed_data), .o_LFSR_Data(lfsr_data), .o_LFSR_Done(lfsr_done)
    );
    Debounce_Filter #(.DEBOUNCE_LIMIT(4)) u_deb (
        .i_Clk(clk), .i_Bouncy(bouncy), .o_Debounced(debounced)
    );

    integer i, period = 0;
    reg [4:0] seq [0:5];
    reg deb_after_glitch, deb_after_hold;

    initial begin
        // Load seed
        @(negedge clk); seed_dv = 1; @(posedge clk);
        @(negedge clk); seed_dv = 0;
        for (i = 0; i < 40; i = i + 1) begin
            @(posedge clk); #1;
            if (i < 6) seq[i] = lfsr_data;
            if (period == 0 && lfsr_done) period = i + 1;
        end

        // Short 2-cycle glitch must NOT change debounced output
        @(negedge clk); bouncy = 1; repeat (2) @(posedge clk);
        @(negedge clk); bouncy = 0; repeat (2) @(posedge clk); #1;
        deb_after_glitch = debounced;

        // Sustained 5-cycle high pulse MUST update debounced output to 1
        @(negedge clk); bouncy = 1; repeat (5) @(posedge clk); #1;
        deb_after_hold = debounced;

        $display("{\"lfsr_period\":%0d,\"first6\":[%0d,%0d,%0d,%0d,%0d,%0d],\"deb_after_glitch\":%0d,\"deb_after_hold\":%0d}",
            period, seq[0], seq[1], seq[2], seq[3], seq[4], seq[5],
            deb_after_glitch, deb_after_hold);
        $finish(0);
    end
endmodule
"""
    row_exec_1 = build_exec_row(
        task_id="wave38_verilog_nandland_exec_1",
        split="train",
        language="verilog",
        oss_repo=repo,
        oss_files=["chapter06/lfsr/Verilog/source/LFSR.v", "chapter05/Debounce_Filter.v"],
        workspace_files={"LFSR.v": lfsr_v, "Debounce_Filter.v": deb_v, "tb.v": tb_exec_1},
        run_config={"verilog_sources": ["LFSR.v", "Debounce_Filter.v", "tb.v"], "iverilog_std": "2012"},
        schema_description=(
            "Flat JSON object with keys: `lfsr_period` (int), `first6` (array of 6 ints), "
            "`deb_after_glitch` (int), `deb_after_hold` (int)."
        ),
        subtopic="lfsr_maximal_period_and_debounce",
    )

    # 2. exec_json: Dual-Port RAM FIFO with almost-full/almost-empty thresholds & simultaneous R/W
    tb_exec_2 = r"""`timescale 1ns/1ps
module tb;
    reg clk = 0, rst_l = 0, wr_dv = 0, rd_en = 0;
    reg [7:0] wr_data = 0;
    reg [2:0] af_lvl = 3'd2, ae_lvl = 3'd2;
    wire af_flag, full, rd_dv, ae_flag, empty;
    wire [7:0] rd_data;
    always #5 clk = ~clk;

    FIFO #(.WIDTH(8), .DEPTH(8)) dut (
        .i_Rst_L(rst_l), .i_Clk(clk),
        .i_Wr_DV(wr_dv), .i_Wr_Data(wr_data), .i_AF_Level(af_lvl),
        .o_AF_Flag(af_flag), .o_Full(full),
        .i_Rd_En(rd_en), .o_Rd_DV(rd_dv), .o_Rd_Data(rd_data),
        .i_AE_Level(ae_lvl), .o_AE_Flag(ae_flag), .o_Empty(empty)
    );

    integer i;
    reg ae_at_1, af_at_7, full_at_8, empty_end;
    reg [7:0] rd_seq [0:4];

    initial begin
        repeat (2) @(posedge clk);
        @(negedge clk); rst_l = 1;
        // Write 1 item -> count=1 (< ae_lvl=2 => ae_flag=1)
        @(negedge clk); wr_dv = 1; wr_data = 8'd10; @(posedge clk); #1;
        ae_at_1 = ae_flag;

        // Write 6 more items -> count=7 (> 8-2=6 => af_flag=1)
        for (i = 1; i < 7; i = i + 1) begin
            @(negedge clk); wr_dv = 1; wr_data = 8'd10 + i[7:0] * 8'd10; @(posedge clk);
        end
        #1; af_at_7 = af_flag;

        // Write 8th item -> count=8 (full=1)
        @(negedge clk); wr_dv = 1; wr_data = 8'd80; @(posedge clk);
        @(negedge clk); wr_dv = 0; #1; full_at_8 = full;

        // Read 5 items (1-cycle RAM_2Port latency + 1-cycle FIFO output register)
        for (i = 0; i < 5; i = i + 1) begin
            @(negedge clk); rd_en = 1; @(posedge clk);
            @(negedge clk); rd_en = 0; @(posedge clk); #1;
            rd_seq[i] = rd_data;
        end
        // Drain remaining 3
        for (i = 0; i < 3; i = i + 1) begin
            @(negedge clk); rd_en = 1; @(posedge clk);
            @(negedge clk); rd_en = 0; @(posedge clk);
        end
        #1; empty_end = empty;

        $display("{\"ae_at_1\":%s,\"af_at_7\":%s,\"full_at_8\":%s,\"empty_end\":%s,\"first5\":[%0d,%0d,%0d,%0d,%0d]}",
            ae_at_1 ? "true" : "false", af_at_7 ? "true" : "false",
            full_at_8 ? "true" : "false", empty_end ? "true" : "false",
            rd_seq[0], rd_seq[1], rd_seq[2], rd_seq[3], rd_seq[4]);
        $finish(0);
    end
endmodule
"""
    row_exec_2 = build_exec_row(
        task_id="wave38_verilog_nandland_exec_2",
        split="train",
        language="verilog",
        oss_repo=repo,
        oss_files=["chapter06/memory/Verilog/source/RAM_2Port.v", "chapter06/memory/Verilog/source/FIFO.v"],
        workspace_files={"RAM_2Port.v": ram_v, "FIFO.v": fifo_v, "tb.v": tb_exec_2},
        run_config={"verilog_sources": ["RAM_2Port.v", "FIFO.v", "tb.v"], "iverilog_std": "2012"},
        schema_description=(
            "Flat JSON object with keys: `ae_at_1` (bool), `af_at_7` (bool), "
            "`full_at_8` (bool), `empty_end` (bool), `first5` (array of 5 ints)."
        ),
        subtopic="dpram_fifo_thresholds_and_latency",
    )

    # 3. native_bugfix (json_patch on LFSR.v, 4313B): wrong 5-bit LFSR feedback tap breaks maximal period 31
    tb_bf_1 = r"""`timescale 1ns/1ps
module tb;
    reg clk = 0, en = 1, seed_dv = 0;
    reg [4:0] seed_data = 5'b01101;
    wire [4:0] lfsr_data;
    wire lfsr_done;
    always #5 clk = ~clk;

    LFSR #(.NUM_BITS(5)) dut (
        .i_Clk(clk), .i_Enable(en), .i_Seed_DV(seed_dv),
        .i_Seed_Data(seed_data), .o_LFSR_Data(lfsr_data), .o_LFSR_Done(lfsr_done)
    );

    integer i, period = 0;
    reg [31:0] seen = 32'b0;
    integer uniq = 0;

    initial begin
        @(negedge clk); seed_dv = 1; @(posedge clk);
        @(negedge clk); seed_dv = 0;
        for (i = 0; i < 31; i = i + 1) begin
            @(posedge clk); #1;
            if (!seen[lfsr_data]) begin
                seen[lfsr_data] = 1'b1;
                uniq = uniq + 1;
            end
            if (period == 0 && lfsr_done) period = i + 1;
        end
        if (period != 31 || uniq != 31) begin
            $display("FAIL: 5-bit LFSR period=%0d unique=%0d (expected 31/31)", period, uniq);
            $fatal(1, "LFSR non-maximal polynomial");
        end
        $display("WAVE38_PASS");
        $finish(0);
    end
endmodule
"""
    row_bf_1 = build_bugfix_row(
        task_id="wave38_verilog_nandland_bugfix_1",
        split="train",
        language="verilog",
        oss_repo=repo,
        oss_files=["chapter06/lfsr/Verilog/source/LFSR.v"],
        clean_workspace_files={"LFSR.v": lfsr_v, "tb.v": tb_bf_1},
        bug_file="LFSR.v",
        bug_old="          r_XNOR = r_LFSR[5] ^~ r_LFSR[3];",
        bug_new="          r_XNOR = r_LFSR[5] ^~ r_LFSR[4];",
        run_config={"verilog_sources": ["LFSR.v", "tb.v"], "iverilog_std": "2012"},
        subtopic="lfsr_xnor_feedback_tap",
    )

    # 4. native_bugfix (full_file on Debounce_Filter.v, 1287B): glitch does not reset counter
    tb_bf_2 = r"""`timescale 1ns/1ps
module tb;
    reg clk = 0, bouncy = 0;
    wire debounced;
    always #5 clk = ~clk;

    Debounce_Filter #(.DEBOUNCE_LIMIT(5)) dut (
        .i_Clk(clk), .i_Bouncy(bouncy), .o_Debounced(debounced)
    );

    integer k;
    initial begin
        // Three separate 3-cycle glitches separated by 2 low cycles must NEVER trigger debounced=1
        for (k = 0; k < 3; k = k + 1) begin
            @(negedge clk); bouncy = 1; repeat (3) @(posedge clk);
            @(negedge clk); bouncy = 0; repeat (2) @(posedge clk); #1;
            if (debounced !== 1'b0) begin
                $display("FAIL: glitch burst %0d falsely triggered debounced=1", k);
                $fatal(1, "Debounce failed to reset counter on glitch");
            end
        end
        // Now hold bouncy=1 for 6 cycles -> must transition to 1
        @(negedge clk); bouncy = 1; repeat (6) @(posedge clk); #1;
        if (debounced !== 1'b1) begin
            $display("FAIL: sustained high failed to set debounced=1");
            $fatal(1, "Debounce failed on stable input");
        end
        $display("WAVE38_PASS");
        $finish(0);
    end
endmodule
"""
    row_bf_2 = build_bugfix_row(
        task_id="wave38_verilog_nandland_bugfix_2",
        split="train",
        language="verilog",
        oss_repo=repo,
        oss_files=["chapter05/Debounce_Filter.v"],
        clean_workspace_files={"Debounce_Filter.v": deb_v, "tb.v": tb_bf_2},
        bug_file="Debounce_Filter.v",
        bug_old="    // Switches are the same state, reset the counter\n    else\n    begin\n      r_Count <= 0;",
        bug_new="    // Switches are the same state, reset the counter\n    else\n    begin\n      r_Count <= r_Count;",
        run_config={"verilog_sources": ["Debounce_Filter.v", "tb.v"], "iverilog_std": "2012"},
        subtopic="debounce_counter_reset_on_glitch",
    )

    return [row_exec_1, row_exec_2, row_bf_1, row_bf_2]


# ---------------------------------------------------------------------------
# Train Repo 2: teekamkhandelwal/asynchronous_fifo (MIT)
# ---------------------------------------------------------------------------

def _v_async_fifo_rows() -> list[dict[str, Any]]:
    repo = "teekamkhandelwal/asynchronous_fifo"
    files = {
        "TOP.V": read_repo_file("verilog", repo, "TOP.V"),
        "fifo_memory.v": read_repo_file("verilog", repo, "fifo_memory.v"),
        "w_ptr_wfull.v": read_repo_file("verilog", repo, "w_ptr_wfull.v"),
        "r_pointer_epty.v": read_repo_file("verilog", repo, "r_pointer_epty.v"),
        "sync_r2w.v": read_repo_file("verilog", repo, "sync_r2w.v"),
        "syncw2r.v": read_repo_file("verilog", repo, "syncw2r.v"),
    }
    oss_files = list(files.keys())
    base_srcs = ["sync_r2w.v", "syncw2r.v", "fifo_memory.v", "r_pointer_epty.v", "w_ptr_wfull.v", "TOP.V"]

    # 1. exec_json: dual-clock fill to full + blocked overflow + full drain to empty
    tb_exec_1 = r"""`timescale 1ns/1ps
module tb;
    reg wclk = 0, rclk = 0;
    reg wrst_n = 0, rrst_n = 0;
    reg winc = 0, rinc = 0;
    reg [7:0] wdata = 8'h00;
    wire [7:0] rdata;
    wire wfull, rempty;

    always #5 wclk = ~wclk;
    always #7 rclk = ~rclk;

    async_fifo1 #(.DSIZE(8), .ASIZE(3)) dut (
        .winc(winc), .wclk(wclk), .wrst_n(wrst_n),
        .rinc(rinc), .rclk(rclk), .rrst_n(rrst_n),
        .wdata(wdata), .rdata(rdata), .wfull(wfull), .rempty(rempty)
    );

    integer i;
    reg full_after_8, empty_init, empty_after_8;
    reg [7:0] rd_vals [0:7];

    initial begin
        repeat (3) @(posedge wclk);
        repeat (3) @(posedge rclk);
        empty_init = rempty;
        wrst_n = 1'b1; rrst_n = 1'b1;
        repeat (2) @(posedge wclk);

        // Push 8 values (depth = 2^3 = 8) plus 1 blocked overflow write 0xEE
        for (i = 0; i < 8; i = i + 1) begin
            @(negedge wclk);
            winc = 1'b1;
            wdata = 8'h10 + i[7:0] * 8'h05;
            @(posedge wclk);
        end
        @(negedge wclk);
        full_after_8 = wfull;
        wdata = 8'hEE;
        winc = 1'b1;
        @(posedge wclk);
        @(negedge wclk);
        winc = 1'b0;

        // Wait CDC sync into rclk domain
        repeat (5) @(posedge rclk);

        // Pop 8 values
        for (i = 0; i < 8; i = i + 1) begin
            @(negedge rclk);
            rd_vals[i] = rdata;
            rinc = 1'b1;
            @(posedge rclk);
        end
        @(negedge rclk);
        rinc = 1'b0;
        @(posedge rclk);
        empty_after_8 = rempty;

        $display("{\"empty_init\":%s,\"full_after_8\":%s,\"empty_after_8\":%s,\"read_vals\":[%0d,%0d,%0d,%0d,%0d,%0d,%0d,%0d]}",
            empty_init ? "true" : "false",
            full_after_8 ? "true" : "false",
            empty_after_8 ? "true" : "false",
            rd_vals[0], rd_vals[1], rd_vals[2], rd_vals[3],
            rd_vals[4], rd_vals[5], rd_vals[6], rd_vals[7]);
        $finish(0);
    end
endmodule
"""
    row_exec_1 = build_exec_row(
        task_id="wave38_verilog_async_fifo_exec_1",
        split="train",
        language="verilog",
        oss_repo=repo,
        oss_files=oss_files,
        workspace_files={**files, "tb.v": tb_exec_1},
        run_config={"verilog_sources": [*base_srcs, "tb.v"], "iverilog_std": "2012"},
        schema_description=(
            "Flat JSON object with keys: `empty_init` (bool), `full_after_8` (bool), "
            "`empty_after_8` (bool), `read_vals` (array of 8 ints)."
        ),
        subtopic="async_fifo_cdc_fill_and_drain",
    )

    # 2. exec_json: ASIZE=2 (depth 4) Gray pointer wrap-around across MSB boundary
    tb_exec_2 = r"""`timescale 1ns/1ps
module tb;
    reg wclk = 0, rclk = 0;
    reg wrst_n = 0, rrst_n = 0;
    reg winc = 0, rinc = 0;
    reg [7:0] wdata = 8'h00;
    wire [7:0] rdata;
    wire wfull, rempty;

    always #5 wclk = ~wclk;
    always #8 rclk = ~rclk;

    async_fifo1 #(.DSIZE(8), .ASIZE(2)) dut (
        .winc(winc), .wclk(wclk), .wrst_n(wrst_n),
        .rinc(rinc), .rclk(rclk), .rrst_n(rrst_n),
        .wdata(wdata), .rdata(rdata), .wfull(wfull), .rempty(rempty)
    );

    integer i;
    reg full_wave1, full_wave2, empty_end;
    reg [7:0] out_seq [0:5];

    initial begin
        repeat (3) @(posedge wclk);
        repeat (3) @(posedge rclk);
        wrst_n = 1'b1; rrst_n = 1'b1;
        repeat (2) @(posedge wclk);

        // Wave 1: push 4 items (101, 102, 103, 104)
        for (i = 0; i < 4; i = i + 1) begin
            @(negedge wclk); winc = 1'b1; wdata = 8'd101 + i[7:0];
            @(posedge wclk);
        end
        @(negedge wclk); winc = 1'b0; full_wave1 = wfull;

        // Pop 2 items after sync
        repeat (4) @(posedge rclk);
        for (i = 0; i < 2; i = i + 1) begin
            @(negedge rclk); out_seq[i] = rdata; rinc = 1'b1;
            @(posedge rclk);
        end
        @(negedge rclk); rinc = 1'b0;

        // Sync read pointer back to write clock domain, then push 2 more (201, 202) wrapping pointer
        repeat (5) @(posedge wclk);
        for (i = 0; i < 2; i = i + 1) begin
            @(negedge wclk); winc = 1'b1; wdata = 8'd201 + i[7:0];
            @(posedge wclk);
        end
        @(negedge wclk); winc = 1'b0; full_wave2 = wfull;

        // Drain remaining 4 items
        repeat (5) @(posedge rclk);
        for (i = 2; i < 6; i = i + 1) begin
            @(negedge rclk); out_seq[i] = rdata; rinc = 1'b1;
            @(posedge rclk);
        end
        @(negedge rclk); rinc = 1'b0;
        @(posedge rclk);
        empty_end = rempty;

        $display("{\"full_wave1\":%s,\"full_wave2\":%s,\"empty_end\":%s,\"seq\":[%0d,%0d,%0d,%0d,%0d,%0d]}",
            full_wave1 ? "true" : "false",
            full_wave2 ? "true" : "false",
            empty_end ? "true" : "false",
            out_seq[0], out_seq[1], out_seq[2], out_seq[3], out_seq[4], out_seq[5]);
        $finish(0);
    end
endmodule
"""
    row_exec_2 = build_exec_row(
        task_id="wave38_verilog_async_fifo_exec_2",
        split="train",
        language="verilog",
        oss_repo=repo,
        oss_files=oss_files,
        workspace_files={**files, "tb.v": tb_exec_2},
        run_config={"verilog_sources": [*base_srcs, "tb.v"], "iverilog_std": "2012"},
        schema_description=(
            "Flat JSON object with keys: `full_wave1` (bool), `full_wave2` (bool), "
            "`empty_end` (bool), `seq` (array of 6 ints)."
        ),
        subtopic="async_fifo_gray_wraparound",
    )

    # 3. native_bugfix (full_file on w_ptr_wfull.v, 1237B): full condition missing MSB inversion
    tb_bf_1 = r"""`timescale 1ns/1ps
module tb;
    reg wclk = 0, rclk = 0, wrst_n = 0, rrst_n = 0, winc = 0, rinc = 0;
    reg [7:0] wdata = 0;
    wire [7:0] rdata;
    wire wfull, rempty;
    always #5 wclk = ~wclk;
    always #7 rclk = ~rclk;

    async_fifo1 #(.DSIZE(8), .ASIZE(2)) dut (
        .winc(winc), .wclk(wclk), .wrst_n(wrst_n),
        .rinc(rinc), .rclk(rclk), .rrst_n(rrst_n),
        .wdata(wdata), .rdata(rdata), .wfull(wfull), .rempty(rempty)
    );

    integer i;
    initial begin
        repeat (3) @(posedge wclk); repeat (3) @(posedge rclk);
        wrst_n = 1; rrst_n = 1;
        repeat (2) @(posedge wclk);
        if (wfull !== 1'b0) $fatal(1, "FAIL: wfull asserted on empty FIFO");
        for (i = 0; i < 4; i = i + 1) begin
            @(negedge wclk); winc = 1; wdata = 8'hA0 + i[7:0];
            @(posedge wclk);
        end
        @(negedge wclk); winc = 0;
        if (wfull !== 1'b1) begin
            $display("FAIL: expected wfull=1 after 4 writes, got %b", wfull);
            $fatal(1, "wfull not asserted");
        end
        // Attempt overflow write that must be ignored
        @(negedge wclk); winc = 1; wdata = 8'hFF; @(posedge wclk);
        @(negedge wclk); winc = 0;
        repeat (5) @(posedge rclk);
        for (i = 0; i < 4; i = i + 1) begin
            @(negedge rclk);
            if (rdata !== (8'hA0 + i[7:0])) begin
                $display("FAIL: idx %0d got 0x%02h expected 0x%02h", i, rdata, 8'hA0 + i);
                $fatal(1, "FIFO data corrupted");
            end
            rinc = 1; @(posedge rclk);
        end
        @(negedge rclk); rinc = 0;
        $display("WAVE38_PASS");
        $finish(0);
    end
endmodule
"""
    row_bf_1 = build_bugfix_row(
        task_id="wave38_verilog_async_fifo_bugfix_1",
        split="train",
        language="verilog",
        oss_repo=repo,
        oss_files=oss_files,
        clean_workspace_files={**files, "tb.v": tb_bf_1},
        bug_file="w_ptr_wfull.v",
        bug_old="  assign wfull_val = (wgraynext=={~wq2_rptr[ADDRSIZE:ADDRSIZE-1], wq2_rptr[ADDRSIZE-2:0]});",
        bug_new="  assign wfull_val = (wgraynext=={wq2_rptr[ADDRSIZE:ADDRSIZE-1], wq2_rptr[ADDRSIZE-2:0]});",
        run_config={"verilog_sources": [*base_srcs, "tb.v"], "iverilog_std": "2012"},
        subtopic="gray_code_full_flag_msb_inversion",
    )

    # 4. native_bugfix (full_file on r_pointer_epty.v, 1074B): Gray conversion uses & instead of ^
    tb_bf_2 = r"""`timescale 1ns/1ps
module tb;
    reg wclk = 0, rclk = 0, wrst_n = 0, rrst_n = 0, winc = 0, rinc = 0;
    reg [7:0] wdata = 0;
    wire [7:0] rdata;
    wire wfull, rempty;
    always #5 wclk = ~wclk;
    always #7 rclk = ~rclk;

    async_fifo1 #(.DSIZE(8), .ASIZE(3)) dut (
        .winc(winc), .wclk(wclk), .wrst_n(wrst_n),
        .rinc(rinc), .rclk(rclk), .rrst_n(rrst_n),
        .wdata(wdata), .rdata(rdata), .wfull(wfull), .rempty(rempty)
    );

    integer i;
    initial begin
        repeat (3) @(posedge wclk); repeat (3) @(posedge rclk);
        wrst_n = 1; rrst_n = 1;
        repeat (2) @(posedge wclk);
        for (i = 0; i < 5; i = i + 1) begin
            @(negedge wclk); winc = 1; wdata = 8'd20 + i[7:0];
            @(posedge wclk);
        end
        @(negedge wclk); winc = 0;
        repeat (5) @(posedge rclk);
        for (i = 0; i < 5; i = i + 1) begin
            @(negedge rclk);
            if (rempty !== 1'b0) begin
                $display("FAIL: premature rempty=1 at read %0d", i);
                $fatal(1, "premature empty");
            end
            if (rdata !== (8'd20 + i[7:0])) $fatal(1, "data mismatch");
            rinc = 1; @(posedge rclk);
        end
        @(negedge rclk); rinc = 0;
        @(posedge rclk);
        if (rempty !== 1'b1) begin
            $display("FAIL: expected rempty=1 after draining all 5 items, got %b", rempty);
            $fatal(1, "rempty not asserted");
        end
        $display("WAVE38_PASS");
        $finish(0);
    end
endmodule
"""
    row_bf_2 = build_bugfix_row(
        task_id="wave38_verilog_async_fifo_bugfix_2",
        split="train",
        language="verilog",
        oss_repo=repo,
        oss_files=oss_files,
        clean_workspace_files={**files, "tb.v": tb_bf_2},
        bug_file="r_pointer_epty.v",
        bug_old="  assign rgraynext = (rbinnext>>1) ^ rbinnext;",
        bug_new="  assign rgraynext = (rbinnext>>1) & rbinnext;",
        run_config={"verilog_sources": [*base_srcs, "tb.v"], "iverilog_std": "2012"},
        subtopic="gray_code_binary_to_gray_xor",
    )

    return [row_exec_1, row_exec_2, row_bf_1, row_bf_2]


# ---------------------------------------------------------------------------
# Train Repo 3: nanamake/r22sdf (MIT)
# ---------------------------------------------------------------------------

def _v_r22sdf_rows() -> list[dict[str, Any]]:
    repo = "nanamake/r22sdf"
    bf_v = read_repo_file("verilog", repo, "verilog/Butterfly.v")
    db_v = read_repo_file("verilog", repo, "verilog/DelayBuffer.v")
    mul_v = read_repo_file("verilog", repo, "verilog/Multiply.v")
    sdf2_v = read_repo_file("verilog", repo, "verilog/SdfUnit2.v")

    sdf_ws = {"Butterfly.v": bf_v, "DelayBuffer.v": db_v, "SdfUnit2.v": sdf2_v}
    sdf_srcs = ["Butterfly.v", "DelayBuffer.v", "SdfUnit2.v"]
    sdf_oss = ["verilog/Butterfly.v", "verilog/DelayBuffer.v", "verilog/SdfUnit2.v"]

    # 1. exec_json: SdfUnit2 streaming radix-2 single-path delay-feedback stage
    tb_exec_1 = r"""`timescale 1ns/1ps
module tb;
    reg clock = 0, reset = 1, di_en = 0;
    reg signed [15:0] di_re = 0, di_im = 0;
    wire do_en;
    wire signed [15:0] do_re, do_im;
    always #5 clock = ~clock;

    SdfUnit2 #(.WIDTH(16), .BF_RH(1)) dut (
        .clock(clock), .reset(reset), .di_en(di_en),
        .di_re(di_re), .di_im(di_im),
        .do_en(do_en), .do_re(do_re), .do_im(do_im)
    );

    reg signed [15:0] in_re [0:5];
    reg signed [15:0] in_im [0:5];
    reg signed [15:0] out_re [0:5];
    reg signed [15:0] out_im [0:5];
    integer i, cnt = 0;

    always @(posedge clock) begin
        if (!reset && do_en && cnt < 6) begin
            out_re[cnt] <= do_re;
            out_im[cnt] <= do_im;
            cnt <= cnt + 1;
        end
    end

    initial begin
        in_re[0]=100; in_im[0]=20;  in_re[1]=40;  in_im[1]=-10;
        in_re[2]=-60; in_im[2]=80;  in_re[3]=20;  in_im[3]=40;
        in_re[4]=15;  in_im[4]=-25; in_re[5]=45;  in_im[5]=35;

        repeat (2) @(posedge clock);
        @(negedge clock); reset = 0;
        for (i = 0; i < 6; i = i + 1) begin
            @(negedge clock);
            di_en = 1; di_re = in_re[i]; di_im = in_im[i];
            @(posedge clock);
        end
        @(negedge clock); di_en = 0;
        repeat (5) @(posedge clock);

        $display("{\"out_count\":%0d,\"out_re\":[%0d,%0d,%0d,%0d,%0d,%0d],\"out_im\":[%0d,%0d,%0d,%0d,%0d,%0d]}",
            cnt,
            out_re[0], out_re[1], out_re[2], out_re[3], out_re[4], out_re[5],
            out_im[0], out_im[1], out_im[2], out_im[3], out_im[4], out_im[5]);
        $finish(0);
    end
endmodule
"""
    row_exec_1 = build_exec_row(
        task_id="wave38_verilog_r22sdf_exec_1",
        split="train",
        language="verilog",
        oss_repo=repo,
        oss_files=sdf_oss,
        workspace_files={**sdf_ws, "tb.v": tb_exec_1},
        run_config={"verilog_sources": [*sdf_srcs, "tb.v"], "iverilog_std": "2005"},
        schema_description=(
            "Flat JSON object with keys: `out_count` (int), `out_re` (array of 6 signed ints), "
            "`out_im` (array of 6 signed ints)."
        ),
        subtopic="r22sdf_delay_feedback_butterfly",
    )

    # 2. exec_json: Q1.15 signed fixed-point complex multiplier Multiply.v
    tb_exec_2 = r"""`timescale 1ns/1ps
module tb;
    reg signed [15:0] a_re, a_im, b_re, b_im;
    wire signed [15:0] m_re, m_im;

    Multiply #(.WIDTH(16)) dut (
        .a_re(a_re), .a_im(a_im), .b_re(b_re), .b_im(b_im),
        .m_re(m_re), .m_im(m_im)
    );

    reg signed [15:0] r0, i0, r1, i1, r2, i2, r3, i3;
    initial begin
        // 0.5 + 0.25j times 1.0 (16384=0.5, 8192=0.25, 32767~1.0)
        a_re = 16'sd16384; a_im = 16'sd8192; b_re = 16'sd16384; b_im = 16'sd0;     #5; r0=m_re; i0=m_im;
        // Rotate by -j: (0.5 + 0.25j) * (0 - 0.5j) = 0.125 - 0.25j
        a_re = 16'sd16384; a_im = 16'sd8192; b_re = 16'sd0;     b_im = -16'sd16384;#5; r1=m_re; i1=m_im;
        // General complex: (12000 - 4000j) * (16384 + 16384j)
        a_re = 16'sd12000; a_im = -16'sd4000; b_re = 16'sd16384; b_im = 16'sd16384; #5; r2=m_re; i2=m_im;
        // Negative * negative: (-8192 - 8192j) * (-16384 + 8192j)
        a_re = -16'sd8192; a_im = -16'sd8192; b_re = -16'sd16384; b_im = 16'sd8192; #5; r3=m_re; i3=m_im;

        $display("{\"re\":[%0d,%0d,%0d,%0d],\"im\":[%0d,%0d,%0d,%0d]}",
            r0, r1, r2, r3, i0, i1, i2, i3);
        $finish(0);
    end
endmodule
"""
    row_exec_2 = build_exec_row(
        task_id="wave38_verilog_r22sdf_exec_2",
        split="train",
        language="verilog",
        oss_repo=repo,
        oss_files=["verilog/Multiply.v"],
        workspace_files={"Multiply.v": mul_v, "tb.v": tb_exec_2},
        run_config={"verilog_sources": ["Multiply.v", "tb.v"], "iverilog_std": "2005"},
        schema_description=(
            "Flat JSON object with keys: `re` (array of 4 signed ints), `im` (array of 4 signed ints)."
        ),
        subtopic="fixed_point_complex_multiplier",
    )

    # 3. native_bugfix (full_file on Multiply.v, 1033B): imaginary product subtracts instead of adding
    tb_bf_1 = r"""`timescale 1ns/1ps
module tb;
    reg signed [15:0] a_re, a_im, b_re, b_im;
    wire signed [15:0] m_re, m_im;

    Multiply #(.WIDTH(16)) dut (
        .a_re(a_re), .a_im(a_im), .b_re(b_re), .b_im(b_im),
        .m_re(m_re), .m_im(m_im)
    );

    initial begin
        // (0.5 + 0.5j) * (0.5 + 0.5j) = 0 + 0.5j -> m_re=0, m_im=16384
        a_re = 16'sd16384; a_im = 16'sd16384; b_re = 16'sd16384; b_im = 16'sd16384; #5;
        if (m_re !== 16'sd0 || m_im !== 16'sd16384) begin
            $display("FAIL case1: got (%0d,%0d) exp (0,16384)", m_re, m_im);
            $fatal(1, "Multiply imag sign mismatch");
        end
        // (0.5 + 0.25j) * (0.5 + 0.25j) = 0.1875 + 0.25j -> (6144, 8192)
        a_re = 16'sd16384; a_im = 16'sd8192; b_re = 16'sd16384; b_im = 16'sd8192; #5;
        if (m_re !== 16'sd6144 || m_im !== 16'sd8192) begin
            $display("FAIL case2: got (%0d,%0d) exp (6144,8192)", m_re, m_im);
            $fatal(1, "Multiply case2 mismatch");
        end
        $display("WAVE38_PASS");
        $finish(0);
    end
endmodule
"""
    row_bf_1 = build_bugfix_row(
        task_id="wave38_verilog_r22sdf_bugfix_1",
        split="train",
        language="verilog",
        oss_repo=repo,
        oss_files=["verilog/Multiply.v"],
        clean_workspace_files={"Multiply.v": mul_v, "tb.v": tb_bf_1},
        bug_file="Multiply.v",
        bug_old="assign  m_im = sc_arbi + sc_aibr;",
        bug_new="assign  m_im = sc_arbi - sc_aibr;",
        run_config={"verilog_sources": ["Multiply.v", "tb.v"], "iverilog_std": "2005"},
        subtopic="complex_mul_imag_addition",
    )

    # 4. native_bugfix (full_file on Butterfly.v, 1171B): y1_re uses add_re instead of sub_re
    tb_bf_2 = r"""`timescale 1ns/1ps
module tb;
    reg signed [15:0] x0_re, x0_im, x1_re, x1_im;
    wire signed [15:0] y0_re, y0_im, y1_re, y1_im;

    Butterfly #(.WIDTH(16), .RH(0)) dut (
        .x0_re(x0_re), .x0_im(x0_im), .x1_re(x1_re), .x1_im(x1_im),
        .y0_re(y0_re), .y0_im(y0_im), .y1_re(y1_re), .y1_im(y1_im)
    );

    initial begin
        x0_re = 16'sd100; x0_im = 16'sd40; x1_re = 16'sd20; x1_im = -16'sd10; #5;
        if (y0_re !== 16'sd60 || y0_im !== 16'sd15 || y1_re !== 16'sd40 || y1_im !== 16'sd25) begin
            $display("FAIL: got y0=(%0d,%0d) y1=(%0d,%0d)", y0_re, y0_im, y1_re, y1_im);
            $fatal(1, "Butterfly add/sub mismatch");
        end
        x0_re = -16'sd80; x0_im = 16'sd30; x1_re = 16'sd40; x1_im = 16'sd50; #5;
        if (y0_re !== -16'sd20 || y0_im !== 16'sd40 || y1_re !== -16'sd60 || y1_im !== -16'sd10) begin
            $display("FAIL2: got y0=(%0d,%0d) y1=(%0d,%0d)", y0_re, y0_im, y1_re, y1_im);
            $fatal(1, "Butterfly signed mismatch");
        end
        $display("WAVE38_PASS");
        $finish(0);
    end
endmodule
"""
    row_bf_2 = build_bugfix_row(
        task_id="wave38_verilog_r22sdf_bugfix_2",
        split="train",
        language="verilog",
        oss_repo=repo,
        oss_files=["verilog/Butterfly.v"],
        clean_workspace_files={"Butterfly.v": bf_v, "tb.v": tb_bf_2},
        bug_file="Butterfly.v",
        bug_old="assign  y1_re = (sub_re + RH) >>> 1;",
        bug_new="assign  y1_re = (add_re + RH) >>> 1;",
        run_config={"verilog_sources": ["Butterfly.v", "tb.v"], "iverilog_std": "2005"},
        subtopic="butterfly_difference_output",
    )

    return [row_exec_1, row_exec_2, row_bf_1, row_bf_2]


# ---------------------------------------------------------------------------
# Train Repo 4: roo16kie/MAC_Verilog (MIT)
# ---------------------------------------------------------------------------

def _v_mac_verilog_rows() -> list[dict[str, Any]]:
    repo = "roo16kie/MAC_Verilog"
    mac_v = read_repo_file("verilog", repo, "mac.v")

    # 1. exec_json: back-to-back 8-element signed dot products
    tb_exec_1 = r"""`timescale 1ns/1ps
module tb;
    reg signed [3:0] in_a = 0, in_b = 0;
    reg in_valid_a = 0, in_valid_b = 0, clk = 0, reset = 1;
    wire signed [10:0] mac_out;
    wire out_valid;
    always #5 clk = ~clk;

    mac dut (
        .in_a(in_a), .in_b(in_b), .in_valid_a(in_valid_a), .in_valid_b(in_valid_b),
        .clk(clk), .reset(reset), .mac_out(mac_out), .out_valid(out_valid)
    );

    reg signed [3:0] va [0:15];
    reg signed [3:0] vb [0:15];
    integer i, cyc = 0, res_cnt = 0;
    integer res_vals [0:1];
    integer res_cycs [0:1];

    always @(posedge clk) begin
        cyc <= cyc + 1;
        if (!reset && out_valid && res_cnt < 2) begin
            res_vals[res_cnt] <= mac_out;
            res_cycs[res_cnt] <= cyc;
            res_cnt <= res_cnt + 1;
        end
    end

    initial begin
        va[0]=2;  vb[0]=3;   va[1]=-3; vb[1]=2;   va[2]=4;  vb[2]=-1;  va[3]=1;  vb[3]=4;
        va[4]=-2; vb[4]=2;   va[5]=5;  vb[5]=-2;  va[6]=-1; vb[6]=6;   va[7]=3;  vb[7]=-1;
        va[8]=7;  vb[8]=2;   va[9]=-4; vb[9]=-3;  va[10]=1; vb[10]=5;  va[11]=2; vb[11]=2;
        va[12]=-5;vb[12]=1;  va[13]=3; vb[13]=3;  va[14]=0; vb[14]=7;  va[15]=-2;vb[15]=-4;

        repeat (2) @(posedge clk);
        @(negedge clk); reset = 0;
        for (i = 0; i < 16; i = i + 1) begin
            @(negedge clk);
            in_a = va[i]; in_b = vb[i];
            in_valid_a = 1; in_valid_b = 1;
        end
        @(negedge clk); in_valid_a = 0; in_valid_b = 0;
        repeat (6) @(posedge clk);
        $display("{\"valid_pulses\":%0d,\"dot0\":%0d,\"dot1\":%0d,\"pulse_cycles\":[%0d,%0d]}",
            res_cnt, res_vals[0], res_vals[1], res_cycs[0], res_cycs[1]);
        $finish(0);
    end
endmodule
"""
    row_exec_1 = build_exec_row(
        task_id="wave38_verilog_mac_exec_1",
        split="train",
        language="verilog",
        oss_repo=repo,
        oss_files=["mac.v"],
        workspace_files={"mac.v": mac_v, "tb.v": tb_exec_1},
        run_config={"verilog_sources": ["mac.v", "tb.v"], "iverilog_std": "2012"},
        schema_description=(
            "Flat JSON object with keys: `valid_pulses` (int), `dot0` (int), `dot1` (int), "
            "`pulse_cycles` (array of 2 ints)."
        ),
        subtopic="signed_mac_streaming_dot_product",
    )

    # 2. exec_json: staggered WAIT_A / WAIT_B handshaking FSM
    tb_exec_2 = r"""`timescale 1ns/1ps
module tb;
    reg signed [3:0] in_a = 0, in_b = 0;
    reg in_valid_a = 0, in_valid_b = 0, clk = 0, reset = 1;
    wire signed [10:0] mac_out;
    wire out_valid;
    always #5 clk = ~clk;

    mac dut (
        .in_a(in_a), .in_b(in_b), .in_valid_a(in_valid_a), .in_valid_b(in_valid_b),
        .clk(clk), .reset(reset), .mac_out(mac_out), .out_valid(out_valid)
    );

    integer cyc = 0, got_val = 0, got_cyc = -1, pulses = 0;
    always @(posedge clk) begin
        cyc <= cyc + 1;
        if (!reset && out_valid) begin
            got_val <= mac_out;
            got_cyc <= cyc;
            pulses <= pulses + 1;
        end
    end

    task feed_ab_split(input signed [3:0] a, input signed [3:0] b, input a_first);
        begin
            if (a_first) begin
                @(negedge clk); in_a = a; in_valid_a = 1; in_valid_b = 0;
                @(negedge clk); in_b = b; in_valid_a = 0; in_valid_b = 1;
            end else begin
                @(negedge clk); in_b = b; in_valid_a = 0; in_valid_b = 1;
                @(negedge clk); in_a = a; in_valid_a = 1; in_valid_b = 0;
            end
        end
    endtask

    initial begin
        repeat (2) @(posedge clk);
        @(negedge clk); reset = 0;
        feed_ab_split(4'sd3,  4'sd2,  1'b1);
        feed_ab_split(-4'sd2, 4'sd5,  1'b0);
        feed_ab_split(4'sd4,  4'sd4,  1'b1);
        feed_ab_split(4'sd1, -4'sd6,  1'b0);
        feed_ab_split(4'sd6,  4'sd2,  1'b1);
        feed_ab_split(-4'sd3,-4'sd3,  1'b0);
        feed_ab_split(4'sd2,  4'sd7,  1'b1);
        feed_ab_split(-4'sd5, 4'sd1,  1'b0);
        @(negedge clk); in_valid_a = 0; in_valid_b = 0;
        repeat (8) @(posedge clk);
        $display("{\"pulses\":%0d,\"mac_out\":%0d,\"done_cycle\":%0d}",
            pulses, got_val, got_cyc);
        $finish(0);
    end
endmodule
"""
    row_exec_2 = build_exec_row(
        task_id="wave38_verilog_mac_exec_2",
        split="train",
        language="verilog",
        oss_repo=repo,
        oss_files=["mac.v"],
        workspace_files={"mac.v": mac_v, "tb.v": tb_exec_2},
        run_config={"verilog_sources": ["mac.v", "tb.v"], "iverilog_std": "2012"},
        schema_description=(
            "Flat JSON object with keys: `pulses` (int), `mac_out` (int), `done_cycle` (int)."
        ),
        subtopic="mac_wait_a_wait_b_fsm_handshake",
    )

    # 3. native_bugfix (full_file on mac.v, 2285B): accumulator subtracts instead of adding
    tb_bf_1 = r"""`timescale 1ns/1ps
module tb;
    reg signed [3:0] in_a = 0, in_b = 0;
    reg in_valid_a = 0, in_valid_b = 0, clk = 0, reset = 1;
    wire signed [10:0] mac_out;
    wire out_valid;
    always #5 clk = ~clk;

    mac dut (
        .in_a(in_a), .in_b(in_b), .in_valid_a(in_valid_a), .in_valid_b(in_valid_b),
        .clk(clk), .reset(reset), .mac_out(mac_out), .out_valid(out_valid)
    );

    integer i, got = 0, seen = 0;
    always @(posedge clk) if (!reset && out_valid) begin got <= mac_out; seen <= seen + 1; end

    initial begin
        repeat (2) @(posedge clk);
        @(negedge clk); reset = 0;
        // 8 pairs of (3, 2) => sum = 48
        for (i = 0; i < 8; i = i + 1) begin
            @(negedge clk); in_a = 4'sd3; in_b = 4'sd2; in_valid_a = 1; in_valid_b = 1;
        end
        @(negedge clk); in_valid_a = 0; in_valid_b = 0;
        repeat (6) @(posedge clk);
        if (seen != 1 || got != 48) begin
            $display("FAIL: seen=%0d mac_out=%0d expected=48", seen, got);
            $fatal(1, "MAC accumulation error");
        end
        $display("WAVE38_PASS");
        $finish(0);
    end
endmodule
"""
    row_bf_1 = build_bugfix_row(
        task_id="wave38_verilog_mac_bugfix_1",
        split="train",
        language="verilog",
        oss_repo=repo,
        oss_files=["mac.v"],
        clean_workspace_files={"mac.v": mac_v, "tb.v": tb_bf_1},
        bug_file="mac.v",
        bug_old="\t\treg_c <= reg_c + (reg_a*reg_b) ;",
        bug_new="\t\treg_c <= reg_c - (reg_a*reg_b) ;",
        run_config={"verilog_sources": ["mac.v", "tb.v"], "iverilog_std": "2012"},
        subtopic="mac_accumulator_add_sign",
    )

    # 4. native_bugfix (full_file on mac.v, 2285B): WAIT_B checks in_valid_a instead of in_valid_b
    tb_bf_2 = r"""`timescale 1ns/1ps
module tb;
    reg signed [3:0] in_a = 0, in_b = 0;
    reg in_valid_a = 0, in_valid_b = 0, clk = 0, reset = 1;
    wire signed [10:0] mac_out;
    wire out_valid;
    always #5 clk = ~clk;

    mac dut (
        .in_a(in_a), .in_b(in_b), .in_valid_a(in_valid_a), .in_valid_b(in_valid_b),
        .clk(clk), .reset(reset), .mac_out(mac_out), .out_valid(out_valid)
    );

    integer i, got = 0, seen = 0;
    always @(posedge clk) if (!reset && out_valid) begin got <= mac_out; seen <= seen + 1; end

    initial begin
        repeat (2) @(posedge clk);
        @(negedge clk); reset = 0;
        // Every pair sends A first (entering WAIT_B), then B next cycle => 8 * (2*5) = 80
        for (i = 0; i < 8; i = i + 1) begin
            @(negedge clk); in_a = 4'sd2; in_valid_a = 1; in_valid_b = 0;
            @(negedge clk); in_b = 4'sd5; in_valid_a = 0; in_valid_b = 1;
        end
        @(negedge clk); in_valid_a = 0; in_valid_b = 0;
        repeat (8) @(posedge clk);
        if (seen != 1 || got != 80) begin
            $display("FAIL: seen=%0d mac_out=%0d expected=80", seen, got);
            $fatal(1, "MAC WAIT_B handshake failure");
        end
        $display("WAVE38_PASS");
        $finish(0);
    end
endmodule
"""
    row_bf_2 = build_bugfix_row(
        task_id="wave38_verilog_mac_bugfix_2",
        split="train",
        language="verilog",
        oss_repo=repo,
        oss_files=["mac.v"],
        clean_workspace_files={"mac.v": mac_v, "tb.v": tb_bf_2},
        bug_file="mac.v",
        bug_old="\t\tWAIT_B : if(in_valid_b) \n\t\t          state_Next = MAC ;",
        bug_new="\t\tWAIT_B : if(in_valid_a) \n\t\t          state_Next = MAC ;",
        run_config={"verilog_sources": ["mac.v", "tb.v"], "iverilog_std": "2012"},
        subtopic="mac_fsm_wait_b_transition",
    )

    return [row_exec_1, row_exec_2, row_bf_1, row_bf_2]


# ---------------------------------------------------------------------------
# Train Repo 5: Divyajyotipatra10/APB_UART_SLAVE (MIT)
# ---------------------------------------------------------------------------

def _v_apb_uart_slave_rows() -> list[dict[str, Any]]:
    repo = "Divyajyotipatra10/APB_UART_SLAVE"
    fifo_all = read_repo_file("verilog", repo, "rtl/FIFO_ALL.v")
    fifo_buff = read_repo_file("verilog", repo, "rtl/FIFO_BUFF.v")
    fifo_wr = read_repo_file("verilog", repo, "rtl/FIFO_WR.v")
    fifo_rd = read_repo_file("verilog", repo, "rtl/FIFO_RD.v")
    uart_clk = read_repo_file("verilog", repo, "rtl/UART_CLK.v")
    uart_tx = read_repo_file("verilog", repo, "rtl/UART_TX.v")

    fifo_ws = {
        "FIFO_BUFF.v": fifo_buff,
        "FIFO_WR.v": fifo_wr,
        "FIFO_RD.v": fifo_rd,
        "FIFO_ALL.v": fifo_all,
    }
    fifo_srcs = ["FIFO_BUFF.v", "FIFO_WR.v", "FIFO_RD.v", "FIFO_ALL.v"]
    fifo_oss = ["rtl/FIFO_BUFF.v", "rtl/FIFO_WR.v", "rtl/FIFO_RD.v", "rtl/FIFO_ALL.v"]

    # 1. exec_json: non-power-of-two depth=5 FIFO wraparound & full/empty flags
    tb_exec_1 = r"""`timescale 1ns/1ps
module tb;
    reg clk = 0, rstn = 0, wren = 0, rden = 0;
    reg [7:0] wr_data = 0;
    wire [7:0] rd_data;
    wire full, empty;
    always #5 clk = ~clk;

    FIFO_ALL #(.DATA_WIDTH(8), .FIFO_DEPTH(5)) dut (
        .clk_i(clk), .rstn_i(rstn), .wren_i(wren), .rden_i(rden),
        .wr_data_i(wr_data), .rd_data_o(rd_data), .full_o(full), .empty_o(empty)
    );

    integer i;
    reg empty_rst, full_at_5, empty_end;
    reg [7:0] seq [0:6];

    initial begin
        repeat (2) @(posedge clk);
        empty_rst = empty;
        @(negedge clk); rstn = 1;
        // Write 5 items: 11, 22, 33, 44, 55
        for (i = 0; i < 5; i = i + 1) begin
            @(negedge clk); wren = 1; wr_data = 8'd11 * (i[7:0] + 8'd1);
            @(posedge clk);
        end
        @(negedge clk); wren = 0; #1; full_at_5 = full;
        // Blocked 6th write
        wren = 1; wr_data = 8'd99; @(posedge clk); @(negedge clk); wren = 0;

        // Read 2 items
        for (i = 0; i < 2; i = i + 1) begin
            @(negedge clk); rden = 1;
            @(posedge clk); #1; seq[i] = rd_data;
        end
        @(negedge clk); rden = 0;

        // Write 2 more wrapping modulo-5: 66, 77
        for (i = 0; i < 2; i = i + 1) begin
            @(negedge clk); wren = 1; wr_data = 8'd66 + i[7:0] * 8'd11;
            @(posedge clk);
        end
        @(negedge clk); wren = 0;

        // Drain all 5 items
        for (i = 2; i < 7; i = i + 1) begin
            @(negedge clk); rden = 1;
            @(posedge clk); #1; seq[i] = rd_data;
        end
        @(negedge clk); rden = 0; #1; empty_end = empty;

        $display("{\"empty_rst\":%s,\"full_at_5\":%s,\"empty_end\":%s,\"seq\":[%0d,%0d,%0d,%0d,%0d,%0d,%0d]}",
            empty_rst ? "true" : "false",
            full_at_5 ? "true" : "false",
            empty_end ? "true" : "false",
            seq[0], seq[1], seq[2], seq[3], seq[4], seq[5], seq[6]);
        $finish(0);
    end
endmodule
"""
    row_exec_1 = build_exec_row(
        task_id="wave38_verilog_apb_uart_exec_1",
        split="train",
        language="verilog",
        oss_repo=repo,
        oss_files=fifo_oss,
        workspace_files={**fifo_ws, "tb.v": tb_exec_1},
        run_config={"verilog_sources": [*fifo_srcs, "tb.v"], "iverilog_std": "2012"},
        schema_description=(
            "Flat JSON object with keys: `empty_rst` (bool), `full_at_5` (bool), "
            "`empty_end` (bool), `seq` (array of 7 ints)."
        ),
        subtopic="modulo_depth_fifo_wraparound",
    )

    # 2. exec_json: UART_CLK divider + FIFO_ALL + UART_TX serial frame transmission
    tb_exec_2 = r"""`timescale 1ns/1ps
module tb;
    reg clk = 0, rstn = 0, wr_en = 0, tx_en = 0;
    reg [7:0] wr_data = 0;
    wire [7:0] fifo_rd_data;
    wire fifo_full, fifo_empty, uart_clk, fifo_rd_en, tx_line;
    wire [1:0] tx_stat;

    always #5 clk = ~clk;

    UART_CLK #(.APB_CLK_FRQ(1)) u_clk (
        .clk_i(clk), .baud_sel(3'd5), .rstn_i(rstn), .uart_clk_o(uart_clk)
    );
    FIFO_ALL #(.DATA_WIDTH(8), .FIFO_DEPTH(4)) u_fifo (
        .clk_i(clk), .rstn_i(rstn), .wren_i(wr_en), .rden_i(fifo_rd_en),
        .wr_data_i(wr_data), .rd_data_o(fifo_rd_data), .full_o(fifo_full), .empty_o(fifo_empty)
    );
    UART_TX u_tx (
        .clk_i(clk), .rstn_i(rstn), .uart_clk_i(uart_clk),
        .tx_data_i(fifo_rd_data), .tx_en_i(tx_en), .fifo_E_i(fifo_empty),
        .rd_en_o(fifo_rd_en), .tx_stat_o(tx_stat), .tx_o(tx_line)
    );

    integer bit_cnt = 0;
    reg [9:0] frame_bits = 10'b0;
    integer capturing = 0;

    always @(negedge uart_clk) begin
        if (rstn) begin
            if (!capturing && tx_line == 1'b0) begin
                capturing <= 1;
                frame_bits[0] <= tx_line;
                bit_cnt <= 1;
            end else if (capturing && bit_cnt < 10) begin
                frame_bits[bit_cnt] <= tx_line;
                bit_cnt <= bit_cnt + 1;
            end
        end
    end

    initial begin
        repeat (3) @(posedge clk);
        @(negedge clk); rstn = 1;
        @(negedge clk); wr_en = 1; wr_data = 8'hA5; @(posedge clk);
        @(negedge clk); wr_en = 0;
        @(negedge clk); tx_en = 1;
        repeat (160) @(posedge clk);
        $display("{\"captured_bits\":%0d,\"start\":%0d,\"payload\":%0d,\"stop\":%0d,\"fifo_empty\":%s,\"tx_done\":%0d}",
            bit_cnt, frame_bits[0], frame_bits[8:1], frame_bits[9],
            fifo_empty ? "true" : "false", tx_stat[1]);
        $finish(0);
    end
endmodule
"""
    row_exec_2 = build_exec_row(
        task_id="wave38_verilog_apb_uart_exec_2",
        split="train",
        language="verilog",
        oss_repo=repo,
        oss_files=[*fifo_oss, "rtl/UART_CLK.v", "rtl/UART_TX.v"],
        workspace_files={**fifo_ws, "UART_CLK.v": uart_clk, "UART_TX.v": uart_tx, "tb.v": tb_exec_2},
        run_config={"verilog_sources": [*fifo_srcs, "UART_CLK.v", "UART_TX.v", "tb.v"], "iverilog_std": "2012"},
        schema_description=(
            "Flat JSON object with keys: `captured_bits` (int), `start` (int), `payload` (int), "
            "`stop` (int), `fifo_empty` (bool), `tx_done` (int)."
        ),
        subtopic="uart_clk_fifo_tx_integration",
    )

    # 3. native_bugfix (full_file on FIFO_WR.v, 2465B): full_o checks equal MSB instead of != MSB
    tb_bf_1 = r"""`timescale 1ns/1ps
module tb;
    reg clk = 0, rstn = 0, wren = 0, rden = 0;
    reg [7:0] wr_data = 0;
    wire [7:0] rd_data;
    wire full, empty;
    always #5 clk = ~clk;

    FIFO_ALL #(.DATA_WIDTH(8), .FIFO_DEPTH(4)) dut (
        .clk_i(clk), .rstn_i(rstn), .wren_i(wren), .rden_i(rden),
        .wr_data_i(wr_data), .rd_data_o(rd_data), .full_o(full), .empty_o(empty)
    );

    integer i;
    initial begin
        repeat (2) @(posedge clk);
        @(negedge clk); rstn = 1; #1;
        if (full !== 1'b0 || empty !== 1'b1) begin
            $display("FAIL: after reset full=%b empty=%b", full, empty);
            $fatal(1, "bad reset flags");
        end
        for (i = 0; i < 4; i = i + 1) begin
            @(negedge clk); wren = 1; wr_data = 8'h30 + i[7:0]; @(posedge clk);
        end
        @(negedge clk); wren = 0; #1;
        if (full !== 1'b1 || empty !== 1'b0) begin
            $display("FAIL: after 4 writes full=%b empty=%b", full, empty);
            $fatal(1, "expected full=1");
        end
        for (i = 0; i < 4; i = i + 1) begin
            @(negedge clk); rden = 1; @(posedge clk); #1;
            if (rd_data !== (8'h30 + i[7:0])) $fatal(1, "read mismatch");
        end
        $display("WAVE38_PASS");
        $finish(0);
    end
endmodule
"""
    row_bf_1 = build_bugfix_row(
        task_id="wave38_verilog_apb_uart_bugfix_1",
        split="train",
        language="verilog",
        oss_repo=repo,
        oss_files=fifo_oss,
        clean_workspace_files={**fifo_ws, "tb.v": tb_bf_1},
        bug_file="FIFO_WR.v",
        bug_old="    assign full_o     = (wr_ptr_msb_reg!= rd_ptr_i[ADDR_WIDTH]) && (wr_ptr_reg == rd_ptr_i[ADDR_WIDTH-1:0]);",
        bug_new="    assign full_o     = (wr_ptr_msb_reg== rd_ptr_i[ADDR_WIDTH]) && (wr_ptr_reg == rd_ptr_i[ADDR_WIDTH-1:0]);",
        run_config={"verilog_sources": [*fifo_srcs, "tb.v"], "iverilog_std": "2012"},
        subtopic="fifo_wr_full_msb_comparison",
    )

    # 4. native_bugfix (json_patch on UART_TX.v, 4104B): stop bit driven 0 instead of 1
    tb_bf_2 = r"""`timescale 1ns/1ps
module tb;
    reg clk = 0, rstn = 0, wr_en = 0, tx_en = 0;
    reg [7:0] wr_data = 0;
    wire [7:0] fifo_rd_data;
    wire fifo_full, fifo_empty, uart_clk, fifo_rd_en, tx_line;
    wire [1:0] tx_stat;
    always #5 clk = ~clk;

    UART_CLK #(.APB_CLK_FRQ(1)) u_clk (
        .clk_i(clk), .baud_sel(3'd5), .rstn_i(rstn), .uart_clk_o(uart_clk)
    );
    FIFO_ALL #(.DATA_WIDTH(8), .FIFO_DEPTH(4)) u_fifo (
        .clk_i(clk), .rstn_i(rstn), .wren_i(wr_en), .rden_i(fifo_rd_en),
        .wr_data_i(wr_data), .rd_data_o(fifo_rd_data), .full_o(fifo_full), .empty_o(fifo_empty)
    );
    UART_TX u_tx (
        .clk_i(clk), .rstn_i(rstn), .uart_clk_i(uart_clk),
        .tx_data_i(fifo_rd_data), .tx_en_i(tx_en), .fifo_E_i(fifo_empty),
        .rd_en_o(fifo_rd_en), .tx_stat_o(tx_stat), .tx_o(tx_line)
    );

    integer bit_cnt = 0, capturing = 0;
    reg [9:0] frame_bits = 10'b0;
    always @(negedge uart_clk) if (rstn) begin
        if (!capturing && tx_line == 1'b0) begin
            capturing <= 1; frame_bits[0] <= tx_line; bit_cnt <= 1;
        end else if (capturing && bit_cnt < 10) begin
            frame_bits[bit_cnt] <= tx_line; bit_cnt <= bit_cnt + 1;
        end
    end

    initial begin
        repeat (3) @(posedge clk);
        @(negedge clk); rstn = 1;
        @(negedge clk); wr_en = 1; wr_data = 8'h6C; @(posedge clk);
        @(negedge clk); wr_en = 0; tx_en = 1;
        repeat (160) @(posedge clk);
        if (bit_cnt != 10 || frame_bits[0] !== 1'b0 || frame_bits[8:1] !== 8'h6C || frame_bits[9] !== 1'b1) begin
            $display("FAIL: bits=%0d start=%b data=0x%02h stop=%b", bit_cnt, frame_bits[0], frame_bits[8:1], frame_bits[9]);
            $fatal(1, "UART_TX frame mismatch");
        end
        $display("WAVE38_PASS");
        $finish(0);
    end
endmodule
"""
    row_bf_2 = build_bugfix_row(
        task_id="wave38_verilog_apb_uart_bugfix_2",
        split="train",
        language="verilog",
        oss_repo=repo,
        oss_files=[*fifo_oss, "rtl/UART_CLK.v", "rtl/UART_TX.v"],
        clean_workspace_files={**fifo_ws, "UART_CLK.v": uart_clk, "UART_TX.v": uart_tx, "tb.v": tb_bf_2},
        bug_file="UART_TX.v",
        bug_old="                    tx_done         <=     1;\n                    tx_reg          <=     1;\n                    datacount       <=     0;",
        bug_new="                    tx_done         <=     1;\n                    tx_reg          <=     0;\n                    datacount       <=     0;",
        run_config={"verilog_sources": [*fifo_srcs, "UART_CLK.v", "UART_TX.v", "tb.v"], "iverilog_std": "2012"},
        subtopic="uart_tx_stop_bit_level",
    )

    return [row_exec_1, row_exec_2, row_bf_1, row_bf_2]


# ---------------------------------------------------------------------------
# Train Repo 6: splinedrive/i2c_oled_fpga_bresenham (ISC)
# ---------------------------------------------------------------------------

def _v_i2c_oled_rows() -> list[dict[str, Any]]:
    repo = "splinedrive/i2c_oled_fpga_bresenham"
    fb_v = read_repo_file("verilog", repo, "framebuffer.v")
    i2c_v = read_repo_file("verilog", repo, "i2c.v")
    i2c_vh = read_repo_file("verilog", repo, "i2c.vh")

    # 1. exec_json: my_i2c START + 7-bit address + WRITE_BYTE + STOP serial capture
    tb_exec_1 = r"""`timescale 1ns/10ps
`default_nettype wire
`include "i2c.vh"
module tb;
    `MY_I2C_DECLS
    reg clk = 0, resetn = 0, enable = 1, transaction = 0, rd_wr = 0, sda_in = 0;
    reg [7:0] i2c_atomic = MY_I2C_IDLE;
    reg [6:0] slave_addr = 7'h3C;
    reg [7:0] data_out = 8'hA5;
    wire [7:0] data_in;
    wire scl, sda_oe, sda_out, ready;
    always #5 clk = ~clk;

    my_i2c #(.TRANSFER_RATE(200_000), .CLK_FREQ(1_600_000)) dut (
        .clk(clk), .resetn(resetn), .enable(enable), .transaction(transaction),
        .i2c_atomic(i2c_atomic), .slave_addr(slave_addr), .rd_wr(rd_wr),
        .data_out(data_out), .data_in(data_in),
        .scl(scl), .sda_oe(sda_oe), .sda_in(sda_in), .sda_out(sda_out), .ready(ready)
    );

    reg prev_scl = 1'b1;
    integer cap_bits = 0;
    reg [15:0] shift_cap = 16'h0000;

    always @(posedge clk) begin
        prev_scl <= scl;
        if (resetn && !prev_scl && scl && sda_oe && cap_bits < 16) begin
            shift_cap <= {shift_cap[14:0], sda_out};
            cap_bits <= cap_bits + 1;
        end
    end

    task issue_cmd(input [7:0] cmd, input trans);
        begin
            wait (ready == 1'b1);
            @(negedge clk);
            transaction = trans;
            i2c_atomic = cmd;
            @(posedge clk);
            @(negedge clk);
            i2c_atomic = MY_I2C_IDLE;
            wait (ready == 1'b0);
            wait (ready == 1'b1);
        end
    endtask

    initial begin
        repeat (4) @(posedge clk);
        @(negedge clk); resetn = 1'b1;
        repeat (2) @(posedge clk);

        issue_cmd(MY_I2C_START, 1'b1);
        issue_cmd(MY_I2C_WRITE, 1'b1);
        issue_cmd(MY_I2C_STOP,  1'b0);
        repeat (4) @(posedge clk);

        $display("{\"cap_bits\":%0d,\"addr_rw\":%0d,\"data_byte\":%0d,\"scl_end\":%0d,\"sda_end\":%0d}",
            cap_bits, shift_cap[15:8], shift_cap[7:0], scl, sda_out);
        $finish(0);
    end
endmodule
"""
    row_exec_1 = build_exec_row(
        task_id="wave38_verilog_i2c_oled_exec_1",
        split="train",
        language="verilog",
        oss_repo=repo,
        oss_files=["i2c.vh", "i2c.v"],
        workspace_files={"i2c.vh": i2c_vh, "i2c.v": i2c_v, "tb.v": tb_exec_1},
        run_config={"verilog_sources": ["i2c.v", "tb.v"], "include_dirs": ["."], "iverilog_std": "2005"},
        schema_description=(
            "Flat JSON object with keys: `cap_bits` (int), `addr_rw` (int), "
            "`data_byte` (int), `scl_end` (int), `sda_end` (int)."
        ),
        subtopic="i2c_master_start_addr_write_stop",
    )

    # 2. exec_json: OLED framebuffer read-modify-write, chip-select gating & overwrite semantics
    tb_exec_2 = r"""`timescale 1ns/10ps
`default_nettype wire
module tb;
    reg clk = 0, cs = 0, we = 0;
    reg [9:0] wr_addr = 0, rd_addr = 0;
    reg [7:0] in_d = 0;
    wire [7:0] out_d;
    always #5 clk = ~clk;

    framebuffer dut (
        .clk(clk), .wr_addr(wr_addr), .rd_addr(rd_addr),
        .in(in_d), .out(out_d), .cs(cs), .we(we)
    );

    reg [7:0] r0, r1, r2, r3;
    reg out_is_z;

    initial begin
        // Write 4 page bytes
        @(negedge clk); cs = 1; we = 1; wr_addr = 10'd0;   in_d = 8'h11; @(posedge clk);
        @(negedge clk); cs = 1; we = 1; wr_addr = 10'd128; in_d = 8'h22; @(posedge clk);
        @(negedge clk); cs = 1; we = 1; wr_addr = 10'd255; in_d = 8'h44; @(posedge clk);
        // Simultaneous read addr 0 while writing addr 0 (reads OLD value 0x11, writes NEW 0x99)
        @(negedge clk); cs = 1; we = 1; wr_addr = 10'd0; rd_addr = 10'd0; in_d = 8'h99; @(posedge clk); #1;
        r0 = out_d;
        // Read updated addr 0
        @(negedge clk); cs = 1; we = 0; rd_addr = 10'd0; @(posedge clk); #1;
        r1 = out_d;
        // Read addr 128 and addr 255
        @(negedge clk); cs = 1; we = 0; rd_addr = 10'd128; @(posedge clk); #1;
        r2 = out_d;
        @(negedge clk); cs = 1; we = 0; rd_addr = 10'd255; @(posedge clk); #1;
        r3 = out_d;
        // Deassert cs -> out must go high-Z
        @(negedge clk); cs = 0; #1;
        out_is_z = (out_d === 8'hzz);

        $display("{\"r0_old\":%0d,\"r1_new\":%0d,\"r2_p1\":%0d,\"r3_p1_end\":%0d,\"cs_low_hiz\":%s}",
            r0, r1, r2, r3, out_is_z ? "true" : "false");
        $finish(0);
    end
endmodule
"""
    row_exec_2 = build_exec_row(
        task_id="wave38_verilog_i2c_oled_exec_2",
        split="train",
        language="verilog",
        oss_repo=repo,
        oss_files=["framebuffer.v"],
        workspace_files={"framebuffer.v": fb_v, "tb.v": tb_exec_2},
        run_config={"verilog_sources": ["framebuffer.v", "tb.v"], "iverilog_std": "2005"},
        schema_description=(
            "Flat JSON object with keys: `r0_old` (int), `r1_new` (int), `r2_p1` (int), "
            "`r3_p1_end` (int), `cs_low_hiz` (bool)."
        ),
        subtopic="oled_framebuffer_rw_and_tristate",
    )

    # 3. native_bugfix (json_patch on i2c.v, 12335B): WRITE_BYTE transmits LSB-first instead of MSB-first
    tb_bf_1 = r"""`timescale 1ns/10ps
`default_nettype wire
`include "i2c.vh"
module tb;
    `MY_I2C_DECLS
    reg clk = 0, resetn = 0, enable = 1, transaction = 0, rd_wr = 0, sda_in = 0;
    reg [7:0] i2c_atomic = MY_I2C_IDLE;
    reg [6:0] slave_addr = 7'h3C;
    reg [7:0] data_out = 8'hD2;
    wire [7:0] data_in;
    wire scl, sda_oe, sda_out, ready;
    always #5 clk = ~clk;

    my_i2c #(.TRANSFER_RATE(200_000), .CLK_FREQ(1_600_000)) dut (
        .clk(clk), .resetn(resetn), .enable(enable), .transaction(transaction),
        .i2c_atomic(i2c_atomic), .slave_addr(slave_addr), .rd_wr(rd_wr),
        .data_out(data_out), .data_in(data_in),
        .scl(scl), .sda_oe(sda_oe), .sda_in(sda_in), .sda_out(sda_out), .ready(ready)
    );

    reg prev_scl = 1'b1;
    integer cap_bits = 0;
    reg [15:0] shift_cap = 16'h0000;

    always @(posedge clk) begin
        prev_scl <= scl;
        if (resetn && !prev_scl && scl && sda_oe && cap_bits < 16) begin
            shift_cap <= {shift_cap[14:0], sda_out};
            cap_bits <= cap_bits + 1;
        end
    end

    task issue_cmd(input [7:0] cmd, input trans);
        begin
            wait (ready == 1'b1);
            @(negedge clk); transaction = trans; i2c_atomic = cmd;
            @(posedge clk); @(negedge clk); i2c_atomic = MY_I2C_IDLE;
            wait (ready == 1'b0); wait (ready == 1'b1);
        end
    endtask

    initial begin
        repeat (4) @(posedge clk); @(negedge clk); resetn = 1'b1; repeat (2) @(posedge clk);
        issue_cmd(MY_I2C_START, 1'b1);
        issue_cmd(MY_I2C_WRITE, 1'b1);
        issue_cmd(MY_I2C_STOP,  1'b0);
        if (cap_bits != 16 || shift_cap[15:8] !== 8'h78 || shift_cap[7:0] !== 8'hD2) begin
            $display("FAIL: bits=%0d addr_rw=0x%02h(exp 0x78) data=0x%02h(exp 0xD2)",
                cap_bits, shift_cap[15:8], shift_cap[7:0]);
            $fatal(1, "I2C WRITE_BYTE bit order mismatch");
        end
        $display("WAVE38_PASS");
        $finish(0);
    end
endmodule
"""
    row_bf_1 = build_bugfix_row(
        task_id="wave38_verilog_i2c_oled_bugfix_1",
        split="train",
        language="verilog",
        oss_repo=repo,
        oss_files=["i2c.vh", "i2c.v"],
        clean_workspace_files={"i2c.vh": i2c_vh, "i2c.v": i2c_v, "tb.v": tb_bf_1},
        bug_file="i2c.v",
        bug_old="                        if (bit_counter > 0) sda_out <= data_out[bit_counter -1'b1];",
        bug_new="                        if (bit_counter > 0) sda_out <= data_out[8 - bit_counter];",
        run_config={"verilog_sources": ["i2c.v", "tb.v"], "include_dirs": ["."], "iverilog_std": "2005"},
        subtopic="i2c_write_byte_msb_first",
    )

    # 4. native_bugfix (full_file on framebuffer.v, 1879B): write-enable polarity inverted
    tb_bf_2 = r"""`timescale 1ns/10ps
`default_nettype wire
module tb;
    reg clk = 0, cs = 0, we = 0;
    reg [9:0] wr_addr = 0, rd_addr = 0;
    reg [7:0] in_d = 0;
    wire [7:0] out_d;
    always #5 clk = ~clk;

    framebuffer dut (
        .clk(clk), .wr_addr(wr_addr), .rd_addr(rd_addr),
        .in(in_d), .out(out_d), .cs(cs), .we(we)
    );

    initial begin
        @(negedge clk); cs = 1; we = 1; wr_addr = 10'd5; in_d = 8'hA5; @(posedge clk);
        @(negedge clk); cs = 1; we = 1; wr_addr = 10'd6; in_d = 8'h3C; @(posedge clk);
        // Read with we=0 must NOT overwrite address 5 with 8'hFF
        @(negedge clk); cs = 1; we = 0; wr_addr = 10'd5; in_d = 8'hFF; rd_addr = 10'd5; @(posedge clk); #1;
        if (out_d !== 8'hA5) begin
            $display("FAIL: addr 5 got=0x%02h expected=0xA5", out_d);
            $fatal(1, "framebuffer read/write mismatch");
        end
        @(negedge clk); cs = 1; we = 0; rd_addr = 10'd5; @(posedge clk); #1;
        if (out_d !== 8'hA5) begin
            $display("FAIL: addr 5 overwritten during read! got=0x%02h", out_d);
            $fatal(1, "framebuffer corrupted on read");
        end
        @(negedge clk); cs = 1; we = 0; rd_addr = 10'd6; @(posedge clk); #1;
        if (out_d !== 8'h3C) begin
            $display("FAIL: addr 6 got=0x%02h expected=0x3C", out_d);
            $fatal(1, "framebuffer addr 6 mismatch");
        end
        $display("WAVE38_PASS");
        $finish(0);
    end
endmodule
"""
    row_bf_2 = build_bugfix_row(
        task_id="wave38_verilog_i2c_oled_bugfix_2",
        split="train",
        language="verilog",
        oss_repo=repo,
        oss_files=["framebuffer.v"],
        clean_workspace_files={"framebuffer.v": fb_v, "tb.v": tb_bf_2},
        bug_file="framebuffer.v",
        bug_old="        if (we) begin\n            fb_buffer[wr_addr] <= in;",
        bug_new="        if (!we) begin\n            fb_buffer[wr_addr] <= in;",
        run_config={"verilog_sources": ["framebuffer.v", "tb.v"], "iverilog_std": "2005"},
        subtopic="framebuffer_write_enable_polarity",
    )

    return [row_exec_1, row_exec_2, row_bf_1, row_bf_2]


# ---------------------------------------------------------------------------
# Eval Repo 1 (Repo 7): z3oya/fft_verilog (MIT)
# ---------------------------------------------------------------------------

def _v_fft_verilog_rows() -> list[dict[str, Any]]:
    repo = "z3oya/fft_verilog"
    bf_v = read_repo_file("verilog", repo, "butterfly.v")
    fft4_v = read_repo_file("verilog", repo, "fft4.v")

    # 1. eval exec_json: 4-point pipelined complex FFT on 2 test vectors
    tb_exec = r"""`timescale 1ns/1ps
module tb;
    reg clk = 0, rst_n = 0, en = 0;
    reg signed [7:0] i0r=0, i0i=0, i1r=0, i1i=0, i2r=0, i2i=0, i3r=0, i3i=0;
    wire signed [9:0] o0r, o0i, o1r, o1i, o2r, o2i, o3r, o3i;
    wire valid;
    always #5 clk = ~clk;

    fft4 #(.DATA_WIDTH(8)) dut (
        .clk(clk), .rst_n(rst_n), .en(en),
        .in0_real(i0r), .in0_imag(i0i), .in1_real(i1r), .in1_imag(i1i),
        .in2_real(i2r), .in2_imag(i2i), .in3_real(i3r), .in3_imag(i3i),
        .out0_real(o0r), .out0_imag(o0i), .out1_real(o1r), .out1_imag(o1i),
        .out2_real(o2r), .out2_imag(o2i), .out3_real(o3r), .out3_imag(o3i),
        .valid(valid)
    );

    integer lat = 0;
    reg signed [9:0] a0r, a0i, a1r, a1i, a2r, a2i, a3r, a3i;
    reg signed [9:0] b0r, b0i, b1r, b1i, b2r, b2i, b3r, b3i;

    initial begin
        repeat (2) @(posedge clk);
        @(negedge clk); rst_n = 1'b1;
        // Vector 1: real [10, 20, 30, 40] -> DFT: [100, -20+20j, -20, -20-20j]
        @(negedge clk);
        en = 1'b1;
        i0r = 10; i0i = 0; i1r = 20; i1i = 0; i2r = 30; i2i = 0; i3r = 40; i3i = 0;
        @(posedge clk);
        @(negedge clk); en = 1'b0;

        lat = 1;
        while (!valid) begin
            @(posedge clk);
            lat = lat + 1;
        end
        #1;
        a0r=o0r; a0i=o0i; a1r=o1r; a1i=o1i; a2r=o2r; a2i=o2i; a3r=o3r; a3i=o3i;

        // Wait for valid to deassert, then feed Vector 2: complex [4+2j, -2+6j, 8-4j, -6+0j]
        wait (valid == 1'b0);
        @(negedge clk);
        en = 1'b1;
        i0r = 4; i0i = 2; i1r = -2; i1i = 6; i2r = 8; i2i = -4; i3r = -6; i3i = 0;
        @(posedge clk);
        @(negedge clk); en = 1'b0;
        wait (valid == 1'b1);
        #1;
        b0r=o0r; b0i=o0i; b1r=o1r; b1i=o1i; b2r=o2r; b2i=o2i; b3r=o3r; b3i=o3i;

        $display("{\"latency_cycles\":%0d,\"v1_real\":[%0d,%0d,%0d,%0d],\"v1_imag\":[%0d,%0d,%0d,%0d],\"v2_real\":[%0d,%0d,%0d,%0d],\"v2_imag\":[%0d,%0d,%0d,%0d]}",
            lat,
            a0r, a1r, a2r, a3r, a0i, a1i, a2i, a3i,
            b0r, b1r, b2r, b3r, b0i, b1i, b2i, b3i);
        $finish(0);
    end
endmodule
"""
    row_exec = build_exec_row(
        task_id="wave38_verilog_fft4_exec_1",
        split="eval",
        language="verilog",
        oss_repo=repo,
        oss_files=["butterfly.v", "fft4.v"],
        workspace_files={"butterfly.v": bf_v, "fft4.v": fft4_v, "tb.v": tb_exec},
        run_config={"verilog_sources": ["butterfly.v", "fft4.v", "tb.v"], "iverilog_std": "2012"},
        schema_description=(
            "Flat JSON object with keys: `latency_cycles` (int), `v1_real` (array of 4 ints), "
            "`v1_imag` (array of 4 ints), `v2_real` (array of 4 ints), `v2_imag` (array of 4 ints)."
        ),
        subtopic="pipelined_radix2_fft4",
    )

    # 2. eval native_bugfix (json_patch on butterfly.v, 6405B): complex multiply real-part sign error
    tb_bf = r"""`timescale 1ns/1ps
module tb;
    reg clk = 0, rst_n = 0, en = 0;
    reg signed [7:0] i0r=0, i0i=0, i1r=0, i1i=0, i2r=0, i2i=0, i3r=0, i3i=0;
    wire signed [9:0] o0r, o0i, o1r, o1i, o2r, o2i, o3r, o3i;
    wire valid;
    always #5 clk = ~clk;

    fft4 #(.DATA_WIDTH(8)) dut (
        .clk(clk), .rst_n(rst_n), .en(en),
        .in0_real(i0r), .in0_imag(i0i), .in1_real(i1r), .in1_imag(i1i),
        .in2_real(i2r), .in2_imag(i2i), .in3_real(i3r), .in3_imag(i3i),
        .out0_real(o0r), .out0_imag(o0i), .out1_real(o1r), .out1_imag(o1i),
        .out2_real(o2r), .out2_imag(o2i), .out3_real(o3r), .out3_imag(o3i),
        .valid(valid)
    );

    initial begin
        repeat (2) @(posedge clk);
        @(negedge clk); rst_n = 1'b1;
        // Complex input [4+2j, -2+6j, 8-4j, -6+0j]:
        // X[0]=4+4j, X[1]=2+2j, X[2]=20-8j, X[3]=-10+10j
        @(negedge clk);
        en = 1'b1;
        i0r = 4; i0i = 2; i1r = -2; i1i = 6; i2r = 8; i2i = -4; i3r = -6; i3i = 0;
        @(posedge clk);
        @(negedge clk); en = 1'b0;
        wait (valid == 1'b1);
        #1;
        if (o0r !== 10'sd4 || o0i !== 10'sd4 ||
            o1r !== 10'sd2 || o1i !== 10'sd2 ||
            o2r !== 10'sd20 || o2i !== -10'sd8 ||
            o3r !== -10'sd10 || o3i !== 10'sd10) begin
            $display("FAIL: got (%0d+%0dj, %0d+%0dj, %0d+%0dj, %0d+%0dj)",
                o0r, o0i, o1r, o1i, o2r, o2i, o3r, o3i);
            $fatal(1, "FFT4 complex butterfly mismatch");
        end
        $display("WAVE38_PASS");
        $finish(0);
    end
endmodule
"""
    row_bf = build_bugfix_row(
        task_id="wave38_verilog_fft4_bugfix_1",
        split="eval",
        language="verilog",
        oss_repo=repo,
        oss_files=["butterfly.v", "fft4.v"],
        clean_workspace_files={"butterfly.v": bf_v, "fft4.v": fft4_v, "tb.v": tb_bf},
        bug_file="butterfly.v",
        bug_old="            rod_real <= rod_real_0 - rod_real_1; ",
        bug_new="            rod_real <= rod_real_0 + rod_real_1; ",
        run_config={"verilog_sources": ["butterfly.v", "fft4.v", "tb.v"], "iverilog_std": "2012"},
        subtopic="butterfly_complex_mul_real_sign",
    )

    return [row_exec, row_bf]


# ---------------------------------------------------------------------------
# Eval Repo 2 (Repo 8): ilyajob05/verilog_modules (MIT)
# ---------------------------------------------------------------------------

def _v_verilog_modules_rows() -> list[dict[str, Any]]:
    repo = "ilyajob05/verilog_modules"
    rmii_tx = read_repo_file("verilog", repo, "rmii_tx.v")

    # 1. eval exec_json: 3-byte RMII frame transmission dibit capture
    tb_exec = r"""`timescale 1ns/1ps
module tb;
    reg clk = 0, rst = 1, start = 0;
    reg [7:0] dataIn = 0;
    reg [15:0] dataLen = 16'd3;
    wire getByte, ready, TXEN;
    wire [1:0] dataOut;
    wire [15:0] numByteSend;
    always #5 clk = ~clk;

    rmii_tx dut (
        .clk(clk), .rst(rst), .dataIn(dataIn), .dataLen(dataLen), .start(start),
        .getByte(getByte), .ready(ready), .dataOut(dataOut), .TXEN(TXEN), .numByteSend(numByteSend)
    );

    reg [7:0] frame [0:2];
    integer fidx = 1;
    integer dibit_cnt = 0;
    reg [1:0] dibits [0:15];
    reg [7:0] rec0, rec1, rec2;

    always @(posedge clk) begin
        if (!rst) begin
            if (getByte && fidx < 3) begin
                dataIn <= frame[fidx];
                fidx <= fidx + 1;
            end
            if (TXEN && dut.clkDev2 && dibit_cnt < 16) begin
                dibits[dibit_cnt] <= dataOut;
                dibit_cnt <= dibit_cnt + 1;
            end
        end
    end

    initial begin
        frame[0] = 8'hD5;
        frame[1] = 8'h3A;
        frame[2] = 8'hC6;
        dataIn = frame[0];
        repeat (3) @(posedge clk);
        rst = 1'b0;
        repeat (2) @(posedge clk);
        start = 1'b1;
        wait (TXEN == 1'b1);
        start = 1'b0;
        wait (TXEN == 1'b0);
        repeat (4) @(posedge clk);
        rec0 = {dibits[3],  dibits[2],  dibits[1],  dibits[0]};
        rec1 = {dibits[7],  dibits[6],  dibits[5],  dibits[4]};
        rec2 = {dibits[11], dibits[10], dibits[9],  dibits[8]};
        $display("{\"dibit_count\":%0d,\"reconstructed_bytes\":[%0d,%0d,%0d],\"ready_end\":%s,\"num_byte_send\":%0d}",
            dibit_cnt, rec0, rec1, rec2, ready ? "true" : "false", numByteSend);
        $finish(0);
    end
endmodule
"""
    row_exec = build_exec_row(
        task_id="wave38_verilog_rmii_tx_exec_1",
        split="eval",
        language="verilog",
        oss_repo=repo,
        oss_files=["rmii_tx.v"],
        workspace_files={"rmii_tx.v": rmii_tx, "tb.v": tb_exec},
        run_config={"verilog_sources": ["rmii_tx.v", "tb.v"], "iverilog_std": "2012"},
        schema_description=(
            "Flat JSON object with keys: `dibit_count` (int), `reconstructed_bytes` (array of 3 ints), "
            "`ready_end` (bool), `num_byte_send` (int)."
        ),
        subtopic="rmii_ethernet_dibit_tx",
    )

    # 2. eval native_bugfix (full_file on rmii_tx.v, 2772B): shift by 1 instead of 2 bits per dibit
    tb_bf = r"""`timescale 1ns/1ps
module tb;
    reg clk = 0, rst = 1, start = 0;
    reg [7:0] dataIn = 0;
    reg [15:0] dataLen = 16'd2;
    wire getByte, ready, TXEN;
    wire [1:0] dataOut;
    wire [15:0] numByteSend;
    always #5 clk = ~clk;

    rmii_tx dut (
        .clk(clk), .rst(rst), .dataIn(dataIn), .dataLen(dataLen), .start(start),
        .getByte(getByte), .ready(ready), .dataOut(dataOut), .TXEN(TXEN), .numByteSend(numByteSend)
    );

    reg [7:0] frame [0:1];
    integer fidx = 1, dibit_cnt = 0;
    reg [1:0] dibits [0:15];
    reg [7:0] rec0, rec1;

    always @(posedge clk) if (!rst) begin
        if (getByte && fidx < 2) begin
            dataIn <= frame[fidx];
            fidx <= fidx + 1;
        end
        if (TXEN && dut.clkDev2 && dibit_cnt < 16) begin
            dibits[dibit_cnt] <= dataOut;
            dibit_cnt <= dibit_cnt + 1;
        end
    end

    initial begin
        frame[0] = 8'h9E;
        frame[1] = 8'h53;
        dataIn = frame[0];
        repeat (3) @(posedge clk);
        rst = 1'b0;
        repeat (2) @(posedge clk);
        start = 1'b1;
        wait (TXEN == 1'b1);
        start = 1'b0;
        wait (TXEN == 1'b0);
        repeat (4) @(posedge clk);
        rec0 = {dibits[3], dibits[2], dibits[1], dibits[0]};
        rec1 = {dibits[7], dibits[6], dibits[5], dibits[4]};
        if (dibit_cnt != 8 || rec0 !== 8'h9E || rec1 !== 8'h53) begin
            $display("FAIL: dibits=%0d rec0=0x%02h(exp 0x9E) rec1=0x%02h(exp 0x53)", dibit_cnt, rec0, rec1);
            $fatal(1, "RMII dibit shift mismatch");
        end
        $display("WAVE38_PASS");
        $finish(0);
    end
endmodule
"""
    row_bf = build_bugfix_row(
        task_id="wave38_verilog_rmii_tx_bugfix_1",
        split="eval",
        language="verilog",
        oss_repo=repo,
        oss_files=["rmii_tx.v"],
        clean_workspace_files={"rmii_tx.v": rmii_tx, "tb.v": tb_bf},
        bug_file="rmii_tx.v",
        bug_old="\t\t\t\tdataTransmit <= dataTransmit >> 2;",
        bug_new="\t\t\t\tdataTransmit <= dataTransmit >> 1;",
        run_config={"verilog_sources": ["rmii_tx.v", "tb.v"], "iverilog_std": "2012"},
        subtopic="rmii_tx_dibit_shift_width",
    )

    return [row_exec, row_bf]


# ---------------------------------------------------------------------------
# Eval Repo 3 (Repo 9): lucky-wfw/IC_System_Design (Apache-2.0)
# ---------------------------------------------------------------------------

def _v_open_mips_rows() -> list[dict[str, Any]]:
    repo = "lucky-wfw/IC_System_Design"
    defines_v = read_repo_file("verilog", repo, "Open_mips/defines.v")
    regfile_v = read_repo_file("verilog", repo, "Open_mips/regfile.v")
    ex_v = read_repo_file("verilog", repo, "Open_mips/ex.v")
    base_ws = {"defines.v": defines_v, "regfile.v": regfile_v, "ex.v": ex_v}
    oss_files = ["Open_mips/defines.v", "Open_mips/regfile.v", "Open_mips/ex.v"]

    # 1. eval exec_json: OpenMIPS regfile ($0 hardwired zero + write-through bypass) + ex (logic, SRA, HI/LO forwarding)
    tb_exec = r"""`timescale 1ns/1ps
`include "defines.v"
module tb;
    reg clk = 0, rst = `RstEnable;
    reg we = 0, re1 = 0, re2 = 0;
    reg [4:0] waddr = 0, raddr1 = 0, raddr2 = 0;
    reg [31:0] wdata = 0;
    wire [31:0] rdata1, rdata2;

    reg [7:0] aluop = 0;
    reg [2:0] alusel = 0;
    reg [4:0] wd_i = 0;
    reg wreg_i = 0;
    reg [31:0] hi_i = 32'h1111_0001, lo_i = 32'h2222_0002;
    reg [31:0] wb_hi_i = 32'h3333_0003, wb_lo_i = 32'h4444_0004;
    reg [31:0] mem_hi_i = 32'h5555_0005, mem_lo_i = 32'h6666_0006;
    reg wb_whilo_i = 0, mem_whilo_i = 0;
    wire [4:0] wd_o;
    wire wreg_o, whilo_o;
    wire [31:0] wdata_o, hi_o, lo_o;

    always #5 clk = ~clk;

    regfile u_rf (
        .clk(clk), .rst(rst), .we(we), .waddr(waddr), .wdata(wdata),
        .re1(re1), .raddr1(raddr1), .rdata1(rdata1),
        .re2(re2), .raddr2(raddr2), .rdata2(rdata2)
    );
    ex u_ex (
        .rst(rst), .aluop_i(aluop), .alusel_i(alusel),
        .reg1_i(rdata1), .reg2_i(rdata2), .wd_i(wd_i), .wreg_i(wreg_i),
        .wd_o(wd_o), .wreg_o(wreg_o), .wdata_o(wdata_o),
        .hi_i(hi_i), .lo_i(lo_i),
        .wb_hi_i(wb_hi_i), .wb_lo_i(wb_lo_i), .wb_whilo_i(wb_whilo_i),
        .mem_hi_i(mem_hi_i), .mem_lo_i(mem_lo_i), .mem_whilo_i(mem_whilo_i),
        .hi_o(hi_o), .lo_o(lo_o), .whilo_o(whilo_o)
    );

    reg [31:0] r0_val, bypass_val, xor_res, sra_res, mfhi_mem, mflo_wb;

    initial begin
        repeat (2) @(posedge clk);
        @(negedge clk); rst = `RstDisable;
        // Attempt write to $0 (must remain 0), write $1 = 4, write $2 = -32 (0xFFFFFFE0)
        we = `WriteEnable; waddr = 5'd0; wdata = 32'hDEAD_BEEF; @(posedge clk);
        @(negedge clk); waddr = 5'd1; wdata = 32'd4; @(posedge clk);
        @(negedge clk); waddr = 5'd2; wdata = 32'hFFFF_FFE0; @(posedge clk);
        @(negedge clk); we = `WriteDisable;

        // Read $0 and test simultaneous write-through bypass on $3
        re1 = `ReadEnable; raddr1 = 5'd0;
        re2 = `ReadEnable; raddr2 = 5'd3;
        we = `WriteEnable; waddr = 5'd3; wdata = 32'h0000_00F5;
        #2;
        r0_val = rdata1;
        bypass_val = rdata2;
        @(posedge clk);
        @(negedge clk); we = `WriteDisable;

        // XOR: $1 (4) ^ $3 (0xF5) = 0xF1
        raddr1 = 5'd1; raddr2 = 5'd3;
        aluop = `EXE_XOR_OP; alusel = `EXE_RES_LOGIC; #2;
        xor_res = wdata_o;

        // SRA: $2 (0xFFFFFFE0 = -32) >>> $1 (4) = 0xFFFFFFFE (-2)
        raddr1 = 5'd1; raddr2 = 5'd2;
        aluop = `EXE_SRA_OP; alusel = `EXE_RES_SHIFT; #2;
        sra_res = wdata_o;

        // MFHI with BOTH mem_whilo_i=1 and wb_whilo_i=1 (MEM must win!)
        mem_whilo_i = `WriteEnable; wb_whilo_i = `WriteEnable;
        aluop = `EXE_MFHI_OP; alusel = `EXE_RES_MOVE; #2;
        mfhi_mem = wdata_o;

        // MFLO with only wb_whilo_i=1
        mem_whilo_i = `WriteDisable; wb_whilo_i = `WriteEnable;
        aluop = `EXE_MFLO_OP; alusel = `EXE_RES_MOVE; #2;
        mflo_wb = wdata_o;

        $display("{\"r0_val\":%0d,\"bypass_val\":%0d,\"xor_res\":%0d,\"sra_signed\":%0d,\"mfhi_mem_hex\":\"%08h\",\"mflo_wb_hex\":\"%08h\"}",
            r0_val, bypass_val, xor_res, $signed(sra_res), mfhi_mem, mflo_wb);
        $finish(0);
    end
endmodule
"""
    row_exec = build_exec_row(
        task_id="wave38_verilog_openmips_exec_1",
        split="eval",
        language="verilog",
        oss_repo=repo,
        oss_files=oss_files,
        workspace_files={**base_ws, "tb.v": tb_exec},
        run_config={"verilog_sources": ["regfile.v", "ex.v", "tb.v"], "include_dirs": ["."], "iverilog_std": "2012"},
        schema_description=(
            "Flat JSON object with keys: `r0_val` (int), `bypass_val` (int), `xor_res` (int), "
            "`sra_signed` (signed int), `mfhi_mem_hex` (8-char lowercase hex string), "
            "`mflo_wb_hex` (8-char lowercase hex string)."
        ),
        subtopic="mips_regfile_bypass_and_ex_forwarding",
    )

    # 2. eval native_bugfix (full_file on ex.v, 3683B <= 3700B!): SRA sign-extension bug
    tb_bf = r"""`timescale 1ns/1ps
`include "defines.v"
module tb;
    reg rst = `RstDisable;
    reg [7:0] aluop = 0;
    reg [2:0] alusel = 0;
    reg [31:0] reg1 = 0, reg2 = 0;
    wire [4:0] wd_o;
    wire wreg_o, whilo_o;
    wire [31:0] wdata_o, hi_o, lo_o;

    ex u_ex (
        .rst(rst), .aluop_i(aluop), .alusel_i(alusel),
        .reg1_i(reg1), .reg2_i(reg2), .wd_i(5'd5), .wreg_i(`WriteEnable),
        .wd_o(wd_o), .wreg_o(wreg_o), .wdata_o(wdata_o),
        .hi_i(32'd0), .lo_i(32'd0),
        .wb_hi_i(32'd0), .wb_lo_i(32'd0), .wb_whilo_i(1'b0),
        .mem_hi_i(32'd0), .mem_lo_i(32'd0), .mem_whilo_i(1'b0),
        .hi_o(hi_o), .lo_o(lo_o), .whilo_o(whilo_o)
    );

    initial begin
        // Test SRA on negative number: 0x80000000 >>> 4 = 0xF8000000
        aluop = `EXE_SRA_OP; alusel = `EXE_RES_SHIFT;
        reg1 = 32'd4; reg2 = 32'h8000_0000; #5;
        if (wdata_o !== 32'hF800_0000) begin
            $display("FAIL: SRA 0x80000000 >>> 4 got=0x%08h exp=0xF8000000", wdata_o);
            $fatal(1, "SRA sign extension broken");
        end
        // Test SRA on -64 >>> 3 = -8 (0xFFFFFFF8)
        reg1 = 32'd3; reg2 = 32'hFFFF_FFC0; #5;
        if (wdata_o !== 32'hFFFF_FFF8) begin
            $display("FAIL: SRA -64 >>> 3 got=0x%08h exp=0xFFFFFFF8", wdata_o);
            $fatal(1, "SRA negative shift broken");
        end
        // Test SRA on positive number: 0x00000100 >>> 2 = 0x00000040
        reg1 = 32'd2; reg2 = 32'h0000_0100; #5;
        if (wdata_o !== 32'h0000_0040) begin
            $display("FAIL: SRA positive got=0x%08h exp=0x00000040", wdata_o);
            $fatal(1, "SRA positive shift broken");
        end
        $display("WAVE38_PASS");
        $finish(0);
    end
endmodule
"""
    row_bf = build_bugfix_row(
        task_id="wave38_verilog_openmips_bugfix_1",
        split="eval",
        language="verilog",
        oss_repo=repo,
        oss_files=["Open_mips/defines.v", "Open_mips/ex.v"],
        clean_workspace_files={"defines.v": defines_v, "ex.v": ex_v, "tb.v": tb_bf},
        bug_file="ex.v",
        bug_old="        shiftres <= ({32{reg2_i[31]}}<<(6'd32-{1'b0,reg1_i[4:0]})) | reg2_i >> reg1_i[4:0];",
        bug_new="        shiftres <= ({32{1'b0}}<<(6'd32-{1'b0,reg1_i[4:0]})) | reg2_i >> reg1_i[4:0];",
        run_config={"verilog_sources": ["ex.v", "tb.v"], "include_dirs": ["."], "iverilog_std": "2012"},
        subtopic="mips_sra_sign_extension",
    )

    return [row_exec, row_bf]


def build_verilog_rows() -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, str]]]:
    train_rows: list[dict[str, Any]] = []
    eval_rows: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []

    for label, fn in (
        ("nandland/getting-started-with-fpgas", _v_nandland_fpga_rows),
        ("teekamkhandelwal/asynchronous_fifo", _v_async_fifo_rows),
        ("nanamake/r22sdf", _v_r22sdf_rows),
        ("roo16kie/MAC_Verilog", _v_mac_verilog_rows),
        ("Divyajyotipatra10/APB_UART_SLAVE", _v_apb_uart_slave_rows),
        ("splinedrive/i2c_oled_fpga_bresenham", _v_i2c_oled_rows),
        ("z3oya/fft_verilog", _v_fft_verilog_rows),
        ("ilyajob05/verilog_modules", _v_verilog_modules_rows),
        ("lucky-wfw/IC_System_Design", _v_open_mips_rows),
    ):
        try:
            for row in fn():
                if row["split"] == "eval":
                    eval_rows.append(row)
                else:
                    train_rows.append(row)
        except Exception as exc:
            errors.append({"task_id": f"verilog::{label}", "error": f"{type(exc).__name__}: {exc}"})

    return train_rows, eval_rows, errors
