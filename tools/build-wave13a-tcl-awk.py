#!/usr/bin/env python3
"""Wave 13A Dataset Builder: Native Tcl (#12) + Native AWK (#13).

Builds ~124 Native Tcl (`tclsh 8.6`) + ~124 Native AWK (`mawk 1.3.4`) verified
execution trajectories (>= 24 families & >= 50 counterfactual causal pairs each):
  - Outputs:
      runs/wave13a-tcl-awk/wave13a-tcl-awk.jsonl
      runs/wave13a-tcl-awk/manifest.json
  - Optionally mirrors verified artifacts via `--mirror-dir` (defaults to `--out-dir`)
  - Verifies:
      1. 2x native deterministic execution + 100% untraced-vs-traced parity
      2. Counterfactual divergence on 100% of causal pairs
      3. 100% live-bridge replay via tools/tinker-execution-py.py
      4. Exact Inkling tokenizer/renderer preflight (validate_prompt + render_sft)
      5. 0-leakage audit (task_id, family, sourceHash, taskHash, split_component)
         against realexecbench-v1, polyglot-bench-v1, and stage13-11lang-merged
"""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
_TRAINING_DIR = str(_REPO_ROOT / "training")
if _TRAINING_DIR not in sys.path:
    sys.path.insert(0, _TRAINING_DIR)

_VENV_SITE = _REPO_ROOT / ".venv-tinker" / "lib"
if _VENV_SITE.exists():
    for _sp in sorted(_VENV_SITE.glob("python*/site-packages")):
        if str(_sp) not in sys.path:
            sys.path.append(str(_sp))

from tinker_multilang import export_multilang_example  # noqa: E402
from tinker_py.execution import _audit_causal_prefix_pair  # noqa: E402

BRIDGE_PY = _REPO_ROOT / "tools/tinker-execution-py.py"
DEFAULT_OUT_DIR = _REPO_ROOT / "runs/wave13a-tcl-awk"
DEFAULT_MIRROR_DIR = _REPO_ROOT / "runs/wave13a-tcl-awk"

REF_REALEXECBENCH = _REPO_ROOT / "runs/realexecbench-v1/benchmark.jsonl"
REF_POLYGLOTBENCH = _REPO_ROOT / "runs/polyglot-bench-v1/benchmark.jsonl"
REF_STAGE13_MERGED = _REPO_ROOT / "runs/messy-v11-stage13/stage13-11lang-merged.jsonl"


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _json_compact(val: Any) -> str:
    return json.dumps(val, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def _pair_meta(pair_id: str, variant: str, features: list[str], tier: int = 4) -> dict[str, Any]:
    return {
        "pairId": pair_id,
        "variant": variant,
        "wave": "wave13a-tcl-awk",
        "features": features,
        "tier": tier,
    }


def _make_tcl_fn(
    tid: str,
    family: str,
    source: str,
    args: list[Any],
    pair_id: str,
    variant: str,
    features: list[str],
    *,
    entry: str = "run",
    tier: int = 4,
    files: dict[str, str] | None = None,
    entry_file: str | None = None,
    code_load_plan: list[dict[str, Any]] | None = None,
    world_mode: str = "scripted",
    initial_world: dict[str, Any] | None = None,
    fixture: dict[str, Any] | None = None,
    batch_reads: bool = False,
) -> dict[str, Any]:
    feats = sorted(set(["tcl", *features]))
    spec: dict[str, Any] = {
        "id": tid,
        "family": family,
        "language": "tcl",
        "entry": entry,
        "args": args,
        "features": feats,
        "tier": tier,
        "metadata": _pair_meta(pair_id, variant, feats, tier),
    }
    if files is not None:
        spec["files"] = files
        spec["entryFile"] = entry_file or "main.tcl"
        if code_load_plan is not None:
            spec["codeLoadPlan"] = code_load_plan
    else:
        spec["source"] = source.strip() + "\n"
    if world_mode != "scripted":
        spec["worldMode"] = world_mode
    if initial_world is not None:
        spec["initialWorld"] = initial_world
    if fixture is not None:
        spec["fixture"] = fixture
    if batch_reads:
        spec["batchCommutativeReads"] = True
    return spec


def _make_tcl_cli(
    tid: str,
    family: str,
    source: str,
    argv: list[str],
    stdin: str,
    pair_id: str,
    variant: str,
    features: list[str],
    *,
    tier: int = 4,
    files: dict[str, str] | None = None,
    entry_file: str | None = None,
    code_load_plan: list[dict[str, Any]] | None = None,
    initial_world: dict[str, Any] | None = None,
) -> dict[str, Any]:
    feats = sorted(set(["tcl", "cli", *features]))
    spec: dict[str, Any] = {
        "id": tid,
        "family": family,
        "language": "tcl",
        "executionKind": "cli",
        "argv": argv,
        "stdin": stdin,
        "features": feats,
        "tier": tier,
        "metadata": _pair_meta(pair_id, variant, feats, tier),
    }
    if files is not None:
        spec["files"] = files
        spec["entryFile"] = entry_file or "main.tcl"
        if code_load_plan is not None:
            spec["codeLoadPlan"] = code_load_plan
    else:
        spec["source"] = source.strip() + "\n"
    if initial_world is not None:
        spec["initialWorld"] = initial_world
    return spec


def _make_awk(
    tid: str,
    family: str,
    source: str,
    argv: list[str],
    stdin: str,
    pair_id: str,
    variant: str,
    features: list[str],
    *,
    tier: int = 4,
    files: dict[str, str] | None = None,
    entry_file: str | None = None,
    code_load_plan: list[dict[str, Any]] | None = None,
    world_mode: str = "scripted",
    initial_world: dict[str, Any] | None = None,
) -> dict[str, Any]:
    feats = sorted(set(["awk", "cli", *features]))
    spec: dict[str, Any] = {
        "id": tid,
        "family": family,
        "language": "awk",
        "executionKind": "cli",
        "argv": argv,
        "stdin": stdin,
        "features": feats,
        "tier": tier,
        "metadata": _pair_meta(pair_id, variant, feats, tier),
    }
    if files is not None:
        spec["files"] = files
        spec["entryFile"] = entry_file or "main.awk"
        if code_load_plan is not None:
            spec["codeLoadPlan"] = code_load_plan
    else:
        spec["source"] = source.strip() + "\n"
    if world_mode != "scripted":
        spec["worldMode"] = world_mode
    if initial_world is not None:
        spec["initialWorld"] = initial_world
    return spec


# ===========================================================================
# LANGUAGE #12: NATIVE TCL (124 tasks, 26 families, 62 counterfactual pairs)
# ===========================================================================

def build_tcl_task_specs() -> list[dict[str, Any]]:
    tasks: list[dict[str, Any]] = []

    # 1. tcl-w13a-upvar-passbyref (2 pairs = 4 tasks)
    src_upvar = r"""
proc clamp_add {varName delta lo hi} {
    upvar 1 $varName val
    set nxt [expr {$val + $delta}]
    if {$nxt < $lo} {
        set val $lo
        return "floor"
    } elseif {$nxt > $hi} {
        set val $hi
        return "ceil"
    }
    set val $nxt
    return "ok"
}
proc swap_vars {aName bName} {
    upvar 1 $aName a
    upvar 1 $bName b
    set tmp $a
    set a $b
    set b $tmp
}
proc run {start deltas lo hi doSwap} {
    set cur $start
    set alt 0
    set events {}
    foreach d $deltas {
        lappend events [clamp_add cur $d $lo $hi]
        incr alt [expr {$cur % 7}]
    }
    if {$doSwap} {
        swap_vars cur alt
    }
    return "cur=$cur;alt=$alt;ev=[join $events ,]"
}
"""
    for idx, (a1, a2) in enumerate([
        ([10, [4, -20, 15, 8], 0, 20, 0], [10, [4, -20, 15, 8], 0, 20, 1]),
        ([5, [12, 6, -3, -9], 0, 15, 0], [5, [12, 6, -3, -9], 0, 25, 0]),
    ], 1):
        pid = f"tcl-w13a-upvar-p{idx}"
        tasks.append(_make_tcl_fn(f"tcl-w13a-upvar-{idx}a", "tcl-w13a-upvar-passbyref", src_upvar, a1, pid, "a", ["upvar", "dynamic-scope"]))
        tasks.append(_make_tcl_fn(f"tcl-w13a-upvar-{idx}b", "tcl-w13a-upvar-passbyref", src_upvar, a2, pid, "b", ["upvar", "dynamic-scope"]))

    # 2. tcl-w13a-uplevel-dsl (3 pairs = 6 tasks)
    src_uplevel = r"""
proc repeat_until {maxIter condExpr body} {
    set count 0
    while {$count < $maxIter} {
        incr count
        uplevel 1 $body
        if {[uplevel 1 [list expr $condExpr]]} {
            return "stopped:$count"
        }
    }
    return "exhausted:$count"
}
proc with_step {stepVal body} {
    upvar 1 step step
    set old $step
    set step $stepVal
    set res [uplevel 1 $body]
    set step $old
    return $res
}
proc run {init stepVal limit maxIter} {
    set acc $init
    set step 1
    set trace {}
    set status [with_step $stepVal {
        repeat_until $maxIter {$acc >= $limit} {
            incr acc $step
            lappend trace $acc
        }
    }]
    return "$status|step=$step|acc=$acc|tr=[join $trace ,]"
}
"""
    for idx, (a1, a2) in enumerate([
        ([2, 5, 18, 5], [2, 5, 18, 2]),
        ([0, 3, 10, 6], [0, 4, 10, 6]),
        ([7, 2, 15, 3], [7, 2, 11, 3]),
    ], 1):
        pid = f"tcl-w13a-uplevel-p{idx}"
        tasks.append(_make_tcl_fn(f"tcl-w13a-uplevel-{idx}a", "tcl-w13a-uplevel-dsl", src_uplevel, a1, pid, "a", ["uplevel", "dsl"]))
        tasks.append(_make_tcl_fn(f"tcl-w13a-uplevel-{idx}b", "tcl-w13a-uplevel-dsl", src_uplevel, a2, pid, "b", ["uplevel", "dsl"]))

    # 3. tcl-w13a-namespace-counter (2 pairs = 4 tasks)
    src_ns = r"""
namespace eval ledger {
    variable balance 0
    variable fee 2
    variable log {}

    proc reset {init feeAmt} {
        variable balance
        variable fee
        variable log
        set balance $init
        set fee $feeAmt
        set log {}
    }
    proc deposit {amt} {
        variable balance
        variable log
        incr balance $amt
        lappend log "+$amt"
    }
    proc withdraw {amt} {
        variable balance
        variable fee
        variable log
        set cost [expr {$amt + $fee}]
        if {$cost > $balance} {
            lappend log "deny:$amt"
            return 0
        }
        incr balance -$cost
        lappend log "-$amt(f$fee)"
        return 1
    }
    proc summary {} {
        variable balance
        variable log
        return "bal=$balance|[join $log ,]"
    }
}
proc run {init fee ops} {
    ledger::reset $init $fee
    set ok 0
    foreach op $ops {
        lassign $op kind amt
        if {$kind eq "dep"} {
            ledger::deposit $amt
            incr ok
        } elseif {$kind eq "wd"} {
            incr ok [ledger::withdraw $amt]
        }
    }
    return "ok=$ok|[ledger::summary]"
}
"""
    for idx, (a1, a2) in enumerate([
        ([50, 2, [["wd", 20], ["dep", 15], ["wd", 42], ["wd", 10]]], [50, 5, [["wd", 20], ["dep", 15], ["wd", 42], ["wd", 10]]]),
        ([30, 1, [["wd", 29], ["dep", 10], ["wd", 9]]], [30, 2, [["wd", 29], ["dep", 10], ["wd", 9]]]),
    ], 1):
        pid = f"tcl-w13a-ns-p{idx}"
        tasks.append(_make_tcl_fn(f"tcl-w13a-ns-{idx}a", "tcl-w13a-namespace-counter", src_ns, a1, pid, "a", ["namespace", "state"]))
        tasks.append(_make_tcl_fn(f"tcl-w13a-ns-{idx}b", "tcl-w13a-namespace-counter", src_ns, a2, pid, "b", ["namespace", "state"]))

    # 4. tcl-w13a-dict-nested (3 pairs = 6 tasks)
    src_dict = r"""
proc apply_txns {stock txns allowBackorder} {
    set inv $stock
    set rejected {}
    foreach t $txns {
        lassign $t sku delta
        set cur [expr {[dict exists $inv $sku] ? [dict get $inv $sku] : 0}]
        set nxt [expr {$cur + $delta}]
        if {$nxt < 0 && !$allowBackorder} {
            lappend rejected "$sku:$delta"
        } else {
            dict set inv $sku $nxt
        }
    }
    set parts {}
    foreach k [lsort [dict keys $inv]] {
        lappend parts "$k=[dict get $inv $k]"
    }
    return "[join $parts ,]|rej=[join $rejected ,]"
}
proc run {stock txns allowBackorder} {
    return [apply_txns $stock $txns $allowBackorder]
}
"""
    for idx, (a1, a2) in enumerate([
        ([{"a": 5, "b": 2}, [["a", -3], ["b", -4], ["c", 6], ["b", 3]], 0], [{"a": 5, "b": 2}, [["a", -3], ["b", -4], ["c", 6], ["b", 3]], 1]),
        ([{"x": 10, "y": 1}, [["y", -2], ["x", -10], ["x", -1]], 0], [{"x": 10, "y": 1}, [["y", -2], ["x", -10], ["x", -1]], 1]),
        ([{"k": 4}, [["k", 5], ["m", -1], ["k", -9]], 0], [{"k": 4}, [["k", 5], ["m", -1], ["k", -8]], 0]),
    ], 1):
        pid = f"tcl-w13a-dict-p{idx}"
        tasks.append(_make_tcl_fn(f"tcl-w13a-dict-{idx}a", "tcl-w13a-dict-nested", src_dict, a1, pid, "a", ["dict"]))
        tasks.append(_make_tcl_fn(f"tcl-w13a-dict-{idx}b", "tcl-w13a-dict-nested", src_dict, a2, pid, "b", ["dict"]))

    # 5. tcl-w13a-list-pipeline (3 pairs = 6 tasks)
    src_list = r"""
proc run {records minScore descFlag} {
    set filtered {}
    foreach rec $records {
        lassign $rec name score
        if {$score >= $minScore} {
            lappend filtered [list $name $score]
        }
    }
    if {$descFlag} {
        set sorted [lsort -integer -decreasing -index 1 $filtered]
    } else {
        set sorted [lsort -integer -increasing -index 1 $filtered]
    }
    set names [lmap r $sorted {
        lassign $r n s
        set _ "$n:$s"
    }]
    return "[llength $names]|[join $names ,]"
}
"""
    recs = [["ada", 88], ["bob", 42], ["cy", 95], ["dee", 70], ["eli", 60]]
    for idx, (a1, a2) in enumerate([
        ([recs, 65, 1], [recs, 65, 0]),
        ([recs, 70, 1], [recs, 71, 1]),
        ([recs, 40, 0], [recs, 85, 0]),
    ], 1):
        pid = f"tcl-w13a-list-p{idx}"
        tasks.append(_make_tcl_fn(f"tcl-w13a-list-{idx}a", "tcl-w13a-list-pipeline", src_list, a1, pid, "a", ["list", "lsort", "lmap"]))
        tasks.append(_make_tcl_fn(f"tcl-w13a-list-{idx}b", "tcl-w13a-list-pipeline", src_list, a2, pid, "b", ["list", "lsort", "lmap"]))

    # 6. tcl-w13a-regexp-lexer (3 pairs = 6 tasks)
    src_rx = r"""
proc parse_kv_line {text strict} {
    set pairs {}
    set bad 0
    foreach tok [split $text ";"] {
        set tok [string trim $tok]
        if {$tok eq ""} continue
        if {[regexp {^([a-zA-Z_][a-zA-Z0-9_]*)=([0-9]+)$} $tok -> k v]} {
            lappend pairs "$k:[expr {$v + 0}]"
        } elseif {$strict} {
            error "invalid_token:$tok"
        } else {
            incr bad
        }
    }
    regsub -all {,} [join $pairs ","] "|" formatted
    return "$formatted#bad=$bad"
}
proc run {text strict} {
    return [parse_kv_line $text $strict]
}
"""
    for idx, (a1, a2) in enumerate([
        (["a=10; bad!; b=25", 0], ["a=10; bad!; b=25", 1]),
        (["x=07; y=3; z=99", 1], ["x=07; y=3; 9z=99", 1]),
        (["k1=1; k2=two; k3=3", 0], ["k1=1; k2=2; k3=3", 0]),
    ], 1):
        pid = f"tcl-w13a-rx-p{idx}"
        tasks.append(_make_tcl_fn(f"tcl-w13a-rx-{idx}a", "tcl-w13a-regexp-lexer", src_rx, a1, pid, "a", ["regexp", "regsub"]))
        tasks.append(_make_tcl_fn(f"tcl-w13a-rx-{idx}b", "tcl-w13a-regexp-lexer", src_rx, a2, pid, "b", ["regexp", "regsub"]))

    # 7. tcl-w13a-try-trap-finally (3 pairs = 6 tasks)
    src_try = r"""
proc safe_div {a b rethrowNeg} {
    set trail {}
    set res ""
    try {
        lappend trail "enter"
        if {$b == 0} {
            throw {MATH ZERO} "div0"
        }
        if {$b < 0} {
            throw {MATH NEG} "neg_div:$b"
        }
        set res [expr {$a / $b}]
        lappend trail "ok:$res"
    } trap {MATH ZERO} {msg} {
        lappend trail "trap0:$msg"
        set res "INF"
    } trap {MATH NEG} {msg} {
        lappend trail "trapNeg:$msg"
        if {$rethrowNeg} {
            error "fatal:$msg"
        }
        set res [expr {-($a / (-$b))}]
    } finally {
        lappend trail "clean"
    }
    return "$res|[join $trail ->]"
}
proc run {a b rethrowNeg} {
    return [safe_div $a $b $rethrowNeg]
}
"""
    for idx, (a1, a2) in enumerate([
        ([24, -4, 0], [24, -4, 1]),
        ([24, 0, 0], [24, 6, 0]),
        ([35, -5, 0], [35, 5, 0]),
    ], 1):
        pid = f"tcl-w13a-try-p{idx}"
        tasks.append(_make_tcl_fn(f"tcl-w13a-try-{idx}a", "tcl-w13a-try-trap-finally", src_try, a1, pid, "a", ["try-trap", "error-handling"]))
        tasks.append(_make_tcl_fn(f"tcl-w13a-try-{idx}b", "tcl-w13a-try-trap-finally", src_try, a2, pid, "b", ["try-trap", "error-handling"]))

    # 8. tcl-w13a-expr-ast-eval (2 pairs = 4 tasks)
    src_ast = r"""
proc eval_node {node envDict} {
    set kind [lindex $node 0]
    switch -- $kind {
        num { return [lindex $node 1] }
        var {
            set k [lindex $node 1]
            if {![dict exists $envDict $k]} { error "undef:$k" }
            return [dict get $envDict $k]
        }
        add { return [expr {[eval_node [lindex $node 1] $envDict] + [eval_node [lindex $node 2] $envDict]}] }
        sub { return [expr {[eval_node [lindex $node 1] $envDict] - [eval_node [lindex $node 2] $envDict]}] }
        mul { return [expr {[eval_node [lindex $node 1] $envDict] * [eval_node [lindex $node 2] $envDict]}] }
        div {
            set rhs [eval_node [lindex $node 2] $envDict]
            if {$rhs == 0} { error "div_by_zero" }
            return [expr {[eval_node [lindex $node 1] $envDict] / $rhs}]
        }
        default { error "bad_op:$kind" }
    }
}
proc run {ast envDict} {
    return [eval_node $ast $envDict]
}
"""
    ast1 = ["mul", ["add", ["var", "x"], ["num", 3]], ["sub", ["var", "y"], ["num", 2]]]
    ast2 = ["div", ["add", ["var", "a"], ["num", 10]], ["sub", ["var", "b"], ["num", 4]]]
    for idx, (a1, a2) in enumerate([
        ([ast1, {"x": 4, "y": 9}], [ast1, {"x": 4, "y": 1}]),
        ([ast2, {"a": 20, "b": 9}], [ast2, {"a": 20, "b": 4}]),
    ], 1):
        pid = f"tcl-w13a-ast-p{idx}"
        tasks.append(_make_tcl_fn(f"tcl-w13a-ast-{idx}a", "tcl-w13a-expr-ast-eval", src_ast, a1, pid, "a", ["recursion", "ast"]))
        tasks.append(_make_tcl_fn(f"tcl-w13a-ast-{idx}b", "tcl-w13a-expr-ast-eval", src_ast, a2, pid, "b", ["recursion", "ast"]))

    # 9. tcl-w13a-coroutine-yield (3 pairs = 6 tasks)
    src_coro = r"""
proc stepper {start mult stopAt} {
    yield
    set cur $start
    set steps 0
    while {$cur < $stopAt && $steps < 8} {
        incr steps
        set delta [yield $cur]
        set cur [expr {$cur * $mult + $delta}]
    }
    return "DONE:$cur"
}
proc run {start mult stopAt deltas} {
    coroutine g stepper $start $mult $stopAt
    set out {}
    lappend out [g]
    foreach d $deltas {
        if {[info commands g] eq ""} break
        lappend out [g $d]
    }
    if {[info commands g] ne ""} {
        rename g ""
    }
    return [join $out ","]
}
"""
    for idx, (a1, a2) in enumerate([
        ([1, 2, 20, [1, 1, 1, 1]], [1, 2, 10, [1, 1, 1, 1]]),
        ([2, 3, 40, [0, 2, 1]], [2, 2, 40, [0, 2, 1]]),
        ([3, 2, 30, [4, -1, 5, 2]], [3, 2, 30, [4, 6, 5, 2]]),
    ], 1):
        pid = f"tcl-w13a-coro-p{idx}"
        tasks.append(_make_tcl_fn(f"tcl-w13a-coro-{idx}a", "tcl-w13a-coroutine-yield", src_coro, a1, pid, "a", ["coroutine", "yield"]))
        tasks.append(_make_tcl_fn(f"tcl-w13a-coro-{idx}b", "tcl-w13a-coroutine-yield", src_coro, a2, pid, "b", ["coroutine", "yield"]))

    # 10. tcl-w13a-string-codec (2 pairs = 4 tasks)
    src_codec = r"""
proc rle_encode {s minRun} {
    set n [string length $s]
    if {$n == 0} { return "" }
    set out ""
    set i 0
    while {$i < $n} {
        set ch [string index $s $i]
        set j $i
        while {$j < $n && [string index $s $j] eq $ch} {
            incr j
        }
        set cnt [expr {$j - $i}]
        if {$cnt >= $minRun} {
            append out "${ch}${cnt}"
        } else {
            append out [string repeat $ch $cnt]
        }
        set i $j
    }
    return $out
}
proc run {s minRun} {
    return [rle_encode $s $minRun]
}
"""
    for idx, (a1, a2) in enumerate([
        (["aaabbcdddda", 2], ["aaabbcdddda", 3]),
        (["xxxyyyzz", 2], ["xxxyyyzz", 4]),
    ], 1):
        pid = f"tcl-w13a-codec-p{idx}"
        tasks.append(_make_tcl_fn(f"tcl-w13a-codec-{idx}a", "tcl-w13a-string-codec", src_codec, a1, pid, "a", ["string", "codec"]))
        tasks.append(_make_tcl_fn(f"tcl-w13a-codec-{idx}b", "tcl-w13a-string-codec", src_codec, a2, pid, "b", ["string", "codec"]))

    # 11. tcl-w13a-array-table (2 pairs = 4 tasks)
    src_arr = r"""
proc run {rows bonusDept bonusAmt} {
    array set totals {}
    array set counts {}
    foreach r $rows {
        lassign $r dept val
        if {![info exists totals($dept)]} {
            set totals($dept) 0
            set counts($dept) 0
        }
        incr totals($dept) $val
        incr counts($dept)
    }
    if {[info exists totals($bonusDept)]} {
        incr totals($bonusDept) $bonusAmt
    }
    set out {}
    foreach d [lsort [array names totals]] {
        set avg [expr {$totals($d) / $counts($d)}]
        lappend out "$d:$totals($d)/$counts($d)=$avg"
    }
    return [join $out ";"]
}
"""
    rows_arr = [["eng", 40], ["ops", 30], ["eng", 50], ["qa", 20], ["ops", 10]]
    for idx, (a1, a2) in enumerate([
        ([rows_arr, "eng", 10], [rows_arr, "ops", 10]),
        ([rows_arr, "qa", 16], [rows_arr, "none", 16]),
    ], 1):
        pid = f"tcl-w13a-arr-p{idx}"
        tasks.append(_make_tcl_fn(f"tcl-w13a-arr-{idx}a", "tcl-w13a-array-table", src_arr, a1, pid, "a", ["array"]))
        tasks.append(_make_tcl_fn(f"tcl-w13a-arr-{idx}b", "tcl-w13a-array-table", src_arr, a2, pid, "b", ["array"]))

    # 12. tcl-w13a-switch-fsm (2 pairs = 4 tasks)
    src_fsm = r"""
proc run {events allowRetry} {
    set state "INIT"
    set history [list $state]
    foreach ev $events {
        switch -- "$state:$ev" {
            INIT:start   { set state "RUNNING" }
            RUNNING:ok   { set state "DONE" }
            RUNNING:fail { set state [expr {$allowRetry ? "RETRY" : "FAILED"}] }
            RETRY:retry  { set state "RUNNING" }
            RETRY:abort  { set state "FAILED" }
            default      { set state "ERR($state/$ev)" ; lappend history $state ; break }
        }
        lappend history $state
    }
    return [join $history "->"]
}
"""
    for idx, (a1, a2) in enumerate([
        ([["start", "fail", "retry", "ok"], 1], [["start", "fail", "retry", "ok"], 0]),
        ([["start", "fail", "abort"], 1], [["start", "ok"], 1]),
    ], 1):
        pid = f"tcl-w13a-fsm-p{idx}"
        tasks.append(_make_tcl_fn(f"tcl-w13a-fsm-{idx}a", "tcl-w13a-switch-fsm", src_fsm, a1, pid, "a", ["switch", "fsm"]))
        tasks.append(_make_tcl_fn(f"tcl-w13a-fsm-{idx}b", "tcl-w13a-switch-fsm", src_fsm, a2, pid, "b", ["switch", "fsm"]))

    # 13. tcl-w13a-apply-lambda (2 pairs = 4 tasks)
    src_lambda = r"""
proc foldl {fn acc items} {
    foreach x $items {
        set acc [apply $fn $acc $x]
    }
    return $acc
}
proc run {nums mode} {
    set f_sum {{a b} { expr {$a + $b} }}
    set f_alt {{a b} { expr {$a * 2 - $b} }}
    set f_max {{a b} { expr {$b > $a ? $b : $a} }}
    set picked [lsearch -all -inline -not -exact $nums 0]
    if {$mode eq "sum"} {
        set r [foldl $f_sum 0 $picked]
    } elseif {$mode eq "alt"} {
        set r [foldl $f_alt 1 $picked]
    } else {
        set r [foldl $f_max -999 $picked]
    }
    return "n=[llength $picked];r=$r"
}
"""
    for idx, (a1, a2) in enumerate([
        ([[3, 0, 5, 2, 0, 4], "sum"], [[3, 0, 5, 2, 0, 4], "alt"]),
        ([[2, 9, 0, 4, 7], "max"], [[2, 9, 0, 4, 7], "alt"]),
    ], 1):
        pid = f"tcl-w13a-lam-p{idx}"
        tasks.append(_make_tcl_fn(f"tcl-w13a-lam-{idx}a", "tcl-w13a-apply-lambda", src_lambda, a1, pid, "a", ["apply", "lambda"]))
        tasks.append(_make_tcl_fn(f"tcl-w13a-lam-{idx}b", "tcl-w13a-apply-lambda", src_lambda, a2, pid, "b", ["apply", "lambda"]))

    # 14. tcl-w13a-graph-bfs (2 pairs = 4 tasks)
    src_bfs = r"""
proc shortest_hops {edges src dst} {
    set adj [dict create]
    foreach e $edges {
        lassign $e u v
        dict lappend adj $u $v
    }
    set dist [dict create $src 0]
    set q [list $src]
    set head 0
    while {$head < [llength $q]} {
        set u [lindex $q $head]
        incr head
        set du [dict get $dist $u]
        if {$u eq $dst} {
            return "hops=$du"
        }
        if {[dict exists $adj $u]} {
            foreach v [dict get $adj $u] {
                if {![dict exists $dist $v]} {
                    dict set dist $v [expr {$du + 1}]
                    lappend q $v
                }
            }
        }
    }
    return "unreachable"
}
proc run {edges src dst} {
    return [shortest_hops $edges $src $dst]
}
"""
    e_base = [["A", "B"], ["B", "C"], ["C", "D"], ["A", "E"], ["E", "D"]]
    e_cut = [["A", "B"], ["B", "C"], ["A", "E"]]
    for idx, (a1, a2) in enumerate([
        ([e_base, "A", "D"], [e_cut, "A", "D"]),
        ([e_base, "A", "D"], [[["A", "B"], ["B", "C"], ["C", "D"]], "A", "D"]),
    ], 1):
        pid = f"tcl-w13a-bfs-p{idx}"
        tasks.append(_make_tcl_fn(f"tcl-w13a-bfs-{idx}a", "tcl-w13a-graph-bfs", src_bfs, a1, pid, "a", ["graph", "bfs"]))
        tasks.append(_make_tcl_fn(f"tcl-w13a-bfs-{idx}b", "tcl-w13a-graph-bfs", src_bfs, a2, pid, "b", ["graph", "bfs"]))

    # 15. tcl-w13a-dp-memo (2 pairs = 4 tasks)
    src_dp = r"""
proc min_coins {coins target} {
    set inf 999999
    set dp [lrepeat [expr {$target + 1}] $inf]
    lset dp 0 0
    for {set a 1} {$a <= $target} {incr a} {
        set best $inf
        foreach c $coins {
            if {$c <= $a} {
                set cand [expr {[lindex $dp [expr {$a - $c}]] + 1}]
                if {$cand < $best} { set best $cand }
            }
        }
        lset dp $a $best
    }
    set ans [lindex $dp $target]
    return [expr {$ans >= $inf ? -1 : $ans}]
}
proc run {coins target} {
    return [min_coins $coins $target]
}
"""
    for idx, (a1, a2) in enumerate([
        ([[1, 3, 4], 6], [[1, 3, 4], 7]),
        ([[2, 5], 11], [[2, 5], 3]),
    ], 1):
        pid = f"tcl-w13a-dp-p{idx}"
        tasks.append(_make_tcl_fn(f"tcl-w13a-dp-{idx}a", "tcl-w13a-dp-memo", src_dp, a1, pid, "a", ["dp", "lset"]))
        tasks.append(_make_tcl_fn(f"tcl-w13a-dp-{idx}b", "tcl-w13a-dp-memo", src_dp, a2, pid, "b", ["dp", "lset"]))

    # 16. tcl-w13a-interval-merge (2 pairs = 4 tasks)
    src_iv = r"""
proc merge_intervals {ivs gap} {
    set sorted [lsort -integer -index 0 $ivs]
    set merged {}
    foreach iv $sorted {
        lassign $iv s e
        if {[llength $merged] == 0} {
            lappend merged [list $s $e]
        } else {
            lassign [lindex $merged end] ps pe
            if {$s <= $pe + $gap} {
                if {$e > $pe} { lset merged end [list $ps $e] }
            } else {
                lappend merged [list $s $e]
            }
        }
    }
    set total 0
    set strs {}
    foreach iv $merged {
        lassign $iv s e
        incr total [expr {$e - $s}]
        lappend strs "$s-$e"
    }
    return "[join $strs ,]|span=$total"
}
proc run {ivs gap} {
    return [merge_intervals $ivs $gap]
}
"""
    ivs1 = [[1, 4], [5, 7], [10, 12], [2, 3]]
    ivs2 = [[0, 2], [4, 6], [7, 9]]
    for idx, (a1, a2) in enumerate([
        ([ivs1, 0], [ivs1, 1]),
        ([ivs2, 1], [ivs2, 2]),
    ], 1):
        pid = f"tcl-w13a-iv-p{idx}"
        tasks.append(_make_tcl_fn(f"tcl-w13a-iv-{idx}a", "tcl-w13a-interval-merge", src_iv, a1, pid, "a", ["intervals", "lsort"]))
        tasks.append(_make_tcl_fn(f"tcl-w13a-iv-{idx}b", "tcl-w13a-interval-merge", src_iv, a2, pid, "b", ["intervals", "lsort"]))

    # 17. tcl-w13a-binary-bitops (2 pairs = 4 tasks)
    src_bits = r"""
proc checksum_frame {bytes mask xorSeed} {
    set acc $xorSeed
    set highBits 0
    foreach b $bytes {
        set masked [expr {$b & $mask}]
        set acc [expr {(($acc << 1) ^ $masked) & 0xFF}]
        if {$masked & 0x80} { incr highBits }
    }
    return [format "hex=%02X;hi=%d" $acc $highBits]
}
proc run {bytes mask xorSeed} {
    return [checksum_frame $bytes $mask $xorSeed]
}
"""
    for idx, (a1, a2) in enumerate([
        ([[15, 130, 42, 200], 255, 0], [[15, 130, 42, 200], 127, 0]),
        ([[10, 20, 30, 40], 255, 5], [[10, 20, 30, 40], 255, 19]),
    ], 1):
        pid = f"tcl-w13a-bits-p{idx}"
        tasks.append(_make_tcl_fn(f"tcl-w13a-bits-{idx}a", "tcl-w13a-binary-bitops", src_bits, a1, pid, "a", ["bitwise", "format"]))
        tasks.append(_make_tcl_fn(f"tcl-w13a-bits-{idx}b", "tcl-w13a-binary-bitops", src_bits, a2, pid, "b", ["bitwise", "format"]))

    # 18. tcl-w13a-tree-transform (2 pairs = 4 tasks)
    src_tree = r"""
proc sum_tree {node maxDepth depth} {
    if {$depth > $maxDepth} {
        return 0
    }
    lassign $node val children
    set s $val
    foreach ch $children {
        incr s [sum_tree $ch $maxDepth [expr {$depth + 1}]]
    }
    return $s
}
proc run {tree maxDepth} {
    return [sum_tree $tree $maxDepth 0]
}
"""
    tree1 = [5, [[3, [[2, []], [4, []]]], [7, [[1, [[9, []]]]]]]]
    for idx, (a1, a2) in enumerate([
        ([tree1, 1], [tree1, 2]),
        ([tree1, 2], [tree1, 3]),
    ], 1):
        pid = f"tcl-w13a-tree-p{idx}"
        tasks.append(_make_tcl_fn(f"tcl-w13a-tree-{idx}a", "tcl-w13a-tree-transform", src_tree, a1, pid, "a", ["tree", "recursion"]))
        tasks.append(_make_tcl_fn(f"tcl-w13a-tree-{idx}b", "tcl-w13a-tree-transform", src_tree, a2, pid, "b", ["tree", "recursion"]))

    # 19. tcl-w13a-cli-logfilter (2 pairs = 4 tasks)
    src_cli_log = r"""
set minLevel "WARN"
if {[llength $::argv] >= 2 && [lindex $::argv 0] eq "--level"} {
    set minLevel [lindex $::argv 1]
}
set rank [dict create INFO 1 WARN 2 ERROR 3]
set minR [dict get $rank $minLevel]
set kept 0
set errs 0
while {[gets stdin line] >= 0} {
    if {[regexp {^(INFO|WARN|ERROR):([a-z]+):(.*)$} $line -> lvl svc msg]} {
        if {[dict get $rank $lvl] >= $minR} {
            puts "$lvl/$svc=$msg"
            incr kept
            if {$lvl eq "ERROR"} { incr errs }
        }
    } else {
        puts stderr "malformed:$line"
        incr errs
    }
}
puts "KEPT=$kept"
exit [expr {$errs > 0 ? 1 : 0}]
"""
    log_in = "INFO:auth:ok\nWARN:db:slow\nERROR:pay:timeout\nINFO:db:done\n"
    log_bad = "INFO:auth:ok\nWARN:db:slow\nbroken_line\n"
    for idx, (av1, in1, av2, in2) in enumerate([
        (["--level", "WARN"], log_in, ["--level", "INFO"], log_in),
        (["--level", "WARN"], log_bad, ["--level", "ERROR"], log_bad),
    ], 1):
        pid = f"tcl-w13a-clilog-p{idx}"
        tasks.append(_make_tcl_cli(f"tcl-w13a-clilog-{idx}a", "tcl-w13a-cli-logfilter", src_cli_log, av1, in1, pid, "a", ["stdin", "regexp"]))
        tasks.append(_make_tcl_cli(f"tcl-w13a-clilog-{idx}b", "tcl-w13a-cli-logfilter", src_cli_log, av2, in2, pid, "b", ["stdin", "regexp"]))

    # 20. tcl-w13a-cli-csv-pivot (2 pairs = 4 tasks)
    src_cli_csv = r"""
set strict [expr {[lsearch -exact $::argv "--strict"] >= 0}]
set totals [dict create]
set bad 0
while {[gets stdin line] >= 0} {
    set parts [split $line ","]
    if {[llength $parts] != 2 || ![string is integer -strict [lindex $parts 1]]} {
        incr bad
        puts stderr "bad_row:$line"
        continue
    }
    lassign $parts k v
    dict incr totals $k $v
}
foreach k [lsort [dict keys $totals]] {
    puts "$k=[dict get $totals $k]"
}
if {$strict && $bad > 0} {
    exit 2
}
exit 0
"""
    csv_in = "a,10\nb,5\na,7\nfoo,bar\nb,8\n"
    csv_clean = "a,10\nb,5\na,7\nb,8\n"
    for idx, (av1, in1, av2, in2) in enumerate([
        ([], csv_in, ["--strict"], csv_in),
        (["--strict"], csv_clean, ["--strict"], csv_in),
    ], 1):
        pid = f"tcl-w13a-clicsv-p{idx}"
        tasks.append(_make_tcl_cli(f"tcl-w13a-clicsv-{idx}a", "tcl-w13a-cli-csv-pivot", src_cli_csv, av1, in1, pid, "a", ["stdin", "dict"]))
        tasks.append(_make_tcl_cli(f"tcl-w13a-clicsv-{idx}b", "tcl-w13a-cli-csv-pivot", src_cli_csv, av2, in2, pid, "b", ["stdin", "dict"]))

    # 21. tcl-w13a-cli-ini-diff (2 pairs = 4 tasks)
    src_cli_ini = r"""
set targetSec [expr {[llength $::argv] > 0 ? [lindex $::argv 0] : "default"}]
set sec "default"
set cfg [dict create]
while {[gets stdin line] >= 0} {
    set line [string trim $line]
    if {$line eq "" || [string index $line 0] eq "#"} continue
    if {[regexp {^\[([a-z0-9_]+)\]$} $line -> s]} {
        set sec $s
    } elseif {[regexp {^([a-z0-9_]+)\s*=\s*(.+)$} $line -> k v]} {
        if {$sec eq $targetSec} {
            dict set cfg $k $v
        }
    }
}
if {[dict size $cfg] == 0} {
    puts stderr "empty:$targetSec"
    exit 3
}
foreach k [lsort [dict keys $cfg]] {
    puts "$targetSec.$k=[dict get $cfg $k]"
}
"""
    ini_in = "# config\n[prod]\nhost=db1\nport=5432\n[dev]\nhost=localhost\nport=5433\n"
    for idx, (av1, av2) in enumerate([
        (["prod"], ["dev"]),
        (["dev"], ["staging"]),
    ], 1):
        pid = f"tcl-w13a-cliini-p{idx}"
        tasks.append(_make_tcl_cli(f"tcl-w13a-cliini-{idx}a", "tcl-w13a-cli-ini-diff", src_cli_ini, av1, ini_in, pid, "a", ["stdin", "ini"]))
        tasks.append(_make_tcl_cli(f"tcl-w13a-cliini-{idx}b", "tcl-w13a-cli-ini-diff", src_cli_ini, av2, ini_in, pid, "b", ["stdin", "ini"]))

    # 22. tcl-w13a-multifile-pricing (2 pairs = 4 tasks, parallel code.load)
    mf_price_files = {
        "main.tcl": r"""
source [file join [file dirname [info script]] lib rules.tcl]
source [file join [file dirname [info script]] lib tax.tcl]

proc run {items tier region} {
    set sub [rules::subtotal $items $tier]
    set t [tax::compute $sub $region]
    return "sub=$sub;tax=$t;total=[expr {$sub + $t}]"
}
""".strip() + "\n",
        "lib/rules.tcl": r"""
namespace eval rules {
    proc subtotal {items tier} {
        set s 0
        foreach it $items {
            lassign $it qty unit
            incr s [expr {$qty * $unit}]
        }
        if {$tier eq "pro" && $s >= 100} {
            set s [expr {$s - ($s / 10)}]
        }
        return $s
    }
}
""".strip() + "\n",
        "lib/tax.tcl": r"""
namespace eval tax {
    proc compute {amt region} {
        switch -- $region {
            eu { return [expr {($amt * 20) / 100}] }
            us { return [expr {($amt * 8) / 100}] }
            default { return 0 }
        }
    }
}
""".strip() + "\n",
    }
    for idx, (a1, a2) in enumerate([
        ([[[2, 40], [1, 50]], "pro", "eu"], [[[2, 40], [1, 50]], "std", "eu"]),
        ([[[3, 50]], "pro", "us"], [[[3, 50]], "pro", "none"]),
    ], 1):
        pid = f"tcl-w13a-mfprice-p{idx}"
        plan = [{"path": "lib/rules.tcl"}, {"path": "lib/tax.tcl"}]
        tasks.append(_make_tcl_fn(f"tcl-w13a-mfprice-{idx}a", "tcl-w13a-multifile-pricing", "", a1, pid, "a", ["multifile", "code-load"], files=mf_price_files, code_load_plan=plan, tier=5))
        tasks.append(_make_tcl_fn(f"tcl-w13a-mfprice-{idx}b", "tcl-w13a-multifile-pricing", "", a2, pid, "b", ["multifile", "code-load"], files=mf_price_files, code_load_plan=plan, tier=5))

    # 23. tcl-w13a-multifile-compiler (2 pairs = 4 tasks, parallel code.load)
    mf_vm_files = {
        "main.tcl": r"""
source [file join [file dirname [info script]] lib parser.tcl]
source [file join [file dirname [info script]] lib vm.tcl]

proc run {program initReg} {
    set ops [parser::decode $program]
    return [vm::exec $ops $initReg]
}
""".strip() + "\n",
        "lib/parser.tcl": r"""
namespace eval parser {
    proc decode {prog} {
        set out {}
        foreach line [split $prog ";"] {
            set t [string trim $line]
            if {$t ne ""} { lappend out [split $t " "] }
        }
        return $out
    }
}
""".strip() + "\n",
        "lib/vm.tcl": r"""
namespace eval vm {
    proc exec {ops reg} {
        set stk [list $reg]
        foreach ins $ops {
            set op [lindex $ins 0]
            if {$op eq "PUSH"} {
                lappend stk [lindex $ins 1]
            } elseif {$op eq "ADD"} {
                set b [lindex $stk end]; set stk [lrange $stk 0 end-1]
                set a [lindex $stk end]; set stk [lrange $stk 0 end-1]
                lappend stk [expr {$a + $b}]
            } elseif {$op eq "MUL"} {
                set b [lindex $stk end]; set stk [lrange $stk 0 end-1]
                set a [lindex $stk end]; set stk [lrange $stk 0 end-1]
                lappend stk [expr {$a * $b}]
            } elseif {$op eq "DUP"} {
                lappend stk [lindex $stk end]
            } else {
                error "unknown_op:$op"
            }
        }
        return [lindex $stk end]
    }
}
""".strip() + "\n",
    }
    for idx, (a1, a2) in enumerate([
        (["PUSH 4; ADD; DUP; MUL", 3], ["PUSH 4; ADD; DUP; MUL", 5]),
        (["DUP; MUL; PUSH 7; ADD", 4], ["DUP; MUL; PUSH 7; BAD", 4]),
    ], 1):
        pid = f"tcl-w13a-mfvm-p{idx}"
        plan = [{"path": "lib/parser.tcl"}, {"path": "lib/vm.tcl"}]
        tasks.append(_make_tcl_fn(f"tcl-w13a-mfvm-{idx}a", "tcl-w13a-multifile-compiler", "", a1, pid, "a", ["multifile", "code-load", "vm"], files=mf_vm_files, code_load_plan=plan, tier=5))
        tasks.append(_make_tcl_fn(f"tcl-w13a-mfvm-{idx}b", "tcl-w13a-multifile-compiler", "", a2, pid, "b", ["multifile", "code-load", "vm"], files=mf_vm_files, code_load_plan=plan, tier=5))

    # 24. tcl-w13a-multifile-router (2 pairs = 4 tasks, parallel code.load)
    mf_router_files = {
        "main.tcl": r"""
source [file join [file dirname [info script]] lib routes.tcl]
source [file join [file dirname [info script]] lib auth.tcl]

proc run {path role} {
    set route [routes::match $path]
    if {$route eq "404"} { return "404:not_found" }
    lassign $route handler needRole
    if {![auth::allow $role $needRole]} {
        return "403:$handler"
    }
    return "200:$handler"
}
""".strip() + "\n",
        "lib/routes.tcl": r"""
namespace eval routes {
    proc match {path} {
        if {[regexp {^/admin/} $path]} { return [list "admin_panel" "admin"] }
        if {[regexp {^/api/v1/} $path]} { return [list "api_v1" "member"] }
        if {$path eq "/health"} { return [list "health" "guest"] }
        return "404"
    }
}
""".strip() + "\n",
        "lib/auth.tcl": r"""
namespace eval auth {
    proc allow {role need} {
        set rank [dict create guest 0 member 1 admin 2]
        set r [expr {[dict exists $rank $role] ? [dict get $rank $role] : -1}]
        set n [dict get $rank $need]
        return [expr {$r >= $n}]
    }
}
""".strip() + "\n",
    }
    for idx, (a1, a2) in enumerate([
        (["/admin/users", "admin"], ["/admin/users", "member"]),
        (["/api/v1/items", "member"], ["/api/v1/items", "guest"]),
    ], 1):
        pid = f"tcl-w13a-mfroute-p{idx}"
        plan = [{"path": "lib/routes.tcl"}, {"path": "lib/auth.tcl"}]
        tasks.append(_make_tcl_fn(f"tcl-w13a-mfroute-{idx}a", "tcl-w13a-multifile-router", "", a1, pid, "a", ["multifile", "code-load", "router"], files=mf_router_files, code_load_plan=plan, tier=5))
        tasks.append(_make_tcl_fn(f"tcl-w13a-mfroute-{idx}b", "tcl-w13a-multifile-router", "", a2, pid, "b", ["multifile", "code-load", "router"], files=mf_router_files, code_load_plan=plan, tier=5))

    # 25. tcl-w13a-stateful-host-ops (3 pairs = 6 tasks, multifile + stateful batched host::* RPC)
    st_host_files = {
        "main.tcl": r"""
source [file join [file dirname [info script]] lib calc.tcl]

proc run {qty} {
    set tier [host::env_get "TIER"]
    set cfg [host::fs_read_text "policy.cfg"]
    set credit [host::kv_get "credit"]
    set resp [host::http_get "https://api.internal/quote"]
    set unit 10
    if {[regexp {unit=([0-9]+)} [dict get $resp body] -> u]} {
        set unit $u
    }
    set net [calc::net_price $qty $unit $tier $cfg $credit]
    host::fs_write_text "invoice.txt" "tier=$tier;net=$net\n"
    host::kv_set "last_net" $net
    return "tier=$tier;net=$net"
}
""".strip() + "\n",
        "lib/calc.tcl": r"""
namespace eval calc {
    proc net_price {qty unit tier cfg credit} {
        set disc 0
        if {$tier eq "gold" && [regexp {gold_disc=([0-9]+)} $cfg -> d]} {
            set disc $d
        }
        set gross [expr {$qty * $unit}]
        set after [expr {$gross - $disc - $credit}]
        return [expr {$after < 0 ? 0 : $after}]
    }
}
""".strip() + "\n",
    }
    for idx, (tier_a, tier_b, cred, body) in enumerate([
        ("gold", "std", "5", "unit=12"),
        ("gold", "std", "15", "unit=8"),
        ("gold", "std", "0", "unit=20"),
    ], 1):
        pid = f"tcl-w13a-sthost-p{idx}"
        fx = {"calls": [{"operation": "http.request", "arguments": [{"method": "GET", "url": "https://api.internal/quote"}], "status": "fulfilled", "result": {"status": 200, "body": body}}]}
        iw_a = {"env": {"TIER": tier_a}, "fs": {"policy.cfg": "gold_disc=15\n"}, "kv": {"credit": cred}}
        iw_b = {"env": {"TIER": tier_b}, "fs": {"policy.cfg": "gold_disc=15\n"}, "kv": {"credit": cred}}
        plan = [{"path": "lib/calc.tcl"}]
        tasks.append(_make_tcl_fn(f"tcl-w13a-sthost-{idx}a", "tcl-w13a-stateful-host-ops", "", [4], pid, "a", ["multifile", "code-load", "stateful-world", "host-io"], files=st_host_files, code_load_plan=plan, world_mode="stateful", initial_world=iw_a, fixture=fx, batch_reads=True, tier=5))
        tasks.append(_make_tcl_fn(f"tcl-w13a-sthost-{idx}b", "tcl-w13a-stateful-host-ops", "", [4], pid, "b", ["multifile", "code-load", "stateful-world", "host-io"], files=st_host_files, code_load_plan=plan, world_mode="stateful", initial_world=iw_b, fixture=fx, batch_reads=True, tier=5))

    # 26. tcl-w13a-stateful-workflow (3 pairs = 6 tasks, stateful host::* conditional branch)
    src_st_wf = r"""
proc run {jobId} {
    set hasLock [host::fs_exists "lock.txt"]
    set retries [host::kv_get "retries"]
    if {$hasLock} {
        set nxt [expr {$retries + 1}]
        host::kv_set "retries" $nxt
        return "deferred:$jobId:$nxt"
    }
    host::fs_write_text "lock.txt" "owner=$jobId"
    host::kv_set "last_job" $jobId
    return "acquired:$jobId:$retries"
}
"""
    for idx, (job, r_val) in enumerate([("j101", "2"), ("j202", "0"), ("j303", "5")], 1):
        pid = f"tcl-w13a-stwf-p{idx}"
        iw_locked = {"fs": {"lock.txt": "owner=other"}, "kv": {"retries": r_val}}
        iw_free = {"fs": {}, "kv": {"retries": r_val}}
        tasks.append(_make_tcl_fn(f"tcl-w13a-stwf-{idx}a", "tcl-w13a-stateful-workflow", src_st_wf, [job], pid, "a", ["stateful-world", "host-io"], world_mode="stateful", initial_world=iw_locked, batch_reads=True, tier=5))
        tasks.append(_make_tcl_fn(f"tcl-w13a-stwf-{idx}b", "tcl-w13a-stateful-workflow", src_st_wf, [job], pid, "b", ["stateful-world", "host-io"], world_mode="stateful", initial_world=iw_free, batch_reads=True, tier=5))

    return tasks


# ===========================================================================
# LANGUAGE #13: NATIVE AWK (mawk 1.3.4 portable, 124 tasks, 26 families, 62 pairs)
# ===========================================================================

def build_awk_task_specs() -> list[dict[str, Any]]:
    tasks: list[dict[str, Any]] = []

    # 1. awk-w13a-groupby-sum (3 pairs = 6 tasks)
    src_gb = r"""
function sort_arr(a, n,    i, j, tmp) {
    for (i = 2; i <= n; i++) {
        tmp = a[i]
        j = i - 1
        while (j >= 1 && a[j] > tmp) {
            a[j + 1] = a[j]
            j--
        }
        a[j + 1] = tmp
    }
}
$2 + 0 >= min_v {
    k = $1
    v = $2 + 0
    if (!(k in cnt)) {
        keys[++nk] = k
        mn[k] = v
        mx[k] = v
    }
    sum[k] += v
    cnt[k]++
    if (v < mn[k]) mn[k] = v
    if (v > mx[k]) mx[k] = v
}
END {
    sort_arr(keys, nk)
    for (i = 1; i <= nk; i++) {
        k = keys[i]
        printf "%s:sum=%d,cnt=%d,min=%d,max=%d\n", k, sum[k], cnt[k], mn[k], mx[k]
    }
}
"""
    gb_in = "eng,12\nsales,4\neng,25\nops,9\nsales,15\nops,3\neng,6\n"
    for idx, (m1, m2) in enumerate([(5, 10), (1, 12), (4, 15)], 1):
        pid = f"awk-w13a-gb-p{idx}"
        tasks.append(_make_awk(f"awk-w13a-gb-{idx}a", "awk-w13a-groupby-sum", src_gb, ["-F,", "-v", f"min_v={m1}"], gb_in, pid, "a", ["groupby", "arrays"]))
        tasks.append(_make_awk(f"awk-w13a-gb-{idx}b", "awk-w13a-groupby-sum", src_gb, ["-F,", "-v", f"min_v={m2}"], gb_in, pid, "b", ["groupby", "arrays"]))

    # 2. awk-w13a-histogram-buckets (2 pairs = 4 tasks)
    src_hist = r"""
BEGIN { max_b = -1 }
{
    v = $1 + 0
    b = int(v / width)
    cnt[b]++
    if (b > max_b) max_b = b
}
END {
    for (b = 0; b <= max_b; b++) {
        if (cnt[b] > 0) {
            printf "%d-%d:%d\n", b * width, (b + 1) * width - 1, cnt[b]
        }
    }
}
"""
    h_in = "3\n7\n12\n18\n21\n25\n29\n4\n"
    for idx, (w1, w2) in enumerate([(10, 5), (8, 15)], 1):
        pid = f"awk-w13a-hist-p{idx}"
        tasks.append(_make_awk(f"awk-w13a-hist-{idx}a", "awk-w13a-histogram-buckets", src_hist, ["-v", f"width={w1}"], h_in, pid, "a", ["histogram"]))
        tasks.append(_make_awk(f"awk-w13a-hist-{idx}b", "awk-w13a-histogram-buckets", src_hist, ["-v", f"width={w2}"], h_in, pid, "b", ["histogram"]))

    # 3. awk-w13a-topk-rank (3 pairs = 6 tasks)
    src_topk = r"""
{
    if (!($1 in tot)) keys[++nk] = $1
    tot[$1] += $2 + 0
}
END {
    for (i = 2; i <= nk; i++) {
        tk = keys[i]
        tv = tot[tk]
        j = i - 1
        while (j >= 1 && (tot[keys[j]] < tv || (tot[keys[j]] == tv && keys[j] > tk))) {
            keys[j + 1] = keys[j]
            j--
        }
        keys[j + 1] = tk
    }
    lim = (top_k < nk) ? top_k : nk
    for (i = 1; i <= lim; i++) {
        if (tot[keys[i]] >= min_tot) {
            printf "#%d %s=%d\n", i, keys[i], tot[keys[i]]
        }
    }
}
"""
    tk_in = "a 10\nb 25\nc 15\na 20\nd 25\nc 5\n"
    for idx, (av1, av2) in enumerate([
        (["-v", "top_k=2", "-v", "min_tot=0"], ["-v", "top_k=4", "-v", "min_tot=0"]),
        (["-v", "top_k=4", "-v", "min_tot=22"], ["-v", "top_k=4", "-v", "min_tot=26"]),
        (["-v", "top_k=3", "-v", "min_tot=15"], ["-v", "top_k=1", "-v", "min_tot=15"]),
    ], 1):
        pid = f"awk-w13a-topk-p{idx}"
        tasks.append(_make_awk(f"awk-w13a-topk-{idx}a", "awk-w13a-topk-rank", src_topk, av1, tk_in, pid, "a", ["topk", "sort"]))
        tasks.append(_make_awk(f"awk-w13a-topk-{idx}b", "awk-w13a-topk-rank", src_topk, av2, tk_in, pid, "b", ["topk", "sort"]))

    # 4. awk-w13a-running-window (2 pairs = 4 tasks)
    src_win = r"""
{
    v = $1 + 0
    buf[NR] = v
    run += v
    if (NR > win) run -= buf[NR - win]
    if (NR >= win) {
        avg = int(run / win)
        if (v > peak) peak = v
        dd = peak - v
        if (dd > max_dd) max_dd = dd
        printf "r%d:sum=%d,avg=%d\n", NR, run, avg
    }
}
END {
    printf "max_dd=%d\n", max_dd
}
"""
    w_in = "10\n20\n15\n30\n12\n24\n"
    for idx, (k1, k2) in enumerate([(2, 3), (3, 4)], 1):
        pid = f"awk-w13a-win-p{idx}"
        tasks.append(_make_awk(f"awk-w13a-win-{idx}a", "awk-w13a-running-window", src_win, ["-v", f"win={k1}"], w_in, pid, "a", ["window", "timeseries"]))
        tasks.append(_make_awk(f"awk-w13a-win-{idx}b", "awk-w13a-running-window", src_win, ["-v", f"win={k2}"], w_in, pid, "b", ["window", "timeseries"]))

    # 5. awk-w13a-range-pattern (3 pairs = 6 tasks)
    src_rng = r"""
/^BEGIN_BLK/,/^END_BLK/ {
    if ($0 ~ /^BEGIN_BLK/) {
        blk++
        if (include_markers) print "M:" $0
        next
    }
    if ($0 ~ /^END_BLK/) {
        if (include_markers) print "M:" $0
        next
    }
    if (blk == target_blk || target_blk == 0) {
        kept++
        print blk ":" $0
    }
}
END {
    print "KEPT=" kept
}
"""
    rng_in = "noise0\nBEGIN_BLK\nalpha\nbeta\nEND_BLK\nnoise1\nBEGIN_BLK\ngamma\nEND_BLK\nnoise2\n"
    for idx, (av1, av2) in enumerate([
        (["-v", "target_blk=0", "-v", "include_markers=0"], ["-v", "target_blk=0", "-v", "include_markers=1"]),
        (["-v", "target_blk=1", "-v", "include_markers=0"], ["-v", "target_blk=2", "-v", "include_markers=0"]),
        (["-v", "target_blk=2", "-v", "include_markers=1"], ["-v", "target_blk=3", "-v", "include_markers=0"]),
    ], 1):
        pid = f"awk-w13a-rng-p{idx}"
        tasks.append(_make_awk(f"awk-w13a-rng-{idx}a", "awk-w13a-range-pattern", src_rng, av1, rng_in, pid, "a", ["range-pattern"]))
        tasks.append(_make_awk(f"awk-w13a-rng-{idx}b", "awk-w13a-range-pattern", src_rng, av2, rng_in, pid, "b", ["range-pattern"]))

    # 6. awk-w13a-ini-parser (2 pairs = 4 tasks)
    src_ini = r"""
BEGIN { sec = "global" }
/^[ \t]*#/ || /^[ \t]*$/ { next }
/^\[.*\]$/ {
    sec = substr($0, 2, length($0) - 2)
    next
}
index($0, "=") > 0 {
    p = index($0, "=")
    k = substr($0, 1, p - 1)
    v = substr($0, p + 1)
    if (sec == want) {
        if (!(k in seen)) {
            seen[k] = 1
            order[++n] = k
        }
        vals[k] = v
    }
}
END {
    if (n == 0) {
        print "missing:" want > "/dev/stderr"
        exit 2
    }
    for (i = 1; i <= n; i++) {
        print want "." order[i] "=" vals[order[i]]
    }
}
"""
    ini_in = "# hdr\n[db]\nhost=pg1\nport=5432\nhost=pg2\n[cache]\nhost=redis\nttl=60\n"
    for idx, (w1, w2) in enumerate([("db", "cache"), ("cache", "queue")], 1):
        pid = f"awk-w13a-ini-p{idx}"
        tasks.append(_make_awk(f"awk-w13a-ini-{idx}a", "awk-w13a-ini-parser", src_ini, ["-v", f"want={w1}"], ini_in, pid, "a", ["ini", "parser"]))
        tasks.append(_make_awk(f"awk-w13a-ini-{idx}b", "awk-w13a-ini-parser", src_ini, ["-v", f"want={w2}"], ini_in, pid, "b", ["ini", "parser"]))

    # 7. awk-w13a-log-analyzer (3 pairs = 6 tasks)
    src_log = r"""
NF != 3 {
    bad++
    printf "bad_line:%d\n", NR > "/dev/stderr"
    next
}
{
    code = $2 + 0
    ms = $3 + 0
    cls = int(code / 100) "xx"
    cc[cls]++
    if (ms > sla) {
        slow++
        printf "slow:%s:%dms\n", $1, ms
    }
}
END {
    printf "2xx=%d 4xx=%d 5xx=%d slow=%d bad=%d\n", cc["2xx"] + 0, cc["4xx"] + 0, cc["5xx"] + 0, slow + 0, bad + 0
    exit ((cc["5xx"] + 0 > 0 || bad > 0) ? 1 : 0)
}
"""
    log1 = "/home 200 45\n/api 200 180\n/pay 503 310\n/img 404 20\n"
    log2 = "/home 200 45\n/api 200 180\n/img 404 20\n"
    for idx, (av1, in1, av2, in2) in enumerate([
        (["-v", "sla=100"], log1, ["-v", "sla=250"], log1),
        (["-v", "sla=100"], log1, ["-v", "sla=100"], log2),
        (["-v", "sla=50"], log2, ["-v", "sla=50"], log2 + "corrupt\n"),
    ], 1):
        pid = f"awk-w13a-log-p{idx}"
        tasks.append(_make_awk(f"awk-w13a-log-{idx}a", "awk-w13a-log-analyzer", src_log, av1, in1, pid, "a", ["logs", "stderr"]))
        tasks.append(_make_awk(f"awk-w13a-log-{idx}b", "awk-w13a-log-analyzer", src_log, av2, in2, pid, "b", ["logs", "stderr"]))

    # 8. awk-w13a-csv-ledger (3 pairs = 6 tasks)
    src_led = r"""
BEGIN { FS = "," }
NR == 1 && $1 == "acct" { next }
{
    acct = $1
    kind = $2
    amt = $3 + 0
    if (!(acct in bal)) {
        bal[acct] = 0
        accts[++na] = acct
    }
    if (kind == "CR") {
        bal[acct] += amt
    } else if (kind == "DR") {
        if (!allow_od && bal[acct] - amt < 0) {
            od++
            printf "overdraft:%s:%d\n", acct, amt > "/dev/stderr"
        } else {
            bal[acct] -= amt
        }
    }
}
END {
    for (i = 2; i <= na; i++) {
        t = accts[i]; j = i - 1
        while (j >= 1 && accts[j] > t) { accts[j + 1] = accts[j]; j-- }
        accts[j + 1] = t
    }
    for (i = 1; i <= na; i++) {
        printf "%s=%d\n", accts[i], bal[accts[i]]
    }
    exit (od > 0 ? 2 : 0)
}
"""
    led_in = "acct,kind,amt\nalice,CR,100\nalice,DR,120\nbob,CR,50\nbob,DR,30\n"
    led_ok = "acct,kind,amt\nalice,CR,100\nalice,DR,40\nbob,CR,50\nbob,DR,30\n"
    for idx, (av1, in1, av2, in2) in enumerate([
        (["-v", "allow_od=0"], led_in, ["-v", "allow_od=1"], led_in),
        (["-v", "allow_od=0"], led_ok, ["-v", "allow_od=0"], led_in),
        (["-v", "allow_od=1"], led_ok, ["-v", "allow_od=1"], led_in),
    ], 1):
        pid = f"awk-w13a-led-p{idx}"
        tasks.append(_make_awk(f"awk-w13a-led-{idx}a", "awk-w13a-csv-ledger", src_led, av1, in1, pid, "a", ["csv", "ledger"]))
        tasks.append(_make_awk(f"awk-w13a-led-{idx}b", "awk-w13a-csv-ledger", src_led, av2, in2, pid, "b", ["csv", "ledger"]))

    # 9. awk-w13a-multiline-rs (3 pairs = 6 tasks)
    src_rs = r"""
BEGIN {
    RS = ""
    FS = "\n"
    OFS = "|"
}
{
    name = ""; role = ""; score = 0
    for (i = 1; i <= NF; i++) {
        if (match($i, /^name:/)) name = substr($i, 6)
        else if (match($i, /^role:/)) role = substr($i, 6)
        else if (match($i, /^score:/)) score = substr($i, 7) + 0
    }
    if (score >= min_s && (want_role == "" || role == want_role)) {
        print name, role, score
        kept++
    }
}
END {
    print "COUNT=" kept + 0
}
"""
    rs_in = "name:ada\nrole:eng\nscore:92\n\nname:bob\nrole:ops\nscore:74\n\nname:cy\nrole:eng\nscore:68\n"
    for idx, (av1, av2) in enumerate([
        (["-v", "min_s=70", "-v", "want_role="], ["-v", "min_s=80", "-v", "want_role="]),
        (["-v", "min_s=60", "-v", "want_role=eng"], ["-v", "min_s=60", "-v", "want_role=ops"]),
        (["-v", "min_s=70", "-v", "want_role=eng"], ["-v", "min_s=95", "-v", "want_role=eng"]),
    ], 1):
        pid = f"awk-w13a-rs-p{idx}"
        tasks.append(_make_awk(f"awk-w13a-rs-{idx}a", "awk-w13a-multiline-rs", src_rs, av1, rs_in, pid, "a", ["multiline-rs", "ofs"]))
        tasks.append(_make_awk(f"awk-w13a-rs-{idx}b", "awk-w13a-multiline-rs", src_rs, av2, rs_in, pid, "b", ["multiline-rs", "ofs"]))

    # 10. awk-w13a-custom-fs-regex (2 pairs = 4 tasks)
    src_fs = r"""
BEGIN { OFS = ":" }
{
    s = 0
    for (i = 2; i <= NF; i++) {
        s += $i + 0
    }
    print $1, NF - 1, s
}
"""
    fs_in = "r1, 10; 20:30\nr2; 5, 15:25\n"
    for idx, (f1, f2) in enumerate([("[,;: ]+", "[,; ]+"), ("[,;: ]+", ":")], 1):
        pid = f"awk-w13a-fs-p{idx}"
        tasks.append(_make_awk(f"awk-w13a-fs-{idx}a", "awk-w13a-custom-fs-regex", src_fs, ["-F", f1], fs_in, pid, "a", ["custom-fs"]))
        tasks.append(_make_awk(f"awk-w13a-fs-{idx}b", "awk-w13a-custom-fs-regex", src_fs, ["-F", f2], fs_in, pid, "b", ["custom-fs"]))

    # 11. awk-w13a-tagged-join (2 pairs = 4 tasks)
    src_tjoin = r"""
BEGIN { FS = "|" }
$1 == "U" {
    uname[$2] = $3
    next
}
$1 == "O" {
    uid = $2
    amt = $3 + 0
    if (uid in uname) {
        printf "%s:%d\n", uname[uid], amt
    } else if (left_join) {
        printf "UNKNOWN(%s):%d\n", uid, amt
    }
}
"""
    tj_in = "U|1|alice\nU|2|bob\nO|1|40\nO|3|25\nO|2|15\n"
    for idx, (l1, l2) in enumerate([(0, 1), (0, 1)], 1):
        tin = tj_in if idx == 1 else "U|1|ada\nO|1|10\nO|9|99\nO|9|1\n"
        pid = f"awk-w13a-tjoin-p{idx}"
        tasks.append(_make_awk(f"awk-w13a-tjoin-{idx}a", "awk-w13a-tagged-join", src_tjoin, ["-v", f"left_join={l1}"], tin, pid, "a", ["join"]))
        tasks.append(_make_awk(f"awk-w13a-tjoin-{idx}b", "awk-w13a-tagged-join", src_tjoin, ["-v", f"left_join={l2}"], tin, pid, "b", ["join"]))

    # 12. awk-w13a-twofile-join (3 pairs = 6 tasks, NR==FNR across sandbox files)
    src_2f = r"""
BEGIN { FS = "," }
NR == FNR {
    price[$1] = $2 + 0
    next
}
{
    sku = $1
    qty = $2 + 0
    if (sku in price) {
        subtot = price[sku] * qty
        grand += subtot
        printf "%s:%d*%d=%d\n", sku, qty, price[sku], subtot
    } else if (strict) {
        printf "missing_sku:%s\n", sku > "/dev/stderr"
        miss++
    }
}
END {
    printf "GRAND=%d\n", grand + 0
    exit (miss > 0 ? 1 : 0)
}
"""
    fs_2f = {
        "catalog.csv": "pen,3\nbook,12\nlamp,25\n",
        "cart.csv": "pen,4\nbook,2\nghost,1\n",
    }
    fs_2f_clean = {
        "catalog.csv": "pen,3\nbook,12\nlamp,25\n",
        "cart.csv": "pen,4\nlamp,2\n",
    }
    for idx, (av1, w1, av2, w2) in enumerate([
        (["-v", "strict=0", "catalog.csv", "cart.csv"], fs_2f, ["-v", "strict=1", "catalog.csv", "cart.csv"], fs_2f),
        (["-v", "strict=1", "catalog.csv", "cart.csv"], fs_2f_clean, ["-v", "strict=1", "catalog.csv", "cart.csv"], fs_2f),
        (["-v", "strict=0", "catalog.csv", "cart.csv"], fs_2f_clean, ["-v", "strict=0", "catalog.csv", "cart.csv"], fs_2f),
    ], 1):
        pid = f"awk-w13a-2f-p{idx}"
        tasks.append(_make_awk(f"awk-w13a-2f-{idx}a", "awk-w13a-twofile-join", src_2f, av1, "", pid, "a", ["twofile-join", "nr-fnr"], initial_world={"fs": w1}, tier=5))
        tasks.append(_make_awk(f"awk-w13a-2f-{idx}b", "awk-w13a-twofile-join", src_2f, av2, "", pid, "b", ["twofile-join", "nr-fnr"], initial_world={"fs": w2}, tier=5))

    # 13. awk-w13a-rpn-calc (3 pairs = 6 tasks)
    src_rpn = r"""
function eval_rpn(line,    toks, n, i, sp, stk, t, a, b) {
    n = split(line, toks, /[ \t]+/)
    sp = 0
    for (i = 1; i <= n; i++) {
        t = toks[i]
        if (t == "") continue
        if (t ~ /^-?[0-9]+$/) {
            stk[++sp] = t + 0
        } else if (t == "dup") {
            if (sp < 1) return "ERR:underflow"
            stk[sp + 1] = stk[sp]; sp++
        } else if (t == "swap") {
            if (sp < 2) return "ERR:underflow"
            a = stk[sp]; stk[sp] = stk[sp - 1]; stk[sp - 1] = a
        } else if (t == "+" || t == "-" || t == "*" || t == "/") {
            if (sp < 2) return "ERR:underflow"
            b = stk[sp--]; a = stk[sp--]
            if (t == "+") stk[++sp] = a + b
            else if (t == "-") stk[++sp] = a - b
            else if (t == "*") stk[++sp] = a * b
            else if (b == 0) return "ERR:div0"
            else stk[++sp] = int(a / b)
        } else {
            return "ERR:op:" t
        }
    }
    if (sp != 1) return "ERR:stack:" sp
    return stk[1]
}
{
    print NR ":" eval_rpn($0)
}
"""
    for idx, (in1, in2) in enumerate([
        ("3 4 + 2 *\n10 3 - 5 +\n", "3 4 + 2 *\n10 3 swap - 5 +\n"),
        ("20 4 /\n5 0 /\n", "20 4 /\n5 2 /\n"),
        ("7 dup +\n1 2 +\n", "7 +\n1 2 3 +\n"),
    ], 1):
        pid = f"awk-w13a-rpn-p{idx}"
        tasks.append(_make_awk(f"awk-w13a-rpn-{idx}a", "awk-w13a-rpn-calc", src_rpn, [], in1, pid, "a", ["functions", "stack"]))
        tasks.append(_make_awk(f"awk-w13a-rpn-{idx}b", "awk-w13a-rpn-calc", src_rpn, [], in2, pid, "b", ["functions", "stack"]))

    # 14. awk-w13a-recursive-math (2 pairs = 4 tasks)
    src_rec = r"""
function gcd(a, b) {
    if (b == 0) return a
    return gcd(b, a % b)
}
function powmod(base, pw, mod,    h) {
    if (pw == 0) return 1 % mod
    h = powmod(base, int(pw / 2), mod)
    h = (h * h) % mod
    if (pw % 2 == 1) h = (h * (base % mod)) % mod
    return h
}
{
    g = gcd($1 + 0, $2 + 0)
    p = powmod($1 + 0, $3 + 0, m)
    printf "gcd=%d pow=%d\n", g, p
}
"""
    rec_in = "48 18 5\n35 14 4\n"
    for idx, (m1, m2) in enumerate([(97, 100), (13, 17)], 1):
        pid = f"awk-w13a-rec-p{idx}"
        tasks.append(_make_awk(f"awk-w13a-rec-{idx}a", "awk-w13a-recursive-math", src_rec, ["-v", f"m={m1}"], rec_in, pid, "a", ["recursion", "math"]))
        tasks.append(_make_awk(f"awk-w13a-rec-{idx}b", "awk-w13a-recursive-math", src_rec, ["-v", f"m={m2}"], rec_in, pid, "b", ["recursion", "math"]))

    # 15. awk-w13a-expr-eval (2 pairs = 4 tasks)
    src_expr = r"""
function skip_ws() {
    while (pos <= len && substr(src, pos, 1) == " ") pos++
}
function parse_expr(    v, op, rhs) {
    v = parse_term()
    while (1) {
        skip_ws()
        op = substr(src, pos, 1)
        if (op == "+" || op == "-") {
            pos++
            rhs = parse_term()
            v = (op == "+") ? v + rhs : v - rhs
        } else {
            break
        }
    }
    return v
}
function parse_term(    v, op, rhs) {
    v = parse_factor()
    while (1) {
        skip_ws()
        op = substr(src, pos, 1)
        if (op == "*" || op == "/") {
            pos++
            rhs = parse_factor()
            v = (op == "*") ? v * rhs : int(v / rhs)
        } else {
            break
        }
    }
    return v
}
function parse_factor(    ch, v, start) {
    skip_ws()
    ch = substr(src, pos, 1)
    if (ch == "(") {
        pos++
        v = parse_expr()
        skip_ws()
        if (substr(src, pos, 1) == ")") pos++
        return v
    }
    start = pos
    while (pos <= len && substr(src, pos, 1) ~ /[0-9]/) pos++
    return substr(src, start, pos - start) + 0
}
{
    src = $0; len = length(src); pos = 1
    print parse_expr()
}
"""
    for idx, (in1, in2) in enumerate([
        ("2 + 3 * 4\n(2 + 3) * 4\n", "2 + 3 * 5\n(2 + 3) * 5\n"),
        ("40 / (2 + 6) + 7\n", "40 / 2 + 6 + 7\n"),
    ], 1):
        pid = f"awk-w13a-expr-p{idx}"
        tasks.append(_make_awk(f"awk-w13a-expr-{idx}a", "awk-w13a-expr-eval", src_expr, [], in1, pid, "a", ["recursion", "parser"]))
        tasks.append(_make_awk(f"awk-w13a-expr-{idx}b", "awk-w13a-expr-eval", src_expr, [], in2, pid, "b", ["recursion", "parser"]))

    # 16. awk-w13a-graph-reach (2 pairs = 4 tasks)
    src_graph = r"""
{
    u = $1; v = $2
    deg[u]++
    adj[u, deg[u]] = v
}
END {
    qh = 1; qt = 1
    q[1] = src
    dist[src] = 0
    while (qh <= qt) {
        cur = q[qh++]
        if (cur == dst) {
            print "hops=" dist[cur]
            exit 0
        }
        for (i = 1; i <= deg[cur]; i++) {
            nxt = adj[cur, i]
            if (!(nxt in dist)) {
                dist[nxt] = dist[cur] + 1
                q[++qt] = nxt
            }
        }
    }
    print "unreachable"
    exit 1
}
"""
    g_in = "A B\nB C\nC D\nA E\nE F\nF D\n"
    for idx, (av1, av2) in enumerate([
        (["-v", "src=A", "-v", "dst=D"], ["-v", "src=B", "-v", "dst=E"]),
        (["-v", "src=A", "-v", "dst=F"], ["-v", "src=C", "-v", "dst=A"]),
    ], 1):
        pid = f"awk-w13a-graph-p{idx}"
        tasks.append(_make_awk(f"awk-w13a-graph-{idx}a", "awk-w13a-graph-reach", src_graph, av1, g_in, pid, "a", ["graph", "subsep"]))
        tasks.append(_make_awk(f"awk-w13a-graph-{idx}b", "awk-w13a-graph-reach", src_graph, av2, g_in, pid, "b", ["graph", "subsep"]))

    # 17. awk-w13a-regex-extract (3 pairs = 6 tasks)
    src_rx = r"""
{
    s = $0
    out = ""
    cnt = 0
    while (match(s, /#[a-zA-Z0-9_]+/)) {
        tag = substr(s, RSTART + 1, RLENGTH - 1)
        if (lower_tags) tag = tolower(tag)
        if (cnt > 0) out = out ","
        out = out tag
        cnt++
        s = substr(s, RSTART + RLENGTH)
    }
    gsub(/[ \t]+/, " ", $0)
    printf "L%d(%d):%s\n", NR, cnt, out
}
"""
    rx_in = "Deploy #Prod_1 and #Alpha\nNo tags here\nFix #BUG_42 #HotFix\n"
    for idx, (av1, in1, av2, in2) in enumerate([
        (["-v", "lower_tags=0"], rx_in, ["-v", "lower_tags=1"], rx_in),
        (["-v", "lower_tags=1"], "Ping #Ops #DB\n", ["-v", "lower_tags=0"], "Ping #Ops #DB\n"),
        (["-v", "lower_tags=0"], "Check #A1 #B2\n", ["-v", "lower_tags=0"], "Check #A1 only\n"),
    ], 1):
        pid = f"awk-w13a-rx-p{idx}"
        tasks.append(_make_awk(f"awk-w13a-rx-{idx}a", "awk-w13a-regex-extract", src_rx, av1, in1, pid, "a", ["match", "rstart-rlength"]))
        tasks.append(_make_awk(f"awk-w13a-rx-{idx}b", "awk-w13a-regex-extract", src_rx, av2, in2, pid, "b", ["match", "rstart-rlength"]))

    # 18. awk-w13a-block-fsm (2 pairs = 4 tasks)
    src_fsm = r"""
BEGIN { st = "IDLE"; errs = 0 }
{
    ev = $1
    if (st == "IDLE" && ev == "LOGIN") st = "AUTH"
    else if (st == "AUTH" && ev == "MFA") st = "ACTIVE"
    else if (st == "AUTH" && ev == "SKIP" && !require_mfa) st = "ACTIVE"
    else if (st == "ACTIVE" && ev == "LOGOUT") st = "CLOSED"
    else {
        errs++
        printf "reject:%s+%s\n", st, ev > "/dev/stderr"
    }
    printf "%d:%s\n", NR, st
}
END {
    exit (errs > 0 ? 1 : 0)
}
"""
    fsm_in = "LOGIN\nSKIP\nLOGOUT\n"
    fsm_in2 = "LOGIN\nMFA\nLOGOUT\n"
    for idx, (av1, in1, av2, in2) in enumerate([
        (["-v", "require_mfa=1"], fsm_in, ["-v", "require_mfa=0"], fsm_in),
        (["-v", "require_mfa=1"], fsm_in2, ["-v", "require_mfa=1"], fsm_in),
    ], 1):
        pid = f"awk-w13a-fsm-p{idx}"
        tasks.append(_make_awk(f"awk-w13a-fsm-{idx}a", "awk-w13a-block-fsm", src_fsm, av1, in1, pid, "a", ["fsm", "state"]))
        tasks.append(_make_awk(f"awk-w13a-fsm-{idx}b", "awk-w13a-block-fsm", src_fsm, av2, in2, pid, "b", ["fsm", "state"]))

    # 19. awk-w13a-matrix-ops (2 pairs = 4 tasks)
    src_mat = r"""
{
    rows = NR
    if (NF > cols) cols = NF
    for (c = 1; c <= NF; c++) {
        m[NR, c] = $c + 0
    }
}
END {
    if (transpose) {
        for (c = 1; c <= cols; c++) {
            line = ""
            for (r = 1; r <= rows; r++) {
                line = (r > 1 ? line " " : "") m[r, c]
            }
            print line
        }
    } else {
        for (r = 1; r <= rows; r++) {
            rs = 0
            for (c = 1; c <= cols; c++) rs += m[r, c]
            printf "row%d=%d\n", r, rs
        }
    }
}
"""
    mat_in = "1 2 3\n4 5 6\n"
    mat_in2 = "2 4\n6 8\n10 12\n"
    for idx, (in_m) in enumerate([mat_in, mat_in2], 1):
        pid = f"awk-w13a-mat-p{idx}"
        tasks.append(_make_awk(f"awk-w13a-mat-{idx}a", "awk-w13a-matrix-ops", src_mat, ["-v", "transpose=1"], in_m, pid, "a", ["matrix", "subsep"]))
        tasks.append(_make_awk(f"awk-w13a-mat-{idx}b", "awk-w13a-matrix-ops", src_mat, ["-v", "transpose=0"], in_m, pid, "b", ["matrix", "subsep"]))

    # 20. awk-w13a-dedup-diff (2 pairs = 4 tasks)
    src_dedup = r"""
BEGIN { FS = "=" }
{
    k = $1; v = $2
    if (!(k in seen)) {
        seen[k] = 1
        order[++n] = k
        val[k] = v
    } else if (keep == "last") {
        val[k] = v
    }
}
END {
    for (i = 1; i <= n; i++) {
        k = order[i]
        print k "=" val[k]
    }
}
"""
    dd_in = "a=1\nb=2\na=9\nc=3\nb=7\n"
    dd_in2 = "x=10\ny=20\nx=30\n"
    for idx, (din) in enumerate([dd_in, dd_in2], 1):
        pid = f"awk-w13a-dedup-p{idx}"
        tasks.append(_make_awk(f"awk-w13a-dedup-{idx}a", "awk-w13a-dedup-diff", src_dedup, ["-v", "keep=first"], din, pid, "a", ["dedup"]))
        tasks.append(_make_awk(f"awk-w13a-dedup-{idx}b", "awk-w13a-dedup-diff", src_dedup, ["-v", "keep=last"], din, pid, "b", ["dedup"]))

    # 21. awk-w13a-tsv-pivot (2 pairs = 4 tasks)
    src_piv = r"""
BEGIN { FS = "\t" }
{
    r = $1; c = $2; v = $3 + 0
    if (!(r in rseen)) { rseen[r] = 1; rkeys[++nr] = r }
    if (!(c in cseen)) { cseen[c] = 1; ckeys[++nc] = c }
    cell[r, c] += v
    rtot[r] += v
    grand += v
}
END {
    for (i = 2; i <= nr; i++) { t = rkeys[i]; j = i - 1; while (j >= 1 && rkeys[j] > t) { rkeys[j + 1] = rkeys[j]; j-- }; rkeys[j + 1] = t }
    for (i = 2; i <= nc; i++) { t = ckeys[i]; j = i - 1; while (j >= 1 && ckeys[j] > t) { ckeys[j + 1] = ckeys[j]; j-- }; ckeys[j + 1] = t }
    hdr = "row"
    for (j = 1; j <= nc; j++) hdr = hdr "\t" ckeys[j]
    if (show_tot) hdr = hdr "\tTOT"
    print hdr
    for (i = 1; i <= nr; i++) {
        r = rkeys[i]
        line = r
        for (j = 1; j <= nc; j++) line = line "\t" (cell[r, ckeys[j]] + 0)
        if (show_tot) line = line "\t" rtot[r]
        print line
    }
    if (show_tot) print "GRAND\t" grand
}
"""
    piv_in = "east\tq1\t10\nwest\tq1\t20\neast\tq2\t15\neast\tq1\t5\n"
    piv_in2 = "n\ta\t4\ns\tb\t9\nn\tb\t6\n"
    for idx, (pin) in enumerate([piv_in, piv_in2], 1):
        pid = f"awk-w13a-piv-p{idx}"
        tasks.append(_make_awk(f"awk-w13a-piv-{idx}a", "awk-w13a-tsv-pivot", src_piv, ["-v", "show_tot=1"], pin, pid, "a", ["pivot", "tsv"]))
        tasks.append(_make_awk(f"awk-w13a-piv-{idx}b", "awk-w13a-tsv-pivot", src_piv, ["-v", "show_tot=0"], pin, pid, "b", ["pivot", "tsv"]))

    # 22. awk-w13a-schema-validate (2 pairs = 4 tasks)
    src_val = r"""
BEGIN { FS = "," }
{
    ok = 1
    if (NF != 3) ok = 0
    else if ($1 !~ /^[A-Z]{2}[0-9]{2}$/) ok = 0
    else if ($2 !~ /^[0-9]+$/ || $2 + 0 > max_age) ok = 0
    else if ($3 != "active" && $3 != "paused") ok = 0
    if (ok) {
        valid++
        print "OK:" $1
    } else {
        invalid++
        printf "ERR:L%d:%s\n", NR, $0 > "/dev/stderr"
    }
}
END {
    printf "valid=%d invalid=%d\n", valid + 0, invalid + 0
    exit ((strict && invalid > 0) ? 2 : 0)
}
"""
    val_in = "AB12,25,active\nCD34,70,paused\nbad,10,active\n"
    for idx, (av1, av2) in enumerate([
        (["-v", "max_age=65", "-v", "strict=1"], ["-v", "max_age=80", "-v", "strict=1"]),
        (["-v", "max_age=80", "-v", "strict=1"], ["-v", "max_age=80", "-v", "strict=0"]),
    ], 1):
        pid = f"awk-w13a-val-p{idx}"
        tasks.append(_make_awk(f"awk-w13a-val-{idx}a", "awk-w13a-schema-validate", src_val, av1, val_in, pid, "a", ["validation", "regex"]))
        tasks.append(_make_awk(f"awk-w13a-val-{idx}b", "awk-w13a-schema-validate", src_val, av2, val_in, pid, "b", ["validation", "regex"]))

    # 23. awk-w13a-multifile-stats (3 pairs = 6 tasks, parallel code.load)
    mf_stats_files = {
        "main.awk": r"""# @include lib/sort.awk
# @include lib/stats.awk
{
    vals[++n] = $1 + 0
}
END {
    sort_nums(vals, n)
    printf "n=%d med=%d tmean=%d\n", n, median_int(vals, n), trimmed_mean(vals, n, trim)
}
""".strip() + "\n",
        "lib/sort.awk": r"""function sort_nums(a, n,    i, j, tmp) {
    for (i = 2; i <= n; i++) {
        tmp = a[i]
        j = i - 1
        while (j >= 1 && a[j] > tmp) {
            a[j + 1] = a[j]
            j--
        }
        a[j + 1] = tmp
    }
}
""".strip() + "\n",
        "lib/stats.awk": r"""function median_int(a, n) {
    if (n <= 0) return 0
    if (n % 2 == 1) return a[int((n + 1) / 2)]
    return int((a[n / 2] + a[n / 2 + 1]) / 2)
}
function trimmed_mean(a, n, k,    i, s, c) {
    if (2 * k >= n) return median_int(a, n)
    s = 0; c = 0
    for (i = 1 + k; i <= n - k; i++) {
        s += a[i]
        c++
    }
    return int(s / c)
}
""".strip() + "\n",
    }
    st_in = "100\n12\n14\n16\n18\n2\n"
    st_in2 = "50\n10\n10\n20\n30\n90\n10\n"
    for idx, (av1, in1, av2, in2) in enumerate([
        (["-v", "trim=0"], st_in, ["-v", "trim=1"], st_in),
        (["-v", "trim=1"], st_in2, ["-v", "trim=2"], st_in2),
        (["-v", "trim=0"], st_in2, ["-v", "trim=3"], st_in2),
    ], 1):
        pid = f"awk-w13a-mfstats-p{idx}"
        plan = [{"path": "lib/sort.awk"}, {"path": "lib/stats.awk"}]
        tasks.append(_make_awk(f"awk-w13a-mfstats-{idx}a", "awk-w13a-multifile-stats", "", av1, in1, pid, "a", ["multifile", "code-load", "stats"], files=mf_stats_files, code_load_plan=plan, tier=5))
        tasks.append(_make_awk(f"awk-w13a-mfstats-{idx}b", "awk-w13a-multifile-stats", "", av2, in2, pid, "b", ["multifile", "code-load", "stats"], files=mf_stats_files, code_load_plan=plan, tier=5))

    # 24. awk-w13a-multifile-billing (2 pairs = 4 tasks, parallel code.load)
    mf_bill_files = {
        "main.awk": r"""# @include lib/rates.awk
# @include lib/fmt.awk
BEGIN { FS = "," }
{
    c = compute_cost($2 + 0, plan)
    tot += c
    print fmt_bill($1, $2 + 0, c)
}
END {
    print "TOTAL=" tot + 0
}
""".strip() + "\n",
        "lib/rates.awk": r"""function compute_cost(units, plan,    cost) {
    if (plan == "tiered") {
        if (units <= 10) cost = units * 5
        else cost = 50 + (units - 10) * 3
    } else {
        cost = units * 4
    }
    return cost
}
""".strip() + "\n",
        "lib/fmt.awk": r"""function fmt_bill(acct, units, cost) {
    return sprintf("%s(%du)=$%d", acct, units, cost)
}
""".strip() + "\n",
    }
    bill_in = "c1,8\nc2,20\nc3,10\n"
    bill_in2 = "x1,5\nx2,30\n"
    for idx, (bin_s) in enumerate([bill_in, bill_in2], 1):
        pid = f"awk-w13a-mfbill-p{idx}"
        plan = [{"path": "lib/rates.awk"}, {"path": "lib/fmt.awk"}]
        tasks.append(_make_awk(f"awk-w13a-mfbill-{idx}a", "awk-w13a-multifile-billing", "", ["-v", "plan=tiered"], bin_s, pid, "a", ["multifile", "code-load", "billing"], files=mf_bill_files, code_load_plan=plan, tier=5))
        tasks.append(_make_awk(f"awk-w13a-mfbill-{idx}b", "awk-w13a-multifile-billing", "", ["-v", "plan=flat"], bin_s, pid, "b", ["multifile", "code-load", "billing"], files=mf_bill_files, code_load_plan=plan, tier=5))

    # 25. awk-w13a-multifile-pipeline (2 pairs = 4 tasks, multifile + two-file join)
    mf_pipe_files = {
        "main.awk": r"""# @include lib/policy.awk
BEGIN { FS = "," }
NR == FNR {
    role[$1] = $2
    next
}
{
    r = ($1 in role) ? role[$1] : "guest"
    res = check_quota(r, $2 + 0, strict)
    printf "%s:%s:%s\n", $1, r, res
    if (res == "DENY") denied++
}
END {
    printf "denied=%d\n", denied + 0
    exit (denied > 0 ? 1 : 0)
}
""".strip() + "\n",
        "lib/policy.awk": r"""function check_quota(r, req, strict,    lim) {
    if (r == "admin") lim = 100
    else if (r == "user") lim = 20
    else lim = strict ? 0 : 5
    return (req <= lim) ? "ALLOW" : "DENY"
}
""".strip() + "\n",
    }
    fs_pipe = {
        "roles.csv": "u1,admin\nu2,user\n",
        "reqs.csv": "u1,50\nu2,15\nu3,4\n",
    }
    fs_pipe2 = {
        "roles.csv": "u1,user\n",
        "reqs.csv": "u1,25\nu2,3\n",
    }
    for idx, (fsp) in enumerate([fs_pipe, fs_pipe2], 1):
        pid = f"awk-w13a-mfpipe-p{idx}"
        plan = [{"path": "lib/policy.awk"}]
        tasks.append(_make_awk(f"awk-w13a-mfpipe-{idx}a", "awk-w13a-multifile-pipeline", "", ["-v", "strict=1", "roles.csv", "reqs.csv"], "", pid, "a", ["multifile", "code-load", "twofile-join"], files=mf_pipe_files, code_load_plan=plan, initial_world={"fs": fsp}, tier=5))
        tasks.append(_make_awk(f"awk-w13a-mfpipe-{idx}b", "awk-w13a-multifile-pipeline", "", ["-v", "strict=0", "roles.csv", "reqs.csv"], "", pid, "b", ["multifile", "code-load", "twofile-join"], files=mf_pipe_files, code_load_plan=plan, initial_world={"fs": fsp}, tier=5))

    # 26. awk-w13a-stateful-report (2 pairs = 4 tasks, stateful sandbox fs + env)
    src_st_awk = r"""
BEGIN {
    FS = ","
    tag = ENVIRON["RUN_TAG"]
    if (tag == "") tag = "default"
    min_amt = ENVIRON["MIN_AMT"] + 0
}
{
    if ($2 + 0 >= min_amt) {
        kept++
        sum += $2 + 0
        printf "%s:%s=%d\n", tag, $1, $2 + 0 > "report.txt"
    }
}
END {
    printf "SUMMARY:%s:kept=%d:sum=%d\n", tag, kept + 0, sum + 0 > "report.txt"
    close("report.txt")
    printf "wrote:%d\n", kept + 0
}
"""
    st_fs = {"orders.csv": "a,15\nb,40\nc,8\nd,25\n"}
    for idx, (e1, e2) in enumerate([
        ({"RUN_TAG": "r1", "MIN_AMT": "10"}, {"RUN_TAG": "r1", "MIN_AMT": "20"}),
        ({"RUN_TAG": "prod", "MIN_AMT": "0"}, {"RUN_TAG": "prod", "MIN_AMT": "30"}),
    ], 1):
        pid = f"awk-w13a-stawk-p{idx}"
        tasks.append(_make_awk(f"awk-w13a-stawk-{idx}a", "awk-w13a-stateful-report", src_st_awk, ["orders.csv"], "", pid, "a", ["stateful-world"], world_mode="stateful", initial_world={"env": e1, "fs": st_fs}, tier=5))
        tasks.append(_make_awk(f"awk-w13a-stawk-{idx}b", "awk-w13a-stateful-report", src_st_awk, ["orders.csv"], "", pid, "b", ["stateful-world"], world_mode="stateful", initial_world={"env": e2, "fs": st_fs}, tier=5))

    return tasks


# ===========================================================================
# Verification: Live Bridge Replay + Exact Inkling Preflight + 0-Leakage Audit
# ===========================================================================

def verify_live_bridge_replay(rows: list[dict[str, Any]]) -> dict[str, Any]:
    proc = subprocess.Popen(
        [sys.executable, str(BRIDGE_PY)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    assert proc.stdin is not None and proc.stdout is not None
    passed = 0
    failures: list[dict[str, Any]] = []
    try:
        def rpc(obj: dict[str, Any]) -> dict[str, Any]:
            proc.stdin.write(_json_compact(obj) + "\n")
            proc.stdin.flush()
            raw = proc.stdout.readline()
            if not raw:
                raise RuntimeError("Bridge closed unexpectedly")
            resp = json.loads(raw)
            if not resp.get("ok"):
                raise RuntimeError(f"Bridge RPC error: {resp}")
            return resp["result"]

        health = rpc({"id": 0, "op": "health"})
        for lang in ("py", "sql", "java", "rust", "c", "cpp", "bash", "perl", "tcl", "awk"):
            if lang not in health.get("languages", []):
                raise RuntimeError(f"Language {lang!r} missing from py bridge health: {health}")

        for idx, row in enumerate(rows, 1):
            try:
                st = rpc({"id": idx * 100, "op": "start", "task": row["task"]})
                sid = st["sessionId"]
                asst_msgs = [m for m in row["messages"] if m.get("role") == "assistant"]
                last = None
                for turn_idx, am in enumerate(asst_msgs):
                    last = rpc({
                        "id": idx * 100 + turn_idx + 1,
                        "op": "step",
                        "sessionId": sid,
                        "action": am,
                        "generatedTokens": 32,
                    })
                rpc({"id": idx * 100 + 99, "op": "close", "sessionId": sid})
                if not (last and last.get("done") and (last.get("grade") or {}).get("success")):
                    failures.append({"id": row["id"], "last": last})
                else:
                    passed += 1
            except Exception as exc:
                failures.append({"id": row["id"], "error": str(exc)})
    finally:
        proc.stdin.close()
        proc.stdout.close()
        if proc.stderr:
            proc.stderr.close()
        proc.wait(timeout=15)

    return {
        "total": len(rows),
        "passed": passed,
        "failed": len(failures),
        "failures": failures[:10],
        "pyBridgeLanguages": health.get("languages", []),
    }


def run_inkling_tokenizer_preflight(rows: list[dict[str, Any]], max_context: int = 65536) -> dict[str, Any]:
    from tinker_js.adapter import TinkerAdapter

    adapter = TinkerAdapter({
        "model": "thinkingmachines/Inkling-2-Mini:peft:65536:free",
        "max_context_tokens": max_context,
        "max_tokens": 4096,
    })
    prompt_toks: list[int] = []
    total_toks: list[int] = []
    errors: list[dict[str, Any]] = []

    for row in rows:
        msgs = row["messages"]
        init_end = 0
        for i, m in enumerate(msgs):
            if m.get("role") == "user":
                init_end = i + 1
                break
        try:
            vp = adapter.validate_prompt(msgs[:init_end])
            pt = int(vp["prompt_tokens"])
            datums = adapter.render_sft(msgs)
            if not datums:
                raise RuntimeError("render_sft returned empty datums")
            # Datum model_input length + 1 gives total rendered sequence tokens
            tt = max(len(d.model_input.to_ints()) + 1 for d in datums)
            if tt > max_context:
                raise RuntimeError(f"Rendered total tokens {tt} > {max_context}")
            prompt_toks.append(pt)
            total_toks.append(tt)
            row.setdefault("metadata", {}).update({
                "inklingPromptTokens": pt,
                "inklingTotalTokens": tt,
            })
        except Exception as exc:
            errors.append({"id": row["id"], "error": str(exc)})

    def _summary(vals: list[int]) -> dict[str, Any]:
        if not vals:
            return {"count": 0, "min": 0, "p50": 0, "p95": 0, "max": 0, "mean": 0.0}
        s = sorted(vals)
        n = len(s)
        return {
            "count": n,
            "min": s[0],
            "p50": s[n // 2],
            "p95": s[min(n - 1, int(round(0.95 * (n - 1))))],
            "max": s[-1],
            "mean": round(statistics.fmean(s), 2),
        }

    return {
        "model": "thinkingmachines/Inkling-2-Mini:peft:65536:free",
        "maxContextTokens": max_context,
        "checked": len(rows),
        "passed": len(rows) - len(errors),
        "failed": len(errors),
        "errors": errors[:10],
        "promptTokens": _summary(prompt_toks),
        "totalTokens": _summary(total_toks),
    }


def _row_task_hash(row: dict[str, Any]) -> str:
    task = row.get("task") if isinstance(row.get("task"), dict) else row
    return _sha256(_json_compact(task))


def run_zero_leakage_audit(
    rows: list[dict[str, Any]],
    ref_paths: list[Path],
) -> dict[str, Any]:
    my_ids = {str(r["id"]) for r in rows}
    my_fams = {str(r["family"]) for r in rows}
    my_sh = {str(r["sourceHash"]) for r in rows if r.get("sourceHash")}
    my_th = {str(r.get("taskHash") or _row_task_hash(r)) for r in rows}
    my_sc = {str(r["split_component"]) for r in rows if r.get("split_component")}

    per_ref: dict[str, Any] = {}
    total_leaks = 0
    for rp in ref_paths:
        if not rp.exists():
            per_ref[str(rp)] = {"exists": False, "rowsScanned": 0, "overlaps": {}}
            continue
        ov_id: set[str] = set()
        ov_fam: set[str] = set()
        ov_sh: set[str] = set()
        ov_th: set[str] = set()
        ov_sc: set[str] = set()
        scanned = 0
        with rp.open("r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                scanned += 1
                rec = json.loads(line)
                rid = str(rec.get("id") or "")
                rfam = str(rec.get("family") or "")
                rsh = str(rec.get("sourceHash") or "")
                rsc = str(rec.get("split_component") or "")
                if rid in my_ids:
                    ov_id.add(rid)
                if rfam in my_fams:
                    ov_fam.add(rfam)
                if rsh and rsh in my_sh:
                    ov_sh.add(rsh)
                if rsc and rsc in my_sc:
                    ov_sc.add(rsc)
                rth = str(rec.get("taskHash") or "")
                if rth and rth in my_th:
                    ov_th.add(rth)
                elif rid in my_ids or rfam in my_fams or (rsh and rsh in my_sh):
                    if _row_task_hash(rec) in my_th:
                        ov_th.add(rid)
        overlaps = {
            "task_id": len(ov_id),
            "family": len(ov_fam),
            "sourceHash": len(ov_sh),
            "taskHash": len(ov_th),
            "split_component": len(ov_sc),
        }
        total_leaks += sum(overlaps.values())
        per_ref[str(rp)] = {
            "exists": True,
            "rowsScanned": scanned,
            "overlaps": overlaps,
        }

    return {
        "zeroLeakage": total_leaks == 0,
        "totalOverlaps": total_leaks,
        "references": per_ref,
    }


def _outcome_signature(row: dict[str, Any]) -> str:
    t = row["task"]
    sig = {
        "expectedOutcome": t.get("expectedOutcome"),
        "expectedCli": t.get("expectedCli"),
        "expectedFinalWorld": t.get("expectedFinalWorld"),
    }
    return _json_compact(sig)


def build_wave13a(out_dir: Path, mirror_dir: Path | None, *, skip_preflight: bool = False) -> dict[str, Any]:
    tcl_specs = build_tcl_task_specs()
    awk_specs = build_awk_task_specs()
    all_specs = [*tcl_specs, *awk_specs]

    rows: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for spec in all_specs:
        tid = spec["id"]
        if tid in seen_ids:
            raise ValueError(f"Duplicate task id in specs: {tid}")
        seen_ids.add(tid)
        ex = export_multilang_example(spec, trace_format="compact", reasoning_channel="thinking")
        if not ex["metadata"]["native2xVerified"]:
            raise RuntimeError(f"Task {tid} failed 2x native verification")
        if not ex["metadata"]["traceParityVerified"]:
            raise RuntimeError(f"Task {tid} failed traced-vs-untraced parity")
        ex["split_component"] = _sha256(f"wave13a:{ex['family']}")
        ex["taskHash"] = _row_task_hash(ex)
        rows.append(ex)

    # Verify counterfactual causal pairs diverge cleanly
    pairs_by_id: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        pid = (r.get("metadata") or {}).get("pairId")
        if pid:
            pairs_by_id.setdefault(str(pid), []).append(r)

    pair_stats = {"tcl": 0, "awk": 0}
    causal_prefix_checked = 0
    for pid, grp in sorted(pairs_by_id.items()):
        if len(grp) != 2:
            raise RuntimeError(f"Incomplete counterfactual pair {pid}: len={len(grp)}")
        ra, rb = grp[0], grp[1]
        if _outcome_signature(ra) == _outcome_signature(rb):
            raise RuntimeError(f"Counterfactual pair {pid} ({ra['id']} vs {rb['id']}) produced identical outcomes!")
        lang = ra["metadata"]["language"]
        pair_stats[lang] = pair_stats.get(lang, 0) + 1
        # If initial prompts are identical (stateful/env-flip pairs), verify zero future leakage
        if ra["messages"][:3] == rb["messages"][:3]:
            ca = _audit_causal_prefix_pair(ra["messages"], rb["messages"])
            if not ca.get("testedDivergence"):
                raise RuntimeError(f"Causal prefix audit failed on pair {pid}: {ca}")
            causal_prefix_checked += 1

    # 1. Live bridge replay on 100% of rows
    bridge_report = verify_live_bridge_replay(rows)
    if bridge_report["failed"] != 0:
        raise RuntimeError(f"Live bridge replay failed: {bridge_report}")

    # 2. Exact Inkling tokenizer preflight on 100% of rows
    preflight_report: dict[str, Any] | None = None
    if not skip_preflight:
        preflight_report = run_inkling_tokenizer_preflight(rows)
        if preflight_report["failed"] != 0:
            raise RuntimeError(f"Inkling tokenizer preflight failed: {preflight_report}")

    # 3. 0-leakage audit
    leakage_report = run_zero_leakage_audit(
        rows,
        [REF_REALEXECBENCH, REF_POLYGLOTBENCH, REF_STAGE13_MERGED],
    )
    if not leakage_report["zeroLeakage"]:
        raise RuntimeError(f"Leakage detected: {leakage_report}")

    # Write dataset & manifest
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_dir / "wave13a-tcl-awk.jsonl"
    manifest_path = out_dir / "manifest.json"
    with jsonl_path.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(_json_compact(r) + "\n")

    lang_counts = Counter(r["metadata"]["language"] for r in rows)
    tcl_fams = sorted({r["family"] for r in rows if r["metadata"]["language"] == "tcl"})
    awk_fams = sorted({r["family"] for r in rows if r["metadata"]["language"] == "awk"})
    multifile_counts = Counter(
        r["metadata"]["language"] for r in rows if r["metadata"].get("multifile")
    )
    stateful_counts = Counter(
        r["metadata"]["language"] for r in rows if r["metadata"].get("worldMode") == "stateful"
    )
    cli_counts = Counter(
        r["metadata"]["language"] for r in rows if r["metadata"].get("executionKind") == "cli"
    )

    manifest: dict[str, Any] = {
        "schema": "wave13a-manifest/1",
        "generatedAt": datetime.now(timezone.utc).isoformat(),
        "datasetFile": "wave13a-tcl-awk.jsonl",
        "totalTasks": len(rows),
        "byLanguage": {
            "tcl": {
                "tasks": lang_counts["tcl"],
                "families": len(tcl_fams),
                "familyList": tcl_fams,
                "counterfactualPairs": pair_stats["tcl"],
                "multifileTasks": multifile_counts["tcl"],
                "statefulTasks": stateful_counts["tcl"],
                "cliTasks": cli_counts["tcl"],
            },
            "awk": {
                "tasks": lang_counts["awk"],
                "families": len(awk_fams),
                "familyList": awk_fams,
                "counterfactualPairs": pair_stats["awk"],
                "multifileTasks": multifile_counts["awk"],
                "statefulTasks": stateful_counts["awk"],
                "cliTasks": cli_counts["awk"],
            },
        },
        "totalFamilies": len(tcl_fams) + len(awk_fams),
        "totalCounterfactualPairs": sum(pair_stats.values()),
        "causalPrefixPairsVerified": causal_prefix_checked,
        "native2xVerified": all(r["metadata"]["native2xVerified"] for r in rows),
        "traceParityVerified": all(r["metadata"]["traceParityVerified"] for r in rows),
        "liveBridgeReplay": bridge_report,
        "inklingPreflight": preflight_report,
        "zeroLeakageAudit": leakage_report,
        "datasetSha256": _sha256(jsonl_path.read_text(encoding="utf-8")),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    if mirror_dir is not None and mirror_dir.resolve() != out_dir.resolve():
        mirror_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(jsonl_path, mirror_dir / jsonl_path.name)
        shutil.copy2(manifest_path, mirror_dir / manifest_path.name)

    return manifest


def main() -> None:
    ap = argparse.ArgumentParser(description="Build Wave 13A Native Tcl + Native AWK verified execution dataset")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--mirror-dir", type=Path, default=DEFAULT_MIRROR_DIR)
    ap.add_argument("--no-mirror", action="store_true")
    ap.add_argument("--skip-preflight", action="store_true")
    args = ap.parse_args()

    manifest = build_wave13a(
        args.out_dir,
        None if args.no_mirror else args.mirror_dir,
        skip_preflight=args.skip_preflight,
    )
    print(json.dumps({
        "totalTasks": manifest["totalTasks"],
        "tcl": {k: v for k, v in manifest["byLanguage"]["tcl"].items() if k != "familyList"},
        "awk": {k: v for k, v in manifest["byLanguage"]["awk"].items() if k != "familyList"},
        "liveBridgeReplay": {k: v for k, v in manifest["liveBridgeReplay"].items() if k != "failures"},
        "inklingPreflight": manifest["inklingPreflight"],
        "zeroLeakageAudit": manifest["zeroLeakageAudit"],
    }, indent=2))


if __name__ == "__main__":
    main()
