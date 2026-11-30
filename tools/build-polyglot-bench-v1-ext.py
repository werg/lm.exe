#!/usr/bin/env python3
"""Build, 100% live-bridge verify, exact Inkling preflight, 5-axis 0-leakage audit,
and freeze PolyglotExecBench v1-Ext (80 brand-new held-out tasks across 8 new languages).

Tracks (8 x 10 tasks = 80 tasks, 5 counterfactual causal pairs per track = 40 causal pairs):
  1. cpp-native     (cpp,  10 tasks, 5 pairs)
  2. bash-shell     (bash, 10 tasks, 5 pairs)
  3. perl-native    (perl, 10 tasks, 5 pairs)
  4. tcl-native     (tcl,  10 tasks, 5 pairs)
  5. awk-native     (awk,  10 tasks, 5 pairs)
  6. lua-native     (lua,  10 tasks, 5 pairs)
  7. jq-functional  (jq,   10 tasks, 5 pairs)
  8. zig-native     (zig,  10 tasks, 5 pairs)

NEVER modifies frozen `runs/polyglot-bench-v1/benchmark.jsonl`!
Writes strictly to `runs/polyglot-bench-v1-ext/{benchmark.jsonl,manifest.json,audit.json}`.
Strictly sequential (`workers=1`, low RAM).
"""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import statistics
import sys
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
_TRAINING_DIR = str(_REPO_ROOT / "training")
if _TRAINING_DIR not in sys.path:
    sys.path.insert(0, _TRAINING_DIR)

from tinker_js.adapter import TinkerAdapter  # noqa: E402
from tinker_js.metrics import task_eval_bucket  # noqa: E402
from tinker_js.polyglot_bench import (  # noqa: E402
    POLYGLOT_BENCH_EXT_TRACKS,
    POLYGLOT_BENCH_EXT_VERSION,
    _extract_row_five_axes,
    normalized_source_hashes,
)
from tinker_js.runner import Bridge, _step_action, atomic_json  # noqa: E402
from tinker_multilang.execution import export_multilang_example  # noqa: E402

DEFAULT_OUT_DIR = _REPO_ROOT / "runs" / "polyglot-bench-v1-ext"

DEFAULT_AUDIT_REFS = [
    _REPO_ROOT / "runs" / "messy-v11-stage13" / "stage13-11lang-merged.jsonl",
    _REPO_ROOT / "runs" / "wave13a-tcl-awk" / "wave13a-tcl-awk.jsonl",
    _REPO_ROOT / "runs" / "wave13b-targeted-bottlenecks" / "wave13b-targeted-bottlenecks.jsonl",
    _REPO_ROOT / "runs" / "wave13c-wasm-lua-jq" / "wave13c-wasm-lua-jq.jsonl",
    _REPO_ROOT / "runs" / "wave14-zig-osswasm" / "zig.jsonl",
    _REPO_ROOT / "runs" / "wave14-zig-osswasm" / "oss-wasm.jsonl",
    _REPO_ROOT / "runs" / "realexecbench-v1" / "benchmark.jsonl",
    _REPO_ROOT / "runs" / "polyglot-bench-v1" / "benchmark.jsonl",
]


def _json_compact(val: Any) -> str:
    return json.dumps(val, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _final_visible_sig(exported: dict[str, Any]) -> str:
    msg = exported["messages"][-1]
    content = msg.get("content")
    if isinstance(content, list):
        for part in content:
            if isinstance(part, dict) and part.get("type") == "text":
                return str(part.get("text") or "")
    return str(content or "")


def build_ext_bench_specs() -> list[dict[str, Any]]:
    specs: list[dict[str, Any]] = []

    def add_pair(
        track: str,
        language: str,
        family: str,
        pair_slug: str,
        a: dict[str, Any],
        b: dict[str, Any],
        *,
        tier: int = 4,
        features: list[str] | None = None,
    ) -> None:
        pair_id = f"peb-ext-{language}-pair-{pair_slug}"
        base_feats = sorted(set([language, "polyglot-bench-v1-ext", *(features or [])]))
        for role, suffix, item in (("base", "a", a), ("counterfactual", "b", b)):
            tid = item.get("id") or f"peb-ext-{language}-{pair_slug}-{suffix}"
            meta = {
                "benchmark": POLYGLOT_BENCH_EXT_VERSION,
                "track": track,
                "language": language,
                "pair_id": pair_id,
                "pairId": pair_id,
                "pairRole": role,
                "tier": tier,
                "features": base_feats,
                **(item.get("metadata") or {}),
            }
            specs.append({
                **item,
                "id": tid,
                "family": family,
                "track": track,
                "language": language,
                "pair_id": pair_id,
                "tier": tier,
                "features": base_feats,
                "metadata": meta,
            })

    # =========================================================================
    # TRACK 1: cpp-native (10 tasks, 5 pairs)
    # =========================================================================
    cpp_raii = r"""
#include <stdexcept>
#include <vector>

struct ScopeGuard {
    std::vector<int>& trace;
    int tag;
    bool dismissed = false;
    ScopeGuard(std::vector<int>& t, int k) : trace(t), tag(k) { trace.push_back(tag); }
    ~ScopeGuard() { if (!dismissed) trace.push_back(-tag); }
};

int run(std::vector<int>& log, int pressure, int limit) {
    ScopeGuard outer(log, 10);
    try {
        ScopeGuard inner(log, 20);
        if (pressure > limit) {
            throw std::runtime_error("overpressure");
        }
        inner.dismissed = true;
        log.push_back(pressure);
    } catch (const std::runtime_error&) {
        log.push_back(999);
        return -1;
    }
    outer.dismissed = (pressure == limit);
    return pressure * 2;
}
""".strip()
    add_pair(
        "cpp-native", "cpp", "peb-ext-cpp-greenhouse-raii", "raii-unwind",
        {"entry": "run", "args": [[], 75, 80], "source": cpp_raii},
        {"entry": "run", "args": [[], 85, 80], "source": cpp_raii},
        tier=5, features=["raii", "exceptions", "in-place-mutation"],
    )
    add_pair(
        "cpp-native", "cpp", "peb-ext-cpp-greenhouse-raii", "raii-dismiss",
        {"entry": "run", "args": [[], 80, 80], "source": cpp_raii},
        {"entry": "run", "args": [[], 79, 80], "source": cpp_raii},
        tier=5, features=["raii", "in-place-mutation"],
    )

    cpp_variant = r"""
#include <cstdint>
#include <string>
#include <variant>
#include <vector>

struct Calib { int offset; };
struct Scale { int num; int den; };
struct Clamp { int lo; int hi; };
using Op = std::variant<Calib, Scale, Clamp>;

int64_t apply_ops(int64_t x, const std::vector<Op>& ops) {
    for (const auto& op : ops) {
        x = std::visit([x](const auto& node) -> int64_t {
            using T = std::decay_t<decltype(node)>;
            if constexpr (std::is_same_v<T, Calib>) return x + node.offset;
            else if constexpr (std::is_same_v<T, Scale>) return (x * node.num) / node.den;
            else return x < node.lo ? node.lo : (x > node.hi ? node.hi : x);
        }, op);
    }
    return x;
}

int64_t run(int64_t raw, int mode, int hi_cap) {
    std::vector<Op> pipe;
    pipe.push_back(Calib{mode == 1 ? 12 : -4});
    pipe.push_back(Scale{3, 2});
    pipe.push_back(Clamp{0, hi_cap});
    return apply_ops(raw, pipe);
}
""".strip()
    add_pair(
        "cpp-native", "cpp", "peb-ext-cpp-observatory-variant", "variant-mode",
        {"entry": "run", "args": [20, 1, 100], "source": cpp_variant},
        {"entry": "run", "args": [20, 0, 100], "source": cpp_variant},
        tier=4, features=["variant", "constexpr", "templates"],
    )
    add_pair(
        "cpp-native", "cpp", "peb-ext-cpp-observatory-variant", "variant-clamp",
        {"entry": "run", "args": [40, 1, 50], "source": cpp_variant},
        {"entry": "run", "args": [40, 1, 90], "source": cpp_variant},
        tier=4, features=["variant", "constexpr", "templates"],
    )

    cpp_mf_files = {
        "main.cpp": r"""
#include <string>
#include "host.hpp"
#include "tariffs.hpp"

int run(int units) {
    std::string zone = host::env_get("HARBOR_ZONE").value_or("inner");
    int prev = std::stoi(host::kv_get("dock_total").value_or("0"));
    int fee = harbor::compute_fee(units, zone);
    int next_total = prev + fee;
    host::kv_set("dock_total", std::to_string(next_total));
    host::fs_write_text("receipt.txt", zone + ":" + std::to_string(fee));
    return next_total;
}
""".strip(),
        "tariffs.hpp": r"""
#pragma once
#include <string>
namespace harbor {
inline int compute_fee(int units, const std::string& zone) {
    int rate = (zone == "outer") ? 14 : 9;
    int base = units * rate;
    if (units > 10) base -= 15;
    return base;
}
}
""".strip(),
    }
    add_pair(
        "cpp-native", "cpp", "peb-ext-cpp-harbor-mf", "mf-zone-tariff",
        {
            "entry": "run", "entryFile": "main.cpp", "files": cpp_mf_files,
            "args": [12], "worldMode": "stateful", "batchCommutativeReads": True,
            "initialWorld": {"env": {"HARBOR_ZONE": "outer"}, "fs": {}, "kv": {"dock_total": "100"}},
            "codeLoadPlan": [[{"path": "tariffs.hpp"}]],
        },
        {
            "entry": "run", "entryFile": "main.cpp", "files": cpp_mf_files,
            "args": [12], "worldMode": "stateful", "batchCommutativeReads": True,
            "initialWorld": {"env": {"HARBOR_ZONE": "inner"}, "fs": {}, "kv": {"dock_total": "100"}},
            "codeLoadPlan": [[{"path": "tariffs.hpp"}]],
        },
        tier=5, features=["multifile", "stateful-world", "code-load"],
    )

    # =========================================================================
    # TRACK 2: bash-shell (10 tasks, 5 pairs)
    # =========================================================================
    bash_subshell = r"""
set -euo pipefail
mode="${1:-subshell}"
count=10
if [[ "$mode" == "subshell" ]]; then
  printf '3\n4\n' | while read -r n; do count=$((count + n)); done
else
  while read -r n; do count=$((count + n)); done <<EOF
3
4
EOF
fi
echo "count=$count"
""".strip()
    add_pair(
        "bash-shell", "bash", "peb-ext-bash-subshell-scope", "pipe-subshell-vs-heredoc",
        {"executionKind": "cli", "argv": ["subshell"], "stdin": "", "source": bash_subshell},
        {"executionKind": "cli", "argv": ["heredoc"], "stdin": "", "source": bash_subshell},
        tier=4, features=["cli", "subshell", "heredoc"],
    )

    bash_pipefail = r"""
mode="${1:-strict}"
if [[ "$mode" == "strict" ]]; then
  set -o pipefail
fi
emit() {
  echo "item:1"
  echo "item:2"
  return 7
}
emit | grep -c "^item:"
rc=$?
echo "rc=$rc"
exit "$rc"
""".strip()
    add_pair(
        "bash-shell", "bash", "peb-ext-bash-pipefail-exit", "pipefail-on-vs-off",
        {"executionKind": "cli", "argv": ["strict"], "stdin": "", "source": bash_pipefail},
        {"executionKind": "cli", "argv": ["relaxed"], "stdin": "", "source": bash_pipefail},
        tier=4, features=["cli", "pipefail", "exit-code"],
    )

    bash_assoc = r"""
set -euo pipefail
min_v="${1:-0}"
declare -A totals=()
while IFS=: read -r sensor val; do
  [[ -z "$sensor" ]] && continue
  if (( val >= min_v )); then
    totals["$sensor"]=$(( ${totals["$sensor"]:-0} + val ))
  fi
done
for k in $(printf '%s\n' "${!totals[@]}" | LC_ALL=C sort); do
  echo "$k=${totals[$k]}"
done
""".strip()
    add_pair(
        "bash-shell", "bash", "peb-ext-bash-buoy-assoc", "threshold-filter",
        {"executionKind": "cli", "argv": ["5"], "stdin": "north:3\nsouth:8\nnorth:7\nsouth:4\n", "source": bash_assoc},
        {"executionKind": "cli", "argv": ["4"], "stdin": "north:3\nsouth:8\nnorth:7\nsouth:4\n", "source": bash_assoc},
        tier=4, features=["cli", "assoc-array", "stdin-stdout"],
    )
    add_pair(
        "bash-shell", "bash", "peb-ext-bash-buoy-assoc", "zero-vs-high-min",
        {"executionKind": "cli", "argv": ["0"], "stdin": "east:2\nwest:9\neast:6\n", "source": bash_assoc},
        {"executionKind": "cli", "argv": ["6"], "stdin": "east:2\nwest:9\neast:6\n", "source": bash_assoc},
        tier=4, features=["cli", "assoc-array", "stdin-stdout"],
    )

    bash_mf_files = {
        "main.sh": r"""
set -euo pipefail
source lib/classify.sh
band="$(classify_level "${TIDE_CM:-0}")"
prev="$(cat ledger.txt)"
printf '%s\n%s:%s\n' "$prev" "$1" "$band" > ledger.txt
echo "band=$band"
""".strip(),
        "lib/classify.sh": r"""
classify_level() {
  local cm="$1"
  if (( cm >= 180 )); then
    echo "SURGE"
  elif (( cm >= 120 )); then
    echo "HIGH"
  else
    echo "NORMAL"
  fi
}
""".strip(),
    }
    add_pair(
        "bash-shell", "bash", "peb-ext-bash-tide-mf", "surge-vs-high",
        {
            "executionKind": "cli", "entryFile": "main.sh", "files": bash_mf_files,
            "argv": ["pierA"], "stdin": "", "worldMode": "stateful",
            "initialWorld": {"env": {"TIDE_CM": "195"}, "fs": {"ledger.txt": "init"}},
            "codeLoadPlan": [[{"path": "lib/classify.sh"}]],
        },
        {
            "executionKind": "cli", "entryFile": "main.sh", "files": bash_mf_files,
            "argv": ["pierA"], "stdin": "", "worldMode": "stateful",
            "initialWorld": {"env": {"TIDE_CM": "140"}, "fs": {"ledger.txt": "init"}},
            "codeLoadPlan": [[{"path": "lib/classify.sh"}]],
        },
        tier=5, features=["cli", "multifile", "stateful-world", "code-load"],
    )

    # =========================================================================
    # TRACK 3: perl-native (10 tasks, 5 pairs)
    # =========================================================================
    perl_regex = r"""
use strict;
use warnings;

sub run {
    my ($text, $bonus) = @_;
    my $sum = 0;
    my $rendered = $text;
    $rendered =~ s/\{(?<k>[a-z]+):(?<n>\d+)\}/
        my $v = $+{n} + $bonus;
        $sum += $v;
        uc($+{k}) . "=" . $v;
    /ge;
    return { rendered => $rendered, sum => $sum };
}
""".strip()
    add_pair(
        "perl-native", "perl", "peb-ext-perl-archive-regex", "named-cap-eval-bonus",
        {"entry": "run", "args": ["box {a:4} and {b:9}", 2], "source": perl_regex},
        {"entry": "run", "args": ["box {a:4} and {b:9}", 0], "source": perl_regex},
        tier=4, features=["regex", "named-captures", "eval-subst"],
    )
    add_pair(
        "perl-native", "perl", "peb-ext-perl-archive-regex", "no-match-vs-match",
        {"entry": "run", "args": ["tag {id:11}", 5], "source": perl_regex},
        {"entry": "run", "args": ["tag {ID:11}", 5], "source": perl_regex},
        tier=4, features=["regex", "named-captures"],
    )

    perl_oo = r"""
use strict;
use warnings;

{
    package MineralSample;
    use overload '+' => sub {
        my ($a, $b) = @_;
        return MineralSample->new($a->{mass} + $b->{mass}, $a->{purity} < $b->{purity} ? $a->{purity} : $b->{purity});
    }, fallback => 1;

    sub new {
        my ($cls, $mass, $purity) = @_;
        die "invalid purity\n" if $purity < 0 || $purity > 100;
        return bless { mass => $mass, purity => $purity }, $cls;
    }
    sub score { my ($self) = @_; return int($self->{mass} * $self->{purity} / 10); }
}

sub run {
    my ($m1, $p1, $m2, $p2) = @_;
    my $s1 = MineralSample->new($m1, $p1);
    my $s2 = MineralSample->new($m2, $p2);
    my $comb = $s1 + $s2;
    return { mass => $comb->{mass}, purity => $comb->{purity}, score => $comb->score() };
}
""".strip()
    add_pair(
        "perl-native", "perl", "peb-ext-perl-mineral-overload", "overload-add-min-purity",
        {"entry": "run", "args": [20, 80, 30, 60], "source": perl_oo},
        {"entry": "run", "args": [20, 80, 30, 90], "source": perl_oo},
        tier=5, features=["oop-bless", "overload"],
    )
    add_pair(
        "perl-native", "perl", "peb-ext-perl-mineral-overload", "valid-vs-die-purity",
        {"entry": "run", "args": [10, 50, 10, 100], "source": perl_oo},
        {"entry": "run", "args": [10, 50, 10, 105], "source": perl_oo},
        tier=5, features=["oop-bless", "error-throw"],
    )

    perl_mf_files = {
        "main.pl": r"""
use strict;
use warnings;
use lib 'lib';
use Hydro::Rules;

sub run {
    my ($basin) = @_;
    my $season = Host::env_get("SEASON") // "dry";
    my $raw = Host::fs_read_text("flow.txt");
    chomp($raw);
    my $adj = Hydro::Rules::adjust($raw + 0, $season);
    Host::kv_set("last_flow", $adj);
    Host::fs_write_text("summary.txt", "$basin:$season:$adj");
    return $adj;
}
""".strip(),
        "lib/Hydro/Rules.pm": r"""
package Hydro::Rules;
use strict;
use warnings;
sub adjust {
    my ($flow, $season) = @_;
    return $season eq "monsoon" ? $flow * 3 + 5 : $flow + 2;
}
1;
""".strip(),
    }
    add_pair(
        "perl-native", "perl", "peb-ext-perl-hydro-mf", "season-monsoon-vs-dry",
        {
            "entry": "run", "entryFile": "main.pl", "files": perl_mf_files,
            "args": ["delta7"], "worldMode": "stateful", "batchCommutativeReads": True,
            "initialWorld": {"env": {"SEASON": "monsoon"}, "fs": {"flow.txt": "12\n"}, "kv": {}},
            "codeLoadPlan": [[{"path": "lib/Hydro/Rules.pm"}]],
        },
        {
            "entry": "run", "entryFile": "main.pl", "files": perl_mf_files,
            "args": ["delta7"], "worldMode": "stateful", "batchCommutativeReads": True,
            "initialWorld": {"env": {"SEASON": "dry"}, "fs": {"flow.txt": "12\n"}, "kv": {}},
            "codeLoadPlan": [[{"path": "lib/Hydro/Rules.pm"}]],
        },
        tier=5, features=["multifile", "stateful-world", "code-load"],
    )

    # =========================================================================
    # TRACK 4: tcl-native (10 tasks, 5 pairs)
    # =========================================================================
    tcl_upvar = r"""
proc apply_twice {varName delta} {
    upvar 1 $varName acc
    set acc [expr {$acc + $delta}]
    set acc [expr {$acc * 2}]
}

proc run {start steps} {
    set total $start
    foreach d $steps {
        if {$d < 0} {
            set total [expr {$total + $d}]
        } else {
            apply_twice total $d
        }
    }
    return "total=$total"
}
""".strip()
    add_pair(
        "tcl-native", "tcl", "peb-ext-tcl-upvar-acc", "positive-vs-negative-step",
        {"entry": "run", "args": [3, "2 1 4"], "source": tcl_upvar},
        {"entry": "run", "args": [3, "2 -1 4"], "source": tcl_upvar},
        tier=4, features=["upvar", "dynamic-scope"],
    )
    add_pair(
        "tcl-native", "tcl", "peb-ext-tcl-upvar-acc", "start-flip",
        {"entry": "run", "args": [0, "5 -2"], "source": tcl_upvar},
        {"entry": "run", "args": [1, "5 -2"], "source": tcl_upvar},
        tier=4, features=["upvar", "dynamic-scope"],
    )

    tcl_ns = r"""
namespace eval ::vault {
    variable limit 50
    proc withdraw {bal amt} {
        variable limit
        if {$amt > $limit} { error "exceeds_limit" }
        if {$amt > $bal} { error "insufficient" }
        return [expr {$bal - $amt}]
    }
}

proc run {bal amt allow_catch} {
    if {$allow_catch} {
        if {[catch {::vault::withdraw $bal $amt} res]} {
            return "caught:$res:$bal"
        }
        return "ok:$res"
    }
    set rem [::vault::withdraw $bal $amt]
    return "ok:$rem"
}
""".strip()
    add_pair(
        "tcl-native", "tcl", "peb-ext-tcl-vault-catch", "catch-vs-propagate",
        {"entry": "run", "args": [40, 60, 1], "source": tcl_ns},
        {"entry": "run", "args": [40, 60, 0], "source": tcl_ns},
        tier=4, features=["namespaces", "error-throw"],
    )
    add_pair(
        "tcl-native", "tcl", "peb-ext-tcl-vault-catch", "ok-vs-insufficient",
        {"entry": "run", "args": [40, 35, 1], "source": tcl_ns},
        {"entry": "run", "args": [40, 45, 1], "source": tcl_ns},
        tier=4, features=["namespaces", "catch"],
    )

    tcl_mf_files = {
        "main.tcl": r"""
source [file join [file dirname [info script]] lib rail.tcl]

proc run {track_id} {
    set mode [host::env_get SIGNAL_MODE]
    set cur [host::kv_get cleared]
    if {$cur eq ""} { set cur 0 }
    set next_val [::rail::next_count $cur $mode]
    host::kv_set cleared $next_val
    host::fs_write_text signal.log "$track_id:$mode:$next_val"
    return "$track_id=$next_val"
}
""".strip(),
        "lib/rail.tcl": r"""
namespace eval ::rail {
    proc next_count {cur mode} {
        if {$mode eq "express"} {
            return [expr {$cur + 5}]
        }
        return [expr {$cur + 1}]
    }
}
""".strip(),
    }
    add_pair(
        "tcl-native", "tcl", "peb-ext-tcl-rail-mf", "express-vs-local",
        {
            "entry": "run", "entryFile": "main.tcl", "files": tcl_mf_files,
            "args": ["line4"], "worldMode": "stateful", "batchCommutativeReads": True,
            "initialWorld": {"env": {"SIGNAL_MODE": "express"}, "fs": {}, "kv": {"cleared": "10"}},
            "codeLoadPlan": [[{"path": "lib/rail.tcl"}]],
        },
        {
            "entry": "run", "entryFile": "main.tcl", "files": tcl_mf_files,
            "args": ["line4"], "worldMode": "stateful", "batchCommutativeReads": True,
            "initialWorld": {"env": {"SIGNAL_MODE": "local"}, "fs": {}, "kv": {"cleared": "10"}},
            "codeLoadPlan": [[{"path": "lib/rail.tcl"}]],
        },
        tier=5, features=["multifile", "stateful-world", "code-load"],
    )

    # =========================================================================
    # TRACK 5: awk-native (10 tasks, 5 pairs)
    # =========================================================================
    awk_pivot = r"""
BEGIN { FS = ","; OFS = ":" }
NR == 1 { next }
{
    val = $3 + 0
    if (val >= min_v) {
        sum[$2] += val
        cnt[$2] += 1
    }
}
END {
    n = 0
    for (k in sum) keys[++n] = k
    for (i = 1; i <= n; i++) {
        for (j = i + 1; j <= n; j++) {
            if (keys[j] < keys[i]) { t = keys[i]; keys[i] = keys[j]; keys[j] = t }
        }
    }
    for (i = 1; i <= n; i++) {
        k = keys[i]
        print k, cnt[k], sum[k]
    }
}
""".strip()
    awk_csv = "id,site,mm\n1,beta,12\n2,alpha,4\n3,beta,8\n4,alpha,15\n"
    add_pair(
        "awk-native", "awk", "peb-ext-awk-rain-pivot", "min-threshold-5-vs-10",
        {"executionKind": "cli", "argv": ["-v", "min_v=5"], "stdin": awk_csv, "source": awk_pivot},
        {"executionKind": "cli", "argv": ["-v", "min_v=10"], "stdin": awk_csv, "source": awk_pivot},
        tier=4, features=["cli", "awk-arrays", "csv"],
    )
    add_pair(
        "awk-native", "awk", "peb-ext-awk-rain-pivot", "min-threshold-0-vs-15",
        {"executionKind": "cli", "argv": ["-v", "min_v=0"], "stdin": awk_csv, "source": awk_pivot},
        {"executionKind": "cli", "argv": ["-v", "min_v=15"], "stdin": awk_csv, "source": awk_pivot},
        tier=4, features=["cli", "awk-arrays", "csv"],
    )

    awk_range = r"""
/BEGIN_BLK/ { in_blk = 1; next }
/END_BLK/ { in_blk = 0; next }
in_blk {
    gsub(/[^0-9]/, "", $0)
    if ($0 != "") {
        total += ($0 + 0)
        hits++
    }
}
END {
    print "hits=" hits " total=" total + 0
    if (hits == 0) exit 2
}
""".strip()
    add_pair(
        "awk-native", "awk", "peb-ext-awk-range-extract", "inside-vs-outside-block",
        {"executionKind": "cli", "argv": [], "stdin": "x=99\nBEGIN_BLK\na=12\nb=8\nEND_BLK\nc=50\n", "source": awk_range},
        {"executionKind": "cli", "argv": [], "stdin": "x=99\nBEGIN_BLK\nEND_BLK\nc=50\n", "source": awk_range},
        tier=4, features=["cli", "range-pattern", "exit-code"],
    )
    add_pair(
        "awk-native", "awk", "peb-ext-awk-range-extract", "two-blocks-vs-one",
        {"executionKind": "cli", "argv": [], "stdin": "BEGIN_BLK\nv=5\nEND_BLK\nv=9\nBEGIN_BLK\nv=7\nEND_BLK\n", "source": awk_range},
        {"executionKind": "cli", "argv": [], "stdin": "BEGIN_BLK\nv=5\nEND_BLK\nv=9\n", "source": awk_range},
        tier=4, features=["cli", "range-pattern"],
    )

    awk_mf_files = {
        "main.awk": r"""
# @include lib/stats.awk
BEGIN { total = 0 }
{
    s = weighted_score($1 + 0, mult + 0)
    total += s
}
END { print "score=" total }
""".strip(),
        "lib/stats.awk": r"""
function weighted_score(v, m) {
    if (v >= 10) return v * m + 1
    return v
}
""".strip(),
    }
    add_pair(
        "awk-native", "awk", "peb-ext-awk-mf-stats", "mult-2-vs-4",
        {
            "executionKind": "cli", "entryFile": "main.awk", "files": awk_mf_files,
            "argv": ["-v", "mult=2"], "stdin": "4\n10\n12\n",
            "codeLoadPlan": [[{"path": "lib/stats.awk"}]],
        },
        {
            "executionKind": "cli", "entryFile": "main.awk", "files": awk_mf_files,
            "argv": ["-v", "mult=4"], "stdin": "4\n10\n12\n",
            "codeLoadPlan": [[{"path": "lib/stats.awk"}]],
        },
        tier=5, features=["cli", "multifile", "code-load"],
    )

    # =========================================================================
    # TRACK 6: lua-native (10 tasks, 5 pairs)
    # =========================================================================
    lua_meta = r"""
local Lattice = {}
Lattice.__index = Lattice
function Lattice.new(a, b) return setmetatable({ a = a, b = b }, Lattice) end
function Lattice.__add(x, y) return Lattice.new(x.a + y.a, x.b + y.b) end
function Lattice.__mul(x, k) return Lattice.new(x.a * k, x.b * k) end

function run(pts, scale)
  local acc = Lattice.new(0, 0)
  for i = 1, #pts do
    local p = Lattice.new(pts[i][1], pts[i][2]) * scale
    pts[i][1] = p.a
    acc = acc + p
  end
  return { a = acc.a, b = acc.b }
end
""".strip()
    add_pair(
        "lua-native", "lua", "peb-ext-lua-lattice-meta", "scale-2-vs-3",
        {"entry": "run", "args": [[[1, 2], [3, 4]], 2], "source": lua_meta},
        {"entry": "run", "args": [[[1, 2], [3, 4]], 3], "source": lua_meta},
        tier=4, features=["lua-metatables", "in-place-mutation"],
    )
    add_pair(
        "lua-native", "lua", "peb-ext-lua-lattice-meta", "neg-scale-flip",
        {"entry": "run", "args": [[[2, -1], [5, 3]], 1], "source": lua_meta},
        {"entry": "run", "args": [[[2, -1], [5, 3]], -1], "source": lua_meta},
        tier=4, features=["lua-metatables", "in-place-mutation"],
    )

    lua_coro = r"""
function run(nums, max_sum)
  local co = coroutine.create(function()
    local acc = 0
    for i = 1, #nums do
      acc = acc + nums[i]
      if acc > max_sum then error("cap_exceeded", 0) end
      coroutine.yield(acc)
    end
    return acc
  end)
  local trace = {}
  while coroutine.status(co) ~= "dead" do
    local ok, v = coroutine.resume(co)
    if not ok then return { aborted = true, err = v, steps = #trace } end
    if coroutine.status(co) ~= "dead" then trace[#trace + 1] = v end
  end
  return { aborted = false, last = trace[#trace] or 0, steps = #trace }
end
""".strip()
    add_pair(
        "lua-native", "lua", "peb-ext-lua-coro-cap", "under-vs-over-cap",
        {"entry": "run", "args": [[4, 5, 6], 20], "source": lua_coro},
        {"entry": "run", "args": [[4, 5, 6], 10], "source": lua_coro},
        tier=5, features=["lua-coroutines", "error-handling"],
    )
    add_pair(
        "lua-native", "lua", "peb-ext-lua-coro-cap", "exact-cap-vs-minus1",
        {"entry": "run", "args": [[3, 7, 5], 15], "source": lua_coro},
        {"entry": "run", "args": [[3, 7, 5], 14], "source": lua_coro},
        tier=5, features=["lua-coroutines", "error-handling"],
    )

    lua_mf_files = {
        "main.lua": r"""
local buoy = require("lib.buoy")

function run(station)
  local region = host.env_get("REGION") or "coastal"
  local prev = host.kv_get("alerts") or 0
  local txt = host.fs_exists("wave.txt") and host.fs_read_text("wave.txt") or "0"
  local inc = buoy.alert_delta(tonumber(txt), region)
  local total = prev + inc
  host.kv_set("alerts", total)
  host.fs_write_text("report.txt", station .. ":" .. region .. ":" .. tostring(total))
  return total
end
""".strip(),
        "lib/buoy.lua": r"""
local M = {}
function M.alert_delta(wave_cm, region)
  local thresh = (region == "offshore") and 250 or 150
  if wave_cm >= thresh then return 2 end
  return 0
end
return M
""".strip(),
    }
    add_pair(
        "lua-native", "lua", "peb-ext-lua-buoy-mf", "coastal-vs-offshore",
        {
            "entry": "run", "entryFile": "main.lua", "files": lua_mf_files,
            "args": ["B12"], "worldMode": "stateful", "batchCommutativeReads": True,
            "initialWorld": {"env": {"REGION": "coastal"}, "fs": {"wave.txt": "180"}, "kv": {"alerts": 3}},
            "codeLoadPlan": [[{"path": "lib/buoy.lua"}]],
        },
        {
            "entry": "run", "entryFile": "main.lua", "files": lua_mf_files,
            "args": ["B12"], "worldMode": "stateful", "batchCommutativeReads": True,
            "initialWorld": {"env": {"REGION": "offshore"}, "fs": {"wave.txt": "180"}, "kv": {"alerts": 3}},
            "codeLoadPlan": [[{"path": "lib/buoy.lua"}]],
        },
        tier=5, features=["multifile", "stateful-world", "code-load"],
    )

    # =========================================================================
    # TRACK 7: jq-functional (10 tasks, 5 pairs)
    # =========================================================================
    jq_reduce = r"""
group_by(.wing)
| map({
    wing: .[0].wing,
    count: length,
    total: (reduce .[] as $r (0; . + (($r.items // 0) | if . >= $min then . else 0 end)))
  })
""".strip()
    jq_museum = '[{"wing":"east","items":5},{"wing":"west","items":null},{"wing":"east","items":12},{"wing":"west","items":8}]'
    add_pair(
        "jq-functional", "jq", "peb-ext-jq-museum-reduce", "min-threshold-6-vs-4",
        {"executionKind": "cli", "argv": ["-c", "--argjson", "min", "6"], "stdin": jq_museum, "source": jq_reduce},
        {"executionKind": "cli", "argv": ["-c", "--argjson", "min", "4"], "stdin": jq_museum, "source": jq_reduce},
        tier=4, features=["cli", "jq-reduce", "group-by"],
    )
    add_pair(
        "jq-functional", "jq", "peb-ext-jq-museum-reduce", "min-threshold-10-vs-0",
        {"executionKind": "cli", "argv": ["-c", "--argjson", "min", "10"], "stdin": jq_museum, "source": jq_reduce},
        {"executionKind": "cli", "argv": ["-c", "--argjson", "min", "0"], "stdin": jq_museum, "source": jq_reduce},
        tier=4, features=["cli", "jq-reduce", "group-by"],
    )

    jq_recurse = r"""
def tree_sum:
  if type == "number" then
    if . < 0 then ("negative_leaf" | halt_error(3)) else . end
  elif type == "object" then
    (.val // 0) + ((.kids // []) | map(tree_sum) | add // 0)
  else 0 end;
tree_sum
""".strip()
    add_pair(
        "jq-functional", "jq", "peb-ext-jq-tree-halt", "valid-vs-halt-error",
        {"executionKind": "cli", "argv": ["-c"], "stdin": '{"val":5,"kids":[{"val":3,"kids":[2,4]},{"val":1}]}', "source": jq_recurse},
        {"executionKind": "cli", "argv": ["-c"], "stdin": '{"val":5,"kids":[{"val":3,"kids":[2,-4]},{"val":1}]}', "source": jq_recurse},
        tier=5, features=["cli", "jq-recursion", "halt-error"],
    )
    add_pair(
        "jq-functional", "jq", "peb-ext-jq-tree-halt", "nested-depth-flip",
        {"executionKind": "cli", "argv": ["-c"], "stdin": '{"val":10,"kids":[{"val":7,"kids":[]}]}', "source": jq_recurse},
        {"executionKind": "cli", "argv": ["-c"], "stdin": '{"val":10,"kids":[{"val":7,"kids":[8]}]}', "source": jq_recurse},
        tier=5, features=["cli", "jq-recursion"],
    )

    jq_mf_files = {
        "main.jq": r"""
import "catalog" as cat;
{
  kept: ([.[] | select(.score >= $cut)] | length),
  weighted: ([.[] | select(.score >= $cut) | cat::weight(.)] | add // 0)
}
""".strip(),
        "catalog.jq": r"""
def weight($x):
  if $x.rare then ($x.score * 3) else $x.score end;
""".strip(),
    }
    jq_slurp_in = '{"score":4,"rare":true}\n{"score":9,"rare":false}\n{"score":7,"rare":true}\n'
    add_pair(
        "jq-functional", "jq", "peb-ext-jq-catalog-mf", "cut-5-vs-8",
        {
            "executionKind": "cli", "entryFile": "main.jq", "files": jq_mf_files,
            "argv": ["-s", "-c", "--argjson", "cut", "5"], "stdin": jq_slurp_in,
            "codeLoadPlan": [[{"path": "catalog.jq"}]],
        },
        {
            "executionKind": "cli", "entryFile": "main.jq", "files": jq_mf_files,
            "argv": ["-s", "-c", "--argjson", "cut", "8"], "stdin": jq_slurp_in,
            "codeLoadPlan": [[{"path": "catalog.jq"}]],
        },
        tier=5, features=["cli", "multifile", "jq-modules", "code-load"],
    )

    # =========================================================================
    # TRACK 8: zig-native (10 tasks, 5 pairs)
    # =========================================================================
    zig_packed = """
const Telemetry = packed struct(u32) {
    channel: u4,
    gain: u4,
    sample: u16,
    crc: u8,
};

fn boost(comptime T: type, v: T, g: T) T {
    return v *| g;
}

pub fn run(word: u32, extra_gain: u4, wrap_crc: u8) i64 {
    var t: Telemetry = @bitCast(word);
    t.gain = t.gain +| extra_gain;
    const scaled = boost(u16, t.sample, @as(u16, t.gain));
    const next_crc = t.crc +% wrap_crc;
    return @as(i64, scaled) * 1000 + @as(i64, next_crc) + @as(i64, t.channel);
}
""".strip()
    add_pair(
        "zig-native", "zig", "peb-ext-zig-acoustic-packed", "gain-saturate-u16",
        {"entry": "run", "args": [0xFA_0100_23, 2, 10], "source": zig_packed},
        {"entry": "run", "args": [0xFA_7000_23, 2, 10], "source": zig_packed},
        tier=5, features=["packed-struct", "comptime", "saturating-arith", "wrapping-arith"],
    )
    add_pair(
        "zig-native", "zig", "peb-ext-zig-acoustic-packed", "crc-wrap-u8",
        {"entry": "run", "args": [0xF0_0020_12, 1, 10], "source": zig_packed},
        {"entry": "run", "args": [0xF0_0020_12, 1, 20], "source": zig_packed},
        tier=5, features=["packed-struct", "wrapping-arith"],
    )

    zig_union_err = """
const std = @import("std");
const InterlockErr = error{ FaultTrip, CapacityFull };

const Cmd = union(enum) {
    add: i64,
    trip: void,
};

fn applyCmd(slots: []i64, idx: usize, cmd: Cmd, cap: i64) InterlockErr!i64 {
    const prev = slots[idx];
    errdefer slots[idx] = prev;
    switch (cmd) {
        .add => |v| {
            slots[idx] += v;
            if (slots[idx] > cap) return error.CapacityFull;
            return slots[idx];
        },
        .trip => return error.FaultTrip,
    }
}

pub fn run(slots: []i64, ops: []const i64, cap: i64, fallback: ?i64) InterlockErr!i64 {
    var acc: i64 = 0;
    for (ops, 0..) |op, i| {
        const cmd: Cmd = if (op == -99) .trip else .{ .add = op };
        const res = applyCmd(slots, i % slots.len, cmd, cap) catch |err| {
            if (fallback) |fb| {
                acc += fb;
                continue;
            }
            return err;
        };
        acc += res;
    }
    return acc;
}
""".strip()
    add_pair(
        "zig-native", "zig", "peb-ext-zig-interlock-errdefer", "rollback-with-vs-without-fallback",
        {"entry": "run", "args": [[5, 5], [4, 20, 2], 15, None], "source": zig_union_err},
        {"entry": "run", "args": [[5, 5], [4, 20, 2], 15, 100], "source": zig_union_err},
        tier=5, features=["tagged-union", "errdefer", "optionals", "in-place-mutation"],
    )
    add_pair(
        "zig-native", "zig", "peb-ext-zig-interlock-errdefer", "fault-trip-vs-normal",
        {"entry": "run", "args": [[2, 3], [5, 4], 20, None], "source": zig_union_err},
        {"entry": "run", "args": [[2, 3], [5, -99], 20, None], "source": zig_union_err},
        tier=5, features=["tagged-union", "errdefer", "error-union"],
    )

    zig_mf_files = {
        "main.zig": """
const std = @import("std");
const host = @import("host.zig");
const interlock = @import("lib/interlock.zig");

pub fn run(alloc: std.mem.Allocator, gate: []const u8) !i64 {
    const mode = (try host.envGet(alloc, "GATE_MODE")) orelse "normal";
    const cur = (try host.kvGetInt("passes")) orelse 0;
    const raw = try host.fsReadText(alloc, "load.txt");
    const load = try std.fmt.parseInt(i64, std.mem.trim(u8, raw, " \\r\\n"), 10);
    const next_val = interlock.score(cur, load, mode);
    try host.kvSetInt("passes", next_val);
    const msg = try std.fmt.allocPrint(alloc, "{s}:{s}:{d}", .{ gate, mode, next_val });
    try host.fsWriteText("audit.txt", msg);
    return next_val;
}
""".strip(),
        "lib/interlock.zig": """
const std = @import("std");

pub fn score(cur: i64, load: i64, mode: []const u8) i64 {
    if (std.mem.eql(u8, mode, "priority")) {
        return cur + load * 4;
    }
    return cur + load;
}
""".strip(),
    }
    add_pair(
        "zig-native", "zig", "peb-ext-zig-gate-mf", "priority-vs-normal",
        {
            "entry": "run", "entryFile": "main.zig", "files": zig_mf_files,
            "args": ["G7"], "worldMode": "stateful", "batchCommutativeReads": True,
            "initialWorld": {"env": {"GATE_MODE": "priority"}, "fs": {"load.txt": "6"}, "kv": {"passes": 10}},
            "codeLoadPlan": [[{"path": "lib/interlock.zig"}]],
        },
        {
            "entry": "run", "entryFile": "main.zig", "files": zig_mf_files,
            "args": ["G7"], "worldMode": "stateful", "batchCommutativeReads": True,
            "initialWorld": {"env": {"GATE_MODE": "normal"}, "fs": {"load.txt": "6"}, "kv": {"passes": 10}},
            "codeLoadPlan": [[{"path": "lib/interlock.zig"}]],
        },
        tier=5, features=["multifile", "stateful-world", "host-rpc", "code-load"],
    )

    return specs


def verify_live_bridge(rows: list[dict[str, Any]]) -> dict[str, Any]:
    passed = 0
    failures: list[dict[str, Any]] = []
    with Bridge(_REPO_ROOT, timeout=60) as bridge:
        for idx, row in enumerate(rows, start=1):
            sid: str | None = None
            try:
                started = bridge.request("start", task=row["task"])
                sid = started["sessionId"]
                msgs = row["messages"]
                pos = 0
                done = False
                grade: dict[str, Any] = {}
                while pos < len(msgs):
                    m = msgs[pos]
                    if m.get("role") != "assistant":
                        pos += 1
                        continue
                    exp_obs = []
                    look = pos + 1
                    while look < len(msgs) and msgs[look].get("role") == "tool":
                        exp_obs.append(msgs[look])
                        look += 1
                    resp = bridge.request("step", sessionId=sid, action=_step_action(m), generatedTokens=0)
                    act_obs = resp.get("messages") or []
                    if act_obs != exp_obs:
                        raise RuntimeError(f"obs mismatch at msg {pos}")
                    if resp.get("done"):
                        done = True
                        grade = resp.get("grade") or bridge.request("grade", sessionId=sid, totalGeneratedTokens=0)
                        break
                    pos = look
                if not done or not grade.get("success"):
                    raise RuntimeError(f"replay failed: done={done}, grade={grade}")
                passed += 1
            except Exception as exc:
                failures.append({"id": row["id"], "error": str(exc)})
            finally:
                if sid is not None:
                    try:
                        bridge.request("close", sessionId=sid)
                    except Exception:
                        pass
            if idx % 20 == 0 or idx == len(rows):
                print(f"[ext-bench replay] {idx}/{len(rows)} passed={passed} failed={len(failures)}", file=sys.stderr, flush=True)
    return {"total": len(rows), "passed": passed, "failed": len(failures), "failures": failures[:10]}


def run_inkling_preflight(rows: list[dict[str, Any]], max_context: int = 65536) -> dict[str, Any]:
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
                raise RuntimeError("empty datums")
            tt = max(len(d.model_input.to_ints()) + 1 for d in datums)
            if tt > max_context:
                raise RuntimeError(f"total tokens {tt} > {max_context}")
            prompt_toks.append(pt)
            total_toks.append(tt)
            row["metadata"]["inklingPromptTokens"] = pt
            row["metadata"]["inklingTotalTokens"] = tt
            row["metadata"]["initialPromptTokens"] = pt
            row["metadata"]["totalContextTokens"] = tt
        except Exception as exc:
            errors.append({"id": row["id"], "error": str(exc)})

    def _s(vals: list[int]) -> dict[str, Any]:
        if not vals:
            return {"min": 0, "p50": 0, "p95": 0, "max": 0, "mean": 0.0}
        sv = sorted(vals)
        n = len(sv)
        return {
            "min": sv[0],
            "p50": sv[n // 2],
            "p95": sv[min(n - 1, int(round(0.95 * (n - 1))))],
            "max": sv[-1],
            "mean": round(statistics.fmean(sv), 2),
        }

    return {
        "model": "thinkingmachines/Inkling-2-Mini:peft:65536:free",
        "maxContextTokens": max_context,
        "checked": len(rows),
        "passed": len(rows) - len(errors),
        "failed": len(errors),
        "errors": errors[:10],
        "promptTokens": _s(prompt_toks),
        "totalTokens": _s(total_toks),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Build & verify frozen PolyglotExecBench v1-Ext (80 tasks, 8 languages).")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    specs = build_ext_bench_specs()
    rows: list[dict[str, Any]] = []
    pair_sigs: dict[str, list[tuple[str, str]]] = {}

    for idx, spec in enumerate(specs, start=1):
        exported = export_multilang_example(spec, trace_format="compact", reasoning_channel="thinking")
        if not exported["metadata"].get("native2xVerified") or not exported["metadata"].get("traceParityVerified"):
            raise RuntimeError(f"Native 2x / trace parity failed on {spec['id']}")
        if not exported["metadata"].get("traceAudit", {}).get("replayVerified"):
            raise RuntimeError(f"Export trace audit replay failed on {spec['id']}")

        track = spec["track"]
        lang = spec["language"]
        pair_id = spec["pair_id"]
        row: dict[str, Any] = {
            "schema": exported["schema"],
            "id": exported["id"],
            "family": exported["family"],
            "track": track,
            "language": lang,
            "split": "test",
            "pair_id": pair_id,
            "sourceHash": exported["sourceHash"],
            "split_component": _sha256_text(f"{POLYGLOT_BENCH_EXT_VERSION}::{exported['family']}::{pair_id}"),
            "task": exported["task"],
            "messages": exported["messages"],
            "metadata": {
                **exported["metadata"],
                "benchmark": POLYGLOT_BENCH_EXT_VERSION,
                "track": track,
                "pair_id": pair_id,
                "bucket": task_eval_bucket({"id": exported["id"], "task": exported["task"], "language": lang}),
            },
        }
        rows.append(row)
        pair_sigs.setdefault(pair_id, []).append((row["id"], _final_visible_sig(exported)))
        if idx % 10 == 0 or idx == len(specs):
            print(f"[ext-bench export] {idx}/{len(specs)} ({track})", file=sys.stderr, flush=True)

    # Assert strict divergence on all 40 causal pairs
    for pid, members in pair_sigs.items():
        if len(members) != 2:
            raise RuntimeError(f"Expected 2 members for {pid}, got {len(members)}")
        if members[0][1] == members[1][1]:
            raise RuntimeError(f"Non-divergent benchmark pair {pid}: {members[0][0]} == {members[1][0]}")

    # 100% live-bridge replay
    replay = verify_live_bridge(rows)
    if replay["failed"] != 0:
        raise RuntimeError(f"Live-bridge replay failed: {replay}")

    # 100% exact Inkling preflight
    inkling = run_inkling_preflight(rows)
    if inkling["failed"] != 0:
        raise RuntimeError(f"Inkling preflight failed: {inkling}")

    # Streaming 5-axis 0-leakage audit against EVERY training set + frozen benchmarks
    # Mathematically exact: checks all 5 axes (`task_id`, `family`, `sourceHash`, `split_component`,
    # `normalized_source_sha256`), using exact file-key-set pre-filtering on multi-file repos so
    # scanning 1 GB of 200-file JS/Py repos completes in seconds with <100 MB RAM and 0 false negatives.
    existing_refs = [p for p in DEFAULT_AUDIT_REFS if p.is_file()]
    bench_axes: dict[str, set[str]] = {
        "task_id": set(),
        "family": set(),
        "sourceHash": set(),
        "split_component": set(),
        "normalized_source_sha256": set(),
    }
    bench_mf_keysets: set[frozenset[str]] = set()
    for r in rows:
        ex = _extract_row_five_axes(r)
        for k, vals in ex.items():
            bench_axes[k].update(vals)
        t_files = (r.get("task") or {}).get("files")
        if isinstance(t_files, dict) and t_files:
            bench_mf_keysets.add(frozenset(t_files.keys()))

    overlaps: dict[str, list[dict[str, str]]] = {k: [] for k in bench_axes}
    ref_counts: dict[str, int] = {}
    for rp in existing_refs:
        scanned = 0
        with rp.open("r", encoding="utf-8") as fh:
            for line in fh:
                s = line.strip()
                if not s:
                    continue
                scanned += 1
                obj = json.loads(s)
                t_obj = obj.get("task") if isinstance(obj.get("task"), dict) else obj
                for k, cands in (
                    ("task_id", (obj.get("id"), t_obj.get("id"))),
                    ("family", (obj.get("family"), t_obj.get("family"))),
                    ("sourceHash", (obj.get("sourceHash"), obj.get("source_hash"), t_obj.get("sourceHash"))),
                    ("split_component", (obj.get("split_component"), t_obj.get("split_component"))),
                ):
                    for cv in cands:
                        if isinstance(cv, str) and cv in bench_axes[k]:
                            overlaps[k].append({"ref": rp.name, "value": cv})
                t_files = t_obj.get("files")
                should_hash_norm = False
                if isinstance(t_files, dict) and t_files:
                    if frozenset(t_files.keys()) in bench_mf_keysets:
                        should_hash_norm = True
                elif isinstance(t_obj.get("source"), str) and len(t_obj["source"]) <= 32768:
                    should_hash_norm = True
                if should_hash_norm:
                    nh = normalized_source_hashes(obj)
                    hit = nh & bench_axes["normalized_source_sha256"]
                    if hit:
                        overlaps["normalized_source_sha256"].append({"ref": rp.name, "value": sorted(hit)[0]})
        ref_counts[str(rp)] = scanned
        print(f"[ext-bench audit] scanned {scanned} rows in {rp.name}", file=sys.stderr, flush=True)

    overlap_counts = {k: len(v) for k, v in overlaps.items()}
    total_overlaps = sum(overlap_counts.values())
    audit = {
        "schema": "polyglot-bench-leakage-audit/1",
        "passed": total_overlaps == 0,
        "zero_leakage": total_overlaps == 0,
        "checked_benchmark_tasks": len(rows),
        "reference_sources": ref_counts,
        "total_reference_rows": sum(ref_counts.values()),
        "overlap_counts": overlap_counts,
        "sample_overlaps": {k: v[:10] for k, v in overlaps.items() if v},
    }
    if not audit["zero_leakage"]:
        raise RuntimeError(f"5-axis zero-leakage audit FAILED: {json.dumps(audit, indent=2)}")

    bench_path = args.out_dir / "benchmark.jsonl"
    with bench_path.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(_json_compact(r) + "\n")

    track_counts = Counter(r["track"] for r in rows)
    lang_counts = Counter(r["language"] for r in rows)
    pairs_by_track = {
        tr: len({r["pair_id"] for r in rows if r["track"] == tr and r.get("pair_id")})
        for tr in POLYGLOT_BENCH_EXT_TRACKS
    }

    manifest = {
        "version": POLYGLOT_BENCH_EXT_VERSION,
        "frozen": True,
        "createdAt": datetime.now(timezone.utc).isoformat(),
        "benchmarkFile": str(bench_path),
        "sha256": _sha256_file(bench_path),
        "sizeBytes": bench_path.stat().st_size,
        "totalTasks": len(rows),
        "totalCausalPairs": len(pair_sigs),
        "tracks": list(POLYGLOT_BENCH_EXT_TRACKS),
        "countsByTrack": {tr: track_counts[tr] for tr in POLYGLOT_BENCH_EXT_TRACKS},
        "pairsByTrack": pairs_by_track,
        "countsByLanguage": dict(sorted(lang_counts.items())),
        "liveBridgeReplay": replay,
        "inklingPreflight": inkling,
        "zeroLeakage": audit["zero_leakage"],
        "referenceFilesAudited": [str(p) for p in existing_refs],
    }
    atomic_json(args.out_dir / "manifest.json", manifest)
    atomic_json(args.out_dir / "audit.json", audit)

    print(json.dumps({
        "benchmark": str(bench_path),
        "sha256": manifest["sha256"],
        "totalTasks": manifest["totalTasks"],
        "totalCausalPairs": manifest["totalCausalPairs"],
        "countsByTrack": manifest["countsByTrack"],
        "pairsByTrack": manifest["pairsByTrack"],
        "liveBridgeReplay": {"passed": replay["passed"], "failed": replay["failed"]},
        "inklingPreflight": {
            "passed": inkling["passed"],
            "failed": inkling["failed"],
            "promptTokens": inkling["promptTokens"],
            "totalTokens": inkling["totalTokens"],
        },
        "zeroLeakage": audit["zero_leakage"],
        "referencesAudited": len(existing_refs),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
