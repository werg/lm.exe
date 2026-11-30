#!/usr/bin/env python3
"""Wave 22 — Real-OSS Dafny 4 (v4.11.0) Corpus & Disjoint `FormalExecBench v1` Builder.

Train (`wave22-formal-oss`, 6 repos x 4 tasks = 24 tasks, 12 divergent causal pairs, 4 handovers):
  1. dafny-lang/libraries                                (Verified MergeSort & BinarySearch)       [4 tasks, 2 pairs]
  2. monadius/dafny_examples                             (Verified GCD & Integer Factorization)    [4 tasks, 2 pairs, handover on pair 2]
  3. Consensys/dafny-sc-fmics                            (Verified ERC-20 Token Contract & Gas)    [4 tasks, 2 pairs]
  4. lemmy/lets-prove-blocking-queue                     (Verified Non-Blocking Bounded Queue)     [4 tasks, 2 pairs, handover on pair 2]
  5. wiegerw/minimax                                     (Verified Game-Tree Minimax Algorithm)    [4 tasks, 2 pairs]
  6. stefanzetzsche/dafny-well-behaved-coalgebraic-semantics (Verified Coalgebraic Regex Automata) [4 tasks, 2 pairs]

Disjoint Held-Out Eval (`formal-exec-bench-v1`, 3 repos x 4 tasks = 12 tasks, 6 pairs):
  7. Consensys/WrappedEther.dfy                          (Verified WETH9 Smart Contract Model)     [4 tasks, 2 pairs]
  8. guimath/BPTree-verif                                (Verified B+ Tree Leaf Node Operations)   [4 tasks, 2 pairs]
  9. namin/dafny-sandbox                                 (Verified DPLL SAT Solver & Imp AST Opt)  [4 tasks, 2 pairs]
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
_TOOLS_DIR = str(_REPO_ROOT / "tools")
_TRAINING_DIR = str(_REPO_ROOT / "training")
for _p in (_TOOLS_DIR, _TRAINING_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from wave22_oss_lib import (  # noqa: E402
    EVAL_SHARDS_DIR,
    TRAIN_SHARDS_DIR,
    WAVE22_EVAL_NAME,
    WAVE22_TRAIN_NAME,
    clone_oss_repo,
    export_real_io_pair,
    read_oss_files,
    verify_dafny_files,
    write_shard,
)

TRACK_TRAIN = "dafny-formal-oss"
TRACK_EVAL = "formal-exec-bench-dafny"


HOST_EXT_PY = r'''import os
import urllib.error
import urllib.request
import _dafny


def _to_str(s):
    return s.VerbatimString(False) if hasattr(s, "VerbatimString") else str(s)


class default__:
    @staticmethod
    def GetEnv(key):
        return _dafny.SeqWithoutIsStrInference(os.environ.get(_to_str(key), ""))

    @staticmethod
    def HttpRequest(base_url, method, path, payload):
        url = _to_str(base_url).rstrip("/") + _to_str(path)
        m = _to_str(method)
        p = _to_str(payload)
        data = p.encode("utf-8") if p else None
        headers = {"Content-Type": "application/json"} if p else {}
        req = urllib.request.Request(url, data=data, method=m, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=10) as resp:
                body = resp.read().decode("utf-8", errors="replace")
                return (int(resp.status), _dafny.SeqWithoutIsStrInference(body))
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", errors="replace") if e.fp else ""
            return (int(e.code), _dafny.SeqWithoutIsStrInference(body))

    @staticmethod
    def RemoveIfExists(path):
        p = _to_str(path)
        if os.path.exists(p):
            os.remove(p)

    @staticmethod
    def EnsureDir(path):
        d = os.path.dirname(_to_str(path))
        if d:
            os.makedirs(d, exist_ok=True)
'''


APP_HOST_DFY = r'''module {:extern "host_ext"} HostExt {
  method {:extern} GetEnv(key: string) returns (val: string)
  method {:extern} HttpRequest(baseUrl: string, meth: string, path: string, payload: string) returns (status: int, body: string)
  method {:extern} RemoveIfExists(path: string)
  method {:extern} EnsureDir(path: string)
}

module AppHost {
  import HostExt
  import Std.FileIO

  function BytesToStr(bs: seq<bv8>): string {
    seq(|bs|, i requires 0 <= i < |bs| => bs[i] as char)
  }

  function StrToBytes(s: string): seq<bv8> {
    seq(|s|, i requires 0 <= i < |s| => (s[i] as int % 256) as bv8)
  }

  function IsWs(c: char): bool {
    c == ' ' || c == '\t' || c == '\n' || c == '\r'
  }

  function Trim(s: string): string {
    if |s| == 0 then ""
    else if IsWs(s[0]) then Trim(s[1..])
    else if IsWs(s[|s| - 1]) then Trim(s[..|s| - 1])
    else s
  }

  function SplitByChar(s: string, sep: char): seq<string> {
    SplitByCharAcc(s, sep, "", [])
  }

  function SplitByCharAcc(s: string, sep: char, cur: string, acc: seq<string>): seq<string>
    decreases |s|
  {
    if |s| == 0 then acc + [cur]
    else if s[0] == sep then SplitByCharAcc(s[1..], sep, "", acc + [cur])
    else SplitByCharAcc(s[1..], sep, cur + [s[0]], acc)
  }

  function NonEmptyLines(s: string): seq<string> {
    FilterNonEmpty(SplitByChar(s, '\n'))
  }

  function FilterNonEmpty(xs: seq<string>): seq<string> {
    if |xs| == 0 then []
    else
      var t := Trim(xs[0]);
      (if |t| > 0 then [t] else []) + FilterNonEmpty(xs[1..])
  }

  function ParseNatAcc(s: string, acc: int): int
    decreases |s|
  {
    if |s| == 0 then acc
    else if '0' <= s[0] <= '9' then ParseNatAcc(s[1..], acc * 10 + (s[0] as int - '0' as int))
    else acc
  }

  function ParseInt(raw: string): int {
    var s := Trim(raw);
    if |s| == 0 then 0
    else if s[0] == '-' then -ParseNatAcc(s[1..], 0)
    else if s[0] == '+' then ParseNatAcc(s[1..], 0)
    else ParseNatAcc(s, 0)
  }

  function NatToStr(n: nat): string {
    if n < 10 then [('0' as int + n) as char]
    else NatToStr(n / 10) + [('0' as int + (n % 10)) as char]
  }

  function IntToStr(n: int): string {
    if n < 0 then "-" + NatToStr(-n)
    else NatToStr(n)
  }

  method ReadText(path: string) returns (txt: string) {
    var r := FileIO.ReadBytesFromFile(path);
    txt := if r.Success? then BytesToStr(r.value) else "";
  }

  method WriteText(path: string, content: string) {
    HostExt.EnsureDir(path);
    var _ := FileIO.WriteBytesToFile(path, StrToBytes(content));
  }

  method HttpGetRetry(baseUrl: string, path: string, maxTries: int) returns (status: int, body: string, tries: int) {
    var cap := if maxTries < 1 then 1 else maxTries;
    tries := 0;
    status := 0;
    body := "";
    while tries < cap {
      tries := tries + 1;
      status, body := HostExt.HttpRequest(baseUrl, "GET", path, "");
      if status != 503 && status != 429 {
        return;
      }
    }
  }
}
'''


def _mk_dafny_task(
    *,
    tid: str,
    family: str,
    files: dict[str, str],
    argv: list[str],
    initial_world: dict[str, Any],
    http_fixtures: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    t: dict[str, Any] = {
        "id": tid,
        "family": family,
        "language": "dafny",
        "executionKind": "cli",
        "worldMode": "stateful",
        "realIo": True,
        "batchCommutativeReads": True,
        "files": files,
        "entryFile": "src/Main.dfy",
        "argv": argv,
        "stdin": "",
        "initialWorld": initial_world,
        "timeoutMs": 30000,
    }
    if http_fixtures:
        t["httpFixtures"] = http_fixtures
    return t


# ---------------------------------------------------------------------------
# Train 1: dafny-lang/libraries (MergeSort + BinarySearch)
# ---------------------------------------------------------------------------
MAIN_LIBS = r'''include "../vendor/Collections/Sequences/MergeSort.dfy"
include "../vendor/Collections/Arrays/BinarySearch.dfy"
include "AppHost.dfy"

function ParseIntSeq(raw: string): seq<int> {
  var lines := AppHost.NonEmptyLines(raw);
  seq(|lines|, i requires 0 <= i < |lines| => AppHost.ParseInt(lines[i]))
}

function JoinInts(xs: seq<int>): string {
  if |xs| == 0 then ""
  else if |xs| == 1 then AppHost.IntToStr(xs[0])
  else AppHost.IntToStr(xs[0]) + "," + JoinInts(xs[1..])
}

method Main(args: seq<string>) {
  var tag := if |args| > 1 then args[1] else "b1";
  var target := if |args| > 2 then AppHost.ParseInt(args[2]) else 10;
  var baseUrl := HostExt.GetEnv("API_BASE_URL");
  if |baseUrl| == 0 { baseUrl := "http://api.local"; }
  var retryStr := HostExt.GetEnv("MAX_RETRIES");
  var maxRetries := if |retryStr| > 0 then AppHost.ParseInt(retryStr) else 2;

  AppHost.WriteText("locks/sort.lock", "1");
  var locTxt := AppHost.ReadText("config/scores.txt");
  var st, bd, tries := AppHost.HttpGetRetry(baseUrl, "/v1/sort-batch?tag=" + tag, maxRetries);
  if st != 200 {
    HostExt.RemoveIfExists("locks/sort.lock");
    print "DFY_LIBS err=", st, " tries=", tries, "\n";
    return;
  }

  var combined := ParseIntSeq(locTxt) + ParseIntSeq(bd);
  var sorted := Seq.MergeSort.MergeSortBy(combined, (x: int, y: int) => x <= y);
  var arr := new int[|sorted|](i requires 0 <= i < |sorted| => sorted[i]);
  var found := BinarySearch.BinarySearch(arr, target, (x: int, y: int) => x < y);
  var idxStr := if found.Some? then AppHost.IntToStr(found.value) else "-1";
  var joined := JoinInts(sorted);
  var report := "tag=" + tag + "\ncount=" + AppHost.IntToStr(|sorted|) + "\nsorted=" + joined + "\ntarget=" + AppHost.IntToStr(target) + "\nidx=" + idxStr + "\n";
  AppHost.WriteText("out/search_report.txt", report);
  var _, _ := HostExt.HttpRequest(baseUrl, "POST", "/v1/sort-ack", "{\"tag\":\"" + tag + "\",\"idx\":" + idxStr + ",\"count\":" + AppHost.IntToStr(|sorted|) + "}");
  HostExt.RemoveIfExists("locks/sort.lock");
  print "DFY_LIBS tag=", tag, " count=", |sorted|, " idx=", idxStr, " tries=", tries, "\n";
}
'''

# ---------------------------------------------------------------------------
# Train 2: monadius/dafny_examples (Gcd + Factors)
# ---------------------------------------------------------------------------
MAIN_MONADIUS = r'''include "../vendor/lib/math/Gcd.dfy"
include "../vendor/lib/math/Factors.dfy"
include "AppHost.dfy"

function JoinInts(xs: seq<int>): string {
  if |xs| == 0 then ""
  else if |xs| == 1 then AppHost.IntToStr(xs[0])
  else AppHost.IntToStr(xs[0]) + "," + JoinInts(xs[1..])
}

method Main(args: seq<string>) {
  var job := if |args| > 1 then args[1] else "m1";
  var baseUrl := HostExt.GetEnv("API_BASE_URL");
  if |baseUrl| == 0 { baseUrl := "http://api.local"; }
  var retryStr := HostExt.GetEnv("MAX_RETRIES");
  var maxRetries := if |retryStr| > 0 then AppHost.ParseInt(retryStr) else 2;

  AppHost.WriteText("locks/math.lock", "1");
  var locTxt := AppHost.ReadText("config/pairs.txt");
  var st, bd, tries := AppHost.HttpGetRetry(baseUrl, "/v1/math-job?id=" + job, maxRetries);
  if st != 200 {
    HostExt.RemoveIfExists("locks/math.lock");
    print "DFY_MATH err=", st, " tries=", tries, "\n";
    return;
  }

  var lines := AppHost.NonEmptyLines(locTxt);
  var gcdSum := 0;
  var i := 0;
  while i < |lines| {
    var parts := AppHost.SplitByChar(lines[i], ',');
    if |parts| >= 2 {
      var a := AppHost.ParseInt(parts[0]);
      var b := AppHost.ParseInt(parts[1]);
      gcdSum := gcdSum + Gcd(a, b);
    }
    i := i + 1;
  }

  var n := AppHost.ParseInt(bd);
  var facs := if n > 0 then FactorsModule.AllFactors(n) else [];
  var fStr := JoinInts(facs);
  var report := "job=" + job + "\ngcd_sum=" + AppHost.IntToStr(gcdSum) + "\nn=" + AppHost.IntToStr(n) + "\nfactors=" + fStr + "\n";
  AppHost.WriteText("out/math_report.txt", report);
  var _, _ := HostExt.HttpRequest(baseUrl, "POST", "/v1/math-ack", "{\"job\":\"" + job + "\",\"gcd_sum\":" + AppHost.IntToStr(gcdSum) + ",\"nfac\":" + AppHost.IntToStr(|facs|) + "}");
  HostExt.RemoveIfExists("locks/math.lock");
  print "DFY_MATH job=", job, " gcd_sum=", gcdSum, " n=", n, " nfac=", |facs|, " tries=", tries, "\n";
}
'''

# ---------------------------------------------------------------------------
# Train 3: Consensys/dafny-sc-fmics (Token contract)
# ---------------------------------------------------------------------------
MAIN_FMICS = r'''include "../vendor/token/token.dfy"
include "AppHost.dfy"

method Main(args: seq<string>) {
  var epoch := if |args| > 1 then args[1] else "ep1";
  var gasBudget := if |args| > 2 then AppHost.ParseInt(args[2]) else 20;
  var baseUrl := HostExt.GetEnv("API_BASE_URL");
  if |baseUrl| == 0 { baseUrl := "http://api.local"; }
  var retryStr := HostExt.GetEnv("MAX_RETRIES");
  var maxRetries := if |retryStr| > 0 then AppHost.ParseInt(retryStr) else 2;

  AppHost.WriteText("locks/token.lock", "1");
  var mintTxt := AppHost.ReadText("config/mint.txt");
  var st, bd, tries := AppHost.HttpGetRetry(baseUrl, "/v1/token-txs?epoch=" + epoch, maxRetries);
  if st != 200 {
    HostExt.RemoveIfExists("locks/token.lock");
    print "DFY_TOKEN err=", st, " tries=", tries, "\n";
    return;
  }

  var minter := new UserAccount(0);
  var alice := new UserAccount(0);
  var bob := new UserAccount(0);
  var carol := new UserAccount(0);
  var tok := new Token(Msg(minter, 0));
  var gas: nat := if gasBudget > 0 then gasBudget as nat else 10;

  var mLines := AppHost.NonEmptyLines(mintTxt);
  var i := 0;
  while i < |mLines| {
    var ps := AppHost.SplitByChar(mLines[i], '=');
    if |ps| >= 2 && gas >= 1 {
      var who := AppHost.Trim(ps[0]);
      var amt := AppHost.ParseInt(ps[1]);
      if amt >= 0 {
        var acct := if who == "alice" then alice else if who == "bob" then bob else carol;
        gas := tok.mint(acct, amt as uint256, Msg(minter, 0), gas);
      }
    }
    i := i + 1;
  }

  var tLines := AppHost.NonEmptyLines(bd);
  var okTx := 0;
  var skipTx := 0;
  var j := 0;
  while j < |tLines| {
    var ps := AppHost.SplitByChar(tLines[j], ':');
    if |ps| >= 3 && gas >= 1 {
      var fromName := AppHost.Trim(ps[0]);
      var toName := AppHost.Trim(ps[1]);
      var amt := AppHost.ParseInt(ps[2]);
      var src := if fromName == "alice" then alice else if fromName == "bob" then bob else carol;
      var dst := if toName == "alice" then alice else if toName == "bob" then bob else carol;
      if amt >= 0 && src in tok.balances && tok.balances[src] >= amt as uint256 {
        gas := tok.transfer(src, dst, amt as uint256, Msg(src, 0), gas);
        okTx := okTx + 1;
      } else {
        skipTx := skipTx + 1;
      }
    }
    j := j + 1;
  }

  var bA := if alice in tok.balances then tok.balances[alice] as int else 0;
  var bB := if bob in tok.balances then tok.balances[bob] as int else 0;
  var bC := if carol in tok.balances then tok.balances[carol] as int else 0;
  var report := "epoch=" + epoch + "\nalice=" + AppHost.IntToStr(bA) + "\nbob=" + AppHost.IntToStr(bB) + "\ncarol=" + AppHost.IntToStr(bC) + "\ngas=" + AppHost.IntToStr(gas) + "\nok=" + AppHost.IntToStr(okTx) + "\nskip=" + AppHost.IntToStr(skipTx) + "\n";
  AppHost.WriteText("out/ledger.txt", report);
  var _, _ := HostExt.HttpRequest(baseUrl, "POST", "/v1/token-ack", "{\"epoch\":\"" + epoch + "\",\"ok\":" + AppHost.IntToStr(okTx) + ",\"gas\":" + AppHost.IntToStr(gas) + "}");
  HostExt.RemoveIfExists("locks/token.lock");
  print "DFY_TOKEN epoch=", epoch, " alice=", bA, " bob=", bB, " carol=", bC, " gas=", gas, " tries=", tries, "\n";
}
'''

# ---------------------------------------------------------------------------
# Train 4: lemmy/lets-prove-blocking-queue (ProdCons bounded queue)
# ---------------------------------------------------------------------------
MAIN_QUEUE = r'''include "../vendor/prod-cons.dfy"
include "AppHost.dfy"

module ConcreteProdCons refines ProdCons {
  type Process = int
  type T = string
}

function JoinStrs(xs: seq<string>): string {
  if |xs| == 0 then ""
  else if |xs| == 1 then xs[0]
  else xs[0] + "," + JoinStrs(xs[1..])
}

method Main(args: seq<string>) {
  var ch := if |args| > 1 then args[1] else "q1";
  var cap := if |args| > 2 then AppHost.ParseInt(args[2]) else 3;
  var baseUrl := HostExt.GetEnv("API_BASE_URL");
  if |baseUrl| == 0 { baseUrl := "http://api.local"; }
  var retryStr := HostExt.GetEnv("MAX_RETRIES");
  var maxRetries := if |retryStr| > 0 then AppHost.ParseInt(retryStr) else 2;

  AppHost.WriteText("locks/queue.lock", "1");
  var initTxt := AppHost.ReadText("config/queue.txt");
  var st, bd, tries := AppHost.HttpGetRetry(baseUrl, "/v1/queue-ops?ch=" + ch, maxRetries);
  if st != 200 {
    HostExt.RemoveIfExists("locks/queue.lock");
    print "DFY_QUEUE err=", st, " tries=", tries, "\n";
    return;
  }

  var maxSz: nat := if cap >= 1 then cap as nat else 1;
  var q := new ConcreteProdCons.ProdCons({1, 2}, maxSz);
  var seedLines := AppHost.NonEmptyLines(initTxt);
  var i := 0;
  while i < |seedLines| {
    if q.putEnabled(1) {
      q.put(1, seedLines[i]);
    }
    i := i + 1;
  }

  var ops := AppHost.NonEmptyLines(bd);
  var puts := 0;
  var gets := 0;
  var blocked := 0;
  var j := 0;
  while j < |ops| {
    var ps := AppHost.SplitByChar(ops[j], ':');
    if |ps| >= 2 {
      var op := AppHost.Trim(ps[0]);
      var pid := AppHost.ParseInt(ps[1]);
      if op == "PUT" && |ps| >= 3 {
        if q.putEnabled(pid) {
          q.put(pid, AppHost.Trim(ps[2]));
          puts := puts + 1;
        } else {
          blocked := blocked + 1;
        }
      } else if op == "GET" {
        if q.getEnabled(pid) {
          q.get(pid);
          gets := gets + 1;
        } else {
          blocked := blocked + 1;
        }
      }
    }
    j := j + 1;
  }

  var bufStr := JoinStrs(q.buffer);
  var report := "ch=" + ch + "\ncap=" + AppHost.IntToStr(maxSz) + "\nputs=" + AppHost.IntToStr(puts) + "\ngets=" + AppHost.IntToStr(gets) + "\nblocked=" + AppHost.IntToStr(blocked) + "\nbuf=" + bufStr + "\n";
  AppHost.WriteText("out/queue_state.txt", report);
  var _, _ := HostExt.HttpRequest(baseUrl, "POST", "/v1/queue-ack", "{\"ch\":\"" + ch + "\",\"size\":" + AppHost.IntToStr(|q.buffer|) + ",\"blocked\":" + AppHost.IntToStr(blocked) + "}");
  HostExt.RemoveIfExists("locks/queue.lock");
  print "DFY_QUEUE ch=", ch, " size=", |q.buffer|, " puts=", puts, " gets=", gets, " blocked=", blocked, " tries=", tries, "\n";
}
'''

# ---------------------------------------------------------------------------
# Train 5: wiegerw/minimax (Verified Game Tree Minimax)
# ---------------------------------------------------------------------------
MAIN_MINIMAX = r'''include "../vendor/minimax.dfy"
include "AppHost.dfy"

import opened Definitions
import opened MinimaxModule

function ClampBounded(x: int): bounded_int {
  if x > INFINITY then INFINITY
  else if x < -INFINITY then -INFINITY
  else x
}

function ParseBoundedSeq(raw: string): seq<bounded_int> {
  var ls := AppHost.NonEmptyLines(raw);
  seq(|ls|, i requires 0 <= i < |ls| => ClampBounded(AppHost.ParseInt(ls[i])))
}

method Main(args: seq<string>) {
  var matchId := if |args| > 1 then args[1] else "g1";
  var rootSide := if |args| > 2 then args[2] else "white";
  var baseUrl := HostExt.GetEnv("API_BASE_URL");
  if |baseUrl| == 0 { baseUrl := "http://api.local"; }
  var retryStr := HostExt.GetEnv("MAX_RETRIES");
  var maxRetries := if |retryStr| > 0 then AppHost.ParseInt(retryStr) else 2;

  AppHost.WriteText("locks/game.lock", "1");
  var locTxt := AppHost.ReadText("config/leaves.txt");
  var st, bd, tries := AppHost.HttpGetRetry(baseUrl, "/v1/game-leaves?match=" + matchId, maxRetries);
  if st != 200 {
    HostExt.RemoveIfExists("locks/game.lock");
    print "DFY_MINIMAX err=", st, " tries=", tries, "\n";
    return;
  }

  var leftVals := ParseBoundedSeq(locTxt);
  var rightVals := ParseBoundedSeq(bd);
  var leftLeaves := seq(|leftVals|, i requires 0 <= i < |leftVals| => Node_(leftVals[i], Color.White, []));
  var rightLeaves := seq(|rightVals|, i requires 0 <= i < |rightVals| => Node_(rightVals[i], Color.White, []));
  var b1 := Node_(0, Color.Black, leftLeaves);
  var b2 := Node_(0, Color.Black, rightLeaves);
  var rColor := if rootSide == "black" then Color.Black else Color.White;
  var root := Node_(0, rColor, [b1, b2]);

  var algo := new MinimaxAlgorithm();
  var fullVal := algo.Minimax(root);
  var truncNode := truncate_at_depth(root, 1);
  var truncVal := algo.Minimax(truncNode);
  var report := "match=" + matchId + "\nside=" + rootSide + "\nminimax=" + AppHost.IntToStr(fullVal) + "\ntrunc1=" + AppHost.IntToStr(truncVal) + "\n";
  AppHost.WriteText("out/minimax.txt", report);
  var _, _ := HostExt.HttpRequest(baseUrl, "POST", "/v1/game-ack", "{\"match\":\"" + matchId + "\",\"minimax\":" + AppHost.IntToStr(fullVal) + "}");
  HostExt.RemoveIfExists("locks/game.lock");
  print "DFY_MINIMAX match=", matchId, " side=", rootSide, " val=", fullVal, " trunc1=", truncVal, " tries=", tries, "\n";
}
'''

# ---------------------------------------------------------------------------
# Train 6: stefanzetzsche/dafny-well-behaved-coalgebraic-semantics
# ---------------------------------------------------------------------------
MAIN_COALG = r'''include "../vendor/Semantics.dfy"
include "AppHost.dfy"

function BuildRegex(spec: string): Expressions.Exp<char> {
  if spec == "a_star_b" then
    Expressions.Comp(Expressions.Star(Expressions.Char('a')), Expressions.Char('b'))
  else if spec == "ab_or_c" then
    Expressions.Plus(Expressions.Comp(Expressions.Char('a'), Expressions.Char('b')), Expressions.Char('c'))
  else if spec == "xy_star" then
    Expressions.Star(Expressions.Comp(Expressions.Char('x'), Expressions.Char('y')))
  else
    Expressions.Comp(Expressions.Char('a'), Expressions.Star(Expressions.Plus(Expressions.Char('b'), Expressions.Char('c'))))
}

function RunLang(L: Languages.Lang<char>, w: string): bool
  decreases |w|
{
  if |w| == 0 then L.eps
  else RunLang(L.delta(w[0]), w[1..])
}

method Main(args: seq<string>) {
  var rule := if |args| > 1 then args[1] else "r1";
  var baseUrl := HostExt.GetEnv("API_BASE_URL");
  if |baseUrl| == 0 { baseUrl := "http://api.local"; }
  var retryStr := HostExt.GetEnv("MAX_RETRIES");
  var maxRetries := if |retryStr| > 0 then AppHost.ParseInt(retryStr) else 2;

  AppHost.WriteText("locks/regex.lock", "1");
  var rawSpec := AppHost.ReadText("config/regex.txt");
  var specTxt := AppHost.Trim(rawSpec);
  var st, bd, tries := AppHost.HttpGetRetry(baseUrl, "/v1/regex-words?rule=" + rule, maxRetries);
  if st != 200 {
    HostExt.RemoveIfExists("locks/regex.lock");
    print "DFY_COALG err=", st, " tries=", tries, "\n";
    return;
  }

  var re := BuildRegex(specTxt);
  var opL := Semantics.Operational(re);
  var denL := Semantics.Denotational(re);
  var words := AppHost.NonEmptyLines(bd);
  var matched := 0;
  var agreed := 0;
  var linesOut := "rule=" + rule + "\nspec=" + specTxt + "\n";
  var i := 0;
  while i < |words| {
    var w := words[i];
    var mOp := RunLang(opL, w);
    var mDen := RunLang(denL, w);
    if mOp { matched := matched + 1; }
    if mOp == mDen { agreed := agreed + 1; }
    linesOut := linesOut + w + ":" + (if mOp then "ACCEPT" else "REJECT") + "\n";
    i := i + 1;
  }

  AppHost.WriteText("out/regex_match.txt", linesOut);
  var _, _ := HostExt.HttpRequest(baseUrl, "POST", "/v1/regex-ack", "{\"rule\":\"" + rule + "\",\"matched\":" + AppHost.IntToStr(matched) + ",\"agreed\":" + AppHost.IntToStr(agreed) + "}");
  HostExt.RemoveIfExists("locks/regex.lock");
  print "DFY_COALG rule=", rule, " spec=", specTxt, " matched=", matched, " agreed=", agreed, "/", |words|, " tries=", tries, "\n";
}
'''

# ---------------------------------------------------------------------------
# Held-Out Eval 1: Consensys/WrappedEther.dfy
# ---------------------------------------------------------------------------
MAIN_WETH = r'''include "../vendor/WrappedEtherModel.dfy"
include "AppHost.dfy"

method Main(args: seq<string>) {
  var blk := if |args| > 1 then args[1] else "b100";
  var baseUrl := HostExt.GetEnv("API_BASE_URL");
  if |baseUrl| == 0 { baseUrl := "http://api.local"; }
  var retryStr := HostExt.GetEnv("MAX_RETRIES");
  var maxRetries := if |retryStr| > 0 then AppHost.ParseInt(retryStr) else 2;

  AppHost.WriteText("locks/weth.lock", "1");
  var depTxt := AppHost.ReadText("config/deposits.txt");
  var st, bd, tries := AppHost.HttpGetRetry(baseUrl, "/v1/weth-txs?block=" + blk, maxRetries);
  if st != 200 {
    HostExt.RemoveIfExists("locks/weth.lock");
    print "DFY_WETH err=", st, " tries=", tries, "\n";
    return;
  }

  var c := new Contract();
  var dLines := AppHost.NonEmptyLines(depTxt);
  var i := 0;
  while i < |dLines| {
    var ps := AppHost.SplitByChar(dLines[i], '=');
    if |ps| >= 2 {
      var addr := AppHost.ParseInt(ps[0]) as u160;
      var wad := AppHost.ParseInt(ps[1]) as u256;
      var _ := c.deposit(Tx(addr, wad));
    }
    i := i + 1;
  }

  var tLines := AppHost.NonEmptyLines(bd);
  var okCnt := 0;
  var revCnt := 0;
  var j := 0;
  while j < |tLines| {
    var ps := AppHost.SplitByChar(tLines[j], ':');
    if |ps| >= 3 {
      var op := AppHost.Trim(ps[0]);
      if op == "APPROVE" && |ps| >= 4 {
        var r := c.approve(Tx(AppHost.ParseInt(ps[1]) as u160, 0), AppHost.ParseInt(ps[2]) as u160, AppHost.ParseInt(ps[3]) as u256);
        if r.Ok? { okCnt := okCnt + 1; } else { revCnt := revCnt + 1; }
      } else if op == "TRANSFER" && |ps| >= 4 {
        var r := c.transfer(Tx(AppHost.ParseInt(ps[1]) as u160, 0), AppHost.ParseInt(ps[2]) as u160, AppHost.ParseInt(ps[3]) as u256);
        if r.Ok? { okCnt := okCnt + 1; } else { revCnt := revCnt + 1; }
      } else if op == "TRANSFERFROM" && |ps| >= 5 {
        var r := c.transferFrom(Tx(AppHost.ParseInt(ps[1]) as u160, 0), AppHost.ParseInt(ps[2]) as u160, AppHost.ParseInt(ps[3]) as u160, AppHost.ParseInt(ps[4]) as u256);
        if r.Ok? { okCnt := okCnt + 1; } else { revCnt := revCnt + 1; }
      } else if op == "WITHDRAW" && |ps| >= 3 {
        var r := c.withdraw(Tx(AppHost.ParseInt(ps[1]) as u160, 0), AppHost.ParseInt(ps[2]) as u256);
        if r.Ok? { okCnt := okCnt + 1; } else { revCnt := revCnt + 1; }
      }
    }
    j := j + 1;
  }

  var b1 := c.balanceOf.Get(1) as int;
  var b2 := c.balanceOf.Get(2) as int;
  var b3 := c.balanceOf.Get(3) as int;
  var report := "block=" + blk + "\nb1=" + AppHost.IntToStr(b1) + "\nb2=" + AppHost.IntToStr(b2) + "\nb3=" + AppHost.IntToStr(b3) + "\nok=" + AppHost.IntToStr(okCnt) + "\nrevert=" + AppHost.IntToStr(revCnt) + "\n";
  AppHost.WriteText("out/weth_state.txt", report);
  var _, _ := HostExt.HttpRequest(baseUrl, "POST", "/v1/weth-ack", "{\"block\":\"" + blk + "\",\"ok\":" + AppHost.IntToStr(okCnt) + ",\"revert\":" + AppHost.IntToStr(revCnt) + "}");
  HostExt.RemoveIfExists("locks/weth.lock");
  print "DFY_WETH block=", blk, " b1=", b1, " b2=", b2, " b3=", b3, " ok=", okCnt, " rev=", revCnt, " tries=", tries, "\n";
}
'''

# ---------------------------------------------------------------------------
# Held-Out Eval 2: guimath/BPTree-verif (BPTNode verified leaf)
# ---------------------------------------------------------------------------
MAIN_BPTREE = r'''include "../vendor/BPTNode.dfy"
include "AppHost.dfy"

method Main(args: seq<string>) {
  var shard := if |args| > 1 then args[1] else "s1";
  var probeKey := if |args| > 2 then AppHost.ParseInt(args[2]) else 25;
  var baseUrl := HostExt.GetEnv("API_BASE_URL");
  if |baseUrl| == 0 { baseUrl := "http://api.local"; }
  var retryStr := HostExt.GetEnv("MAX_RETRIES");
  var maxRetries := if |retryStr| > 0 then AppHost.ParseInt(retryStr) else 2;

  AppHost.WriteText("locks/bpt.lock", "1");
  var initTxt := AppHost.ReadText("config/keys.txt");
  var st, bd, tries := AppHost.HttpGetRetry(baseUrl, "/v1/bpt-ops?shard=" + shard, maxRetries);
  if st != 200 {
    HostExt.RemoveIfExists("locks/bpt.lock");
    print "DFY_BPT err=", st, " tries=", tries, "\n";
    return;
  }

  var leaf := new BPTNode.Init();
  var seen: set<int> := {};
  var allLines := AppHost.NonEmptyLines(initTxt) + AppHost.NonEmptyLines(bd);
  var i := 0;
  var skipped := 0;
  while i < |allLines| {
    var k := AppHost.ParseInt(allLines[i]);
    if k > 0 && !(k in seen) && leaf.keyNum < ORDER {
      leaf.InsertAtLeaf(k);
      seen := seen + {k};
    } else {
      skipped := skipped + 1;
    }
    i := i + 1;
  }

  var probeIdx := -1;
  if !(probeKey in seen) {
    probeIdx := leaf.GetInsertIndex(probeKey);
  }
  var keysStr := "";
  var j := 0;
  while j < leaf.keyNum {
    if j > 0 { keysStr := keysStr + ","; }
    keysStr := keysStr + AppHost.IntToStr(leaf.keys[j]);
    j := j + 1;
  }

  var report := "shard=" + shard + "\nkeyNum=" + AppHost.IntToStr(leaf.keyNum) + "\nkeys=" + keysStr + "\nprobe=" + AppHost.IntToStr(probeKey) + ":" + AppHost.IntToStr(probeIdx) + "\nskipped=" + AppHost.IntToStr(skipped) + "\n";
  AppHost.WriteText("out/bpt_leaf.txt", report);
  var _, _ := HostExt.HttpRequest(baseUrl, "POST", "/v1/bpt-ack", "{\"shard\":\"" + shard + "\",\"keyNum\":" + AppHost.IntToStr(leaf.keyNum) + ",\"probeIdx\":" + AppHost.IntToStr(probeIdx) + "}");
  HostExt.RemoveIfExists("locks/bpt.lock");
  print "DFY_BPT shard=", shard, " keyNum=", leaf.keyNum, " keys=", keysStr, " probeIdx=", probeIdx, " tries=", tries, "\n";
}
'''

# ---------------------------------------------------------------------------
# Held-Out Eval 3: namin/dafny-sandbox (Verified DPLL SAT Solver + Imp Opt)
# ---------------------------------------------------------------------------
MAIN_SANDBOX = r'''include "../vendor/Imp.dfy"
include "../vendor/Sat.dfy"
include "AppHost.dfy"

function ParseClause(line: string): Clause {
  var toks := AppHost.SplitByChar(line, ',');
  ParseClauseToks(toks)
}

function ParseClauseToks(toks: seq<string>): Clause {
  if |toks| == 0 then []
  else
    var v := AppHost.ParseInt(toks[0]);
    var lit := if v < 0 then [Neg((-v) as nat)] else if v > 0 then [Pos(v as nat)] else [];
    lit + ParseClauseToks(toks[1..])
}

function ParseProblem(raw: string): Problem {
  var ls := AppHost.NonEmptyLines(raw);
  seq(|ls|, i requires 0 <= i < |ls| => ParseClause(ls[i]))
}

method Main(args: seq<string>) {
  var inst := if |args| > 1 then args[1] else "cnf1";
  var xVal := if |args| > 2 then AppHost.ParseInt(args[2]) else 5;
  var baseUrl := HostExt.GetEnv("API_BASE_URL");
  if |baseUrl| == 0 { baseUrl := "http://api.local"; }
  var retryStr := HostExt.GetEnv("MAX_RETRIES");
  var maxRetries := if |retryStr| > 0 then AppHost.ParseInt(retryStr) else 2;

  AppHost.WriteText("locks/sat.lock", "1");
  var locCnf := AppHost.ReadText("config/cnf.txt");
  var st, bd, tries := AppHost.HttpGetRetry(baseUrl, "/v1/sat-clauses?inst=" + inst, maxRetries);
  if st != 200 {
    HostExt.RemoveIfExists("locks/sat.lock");
    print "DFY_SAT err=", st, " tries=", tries, "\n";
    return;
  }

  var prob := ParseProblem(locCnf) + ParseProblem(bd);
  var sols := solve(prob);
  var sat := |sols| > 0;
  var firstConsistent := if sat then isConsistent(sols[0]) else true;

  var expr := APlus(ANum(0), AMult(APlus(ANum(0), ANum(xVal)), AMinus(ANum(|prob| + 3), ANum(1))));
  var optExpr := optimize_0plus(expr);
  var evalVal := aeval(optExpr);

  var statusStr := if sat then "SAT" else "UNSAT";
  var report := "inst=" + inst + "\nclauses=" + AppHost.IntToStr(|prob|) + "\nstatus=" + statusStr + "\nmodels=" + AppHost.IntToStr(|sols|) + "\nconsistent=" + (if firstConsistent then "true" else "false") + "\nimp_eval=" + AppHost.IntToStr(evalVal) + "\n";
  AppHost.WriteText("out/sat_report.txt", report);
  var _, _ := HostExt.HttpRequest(baseUrl, "POST", "/v1/sat-ack", "{\"inst\":\"" + inst + "\",\"status\":\"" + statusStr + "\",\"models\":" + AppHost.IntToStr(|sols|) + "}");
  HostExt.RemoveIfExists("locks/sat.lock");
  print "DFY_SAT inst=", inst, " status=", statusStr, " models=", |sols|, " imp=", evalVal, " tries=", tries, "\n";
}
'''


def _compat_fmics(rel: str, src: str) -> str:
    # Dafny 4.11 Python target compat:
    # 1) Place `trait Account` in a dedicated module so Python emits `Account` before `class Token(Account)`.
    # 2) Mark bodyless Dafny-3 spec `function sum` as `ghost function sum`.
    if rel.endswith("Contract.dfy"):
        return (
            src.replace(
                "import opened NonNativeTypes",
                "module ContractAccounts {\nimport opened NonNativeTypes",
                1,
            ).replace("trait Account {", "trait {:termination false} Account {", 1)
            + "\n}\n"
        )
    if rel.endswith("token.dfy"):
        return (
            src.replace("import opened NonNativeTypes", "import opened NonNativeTypes\nimport opened ContractAccounts", 1)
            .replace("\nfunction sum(", "\nghost function sum(", 1)
        )
    return src


def _compat_weth(rel: str, src: str) -> str:
    # Dafny 4.11 Python target generates a `@classmethod def default(cls)` on every datatype;
    # rename the `mapping` constructor field `default` -> `defaultVal` to avoid Python attribute shadowing.
    if rel.endswith("mapping.dfy"):
        return (
            src.replace("Map(data:map<S,T>, default: T)", "Map(data:map<S,T>, defaultVal: T)", 1)
            .replace("|| r == default", "|| r == defaultVal", 1)
            .replace("else\n                default", "else\n                defaultVal", 1)
        )
    if rel.endswith("WrappedEtherModel.dfy"):
        return src.replace(".default", ".defaultVal")
    return src


def _compat_queue(rel: str, src: str) -> str:
    # Dafny 3 -> Dafny 4: module with abstract types must be declared `abstract module` to refine & compile.
    if rel.endswith("prod-cons.dfy"):
        return src.replace("module ProdCons {", "abstract module ProdCons {", 1)
    return src


def _compat_minimax(rel: str, src: str) -> str:
    # Instantiate abstract constant UNSPECIFIED_POSITIVE_NUMBER := 1000 and add empty constructor for cross-module `new`.
    if rel.endswith("definitions.dfy"):
        return src.replace("abstract module Definitions", "module Definitions", 1).replace(
            "const UNSPECIFIED_POSITIVE_NUMBER: pos", "const UNSPECIFIED_POSITIVE_NUMBER: pos := 1000", 1
        )
    if rel.endswith("lemmas.dfy"):
        return src.replace("abstract module Lemmas", "module Lemmas", 1)
    if rel.endswith("minimax.dfy"):
        return src.replace("abstract module MinimaxModule", "module MinimaxModule", 1).replace(
            "class MinimaxAlgorithm\n  {",
            "class MinimaxAlgorithm\n  {\n    constructor () {}",
            1,
        )
    return src


TRAIN_REPO_SPECS: list[dict[str, Any]] = [
    {
        "repo": "dafny-lang/libraries",
        "file_map": {
            "Relations.dfy": "src/Relations.dfy",
            "Wrappers.dfy": "src/Wrappers.dfy",
            "Collections/Sequences/MergeSort.dfy": "src/Collections/Sequences/MergeSort.dfy",
            "Collections/Arrays/BinarySearch.dfy": "src/Collections/Arrays/BinarySearch.dfy",
        },
        "verify_targets": [
            "vendor/Collections/Sequences/MergeSort.dfy",
            "vendor/Collections/Arrays/BinarySearch.dfy",
        ],
        "main_src": MAIN_LIBS,
        "pairs": [
            {
                "pair_id": "w22-dfy-libs-p1",
                "family": "w22-dfy-libraries",
                "id_a": "w22-dfy-libs-hit-a",
                "id_b": "w22-dfy-libs-miss-b",
                "argv_a": ["b1", "42"],
                "argv_b": ["b2", "99"],
                "world_a": {"fs": {"config/scores.txt": "50\n12\n42\n"}, "env": {"API_BASE_URL": "http://api.local", "MAX_RETRIES": "3"}},
                "world_b": {"fs": {"config/scores.txt": "50\n12\n42\n"}, "env": {"API_BASE_URL": "http://api.local", "MAX_RETRIES": "3"}},
                "http_a": [
                    {
                        "method": "GET",
                        "path": "/v1/sort-batch",
                        "query": {"tag": "b1"},
                        "responses": [
                            {"status": 503, "body": "retry"},
                            {"status": 200, "body": "7\n88\n"},
                        ],
                    },
                    {"method": "POST", "path": "/v1/sort-ack", "status": 200, "body": "ok"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/sort-batch", "query": {"tag": "b2"}, "status": 200, "body": "3\n19\n77\n"},
                    {"method": "POST", "path": "/v1/sort-ack", "status": 200, "body": "ok"},
                ],
            },
            {
                "pair_id": "w22-dfy-libs-p2",
                "family": "w22-dfy-libraries",
                "id_a": "w22-dfy-libs-neg-c",
                "id_b": "w22-dfy-libs-dup-d",
                "argv_a": ["b3", "-5"],
                "argv_b": ["b4", "10"],
                "world_a": {"fs": {"config/scores.txt": "10\n-5\n0\n"}, "env": {"API_BASE_URL": "http://api.local", "MAX_RETRIES": "2"}},
                "world_b": {"fs": {"config/scores.txt": "10\n10\n2\n"}, "env": {"API_BASE_URL": "http://api.local", "MAX_RETRIES": "2"}},
                "http_a": [
                    {"method": "GET", "path": "/v1/sort-batch", "query": {"tag": "b3"}, "status": 200, "body": "-20\n15\n"},
                    {"method": "POST", "path": "/v1/sort-ack", "status": 200, "body": "ok"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/sort-batch", "query": {"tag": "b4"}, "status": 200, "body": "1\n30\n"},
                    {"method": "POST", "path": "/v1/sort-ack", "status": 200, "body": "ok"},
                ],
            },
        ],
    },
    {
        "repo": "monadius/dafny_examples",
        "file_map": {
            "lib/math/DivMod.dfy": "lib/math/DivMod.dfy",
            "lib/math/Abs.dfy": "lib/math/Abs.dfy",
            "lib/math/Gcd.dfy": "lib/math/Gcd.dfy",
            "lib/Seq.dfy": "lib/Seq.dfy",
            "lib/math/Factors.dfy": "lib/math/Factors.dfy",
        },
        "verify_targets": ["vendor/lib/math/Gcd.dfy", "vendor/lib/math/Factors.dfy"],
        "main_src": MAIN_MONADIUS,
        "pairs": [
            {
                "pair_id": "w22-dfy-monadius-p1",
                "family": "w22-dfy-monadius",
                "id_a": "w22-dfy-monadius-m1-a",
                "id_b": "w22-dfy-monadius-m2-b",
                "argv_a": ["m1"],
                "argv_b": ["m2"],
                "world_a": {"fs": {"config/pairs.txt": "48,18\n35,14\n"}, "env": {"API_BASE_URL": "http://api.local", "MAX_RETRIES": "3"}},
                "world_b": {"fs": {"config/pairs.txt": "48,18\n100,75\n"}, "env": {"API_BASE_URL": "http://api.local", "MAX_RETRIES": "3"}},
                "http_a": [
                    {
                        "method": "GET",
                        "path": "/v1/math-job",
                        "query": {"id": "m1"},
                        "responses": [
                            {"status": 503, "body": "busy"},
                            {"status": 200, "body": "24"},
                        ],
                    },
                    {"method": "POST", "path": "/v1/math-ack", "status": 200, "body": "ok"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/math-job", "query": {"id": "m2"}, "status": 200, "body": "36"},
                    {"method": "POST", "path": "/v1/math-ack", "status": 200, "body": "ok"},
                ],
            },
            {
                "pair_id": "w22-dfy-monadius-p2",
                "family": "w22-dfy-monadius",
                "id_a": "w22-dfy-monadius-ho-c",
                "id_b": "w22-dfy-monadius-ho-d",
                "argv_a": ["m3"],
                "argv_b": ["m4"],
                "handover_a": True,
                "handover_b": True,
                "world_a": {"fs": {"config/pairs.txt": "21,14\n9,6\n"}, "env": {"API_BASE_URL": "http://api.local", "MAX_RETRIES": "2"}},
                "world_b": {"fs": {"config/pairs.txt": "17,13\n81,27\n"}, "env": {"API_BASE_URL": "http://api.local", "MAX_RETRIES": "2"}},
                "http_a": [
                    {"method": "GET", "path": "/v1/math-job", "query": {"id": "m3"}, "status": 200, "body": "18"},
                    {"method": "POST", "path": "/v1/math-ack", "status": 200, "body": "ok"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/math-job", "query": {"id": "m4"}, "status": 200, "body": "29"},
                    {"method": "POST", "path": "/v1/math-ack", "status": 200, "body": "ok"},
                ],
            },
        ],
    },
    {
        "repo": "Consensys/dafny-sc-fmics",
        "file_map": {
            "utils/NonNativeTypes.dfy": "utils/NonNativeTypes.dfy",
            "token/Contract.dfy": "token/Contract.dfy",
            "token/token.dfy": "token/token.dfy",
        },
        "transform": _compat_fmics,
        "verify_targets": ["vendor/token/token.dfy"],
        "main_src": MAIN_FMICS,
        "pairs": [
            {
                "pair_id": "w22-dfy-fmics-p1",
                "family": "w22-dfy-fmics",
                "id_a": "w22-dfy-fmics-ep1-a",
                "id_b": "w22-dfy-fmics-ep2-b",
                "argv_a": ["ep1", "20"],
                "argv_b": ["ep2", "20"],
                "world_a": {"fs": {"config/mint.txt": "alice=100\nbob=40\n"}, "env": {"API_BASE_URL": "http://api.local", "MAX_RETRIES": "3"}},
                "world_b": {"fs": {"config/mint.txt": "alice=100\nbob=40\n"}, "env": {"API_BASE_URL": "http://api.local", "MAX_RETRIES": "3"}},
                "http_a": [
                    {
                        "method": "GET",
                        "path": "/v1/token-txs",
                        "query": {"epoch": "ep1"},
                        "responses": [
                            {"status": 503, "body": "retry"},
                            {"status": 200, "body": "alice:bob:25\nbob:carol:15\n"},
                        ],
                    },
                    {"method": "POST", "path": "/v1/token-ack", "status": 200, "body": "ok"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/token-txs", "query": {"epoch": "ep2"}, "status": 200, "body": "alice:carol:60\nbob:alice:90\n"},
                    {"method": "POST", "path": "/v1/token-ack", "status": 200, "body": "ok"},
                ],
            },
            {
                "pair_id": "w22-dfy-fmics-p2",
                "family": "w22-dfy-fmics",
                "id_a": "w22-dfy-fmics-ep3-c",
                "id_b": "w22-dfy-fmics-ep4-d",
                "argv_a": ["ep3", "15"],
                "argv_b": ["ep4", "3"],
                "world_a": {"fs": {"config/mint.txt": "alice=50\ncarol=20\n"}, "env": {"API_BASE_URL": "http://api.local", "MAX_RETRIES": "2"}},
                "world_b": {"fs": {"config/mint.txt": "alice=50\ncarol=20\n"}, "env": {"API_BASE_URL": "http://api.local", "MAX_RETRIES": "2"}},
                "http_a": [
                    {"method": "GET", "path": "/v1/token-txs", "query": {"epoch": "ep3"}, "status": 200, "body": "alice:bob:10\ncarol:bob:5\n"},
                    {"method": "POST", "path": "/v1/token-ack", "status": 200, "body": "ok"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/token-txs", "query": {"epoch": "ep4"}, "status": 200, "body": "alice:bob:10\ncarol:bob:5\n"},
                    {"method": "POST", "path": "/v1/token-ack", "status": 200, "body": "ok"},
                ],
            },
        ],
    },
    {
        "repo": "lemmy/lets-prove-blocking-queue",
        "file_map": {"prod-cons.dfy": "dafny/prod-cons.dfy"},
        "transform": _compat_queue,
        "verify_targets": ["vendor/prod-cons.dfy"],
        "main_src": MAIN_QUEUE,
        "pairs": [
            {
                "pair_id": "w22-dfy-queue-p1",
                "family": "w22-dfy-queue",
                "id_a": "w22-dfy-queue-q1-a",
                "id_b": "w22-dfy-queue-q2-b",
                "argv_a": ["q1", "3"],
                "argv_b": ["q2", "2"],
                "world_a": {"fs": {"config/queue.txt": "init1\n"}, "env": {"API_BASE_URL": "http://api.local", "MAX_RETRIES": "3"}},
                "world_b": {"fs": {"config/queue.txt": "init1\ninit2\n"}, "env": {"API_BASE_URL": "http://api.local", "MAX_RETRIES": "3"}},
                "http_a": [
                    {
                        "method": "GET",
                        "path": "/v1/queue-ops",
                        "query": {"ch": "q1"},
                        "responses": [
                            {"status": 503, "body": "retry"},
                            {"status": 200, "body": "PUT:1:jobA\nGET:2\nPUT:1:jobB\n"},
                        ],
                    },
                    {"method": "POST", "path": "/v1/queue-ack", "status": 200, "body": "ok"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/queue-ops", "query": {"ch": "q2"}, "status": 200, "body": "PUT:1:jobX\nGET:2\nPUT:1:jobY\n"},
                    {"method": "POST", "path": "/v1/queue-ack", "status": 200, "body": "ok"},
                ],
            },
            {
                "pair_id": "w22-dfy-queue-p2",
                "family": "w22-dfy-queue",
                "id_a": "w22-dfy-queue-ho-c",
                "id_b": "w22-dfy-queue-ho-d",
                "argv_a": ["q3", "4"],
                "argv_b": ["q4", "2"],
                "handover_a": True,
                "handover_b": True,
                "world_a": {"fs": {"config/queue.txt": "a\nb\n"}, "env": {"API_BASE_URL": "http://api.local", "MAX_RETRIES": "2"}},
                "world_b": {"fs": {"config/queue.txt": "a\n"}, "env": {"API_BASE_URL": "http://api.local", "MAX_RETRIES": "2"}},
                "http_a": [
                    {"method": "GET", "path": "/v1/queue-ops", "query": {"ch": "q3"}, "status": 200, "body": "PUT:1:c\nGET:2\nGET:2\n"},
                    {"method": "POST", "path": "/v1/queue-ack", "status": 200, "body": "ok"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/queue-ops", "query": {"ch": "q4"}, "status": 200, "body": "GET:2\nGET:2\nPUT:1:z\n"},
                    {"method": "POST", "path": "/v1/queue-ack", "status": 200, "body": "ok"},
                ],
            },
        ],
    },
    {
        "repo": "wiegerw/minimax",
        "file_map": {
            "definitions.dfy": "dafny-4.11/definitions.dfy",
            "lemmas.dfy": "dafny-4.11/lemmas.dfy",
            "minimax.dfy": "dafny-4.11/minimax.dfy",
        },
        "transform": _compat_minimax,
        "verify_targets": ["vendor/minimax.dfy"],
        "main_src": MAIN_MINIMAX,
        "pairs": [
            {
                "pair_id": "w22-dfy-minimax-p1",
                "family": "w22-dfy-minimax",
                "id_a": "w22-dfy-minimax-w-a",
                "id_b": "w22-dfy-minimax-b-b",
                "argv_a": ["g1", "white"],
                "argv_b": ["g2", "black"],
                "world_a": {"fs": {"config/leaves.txt": "12\n5\n9\n"}, "env": {"API_BASE_URL": "http://api.local", "MAX_RETRIES": "3"}},
                "world_b": {"fs": {"config/leaves.txt": "12\n5\n9\n"}, "env": {"API_BASE_URL": "http://api.local", "MAX_RETRIES": "3"}},
                "http_a": [
                    {
                        "method": "GET",
                        "path": "/v1/game-leaves",
                        "query": {"match": "g1"},
                        "responses": [
                            {"status": 503, "body": "busy"},
                            {"status": 200, "body": "8\n14\n"},
                        ],
                    },
                    {"method": "POST", "path": "/v1/game-ack", "status": 200, "body": "ok"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/game-leaves", "query": {"match": "g2"}, "status": 200, "body": "8\n14\n"},
                    {"method": "POST", "path": "/v1/game-ack", "status": 200, "body": "ok"},
                ],
            },
            {
                "pair_id": "w22-dfy-minimax-p2",
                "family": "w22-dfy-minimax",
                "id_a": "w22-dfy-minimax-neg-c",
                "id_b": "w22-dfy-minimax-pos-d",
                "argv_a": ["g3", "white"],
                "argv_b": ["g4", "white"],
                "world_a": {"fs": {"config/leaves.txt": "-10\n-3\n"}, "env": {"API_BASE_URL": "http://api.local", "MAX_RETRIES": "2"}},
                "world_b": {"fs": {"config/leaves.txt": "20\n40\n"}, "env": {"API_BASE_URL": "http://api.local", "MAX_RETRIES": "2"}},
                "http_a": [
                    {"method": "GET", "path": "/v1/game-leaves", "query": {"match": "g3"}, "status": 200, "body": "-5\n2\n"},
                    {"method": "POST", "path": "/v1/game-ack", "status": 200, "body": "ok"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/game-leaves", "query": {"match": "g4"}, "status": 200, "body": "15\n30\n"},
                    {"method": "POST", "path": "/v1/game-ack", "status": 200, "body": "ok"},
                ],
            },
        ],
    },
    {
        "repo": "stefanzetzsche/dafny-well-behaved-coalgebraic-semantics",
        "file_map": {
            "Expressions.dfy": "Expressions.dfy",
            "Languages.dfy": "Languages.dfy",
            "Semantics.dfy": "Semantics.dfy",
        },
        "verify_targets": ["vendor/Semantics.dfy"],
        "main_src": MAIN_COALG,
        "pairs": [
            {
                "pair_id": "w22-dfy-coalg-p1",
                "family": "w22-dfy-coalg",
                "id_a": "w22-dfy-coalg-r1-a",
                "id_b": "w22-dfy-coalg-r2-b",
                "argv_a": ["r1"],
                "argv_b": ["r2"],
                "world_a": {"fs": {"config/regex.txt": "a_star_b\n"}, "env": {"API_BASE_URL": "http://api.local", "MAX_RETRIES": "3"}},
                "world_b": {"fs": {"config/regex.txt": "ab_or_c\n"}, "env": {"API_BASE_URL": "http://api.local", "MAX_RETRIES": "3"}},
                "http_a": [
                    {
                        "method": "GET",
                        "path": "/v1/regex-words",
                        "query": {"rule": "r1"},
                        "responses": [
                            {"status": 503, "body": "retry"},
                            {"status": 200, "body": "b\naaab\naa\nabb\n"},
                        ],
                    },
                    {"method": "POST", "path": "/v1/regex-ack", "status": 200, "body": "ok"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/regex-words", "query": {"rule": "r2"}, "status": 200, "body": "ab\nc\nac\nbc\n"},
                    {"method": "POST", "path": "/v1/regex-ack", "status": 200, "body": "ok"},
                ],
            },
            {
                "pair_id": "w22-dfy-coalg-p2",
                "family": "w22-dfy-coalg",
                "id_a": "w22-dfy-coalg-r3-c",
                "id_b": "w22-dfy-coalg-r4-d",
                "argv_a": ["r3"],
                "argv_b": ["r4"],
                "world_a": {"fs": {"config/regex.txt": "xy_star\n"}, "env": {"API_BASE_URL": "http://api.local", "MAX_RETRIES": "2"}},
                "world_b": {"fs": {"config/regex.txt": "a_bc_star\n"}, "env": {"API_BASE_URL": "http://api.local", "MAX_RETRIES": "2"}},
                "http_a": [
                    {"method": "GET", "path": "/v1/regex-words", "query": {"rule": "r3"}, "status": 200, "body": "xy\nxyxy\nxyx\n"},
                    {"method": "POST", "path": "/v1/regex-ack", "status": 200, "body": "ok"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/regex-words", "query": {"rule": "r4"}, "status": 200, "body": "a\nabcb\nbca\n"},
                    {"method": "POST", "path": "/v1/regex-ack", "status": 200, "body": "ok"},
                ],
            },
        ],
    },
]


EVAL_REPO_SPECS: list[dict[str, Any]] = [
    {
        "repo": "Consensys/WrappedEther.dfy",
        "file_map": {
            "util/int.dfy": "src/util/int.dfy",
            "util/mapping.dfy": "src/util/mapping.dfy",
            "util/tx.dfy": "src/util/tx.dfy",
            "WrappedEtherModel.dfy": "src/WrappedEtherModel.dfy",
        },
        "transform": _compat_weth,
        "verify_targets": ["vendor/WrappedEtherModel.dfy"],
        "main_src": MAIN_WETH,
        "pairs": [
            {
                "pair_id": "feb-dfy-weth-p1",
                "family": "feb-dfy-weth",
                "id_a": "feb-dfy-weth-b1-a",
                "id_b": "feb-dfy-weth-b2-b",
                "argv_a": ["b100"],
                "argv_b": ["b101"],
                "world_a": {"fs": {"config/deposits.txt": "1=500\n2=100\n"}, "env": {"API_BASE_URL": "http://api.local", "MAX_RETRIES": "3"}},
                "world_b": {"fs": {"config/deposits.txt": "1=500\n2=100\n"}, "env": {"API_BASE_URL": "http://api.local", "MAX_RETRIES": "3"}},
                "http_a": [
                    {
                        "method": "GET",
                        "path": "/v1/weth-txs",
                        "query": {"block": "b100"},
                        "responses": [
                            {"status": 503, "body": "retry"},
                            {"status": 200, "body": "APPROVE:1:2:200\nTRANSFERFROM:2:1:3:150\nWITHDRAW:3:50\n"},
                        ],
                    },
                    {"method": "POST", "path": "/v1/weth-ack", "status": 200, "body": "ok"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/weth-txs", "query": {"block": "b101"}, "status": 200, "body": "APPROVE:1:2:100\nTRANSFERFROM:2:1:3:150\nTRANSFER:1:2:75\n"},
                    {"method": "POST", "path": "/v1/weth-ack", "status": 200, "body": "ok"},
                ],
            },
            {
                "pair_id": "feb-dfy-weth-p2",
                "family": "feb-dfy-weth",
                "id_a": "feb-dfy-weth-b3-c",
                "id_b": "feb-dfy-weth-b4-d",
                "argv_a": ["b102"],
                "argv_b": ["b103"],
                "world_a": {"fs": {"config/deposits.txt": "1=300\n"}, "env": {"API_BASE_URL": "http://api.local", "MAX_RETRIES": "2"}},
                "world_b": {"fs": {"config/deposits.txt": "1=300\n2=250\n"}, "env": {"API_BASE_URL": "http://api.local", "MAX_RETRIES": "2"}},
                "http_a": [
                    {"method": "GET", "path": "/v1/weth-txs", "query": {"block": "b102"}, "status": 200, "body": "TRANSFER:1:2:120\nWITHDRAW:2:40\n"},
                    {"method": "POST", "path": "/v1/weth-ack", "status": 200, "body": "ok"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/weth-txs", "query": {"block": "b103"}, "status": 200, "body": "WITHDRAW:1:400\nTRANSFER:2:3:90\n"},
                    {"method": "POST", "path": "/v1/weth-ack", "status": 200, "body": "ok"},
                ],
            },
        ],
    },
    {
        "repo": "guimath/BPTree-verif",
        "file_map": {"BPTNode.dfy": "BPTNode.dfy"},
        "verify_targets": ["vendor/BPTNode.dfy"],
        "main_src": MAIN_BPTREE,
        "pairs": [
            {
                "pair_id": "feb-dfy-bptree-p1",
                "family": "feb-dfy-bptree",
                "id_a": "feb-dfy-bptree-s1-a",
                "id_b": "feb-dfy-bptree-s2-b",
                "argv_a": ["s1", "25"],
                "argv_b": ["s2", "15"],
                "world_a": {"fs": {"config/keys.txt": "30\n10\n"}, "env": {"API_BASE_URL": "http://api.local", "MAX_RETRIES": "3"}},
                "world_b": {"fs": {"config/keys.txt": "30\n10\n"}, "env": {"API_BASE_URL": "http://api.local", "MAX_RETRIES": "3"}},
                "http_a": [
                    {
                        "method": "GET",
                        "path": "/v1/bpt-ops",
                        "query": {"shard": "s1"},
                        "responses": [
                            {"status": 503, "body": "busy"},
                            {"status": 200, "body": "20\n40\n"},
                        ],
                    },
                    {"method": "POST", "path": "/v1/bpt-ack", "status": 200, "body": "ok"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/bpt-ops", "query": {"shard": "s2"}, "status": 200, "body": "5\n15\n50\n60\n"},
                    {"method": "POST", "path": "/v1/bpt-ack", "status": 200, "body": "ok"},
                ],
            },
            {
                "pair_id": "feb-dfy-bptree-p2",
                "family": "feb-dfy-bptree",
                "id_a": "feb-dfy-bptree-s3-c",
                "id_b": "feb-dfy-bptree-s4-d",
                "argv_a": ["s3", "7"],
                "argv_b": ["s4", "100"],
                "world_a": {"fs": {"config/keys.txt": "8\n4\n"}, "env": {"API_BASE_URL": "http://api.local", "MAX_RETRIES": "2"}},
                "world_b": {"fs": {"config/keys.txt": "50\n20\n"}, "env": {"API_BASE_URL": "http://api.local", "MAX_RETRIES": "2"}},
                "http_a": [
                    {"method": "GET", "path": "/v1/bpt-ops", "query": {"shard": "s3"}, "status": 200, "body": "12\n8\n"},
                    {"method": "POST", "path": "/v1/bpt-ack", "status": 200, "body": "ok"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/bpt-ops", "query": {"shard": "s4"}, "status": 200, "body": "80\n90\n"},
                    {"method": "POST", "path": "/v1/bpt-ack", "status": 200, "body": "ok"},
                ],
            },
        ],
    },
    {
        "repo": "namin/dafny-sandbox",
        "file_map": {
            "Imp.dfy": "Imp.dfy",
            "Sat.dfy": "Sat.dfy",
        },
        "verify_targets": ["vendor/Imp.dfy", "vendor/Sat.dfy"],
        "main_src": MAIN_SANDBOX,
        "pairs": [
            {
                "pair_id": "feb-dfy-sandbox-p1",
                "family": "feb-dfy-sandbox",
                "id_a": "feb-dfy-sandbox-sat-a",
                "id_b": "feb-dfy-sandbox-unsat-b",
                "argv_a": ["cnf1", "5"],
                "argv_b": ["cnf2", "7"],
                "world_a": {"fs": {"config/cnf.txt": "1,-2\n-1,2\n"}, "env": {"API_BASE_URL": "http://api.local", "MAX_RETRIES": "3"}},
                "world_b": {"fs": {"config/cnf.txt": "1,-2\n-1,2\n"}, "env": {"API_BASE_URL": "http://api.local", "MAX_RETRIES": "3"}},
                "http_a": [
                    {
                        "method": "GET",
                        "path": "/v1/sat-clauses",
                        "query": {"inst": "cnf1"},
                        "responses": [
                            {"status": 503, "body": "retry"},
                            {"status": 200, "body": "2,3\n-3\n"},
                        ],
                    },
                    {"method": "POST", "path": "/v1/sat-ack", "status": 200, "body": "ok"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/sat-clauses", "query": {"inst": "cnf2"}, "status": 200, "body": "1\n-2\n"},
                    {"method": "POST", "path": "/v1/sat-ack", "status": 200, "body": "ok"},
                ],
            },
            {
                "pair_id": "feb-dfy-sandbox-p2",
                "family": "feb-dfy-sandbox",
                "id_a": "feb-dfy-sandbox-multi-c",
                "id_b": "feb-dfy-sandbox-unit-d",
                "argv_a": ["cnf3", "4"],
                "argv_b": ["cnf4", "9"],
                "world_a": {"fs": {"config/cnf.txt": "1,2\n"}, "env": {"API_BASE_URL": "http://api.local", "MAX_RETRIES": "2"}},
                "world_b": {"fs": {"config/cnf.txt": "1,2\n-1\n"}, "env": {"API_BASE_URL": "http://api.local", "MAX_RETRIES": "2"}},
                "http_a": [
                    {"method": "GET", "path": "/v1/sat-clauses", "query": {"inst": "cnf3"}, "status": 200, "body": "2,3\n"},
                    {"method": "POST", "path": "/v1/sat-ack", "status": 200, "body": "ok"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/sat-clauses", "query": {"inst": "cnf4"}, "status": 200, "body": "-2,3\n"},
                    {"method": "POST", "path": "/v1/sat-ack", "status": 200, "body": "ok"},
                ],
            },
        ],
    },
]


def _build_split(
    specs: list[dict[str, Any]],
    *,
    out_path: Path,
    wave: str,
    track: str,
    split: str,
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    for rspec in specs:
        repo = rspec["repo"]
        try:
            with clone_oss_repo(repo) as (rdir, oss_meta):
                vendored_raw = read_oss_files(rdir, rspec["file_map"])
                xform = rspec.get("transform")
                vendored = {
                    f"vendor/{k}": (xform(k, v) if xform else v)
                    for k, v in vendored_raw.items()
                }
                oss_files = list(rspec["file_map"].values())
                base_files = {
                    **vendored,
                    "vendor/host_ext.py": HOST_EXT_PY,
                    "src/AppHost.dfy": APP_HOST_DFY,
                    "src/Main.dfy": rspec["main_src"],
                }
                verify_targets = list(rspec.get("verify_targets") or [])
                dafny_verified, verify_summary = (
                    verify_dafny_files(base_files, verify_targets, timeout_s=60.0)
                    if verify_targets
                    else (False, "skipped")
                )
                print(
                    f"[w22/dafny/{split}] {repo} dafny_verified={dafny_verified} ({verify_summary})",
                    file=sys.stderr,
                    flush=True,
                )
                for p in rspec["pairs"]:
                    ta = _mk_dafny_task(
                        tid=p["id_a"],
                        family=p["family"],
                        files=base_files,
                        argv=p["argv_a"],
                        initial_world=p["world_a"],
                        http_fixtures=p.get("http_a"),
                    )
                    tb = _mk_dafny_task(
                        tid=p["id_b"],
                        family=p["family"],
                        files=base_files,
                        argv=p["argv_b"],
                        initial_world=p["world_b"],
                        http_fixtures=p.get("http_b"),
                    )
                    try:
                        pair_rows = export_real_io_pair(
                            ta,
                            tb,
                            oss_meta=oss_meta,
                            oss_files=oss_files,
                            pair_id=p["pair_id"],
                            track=track,
                            wave=wave,
                            handover_a=bool(p.get("handover_a", False)),
                            handover_b=bool(p.get("handover_b", False)),
                            extra_meta={
                                "split": split,
                                "dafny_verified": dafny_verified,
                                "dafny_verify_summary": verify_summary,
                                "dafny_version": "4.11.0",
                            },
                        )
                        rows.extend(pair_rows)
                        print(f"[w22/dafny/{split}] OK {p['pair_id']} ({repo})", file=sys.stderr, flush=True)
                    except Exception as exc:
                        errors.append({"repo": repo, "pair_id": p["pair_id"], "error": str(exc)[:400]})
                        print(f"[w22/dafny/{split}] FAIL {p['pair_id']}: {exc}", file=sys.stderr, flush=True)
        except Exception as exc:
            errors.append({"repo": repo, "pair_id": "*", "error": str(exc)[:400]})
            print(f"[w22/dafny/{split}] REPO FAIL {repo}: {exc}", file=sys.stderr, flush=True)

    write_shard(rows, out_path)
    return {"language": "dafny", "split": split, "rows": len(rows), "errors": errors, "out": str(out_path)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=("all", "train", "eval"), default="all")
    ap.add_argument("--train-out", type=Path, default=TRAIN_SHARDS_DIR / "dafny.jsonl")
    ap.add_argument("--eval-out", type=Path, default=EVAL_SHARDS_DIR / "dafny.jsonl")
    args = ap.parse_args()

    if args.split in ("all", "train"):
        res_tr = _build_split(
            TRAIN_REPO_SPECS,
            out_path=args.train_out,
            wave=WAVE22_TRAIN_NAME,
            track=TRACK_TRAIN,
            split="train",
        )
        print(f"[w22/dafny/train] DONE rows={res_tr['rows']} errors={len(res_tr['errors'])} -> {res_tr['out']}")
        for e in res_tr["errors"]:
            print("  ERR:", e)

    if args.split in ("all", "eval"):
        res_ev = _build_split(
            EVAL_REPO_SPECS,
            out_path=args.eval_out,
            wave=WAVE22_EVAL_NAME,
            track=TRACK_EVAL,
            split="eval",
        )
        print(f"[w22/dafny/eval]  DONE rows={res_ev['rows']} errors={len(res_ev['errors'])} -> {res_ev['out']}")
        for e in res_ev["errors"]:
            print("  ERR:", e)


if __name__ == "__main__":
    main()
