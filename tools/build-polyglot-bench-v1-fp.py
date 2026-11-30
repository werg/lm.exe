#!/usr/bin/env python3
"""Build, 100% live-bridge verify, exact Inkling preflight, 5-axis 0-leakage audit,
and freeze PolyglotExecBench v1-FP (20 brand-new held-out Typed-FP tasks).

Tracks (2 x 10 tasks = 20 tasks, 5 divergent causal pairs per track = 10 causal pairs):
  1. racket-typed-fp  (racket,  10 tasks, 5 pairs — 100% `#lang typed/racket`)
  2. haskell-typed-fp (haskell, 10 tasks, 5 pairs — native GHC 9.10.1 `runghc`)

NEVER modifies `polyglot-bench-v1` or `polyglot-bench-v1-ext`!
Writes strictly to `runs/polyglot-bench-v1-fp/{benchmark.jsonl,manifest.json,audit.json}`.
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
    POLYGLOT_BENCH_FP_TRACKS,
    POLYGLOT_BENCH_FP_VERSION,
    _extract_row_five_axes,
    normalized_source_hashes,
)
from tinker_js.runner import Bridge, _step_action, atomic_json  # noqa: E402
from tinker_multilang.execution import export_multilang_example  # noqa: E402

DEFAULT_OUT_DIR = _REPO_ROOT / "runs" / "polyglot-bench-v1-fp"

DEFAULT_AUDIT_REFS = [
    _REPO_ROOT / "runs" / "messy-v11-stage13" / "stage13-11lang-merged.jsonl",
    _REPO_ROOT / "runs" / "wave13a-tcl-awk" / "wave13a-tcl-awk.jsonl",
    _REPO_ROOT / "runs" / "wave13b-targeted-bottlenecks" / "wave13b-targeted-bottlenecks.jsonl",
    _REPO_ROOT / "runs" / "wave13c-wasm-lua-jq" / "wave13c-wasm-lua-jq.jsonl",
    _REPO_ROOT / "runs" / "wave14-zig-osswasm" / "wave14-zig-osswasm.jsonl",
    _REPO_ROOT / "runs" / "wave15-deep-oss-fullstack" / "wave15-deep-oss-fullstack.jsonl",
    _REPO_ROOT / "runs" / "wave16-typedfp-longpolyglot" / "racket.jsonl",
    _REPO_ROOT / "runs" / "wave16-typedfp-longpolyglot" / "haskell.jsonl",
    _REPO_ROOT / "runs" / "wave16-typedfp-longpolyglot" / "long-polyglot-7lang.jsonl",
    _REPO_ROOT / "runs" / "wave16-typedfp-longpolyglot" / "long-wasm.jsonl",
    _REPO_ROOT / "runs" / "realexecbench-v1" / "benchmark.jsonl",
    _REPO_ROOT / "runs" / "polyglot-bench-v1" / "benchmark.jsonl",
    _REPO_ROOT / "runs" / "polyglot-bench-v1-ext" / "benchmark.jsonl",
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


def _final_sig(exported: dict[str, Any]) -> str:
    task = exported["task"]
    if task.get("executionKind") == "cli":
        return _json_compact({"cli": task.get("expectedCli"), "world": task.get("expectedFinalWorld")})
    return _json_compact({"outcome": task.get("expectedOutcome"), "world": task.get("expectedFinalWorld")})


def build_fp_bench_specs() -> list[dict[str, Any]]:
    specs: list[dict[str, Any]] = []

    def add_pair(
        track: str,
        language: str,
        family: str,
        pair_slug: str,
        a: dict[str, Any],
        b: dict[str, Any],
        *,
        tier: int = 5,
        features: list[str] | None = None,
    ) -> None:
        pair_id = f"peb-fp-{language}-pair-{pair_slug}"
        base_feats = sorted(set([language, "polyglot-bench-v1-fp", *(features or [])]))
        for role, suffix, item in (("base", "a", a), ("counterfactual", "b", b)):
            tid = item.get("id") or f"peb-fp-{language}-{pair_slug}-{suffix}"
            meta = {
                "benchmark": POLYGLOT_BENCH_FP_VERSION,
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
    # TRACK 1: racket-typed-fp (10 tasks = 5 brand-new families / 5 pairs)
    # =========================================================================

    # 1. Brzozowski Derivative Regex Matcher (#lang typed/racket)
    rkt_regex = """#lang typed/racket
(struct REmpty () #:transparent)
(struct REps () #:transparent)
(struct RChar ([ch : Char]) #:transparent)
(struct RSeq ([a : Rx] [b : Rx]) #:transparent)
(struct RAlt ([a : Rx] [b : Rx]) #:transparent)
(struct RStar ([e : Rx]) #:transparent)
(define-type Rx (U REmpty REps RChar RSeq RAlt RStar))

(: nullable? (-> Rx Boolean))
(define (nullable? r)
  (match r
    [(REmpty) #f]
    [(REps) #t]
    [(RChar _) #f]
    [(RSeq a b) (and (nullable? a) (nullable? b))]
    [(RAlt a b) (or (nullable? a) (nullable? b))]
    [(RStar _) #t]))

(: deriv (-> Char Rx Rx))
(define (deriv c r)
  (match r
    [(REmpty) (REmpty)]
    [(REps) (REmpty)]
    [(RChar ch) (if (char=? c ch) (REps) (REmpty))]
    [(RAlt a b) (RAlt (deriv c a) (deriv c b))]
    [(RStar e) (RSeq (deriv c e) (RStar e))]
    [(RSeq a b)
     (define da (RSeq (deriv c a) b))
     (if (nullable? a) (RAlt da (deriv c b)) da)]))

(: rx-match? (-> Rx String Boolean))
(define (rx-match? r s)
  (define final : Rx
    (for/fold ([cur : Rx r]) ([ch (in-string s)])
      (deriv ch cur)))
  (nullable? final))

(: check-pattern (-> Integer String Boolean))
(define (check-pattern pat-id s)
  (define rx : Rx
    (if (= pat-id 0)
        ;; (a|b)*abb
        (RSeq (RStar (RAlt (RChar #\\a) (RChar #\\b)))
              (RSeq (RChar #\\a) (RSeq (RChar #\\b) (RChar #\\b))))
        ;; (ab)*c
        (RSeq (RStar (RSeq (RChar #\\a) (RChar #\\b))) (RChar #\\c))))
  (rx-match? rx s))
"""
    add_pair(
        "racket-typed-fp",
        "racket",
        "peb-fp-rkt-brzozowski-regex",
        "regex-deriv",
        {"entry": "check-pattern", "args": [0, "baabb"], "source": rkt_regex},
        {"entry": "check-pattern", "args": [0, "baaba"], "source": rkt_regex},
        features=["typed-racket", "algebraic-types", "brzozowski"],
    )

    # 2. Cron Schedule Window Matcher (#lang typed/racket)
    rkt_cron = """#lang typed/racket
(struct AnyTick () #:transparent)
(struct StepTick ([step : Integer]) #:transparent)
(struct RangeTick ([lo : Integer] [hi : Integer]) #:transparent)
(define-type FieldSpec (U AnyTick StepTick RangeTick))

(: field-matches? (-> FieldSpec Integer Boolean))
(define (field-matches? spec v)
  (match spec
    [(AnyTick) #t]
    [(StepTick k) (= (modulo v k) 0)]
    [(RangeTick lo hi) (and (>= v lo) (<= v hi))]))

(: next-fire-ticks (-> Integer Integer Integer Integer (Listof Integer)))
(define (next-fire-ticks start-min limit step-min hi-bound)
  (define spec-a : FieldSpec (StepTick step-min))
  (define spec-b : FieldSpec (RangeTick 10 hi-bound))
  (let loop : (Listof Integer) ([t : Integer start-min] [acc : (Listof Integer) '()])
    (cond
      [(or (>= (length acc) limit) (> t 59)) (reverse acc)]
      [(and (field-matches? spec-a t) (field-matches? spec-b t))
       (loop (+ t 1) (cons t acc))]
      [else (loop (+ t 1) acc)])))
"""
    add_pair(
        "racket-typed-fp",
        "racket",
        "peb-fp-rkt-cron-matcher",
        "cron-window",
        {"entry": "next-fire-ticks", "args": [8, 4, 5, 35], "source": rkt_cron},
        {"entry": "next-fire-ticks", "args": [8, 4, 6, 35], "source": rkt_cron},
        features=["typed-racket", "algebraic-types", "tail-recursion"],
    )

    # 3. Occurrence-Typed Sparse Matrix Min-Cost Path DP (#lang typed/racket)
    rkt_grid = """#lang typed/racket
(: min-grid-cost (-> (Listof (Listof Integer)) Integer))
(define (min-grid-cost grid)
  (define rows (length grid))
  (define cols (length (car grid)))
  (define inf 999999)
  (define dp : (Vectorof Integer) (make-vector (* rows cols) inf))
  (: idx (-> Integer Integer Integer))
  (define (idx r c) (+ (* r cols) c))
  (define gvec : (Vectorof (Vectorof Integer))
    (for/vector : (Vectorof (Vectorof Integer)) ([row (in-list grid)]) (list->vector row)))
  (define start-val (vector-ref (vector-ref gvec 0) 0))
  (when (>= start-val 0)
    (vector-set! dp 0 start-val))
  (for ([r (in-range rows)])
    (for ([c (in-range cols)])
      (unless (and (= r 0) (= c 0))
        (define cell (vector-ref (vector-ref gvec r) c))
        (when (>= cell 0)
          (define from-up (if (> r 0) (vector-ref dp (idx (- r 1) c)) inf))
          (define from-left (if (> c 0) (vector-ref dp (idx r (- c 1))) inf))
          (define best (min from-up from-left))
          (when (< best inf)
            (vector-set! dp (idx r c) (+ best cell)))))))
  (define ans (vector-ref dp (idx (- rows 1) (- cols 1))))
  (if (>= ans inf) -1 ans))
"""
    add_pair(
        "racket-typed-fp",
        "racket",
        "peb-fp-rkt-grid-dp",
        "grid-blocked",
        {"entry": "min-grid-cost", "args": [[[1, 3, 1], [1, -1, 1], [4, 2, 1]]], "source": rkt_grid},
        {"entry": "min-grid-cost", "args": [[[1, 3, -1], [1, -1, 1], [4, 2, 1]]], "source": rkt_grid},
        features=["typed-racket", "dp", "vector"],
    )

    # 4. Multi-file Typed Racket Warehouse Pick-Pack Engine
    rkt_wh_inv = """#lang typed/racket
(provide (struct-out BinItem) bin-weight)
(struct BinItem ([code : String] [weight : Integer] [fragile : Boolean]) #:transparent)

(: bin-weight (-> BinItem Integer))
(define (bin-weight b)
  (if (BinItem-fragile b) (+ (BinItem-weight b) 2) (BinItem-weight b)))
"""
    rkt_wh_pack = """#lang typed/racket
(require "inventory.rkt")
(provide pack-boxes)

(: pack-boxes (-> (Listof BinItem) Integer (Listof Integer)))
(define (pack-boxes items box-cap)
  (let loop : (Listof Integer)
       ([rest : (Listof BinItem) items] [cur-load : Integer 0] [boxes : Integer 1] [total-w : Integer 0])
    (match rest
      ['() (list boxes total-w cur-load)]
      [(cons it tail)
       (define w (bin-weight it))
       (if (> (+ cur-load w) box-cap)
           (loop tail w (+ boxes 1) (+ total-w w))
           (loop tail (+ cur-load w) boxes (+ total-w w)))])))
"""
    rkt_wh_main = """#lang typed/racket
(require "inventory.rkt" "packer.rkt")
(provide plan-shipment)

(: plan-shipment (-> (Listof (List String Integer Boolean)) Integer (Listof Integer)))
(define (plan-shipment raw cap)
  (define items : (Listof BinItem)
    (for/list : (Listof BinItem) ([r (in-list raw)])
      (BinItem (car r) (cadr r) (caddr r))))
  (pack-boxes items cap))
"""
    add_pair(
        "racket-typed-fp",
        "racket",
        "peb-fp-rkt-mf-warehouse",
        "mf-pack",
        {
            "entry": "plan-shipment",
            "entryFile": "main.rkt",
            "files": {"main.rkt": rkt_wh_main, "inventory.rkt": rkt_wh_inv, "packer.rkt": rkt_wh_pack},
            "args": [[["A", 4, False], ["B", 5, True], ["C", 3, False], ["D", 6, True]], 10],
            "codeLoadPlan": [{"path": "inventory.rkt"}, {"path": "packer.rkt"}],
        },
        {
            "entry": "plan-shipment",
            "entryFile": "main.rkt",
            "files": {"main.rkt": rkt_wh_main, "inventory.rkt": rkt_wh_inv, "packer.rkt": rkt_wh_pack},
            "args": [[["A", 4, False], ["B", 5, True], ["C", 3, False], ["D", 6, True]], 12],
            "codeLoadPlan": [{"path": "inventory.rkt"}, {"path": "packer.rkt"}],
        },
        features=["typed-racket", "multifile", "parallel-code-load"],
    )

    # 5. Stateful Host RPC Typed Racket Circuit Breaker
    rkt_cb = """#lang typed/racket
(require/typed "host.rkt"
  [host-kv-get-int (-> String (U Integer False))]
  [host-kv-set (-> String Any Void)]
  [host-fs-write-text (-> String String Void)])

(: record-probe (-> String Boolean Integer String))
(define (record-probe svc ok? trip-limit)
  (define fails (or (host-kv-get-int (string-append svc ":fails")) 0))
  (cond
    [ok?
     (host-kv-set (string-append svc ":fails") 0)
     (host-kv-set (string-append svc ":state") "CLOSED")
     (host-fs-write-text "/cb.log" (string-append svc ":CLOSED"))
     "CLOSED"]
    [else
     (define nxt (+ fails 1))
     (host-kv-set (string-append svc ":fails") nxt)
     (define st (if (>= nxt trip-limit) "OPEN" "HALF"))
     (host-kv-set (string-append svc ":state") st)
     (host-fs-write-text "/cb.log" (format "~a:~a:~a" svc st nxt))
     st]))
"""
    add_pair(
        "racket-typed-fp",
        "racket",
        "peb-fp-rkt-host-circuit",
        "host-cb-trip",
        {
            "entry": "record-probe",
            "args": ["auth", False, 3],
            "worldMode": "stateful",
            "initialWorld": {"kv": {"auth:fails": 1, "auth:state": "CLOSED"}, "fs": {}},
            "source": rkt_cb,
        },
        {
            "entry": "record-probe",
            "args": ["auth", False, 3],
            "worldMode": "stateful",
            "initialWorld": {"kv": {"auth:fails": 2, "auth:state": "HALF"}, "fs": {}},
            "source": rkt_cb,
        },
        features=["typed-racket", "stateful-world", "host-rpc"],
    )

    # =========================================================================
    # TRACK 2: haskell-typed-fp (10 tasks = 5 brand-new families / 5 pairs)
    # =========================================================================

    # 1. Pure Haskell Brzozowski Regex Derivative Matcher
    hs_regex = """module Solution where
import Data.List (foldl')

data Regex
  = REmpty
  | REps
  | RChar Char
  | RSeq Regex Regex
  | RAlt Regex Regex
  | RStar Regex
  deriving (Eq, Show)

nullable :: Regex -> Bool
nullable REmpty = False
nullable REps = True
nullable (RChar _) = False
nullable (RSeq a b) = nullable a && nullable b
nullable (RAlt a b) = nullable a || nullable b
nullable (RStar _) = True

deriv :: Char -> Regex -> Regex
deriv _ REmpty = REmpty
deriv _ REps = REmpty
deriv c (RChar x) = if c == x then REps else REmpty
deriv c (RAlt a b) = RAlt (deriv c a) (deriv c b)
deriv c (RStar e) = RSeq (deriv c e) (RStar e)
deriv c (RSeq a b) =
  let da = RSeq (deriv c a) b
  in if nullable a then RAlt da (deriv c b) else da

matchesRx :: Int -> String -> Bool
matchesRx patId s =
  let rx =
        if patId == 0
          then RSeq (RStar (RAlt (RChar 'a') (RChar 'b'))) (RSeq (RChar 'a') (RSeq (RChar 'b') (RChar 'b')))
          else RSeq (RStar (RSeq (RChar 'a') (RChar 'b'))) (RChar 'c')
  in nullable (foldl' (flip deriv) rx s)
"""
    add_pair(
        "haskell-typed-fp",
        "haskell",
        "peb-fp-hs-brzozowski-regex",
        "regex-deriv",
        {"entry": "matchesRx", "args": [0, "baabb"], "source": hs_regex},
        {"entry": "matchesRx", "args": [0, "baaba"], "source": hs_regex},
        features=["adt", "brzozowski", "foldl-prime"],
    )

    # 2. Pure Haskell Greedy Huffman Tree Weighted Path Length
    hs_huff = """module Solution where
import Data.List (insertBy)
import Data.Ord (comparing)

data HTree = HLeaf Int | HNode Int HTree HTree
  deriving (Eq, Show)

hWeight :: HTree -> Int
hWeight (HLeaf w) = w
hWeight (HNode w _ _) = w

buildHuffman :: [HTree] -> HTree
buildHuffman [t] = t
buildHuffman (a:b:rest) =
  let merged = HNode (hWeight a + hWeight b) a b
  in buildHuffman (insertBy (comparing hWeight) merged rest)
buildHuffman [] = HLeaf 0

weightedBits :: Int -> HTree -> Int
weightedBits depth (HLeaf w) = depth * w
weightedBits depth (HNode _ l r) = weightedBits (depth + 1) l + weightedBits (depth + 1) r

huffmanTotalBits :: [Int] -> Int
huffmanTotalBits freqs =
  let sorted = foldr (insertBy (comparing hWeight) . HLeaf) [] freqs
  in weightedBits 0 (buildHuffman sorted)
"""
    add_pair(
        "haskell-typed-fp",
        "haskell",
        "peb-fp-hs-huffman-bits",
        "huffman-freq",
        {"entry": "huffmanTotalBits", "args": [[5, 9, 12, 13, 16, 45]], "source": hs_huff},
        {"entry": "huffmanTotalBits", "args": [[5, 9, 12, 13, 25, 36]], "source": hs_huff},
        features=["adt", "tree", "greedy"],
    )

    # 3. Lazy Infinite Pascal Triangle Stream & Diagonal Sum
    hs_pascal = """module Solution where

pascal :: [[Integer]]
pascal = iterate nextRow [1]
  where
    nextRow row = zipWith (+) (0 : row) (row ++ [0])

pascalDiagSummary :: Int -> Int -> (Integer, Integer)
pascalDiagSummary rowIdx colIdx =
  let row = pascal !! rowIdx
      val = row !! colIdx
      diagSum = sum [pascal !! r !! colIdx | r <- [colIdx .. rowIdx]]
  in (val, diagSum)
"""
    add_pair(
        "haskell-typed-fp",
        "haskell",
        "peb-fp-hs-lazy-pascal",
        "pascal-diag",
        {"entry": "pascalDiagSummary", "args": [7, 3], "source": hs_pascal},
        {"entry": "pascalDiagSummary", "args": [8, 3], "source": hs_pascal},
        features=["lazy-streams", "iterate", "zipWith"],
    )

    # 4. Multi-file Haskell Job Slot Scheduler
    hs_job_mod = """module JobModel where

data Job = Job
  { jobCost :: Int
  , jobUrgent :: Bool
  } deriving (Eq, Show)

effCost :: Job -> Int
effCost j = if jobUrgent j then jobCost j + 2 else jobCost j
"""
    hs_job_alloc = """module SlotAlloc where
import JobModel (Job(..), effCost)

packSlots :: Int -> [Job] -> (Int, Int, Int)
packSlots cap jobs = go jobs 0 1 0
  where
    go [] cur slots tot = (slots, tot, cur)
    go (j:js) cur slots tot =
      let w = effCost j
      in if cur + w > cap
           then go js w (slots + 1) (tot + w)
           else go js (cur + w) slots (tot + w)
"""
    hs_job_main = """module Solution where
import JobModel (Job(..))
import SlotAlloc (packSlots)

scheduleJobs :: [(Int, Bool)] -> Int -> (Int, Int, Int)
scheduleJobs raw cap = packSlots cap [Job c u | (c, u) <- raw]
"""
    add_pair(
        "haskell-typed-fp",
        "haskell",
        "peb-fp-hs-mf-scheduler",
        "mf-slots",
        {
            "entry": "scheduleJobs",
            "entryFile": "Solution.hs",
            "files": {"Solution.hs": hs_job_main, "JobModel.hs": hs_job_mod, "SlotAlloc.hs": hs_job_alloc},
            "args": [[[4, False], [5, True], [3, False], [6, True]], 10],
            "codeLoadPlan": [{"path": "JobModel.hs"}, {"path": "SlotAlloc.hs"}],
        },
        {
            "entry": "scheduleJobs",
            "entryFile": "Solution.hs",
            "files": {"Solution.hs": hs_job_main, "JobModel.hs": hs_job_mod, "SlotAlloc.hs": hs_job_alloc},
            "args": [[[4, False], [5, True], [3, False], [6, True]], 12],
            "codeLoadPlan": [{"path": "JobModel.hs"}, {"path": "SlotAlloc.hs"}],
        },
        features=["multifile", "parallel-code-load"],
    )

    # 5. Stateful Host RPC Haskell Circuit Breaker
    hs_cb = """module Solution where
import qualified Host

recordProbe :: String -> Bool -> Int -> IO String
recordProbe svc ok tripLimit = do
  mf <- Host.kvGetInt (svc ++ ":fails")
  let fails = maybe 0 id mf
  if ok
    then do
      Host.kvSet (svc ++ ":fails") (0 :: Int)
      Host.kvSet (svc ++ ":state") "CLOSED"
      Host.fsWriteText "/cb.log" (svc ++ ":CLOSED")
      return "CLOSED"
    else do
      let nxt = fails + 1
      Host.kvSet (svc ++ ":fails") nxt
      let st = if nxt >= tripLimit then "OPEN" else "HALF"
      Host.kvSet (svc ++ ":state") st
      Host.fsWriteText "/cb.log" (svc ++ ":" ++ st ++ ":" ++ show nxt)
      return st
"""
    add_pair(
        "haskell-typed-fp",
        "haskell",
        "peb-fp-hs-host-circuit",
        "host-cb-trip",
        {
            "entry": "recordProbe",
            "args": ["auth", False, 3],
            "worldMode": "stateful",
            "initialWorld": {"kv": {"auth:fails": 1, "auth:state": "CLOSED"}, "fs": {}},
            "source": hs_cb,
        },
        {
            "entry": "recordProbe",
            "args": ["auth", False, 3],
            "worldMode": "stateful",
            "initialWorld": {"kv": {"auth:fails": 2, "auth:state": "HALF"}, "fs": {}},
            "source": hs_cb,
        },
        features=["stateful-world", "host-rpc", "io-monad"],
    )

    return specs


def run_live_bridge_replay(rows: list[dict[str, Any]]) -> dict[str, Any]:
    passed = 0
    failures: list[dict[str, Any]] = []
    with Bridge(_REPO_ROOT, timeout=60) as bridge:
        for row in rows:
            sid: str | None = None
            try:
                started = bridge.request("start", task=row["task"])
                sid = started["sessionId"]
                msgs = row["messages"]
                done = False
                grade: dict[str, Any] = {}
                pos = 0
                while pos < len(msgs):
                    m = msgs[pos]
                    if not isinstance(m, dict) or m.get("role") != "assistant":
                        pos += 1
                        continue
                    exp_obs: list[dict[str, Any]] = []
                    look = pos + 1
                    while look < len(msgs) and isinstance(msgs[look], dict) and msgs[look].get("role") == "tool":
                        exp_obs.append(msgs[look])
                        look += 1
                    resp = bridge.request("step", sessionId=sid, action=_step_action(m), generatedTokens=0)
                    act_obs = resp.get("messages") or []
                    if len(act_obs) != len(exp_obs):
                        raise RuntimeError(f"obs count mismatch at {pos}")
                    for exp, act in zip(exp_obs, act_obs):
                        if exp.get("name") != act.get("name") or exp.get("content") != act.get("content"):
                            raise RuntimeError(f"obs content mismatch at {pos}")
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
    return {"total": len(rows), "passed": passed, "failed": len(failures), "failures": failures}


def run_inkling_preflight(rows: list[dict[str, Any]], max_context: int = 65536) -> dict[str, Any]:
    adapter = TinkerAdapter({
        "model": "thinkingmachines/Inkling-2-Mini:peft:65536:free",
        "max_context_tokens": max_context,
        "max_tokens": 4096,
    })
    pts: list[int] = []
    tts: list[int] = []
    errs: list[dict[str, Any]] = []
    for row in rows:
        msgs = row["messages"]
        init_end = next((i + 1 for i, m in enumerate(msgs) if m.get("role") == "user"), 0)
        try:
            vp = adapter.validate_prompt(msgs[:init_end])
            pt = int(vp["prompt_tokens"])
            datums = adapter.render_sft(msgs)
            if not datums:
                raise RuntimeError("empty datums")
            tt = max(len(d.model_input.to_ints()) + 1 for d in datums)
            if tt > max_context:
                raise RuntimeError(f"tt {tt} > {max_context}")
            pts.append(pt)
            tts.append(tt)
            row.setdefault("metadata", {}).update({"inklingPromptTokens": pt, "inklingTotalTokens": tt})
        except Exception as exc:
            errs.append({"id": row["id"], "error": str(exc)})
    return {
        "checked": len(rows),
        "passed": len(rows) - len(errs),
        "failed": len(errs),
        "errors": errs,
        "promptTokens": {"min": min(pts) if pts else 0, "max": max(pts) if pts else 0, "mean": round(statistics.fmean(pts), 2) if pts else 0.0},
        "totalTokens": {"min": min(tts) if tts else 0, "max": max(tts) if tts else 0, "mean": round(statistics.fmean(tts), 2) if tts else 0.0},
    }


def run_five_axis_audit(rows: list[dict[str, Any]], ref_paths: list[Path]) -> dict[str, Any]:
    axes: dict[str, set[str]] = {
        "task_id": set(),
        "family": set(),
        "sourceHash": set(),
        "split_component": set(),
        "normalized_source_sha256": set(),
    }
    my_mf_keysets: set[frozenset[str]] = set()
    for r in rows:
        row_axes = _extract_row_five_axes(r)
        for k in axes:
            axes[k].update(row_axes[k])
        f = (r.get("task") or {}).get("files")
        if isinstance(f, dict) and f:
            my_mf_keysets.add(frozenset(f.keys()))

    per_ref: dict[str, Any] = {}
    total_leaks = 0
    for rp in ref_paths:
        if not rp.is_file():
            per_ref[str(rp)] = {"exists": False, "rowsScanned": 0, "leaks": 0}
            continue
        hits: dict[str, list[str]] = {k: [] for k in axes}
        scanned = 0
        with rp.open("r", encoding="utf-8") as fh:
            for line in fh:
                s = line.strip()
                if not s:
                    continue
                scanned += 1
                obj = json.loads(s)
                t = obj.get("task") if isinstance(obj.get("task"), dict) else {}
                for ax, cands in (
                    ("task_id", (obj.get("id"), t.get("id"))),
                    ("family", (obj.get("family"), t.get("family"))),
                    ("sourceHash", (obj.get("sourceHash"), obj.get("source_hash"), t.get("sourceHash"))),
                    ("split_component", (obj.get("split_component"), t.get("split_component"))),
                ):
                    for cv in cands:
                        if isinstance(cv, str) and cv in axes[ax] and len(hits[ax]) < 5:
                            hits[ax].append(cv)
                tf = t.get("files")
                need_norm = True
                if isinstance(tf, dict) and tf:
                    need_norm = frozenset(tf.keys()) in my_mf_keysets
                if need_norm:
                    nh = normalized_source_hashes(obj)
                    ov = nh & axes["normalized_source_sha256"]
                    if ov and len(hits["normalized_source_sha256"]) < 5:
                        hits["normalized_source_sha256"].append(sorted(ov)[0])
        leaks = sum(len(v) for v in hits.values())
        total_leaks += leaks
        per_ref[str(rp)] = {"exists": True, "rowsScanned": scanned, "leaks": leaks, "overlaps": {k: v for k, v in hits.items() if v}}
        print(f"[polyglot-bench-v1-fp audit] {rp.name}: scanned={scanned} leaks={leaks}", file=sys.stderr, flush=True)
    return {"zeroLeakage": total_leaks == 0, "totalLeaks": total_leaks, "references": per_ref}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    specs = build_fp_bench_specs()
    rows: list[dict[str, Any]] = []
    by_pair: dict[str, list[dict[str, Any]]] = {}

    for idx, spec in enumerate(specs, start=1):
        ex = export_multilang_example(spec, trace_format="compact", reasoning_channel="thinking")
        ex["benchmark"] = POLYGLOT_BENCH_FP_VERSION
        ex["track"] = spec["track"]
        ex["language"] = spec["language"]
        ex["pair_id"] = spec["pair_id"]
        ex["split"] = "benchmark"
        ex["split_component"] = f"polyglot-bench-v1-fp:{spec['track']}:{spec['family']}"
        ex["taskHash"] = _sha256_text(_json_compact(ex["task"]))
        rows.append(ex)
        by_pair.setdefault(spec["pair_id"], []).append(ex)
        print(f"[polyglot-bench-v1-fp] exported {idx}/{len(specs)} ({spec['id']})", file=sys.stderr, flush=True)

    for pid, members in sorted(by_pair.items()):
        sigs = {_final_sig(m) for m in members}
        if len(sigs) < 2:
            raise RuntimeError(f"Non-divergent benchmark pair {pid}")

    replay = run_live_bridge_replay(rows)
    if replay["failed"] != 0:
        raise RuntimeError(f"Live bridge replay failed: {replay}")

    inkling = run_inkling_preflight(rows)
    if inkling["failed"] != 0:
        raise RuntimeError(f"Inkling preflight failed: {inkling}")

    audit = run_five_axis_audit(rows, DEFAULT_AUDIT_REFS)
    if not audit["zeroLeakage"]:
        raise RuntimeError(f"Zero-leakage audit failed: {audit}")

    bench_path = args.out_dir / "benchmark.jsonl"
    with bench_path.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(_json_compact(r) + "\n")

    manifest = {
        "benchmark": POLYGLOT_BENCH_FP_VERSION,
        "version": POLYGLOT_BENCH_FP_VERSION,
        "createdAt": datetime.now(timezone.utc).isoformat(),
        "frozen": True,
        "benchmarkFile": str(bench_path),
        "sha256": _sha256_file(bench_path),
        "sizeBytes": bench_path.stat().st_size,
        "totalTasks": len(rows),
        "tracks": list(POLYGLOT_BENCH_FP_TRACKS),
        "countsByTrack": dict(sorted(Counter(r["track"] for r in rows).items())),
        "countsByLanguage": dict(sorted(Counter(r["language"] for r in rows).items())),
        "countsByBucket": dict(sorted(Counter(task_eval_bucket(r) for r in rows).items())),
        "causalPairs": len(by_pair),
        "allPairsDiverged": True,
        "liveBridgeReplay": replay,
        "inklingPreflight": inkling,
        "zeroLeakage": audit["zeroLeakage"],
    }
    atomic_json(args.out_dir / "manifest.json", manifest)
    atomic_json(args.out_dir / "audit.json", audit)
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
