#!/usr/bin/env python3
"""Wave 22B Diversity Drive for Lean 4 & Dafny 4.

Generates & verifies:
  1. `runs/wave22b-formal-diversity/messy-formal.jsonl` (32 tasks across 8 real OSS repos:
     16 Lean 4 + 16 Dafny 4, strictly disjoint from `FormalExecBench v1`).
     Exercises messy OS side-effects missing from Wave 22:
       - non-empty `stdin` pipelines
       - directory scanning (`fs.readdir`)
       - file/lockfile deletion (`fs.unlink`)
       - non-zero `exitCode` + real diagnostic `stderr`
       - varied entrypoints (`bin/cli.lean`, `app/Runner.lean`, `tools/JsonPipe.lean`,
         `cli/Check.lean`, `cmd/Tool.dfy`, `cli/Verify.dfy`, `app/Auditor.dfy`, `bin/Solver.dfy`)
       - pure local FS+stdin+env tasks (no HTTP) mixed with HTTP retry + multi-file FS tasks
  2. Formal-Contract `spec_to_exec` datasets:
       - `runs/wave22b-formal-diversity/formal-spec-to-exec.jsonl` (48 train tasks derived
         strictly from `runs/wave22-formal-oss/wave22-formal-oss.jsonl`)
       - `runs/formal-exec-bench-v1/formal-spec-bench.jsonl` (16 disjoint eval tasks derived
         strictly from `runs/formal-exec-bench-v1/benchmark.jsonl`)
     Strips vendored implementation bodies while preserving authentic formal contracts
     (`requires`/`ensures`/`modifies`/`reads`/`decreases`/`invariant` in Dafny;
      `structure`/`inductive`/`theorem`/typed `def` signatures + docstrings in Lean 4),
     paired with `src/Main.*` CLI orchestration and graded live via the Bridge.

Runs 100% native 2x + trace parity verification (Part 1), Dafny formal verification,
100% live Bridge replay (`start`/`step`/`grade`) on all 3 corpora, exact 65,536-token
Inkling SFT preflight, and zero-leakage audits, writing `manifest.json` & `audit.json`.
"""

from __future__ import annotations

import argparse
from collections import Counter
from contextlib import contextmanager
import copy
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from typing import Any, Iterator

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(_REPO_ROOT / "training"), str(_REPO_ROOT / "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from tinker_js.spec_to_exec import (  # noqa: E402
    CODE_BROWSE_TOOLS,
    SPEC_TO_EXEC_SYSTEM_PROMPT,
    _extract_thinking_and_text,
    _extract_tool_declarations,
    _parse_completion_from_assistant_text,
    _tool_call_names,
    build_spec_to_exec_prompt_messages,
    extract_spec_body_from_user_message,
    filter_spec_to_exec_tools,
    flatten_completion_action,
    normalize_language,
    spec_hash,
)
from wave17a_oss_lib import detect_license  # noqa: E402
from wave22_oss_lib import (  # noqa: E402
    clone_oss_repo,
    export_real_io_pair,
    extract_oss_repo,
    json_compact,
    read_oss_files,
    sha256_text,
    verify_dafny_files,
)
import wave22_lang_dafny as _w22_dfy  # noqa: E402
import wave22_lang_lean as _w22_lean  # noqa: E402


def _load_mod(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_w19 = _load_mod("build_wave19_mod", _REPO_ROOT / "tools" / "build-wave19-bottleneck-oss.py")
_w21 = _load_mod("build_wave21_mod", _REPO_ROOT / "tools" / "build-wave21-targeted-oss.py")

OUT_DIR = _REPO_ROOT / "runs" / "wave22b-formal-diversity"
WAVE22_TRAIN_PATH = _REPO_ROOT / "runs" / "wave22-formal-oss" / "wave22-formal-oss.jsonl"
FEB_V1_PATH = _REPO_ROOT / "runs" / "formal-exec-bench-v1" / "benchmark.jsonl"
EVAL_SPEC_BENCH_PATH = _REPO_ROOT / "runs" / "formal-exec-bench-v1" / "formal-spec-bench.jsonl"

WAVE22B_NAME = "wave22b-formal-diversity"
FORMAL_EVAL_REPOS = frozenset({
    "scidonia/lexpat",
    "nasa-jpl/l4yaml",
    "cedar-policy/cedar-spec",
    "consensys/wrappedether.dfy",
    "guimath/bptree-verif",
    "namin/dafny-sandbox",
})


@contextmanager
def _sparse_clone_oss_repo(repo: str, sparse_paths: list[str], *, timeout_s: int = 90) -> Iterator[tuple[Path, dict[str, Any]]]:
    """Shallow sparse clone for large OSS monorepos (e.g. `dafny-lang/dafny`)."""
    if repo.strip().lower() in FORMAL_EVAL_REPOS:
        raise RuntimeError(f"Disjointness violation: {repo} is in FormalExecBench v1!")
    url = f"https://github.com/{repo}.git"
    with tempfile.TemporaryDirectory(prefix="w22b-sparse-") as td:
        dest = Path(td) / "repo"
        subprocess.run(
            ["git", "clone", "--depth", "1", "--filter=blob:none", "--sparse", "--quiet", url, str(dest)],
            check=True,
            timeout=timeout_s,
            capture_output=True,
            text=True,
        )
        subprocess.run(
            ["git", "-C", str(dest), "sparse-checkout", "set", *sparse_paths],
            check=True,
            timeout=timeout_s,
            capture_output=True,
            text=True,
        )
        commit = subprocess.check_output(["git", "-C", str(dest), "rev-parse", "HEAD"], text=True).strip()
        lic = detect_license(dest)
        meta = {
            "oss_repo": repo,
            "oss_url": f"https://github.com/{repo}",
            "oss_ref": "HEAD",
            "oss_commit": commit,
            "oss_license": lic,
        }
        yield dest, meta


# ---------------------------------------------------------------------------
# Shared Lean 4 & Dafny 4 Messy-IO Host Libraries
# ---------------------------------------------------------------------------

LEAN_LIB_FS = r"""namespace AppFs

def readText (path : String) : IO String := do
  IO.FS.readFile ⟨path⟩

def writeAtomic (path content : String) : IO Unit := do
  let p : System.FilePath := ⟨path⟩
  if let some dir := p.parent then
    let ds := dir.toString
    if !ds.isEmpty && ds != "." then
      IO.FS.createDirAll dir
  let tmp : System.FilePath := ⟨path ++ ".tmp"⟩
  IO.FS.writeFile tmp content
  IO.FS.rename tmp p

def removeIfExists (path : String) : IO Unit := do
  let p : System.FilePath := ⟨path⟩
  if ← p.pathExists then
    IO.FS.removeFile p

def listDirSorted (dir : String) : IO (Array String) := do
  let p : System.FilePath := ⟨dir⟩
  if !(← p.pathExists) then
    return #[]
  let entries ← System.FilePath.readDir p
  return (entries.map (·.fileName)).qsort (· < ·)

def splitLinesClean (s : String) : List String :=
  (s.splitOn "\n").map (fun l =>
    let cs := l.toList.reverse.dropWhile (· == '\r')
    String.ofList cs.reverse
  ) |>.filter (fun l => !l.isEmpty)

end AppFs
"""

LEAN_LIB_HTTP = r"""namespace AppHttp

structure HttpResp where
  status : Nat
  body : String
  tries : Nat
deriving Repr, Inhabited

def isWs (c : Char) : Bool :=
  c == ' ' || c == '\t' || c == '\n' || c == '\r'

def trimStr (s : String) : String :=
  let cs := s.toList.dropWhile isWs
  String.ofList (cs.reverse.dropWhile isWs).reverse

def splitStatusBody (raw : String) : Nat × String :=
  let rev := raw.toList.reverse
  let codeRev := rev.takeWhile (· != '\n')
  let restRev := rev.dropWhile (· != '\n')
  let codeStr := trimStr (String.ofList codeRev.reverse)
  let body :=
    match restRev with
    | '\n' :: xs => String.ofList xs.reverse
    | _ => ""
  (codeStr.toNat?.getD 0, body)

def httpRequest (baseUrl method path authHeader payload : String) : IO HttpResp := do
  let url := baseUrl ++ path
  let mut args : Array String := #["-sS", "-X", method]
  if !authHeader.isEmpty then
    args := args ++ #["-H", "Authorization: " ++ authHeader]
  if !payload.isEmpty then
    args := args ++ #["-H", "Content-Type: application/json", "--data-raw", payload]
  args := args ++ #["-w", "\n%{http_code}", url]
  let out ← IO.Process.output { cmd := "curl", args := args }
  let (st, bd) := splitStatusBody out.stdout
  return { status := st, body := bd, tries := 1 }

def httpGetRetry (baseUrl path authHeader : String) (maxAttempts : Nat) : IO HttpResp := do
  let cap := if maxAttempts == 0 then 1 else maxAttempts
  let mut attempt : Nat := 1
  let mut last : HttpResp := { status := 0, body := "", tries := 0 }
  while attempt <= cap do
    let r ← httpRequest baseUrl "GET" path authHeader ""
    last := { r with tries := attempt }
    if (r.status == 503 || r.status == 429) && attempt < cap then
      attempt := attempt + 1
    else
      return last
  return last

end AppHttp
"""

DAFNY_HOST_EXT_PY = r'''import os
import sys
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
    def ReadStdin():
        return _dafny.SeqWithoutIsStrInference(sys.stdin.read())

    @staticmethod
    def ListDir(path):
        p = _to_str(path)
        if not os.path.isdir(p):
            return _dafny.SeqWithoutIsStrInference([])
        return _dafny.SeqWithoutIsStrInference([_dafny.SeqWithoutIsStrInference(x) for x in sorted(os.listdir(p))])

    @staticmethod
    def WriteStderr(msg):
        sys.stderr.write(_to_str(msg))
        sys.stderr.flush()

    @staticmethod
    def ExitWithCode(code):
        sys.stdout.flush()
        sys.stderr.flush()
        sys.exit(int(code))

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

DAFNY_APP_HOST = _w22_dfy.APP_HOST_DFY.replace(
    "  method {:extern} EnsureDir(path: string)\n}",
    "  method {:extern} EnsureDir(path: string)\n"
    "  method {:extern} ReadStdin() returns (s: string)\n"
    "  method {:extern} ListDir(path: string) returns (entries: seq<string>)\n"
    "  method {:extern} WriteStderr(msg: string)\n"
    "  method {:extern} ExitWithCode(code: int)\n}",
)


# ---------------------------------------------------------------------------
# Part 1: 8 Real-OSS Messy CLI Programs (4 Lean 4 + 4 Dafny 4)
# ---------------------------------------------------------------------------

# 1. leanprover-community/batteries (v4.16.0) — bin/cli.lean (Pure local FS+stdin+env, NO HTTP)
MAIN_BATTERIES_LAZY = r"""import Batteries.Data.LazyList
import AppFs

set_option linter.deprecated false

def trimStr (s : String) : String :=
  let cs := s.toList.dropWhile (fun c => c == ' ' || c == '\t' || c == '\r' || c == '\n')
  String.ofList (cs.reverse.dropWhile (fun c => c == ' ' || c == '\t' || c == '\r' || c == '\n')).reverse

def parseNatList (s : String) : Option (List Nat) := do
  let toks := (s.splitOn ",").map trimStr |>.filter (fun t => !t.isEmpty)
  let mut acc : List Nat := []
  for tok in toks do
    match tok.toNat? with
    | some n => acc := acc ++ [n]
    | none => failure
  return acc

def main (args : List String) : IO UInt32 := do
  let takeN := ((args.headD "4").toNat?).getD 4
  let rawStdin ← (← IO.getStdin).readToEnd
  let scale := ((← IO.getEnv "SCALE").bind String.toNat?).getD 1
  let files ← AppFs.listDirSorted "inbox"
  if (trimStr rawStdin).isEmpty then
    AppFs.removeIfExists "locks/lazy.lock"
    IO.eprintln "LAZY_ERR: empty stdin stream"
    return 1
  let mut acc : LazyList Nat := LazyList.nil
  for f in files do
    let txt ← AppFs.readText ("inbox/" ++ f)
    match parseNatList txt with
    | some xs =>
      acc := LazyList.append acc (Thunk.mk fun () => LazyList.ofList xs)
      AppFs.removeIfExists ("inbox/" ++ f)
    | none =>
      AppFs.removeIfExists "locks/lazy.lock"
      IO.eprintln ("LAZY_ERR: invalid integer in " ++ f)
      return 2
  match parseNatList rawStdin with
  | none =>
    AppFs.removeIfExists "locks/lazy.lock"
    IO.eprintln "LAZY_ERR: malformed stdin csv"
    return 2
  | some stdinNums =>
    acc := LazyList.append acc (Thunk.mk fun () => LazyList.ofList stdinNums)
  let scaled := LazyList.map (· * scale) acc
  let picked := LazyList.take takeN scaled
  let total := picked.foldl (· + ·) 0
  AppFs.removeIfExists "locks/lazy.lock"
  AppFs.writeAtomic "out/lazy.txt" (s!"{picked}\nsum={total}\n")
  IO.println s!"LAZY_OK count={picked.length} sum={total}"
  return 0
"""

# 2. paulbutcher/lean-cbor — app/Runner.lean (Pure local FS+stdin+env, NO HTTP)
MAIN_CBOR_SPOOL = r"""import Cbor
import AppFs

def trimStr (s : String) : String :=
  let cs := s.toList.dropWhile (fun c => c == ' ' || c == '\t' || c == '\r' || c == '\n')
  String.ofList (cs.reverse.dropWhile (fun c => c == ' ' || c == '\t' || c == '\r' || c == '\n')).reverse

def toHexByte (b : UInt8) : String :=
  let d (n : UInt8) : Char := if n < 10 then Char.ofNat (48 + n.toNat) else Char.ofNat (87 + n.toNat)
  String.ofList [d (b >>> 4), d (b &&& 15)]

def bytesToHex (bs : ByteArray) : String :=
  String.join (bs.toList.map toHexByte)

def parseLine (line : String) : Option (Cbor.Key × Cbor.Item) :=
  match line.splitOn "=" with
  | [k, v] =>
    let k' := trimStr k
    let v' := trimStr v
    match Cbor.Key.text? k' with
    | none => none
    | some ck =>
      match v'.toInt? with
      | some i =>
        match Cbor.Value.ofInt? i with
        | some cv => some (ck, cv.item)
        | none => none
      | none =>
        match Cbor.Value.text? v' with
        | some cv => some (ck, cv.item)
        | none => none
  | _ => none

def main (args : List String) : IO UInt32 := do
  let tag := args.headD "spool"
  let strict := (← IO.getEnv "STRICT_MODE").getD "0"
  let rawStdin ← (← IO.getStdin).readToEnd
  let spoolFiles ← AppFs.listDirSorted "spool"
  let mut entries : List (Cbor.Key × Cbor.Item) := []
  for f in spoolFiles do
    let txt ← AppFs.readText ("spool/" ++ f)
    for ln in AppFs.splitLinesClean txt do
      match parseLine ln with
      | some kv => entries := entries ++ [kv]
      | none =>
        AppFs.removeIfExists "locks/cbor.lock"
        IO.eprintln ("CBOR_ERR: invalid line in " ++ f)
        return 1
    AppFs.removeIfExists ("spool/" ++ f)
  for ln in AppFs.splitLinesClean rawStdin do
    match parseLine ln with
    | some kv => entries := entries ++ [kv]
    | none =>
      AppFs.removeIfExists "locks/cbor.lock"
      IO.eprintln "CBOR_ERR: malformed stdin key=value"
      return 1
  if strict == "1" && entries.isEmpty then
    AppFs.removeIfExists "locks/cbor.lock"
    IO.eprintln "CBOR_ERR: strict mode requires non-empty packet"
    return 2
  let item := Cbor.Item.map entries
  let bytes := Cbor.Item.encode item
  let hex := bytesToHex bytes
  AppFs.removeIfExists "locks/cbor.lock"
  AppFs.writeAtomic "out/bundle.hex" (s!"tag={tag}\nbytes={bytes.size}\nhex={hex}\n")
  IO.println s!"CBOR_SPOOL tag={tag} bytes={bytes.size} hex={hex}"
  return 0
"""

# 3. paulbutcher/lean-json — tools/JsonPipe.lean (HTTP retry + stdin + readdir + unlink + stderr/exitCode)
MAIN_JSON_PIPE = r"""import Json.Number
import Json.Value
import Json.Array
import Json.Fold
import AppHttp
import AppFs

def parseNumLine (line : String) : Option (String × Json.Number) :=
  match line.splitOn "," with
  | [k, mStr, eStr] =>
    match (AppHttp.trimStr mStr).toInt?, (AppHttp.trimStr eStr).toInt? with
    | some m, some e => some (AppHttp.trimStr k, Json.Number.normalize m e)
    | _, _ => none
  | _ => none

def nodeCountAlg : Json.Alg Nat := {
  null := 1
  bool := fun _ => 1
  num := fun _ => 1
  str := fun _ => 1
  arr := fun xs => xs.foldl (· + ·) 1
  obj := fun fs => fs.foldl (fun acc (_, v) => acc + v) 1
}

def main (args : List String) : IO UInt32 := do
  let batchId := args.headD "b1"
  let baseUrl := (← IO.getEnv "API_BASE_URL").getD "http://api.local"
  let maxRetries := ((← IO.getEnv "MAX_RETRIES").bind String.toNat?).getD 2
  let rawStdin ← (← IO.getStdin).readToEnd
  let shardFiles ← AppFs.listDirSorted "shards"
  let mut allPairs : List (String × Json.Number) := []
  for f in shardFiles do
    let txt ← AppFs.readText ("shards/" ++ f)
    for ln in AppFs.splitLinesClean txt do
      match parseNumLine ln with
      | some p => allPairs := allPairs ++ [p]
      | none =>
        AppFs.removeIfExists "locks/json.lock"
        IO.eprintln ("JSON_ERR: malformed shard line in " ++ f)
        return 2
    AppFs.removeIfExists ("shards/" ++ f)
  for ln in AppFs.splitLinesClean rawStdin do
    match parseNumLine ln with
    | some p => allPairs := allPairs ++ [p]
    | none =>
      AppFs.removeIfExists "locks/json.lock"
      IO.eprintln "JSON_ERR: invalid number token in stdin"
      return 2
  let resp ← AppHttp.httpGetRetry baseUrl s!"/v1/json-shift?batch={batchId}" "" maxRetries
  if resp.status != 200 then
    AppFs.removeIfExists "locks/json.lock"
    IO.eprintln s!"JSON_ERR: upstream status={resp.status} tries={resp.tries}"
    return 1
  let shift := (AppHttp.trimStr resp.body).toInt?.getD 0
  let shifted := allPairs.map fun (k, n) => (k, Json.Number.mulPow10 n shift)
  let fields : Array (String × Json) := shifted.toArray.map fun (k, n) => (k, Json.num n)
  let doc : Json := Json.obj #[("batch", Json.str batchId), ("vals", Json.obj fields)]
  let nodes := nodeCountAlg.run doc
  let sorted := shifted.mergeSort (fun a b => Json.Number.cmp a.2 b.2 != .gt)
  let top := match sorted.reverse.head? with
    | some (k, n) => s!"{k}:{n.mantissa}e{n.exponent}"
    | none => "none"
  AppFs.writeAtomic "out/fold.txt" s!"batch={batchId}\nnodes={nodes}\ntop={top}\n"
  let _ ← AppHttp.httpRequest baseUrl "POST" "/v1/json-ack" "" s!"\{\"batch\":\"{batchId}\",\"nodes\":{nodes}}"
  AppFs.removeIfExists "locks/json.lock"
  IO.println s!"JSON_PIPE batch={batchId} nodes={nodes} top={top} tries={resp.tries}"
  return 0
"""

# 4. kim-em/lean-zip — cli/Check.lean (HTTP retry + stdin + readdir + unlink + stderr/exitCode)
MAIN_ZIP_BATCH = r"""import Zip.Native.Adler32
import Zip.Native.Crc32
import AppHttp
import AppFs

def main (args : List String) : IO UInt32 := do
  let job := args.headD "chk1"
  let baseUrl := (← IO.getEnv "API_BASE_URL").getD "http://api.local"
  let maxRetries := ((← IO.getEnv "MAX_RETRIES").bind String.toNat?).getD 2
  let expCrc := (← IO.getEnv "EXPECTED_CRC").bind String.toNat?
  let rawStdin ← (← IO.getStdin).readToEnd
  let blobFiles ← AppFs.listDirSorted "blobs"
  let mut combined := ByteArray.empty
  for f in blobFiles do
    let txt ← AppFs.readText ("blobs/" ++ f)
    combined := combined ++ txt.toUTF8
    AppFs.removeIfExists ("blobs/" ++ f)
  for ln in AppFs.splitLinesClean rawStdin do
    combined := combined ++ (AppHttp.trimStr ln).toUTF8
  let resp ← AppHttp.httpGetRetry baseUrl s!"/v1/zip-salt?job={job}" "" maxRetries
  if resp.status != 200 then
    AppFs.removeIfExists "tmp/stale.idx"
    IO.eprintln s!"ZIP_ERR: registry status={resp.status} tries={resp.tries}"
    return 1
  let full := combined ++ resp.body.toUTF8
  let adler := Adler32.Native.adler32 1 full
  let crc := Crc32.Native.crc32 0 full
  if let some want := expCrc then
    if crc.toNat != want then
      AppFs.removeIfExists "tmp/stale.idx"
      IO.eprintln s!"ZIP_ERR: crc mismatch got={crc} want={want}"
      return 2
  AppFs.removeIfExists "tmp/stale.idx"
  AppFs.writeAtomic "out/manifest.crc" s!"job={job}\nadler={adler}\ncrc={crc}\nsize={full.size}\n"
  let _ ← AppHttp.httpRequest baseUrl "POST" "/v1/zip-ack" "" s!"\{\"job\":\"{job}\",\"crc\":{crc}}"
  IO.println s!"ZIP_CHECK job={job} adler={adler} crc={crc} tries={resp.tries}"
  return 0
"""

# 5. dafny-lang/dafny (vstte2012/RingBuffer.dfy) — cmd/Tool.dfy (Pure local FS+stdin+env, NO HTTP)
MAIN_DFY_RING = r'''include "../vendor/RingBuffer.dfy"
include "../lib/AppHost.dfy"

method Main(args: seq<string>) {
  var capStr := HostExt.GetEnv("RING_CAP");
  var capVal := if |capStr| > 0 then AppHost.ParseInt(capStr) else 4;
  var cap: nat := if capVal > 0 then capVal as nat else 4;
  var rb := new RingBuffer<int>.Create(cap);
  var files := HostExt.ListDir("backlog");
  var i := 0;
  while i < |files|
    invariant rb.Valid() && fresh(rb.Repr)
    invariant rb.N == cap
  {
    var txt := AppHost.ReadText("backlog/" + files[i]);
    var lines := AppHost.NonEmptyLines(txt);
    var j := 0;
    while j < |lines|
      invariant rb.Valid() && fresh(rb.Repr)
      invariant rb.N == cap
    {
      var v := AppHost.ParseInt(lines[j]);
      if rb.len < cap {
        rb.Enqueue(v);
      }
      j := j + 1;
    }
    HostExt.RemoveIfExists("backlog/" + files[i]);
    i := i + 1;
  }
  var rawStdin := HostExt.ReadStdin();
  var cmds := AppHost.NonEmptyLines(rawStdin);
  var popped: seq<int> := [];
  var k := 0;
  while k < |cmds|
    invariant rb.Valid() && fresh(rb.Repr)
    invariant rb.N == cap
  {
    var c := cmds[k];
    if |c| >= 5 && c[..5] == "PUSH " {
      var v := AppHost.ParseInt(c[5..]);
      if rb.len >= cap {
        HostExt.RemoveIfExists("locks/ring.lock");
        HostExt.WriteStderr("RING_ERR: buffer full on PUSH\n");
        HostExt.ExitWithCode(2);
        return;
      }
      rb.Enqueue(v);
    } else if c == "POP" {
      if rb.len == 0 {
        HostExt.RemoveIfExists("locks/ring.lock");
        HostExt.WriteStderr("RING_ERR: underflow on POP\n");
        HostExt.ExitWithCode(1);
        return;
      }
      var x := rb.Dequeue();
      popped := popped + [x];
    } else {
      HostExt.RemoveIfExists("locks/ring.lock");
      HostExt.WriteStderr("RING_ERR: unknown command\n");
      HostExt.ExitWithCode(1);
      return;
    }
    k := k + 1;
  }
  HostExt.RemoveIfExists("locks/ring.lock");
  var outStr := "popped=" + AppHost.IntToStr(|popped|) + ",rem=" + AppHost.IntToStr(rb.len) + "\n";
  AppHost.WriteText("out/ring.txt", outStr);
  print "RING_OK ", outStr;
}
'''

# 6. dafny-lang/libraries — cli/Verify.dfy (Pure local FS+stdin+env, NO HTTP)
MAIN_DFY_LIBS_SPOOL = r'''include "../vendor/Collections/Sequences/MergeSort.dfy"
include "../vendor/Collections/Arrays/BinarySearch.dfy"
include "../lib/AppHost.dfy"

method Main(args: seq<string>) {
  var strict := HostExt.GetEnv("STRICT_SHARDS");
  var shardFiles := HostExt.ListDir("shards");
  if strict == "1" && |shardFiles| == 0 {
    HostExt.RemoveIfExists("tmp/stale.idx");
    HostExt.WriteStderr("LIBS_ERR: no shards in directory\n");
    HostExt.ExitWithCode(2);
    return;
  }
  var allNums: seq<int> := [];
  var i := 0;
  while i < |shardFiles| {
    var txt := AppHost.ReadText("shards/" + shardFiles[i]);
    var ls := AppHost.NonEmptyLines(txt);
    var j := 0;
    while j < |ls| {
      allNums := allNums + [AppHost.ParseInt(ls[j])];
      j := j + 1;
    }
    HostExt.RemoveIfExists("shards/" + shardFiles[i]);
    i := i + 1;
  }
  var rawStdin := HostExt.ReadStdin();
  var qLines := AppHost.NonEmptyLines(rawStdin);
  if |qLines| == 0 {
    HostExt.RemoveIfExists("tmp/stale.idx");
    HostExt.WriteStderr("LIBS_ERR: empty query stdin\n");
    HostExt.ExitWithCode(1);
    return;
  }
  var less := (x: int, y: int) => x < y;
  var sorted := Seq.MergeSort.MergeSortBy(allNums, (x: int, y: int) => x <= y);
  var arr := new int[|sorted|](k requires 0 <= k < |sorted| => sorted[k]);
  var hits := 0;
  var misses := 0;
  var qi := 0;
  while qi < |qLines|
    invariant arr[..] == sorted
  {
    var q := AppHost.ParseInt(qLines[qi]);
    var res := BinarySearch.BinarySearch(arr, q, less);
    if res.Some? {
      hits := hits + 1;
    } else {
      misses := misses + 1;
    }
    qi := qi + 1;
  }
  HostExt.RemoveIfExists("tmp/stale.idx");
  var report := "total=" + AppHost.IntToStr(|sorted|) + "\nhits=" + AppHost.IntToStr(hits) + "\nmisses=" + AppHost.IntToStr(misses) + "\n";
  AppHost.WriteText("out/lookup.txt", report);
  print "LIBS_SPOOL total=", |sorted|, " hits=", hits, " misses=", misses, "\n";
}
'''

# 7. Consensys/dafny-sc-fmics — app/Auditor.dfy (HTTP retry + stdin + readdir + unlink + stderr/exitCode)
MAIN_DFY_FMICS_AUDIT = r'''include "../vendor/token/token.dfy"
include "../lib/AppHost.dfy"

method Main(args: seq<string>) {
  var epoch := if |args| > 1 then args[1] else "ep1";
  var baseUrl := HostExt.GetEnv("API_BASE_URL");
  if |baseUrl| == 0 { baseUrl := "http://api.local"; }
  var retryStr := HostExt.GetEnv("MAX_RETRIES");
  var maxRetries := if |retryStr| > 0 then AppHost.ParseInt(retryStr) else 2;

  var txFiles := HostExt.ListDir("txs");
  var rawStdin := HostExt.ReadStdin();
  var st, bd, tries := AppHost.HttpGetRetry(baseUrl, "/v1/gas-cap?epoch=" + epoch, maxRetries);
  if st != 200 {
    HostExt.RemoveIfExists("locks/token.lock");
    HostExt.WriteStderr("FMICS_ERR: gas oracle status=" + AppHost.IntToStr(st) + "\n");
    HostExt.ExitWithCode(1);
    return;
  }
  var gasCap := AppHost.ParseInt(bd);
  var gas: nat := if gasCap > 0 then gasCap as nat else 10;

  var minter := new UserAccount(0);
  var alice := new UserAccount(0);
  var bob := new UserAccount(0);
  var tok := new Token(Msg(minter, 0));

  var fi := 0;
  while fi < |txFiles|
    invariant tok.GInv()
  {
    var txt := AppHost.ReadText("txs/" + txFiles[fi]);
    var lines := AppHost.NonEmptyLines(txt);
    var li := 0;
    while li < |lines|
      invariant tok.GInv()
    {
      var ps := AppHost.SplitByChar(lines[li], '=');
      if |ps| >= 2 && gas >= 1 {
        var who := AppHost.Trim(ps[0]);
        var amt := AppHost.ParseInt(ps[1]);
        var acct := if who == "alice" then alice else bob;
        if amt >= 0 && amt <= MAX_UINT256 && (acct !in tok.balances || (tok.balances[acct] as nat) + amt <= MAX_UINT256) {
          gas := tok.mint(acct, amt as uint256, Msg(minter, 0), gas);
        }
      }
      li := li + 1;
    }
    HostExt.RemoveIfExists("txs/" + txFiles[fi]);
    fi := fi + 1;
  }

  var stdinLines := AppHost.NonEmptyLines(rawStdin);
  var si := 0;
  while si < |stdinLines|
    invariant tok.GInv()
  {
    var ps := AppHost.SplitByChar(stdinLines[si], ':');
    if |ps| >= 3 && AppHost.Trim(ps[0]) == "XFER" && gas >= 1 {
      var src := if AppHost.Trim(ps[1]) == "alice" then alice else bob;
      var dst := if AppHost.Trim(ps[1]) == "alice" then bob else alice;
      var amt := AppHost.ParseInt(ps[2]);
      if amt >= 0 && amt <= MAX_UINT256 {
        var bal := if src in tok.balances then tok.balances[src] as int else 0;
        if !(src in tok.balances) || amt > bal {
          HostExt.RemoveIfExists("locks/token.lock");
          HostExt.WriteStderr("FMICS_ERR: insufficient balance\n");
          HostExt.ExitWithCode(2);
          return;
        }
        if dst !in tok.balances || (tok.balances[dst] as nat) + amt <= MAX_UINT256 {
          gas := tok.transfer(src, dst, amt as uint256, Msg(src, 0), gas);
        }
      }
    }
    si := si + 1;
  }

  var ab := if alice in tok.balances then tok.balances[alice] as int else 0;
  var bb := if bob in tok.balances then tok.balances[bob] as int else 0;
  HostExt.RemoveIfExists("locks/token.lock");
  var report := "epoch=" + epoch + "\nalice=" + AppHost.IntToStr(ab) + "\nbob=" + AppHost.IntToStr(bb) + "\ngas=" + AppHost.IntToStr(gas) + "\n";
  AppHost.WriteText("out/ledger.txt", report);
  var _, _ := HostExt.HttpRequest(baseUrl, "POST", "/v1/token-ack", "{\"epoch\":\"" + epoch + "\",\"alice\":" + AppHost.IntToStr(ab) + "}");
  print "FMICS_AUDIT epoch=", epoch, " alice=", ab, " bob=", bb, " gas=", gas, " tries=", tries, "\n";
}
'''

# 8. wiegerw/minimax — bin/Solver.dfy (HTTP retry + stdin + readdir + unlink + stderr/exitCode)
MAIN_DFY_MINIMAX_BATCH = r'''include "../vendor/minimax.dfy"
include "../lib/AppHost.dfy"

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
  var matchId := if |args| > 1 then args[1] else "m1";
  var baseUrl := HostExt.GetEnv("API_BASE_URL");
  if |baseUrl| == 0 { baseUrl := "http://api.local"; }
  var retryStr := HostExt.GetEnv("MAX_RETRIES");
  var maxRetries := if |retryStr| > 0 then AppHost.ParseInt(retryStr) else 2;

  var boardFiles := HostExt.ListDir("boards");
  var rawStdin := HostExt.ReadStdin();
  var st, bd, tries := AppHost.HttpGetRetry(baseUrl, "/v1/board-policy?match=" + matchId, maxRetries);
  if st != 200 {
    HostExt.RemoveIfExists("tmp/board.cache");
    HostExt.WriteStderr("MINIMAX_ERR: policy status=" + AppHost.IntToStr(st) + "\n");
    HostExt.ExitWithCode(1);
    return;
  }

  var stdinLeaves := ParseBoundedSeq(rawStdin);
  if |stdinLeaves| == 0 {
    HostExt.RemoveIfExists("tmp/board.cache");
    HostExt.WriteStderr("MINIMAX_ERR: invalid board spec\n");
    HostExt.ExitWithCode(2);
    return;
  }

  var fileLeaves: seq<bounded_int> := [];
  var fi := 0;
  while fi < |boardFiles| {
    var txt := AppHost.ReadText("boards/" + boardFiles[fi]);
    fileLeaves := fileLeaves + ParseBoundedSeq(txt);
    HostExt.RemoveIfExists("boards/" + boardFiles[fi]);
    fi := fi + 1;
  }

  var leftNodes := seq(|fileLeaves|, i requires 0 <= i < |fileLeaves| => Node_(fileLeaves[i], Color.White, []));
  var rightNodes := seq(|stdinLeaves|, i requires 0 <= i < |stdinLeaves| => Node_(stdinLeaves[i], Color.White, []));
  var b1 := Node_(0, Color.Black, leftNodes);
  var b2 := Node_(0, Color.Black, rightNodes);
  var side := if AppHost.Trim(bd) == "black" then Color.Black else Color.White;
  var root := Node_(0, side, [b1, b2]);

  var algo := new MinimaxAlgorithm();
  var val := algo.Minimax(root);
  HostExt.RemoveIfExists("tmp/board.cache");
  var outStr := "match=" + matchId + "\nside=" + AppHost.Trim(bd) + "\nval=" + AppHost.IntToStr(val) + "\n";
  AppHost.WriteText("out/moves.txt", outStr);
  var _, _ := HostExt.HttpRequest(baseUrl, "POST", "/v1/board-ack", "{\"match\":\"" + matchId + "\",\"val\":" + AppHost.IntToStr(val) + "}");
  print "MINIMAX_BATCH match=", matchId, " val=", val, " tries=", tries, "\n";
}
'''


def _mk_messy_task(
    *,
    tid: str,
    family: str,
    language: str,
    entry_file: str,
    files: dict[str, str],
    argv: list[str],
    stdin: str,
    initial_world: dict[str, Any],
    http_fixtures: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    t: dict[str, Any] = {
        "id": tid,
        "family": family,
        "language": language,
        "executionKind": "cli",
        "worldMode": "stateful",
        "realIo": True,
        "batchCommutativeReads": True,
        "files": files,
        "entryFile": entry_file,
        "argv": argv,
        "stdin": stdin,
        "initialWorld": initial_world,
        "timeoutMs": 30000,
    }
    if http_fixtures:
        t["httpFixtures"] = http_fixtures
    return t


def build_messy_formal_dataset() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []

    # ---- Lean 4 Repo 1 (FRESH): leanprover-community/batteries@v4.16.0 ----
    with clone_oss_repo("leanprover-community/batteries", ref="v4.16.0") as (rdir, oss_meta):
        fmap = {"Batteries/Data/LazyList.lean": "Batteries/Data/LazyList.lean"}
        vend = read_oss_files(rdir, fmap)
        files = {**{f"vendor/{k}": v for k, v in vend.items()}, "lib/AppFs.lean": LEAN_LIB_FS, "bin/cli.lean": MAIN_BATTERIES_LAZY}
        oss_files = sorted(fmap.values())
        rows.extend(export_real_io_pair(
            _mk_messy_task(
                tid="w22b-lean-bat-ok-a", family="w22b-lean-batteries-lazy", language="lean",
                entry_file="bin/cli.lean", files=files, argv=["4"], stdin="10, 20\n",
                initial_world={"env": {"SCALE": "2"}, "fs": {"inbox/01.csv": "3, 5\n", "inbox/02.csv": "7\n", "locks/lazy.lock": "1"}},
            ),
            _mk_messy_task(
                tid="w22b-lean-bat-ok-b", family="w22b-lean-batteries-lazy", language="lean",
                entry_file="bin/cli.lean", files=files, argv=["3"], stdin="11, 22, 33\n",
                initial_world={"env": {"SCALE": "3"}, "fs": {"inbox/01.csv": "4\n", "locks/lazy.lock": "1"}},
            ),
            oss_meta=oss_meta, oss_files=oss_files, pair_id="w22b-lean-bat-p1", track="lean4-messy-oss",
            extra_meta={"lean_toolchain": "leanprover/lean4:v4.36.0"},
        ))
        rows.extend(export_real_io_pair(
            _mk_messy_task(
                tid="w22b-lean-bat-err-c", family="w22b-lean-batteries-lazy", language="lean",
                entry_file="bin/cli.lean", files=files, argv=["4"], stdin="   \n",
                initial_world={"env": {"SCALE": "2"}, "fs": {"inbox/01.csv": "3\n", "locks/lazy.lock": "1"}},
            ),
            _mk_messy_task(
                tid="w22b-lean-bat-err-d", family="w22b-lean-batteries-lazy", language="lean",
                entry_file="bin/cli.lean", files=files, argv=["4"], stdin="10, badnum\n",
                initial_world={"env": {"SCALE": "2"}, "fs": {"inbox/01.csv": "3\n", "locks/lazy.lock": "1"}},
            ),
            oss_meta=oss_meta, oss_files=oss_files, pair_id="w22b-lean-bat-p2", track="lean4-messy-oss",
            extra_meta={"lean_toolchain": "leanprover/lean4:v4.36.0"},
        ))

    # ---- Lean 4 Repo 2: paulbutcher/lean-cbor ----
    with clone_oss_repo("paulbutcher/lean-cbor") as (rdir, oss_meta):
        fmap = {
            "Cbor/Error.lean": "Cbor/Error.lean", "Cbor/Head.lean": "Cbor/Head.lean",
            "Cbor/Order.lean": "Cbor/Order.lean", "Cbor/Value.lean": "Cbor/Value.lean",
            "Cbor/Encode.lean": "Cbor/Encode.lean", "Cbor/Decode.lean": "Cbor/Decode.lean",
            "Cbor/Query.lean": "Cbor/Query.lean", "Cbor.lean": "Cbor.lean",
        }
        vend = read_oss_files(rdir, fmap)
        files = {**{f"vendor/{k}": _w22_lean._demodule_lean(v) for k, v in vend.items()}, "lib/AppFs.lean": LEAN_LIB_FS, "app/Runner.lean": MAIN_CBOR_SPOOL}
        oss_files = sorted(fmap.values())
        rows.extend(export_real_io_pair(
            _mk_messy_task(
                tid="w22b-lean-cbor-ok-a", family="w22b-lean-cbor-spool", language="lean",
                entry_file="app/Runner.lean", files=files, argv=["sp1"], stdin="mode=fast\nretry=3\n",
                initial_world={"env": {"STRICT_MODE": "0"}, "fs": {"spool/01.kv": "ver=1\nenv=prod\n", "locks/cbor.lock": "1"}},
            ),
            _mk_messy_task(
                tid="w22b-lean-cbor-ok-b", family="w22b-lean-cbor-spool", language="lean",
                entry_file="app/Runner.lean", files=files, argv=["sp2"], stdin="mode=safe\nretry=-2\n",
                initial_world={"env": {"STRICT_MODE": "1"}, "fs": {"spool/01.kv": "ver=2\n", "spool/02.kv": "region=eu\n", "locks/cbor.lock": "1"}},
            ),
            oss_meta=oss_meta, oss_files=oss_files, pair_id="w22b-lean-cbor-p1", track="lean4-messy-oss",
            extra_meta={"lean_toolchain": "leanprover/lean4:v4.36.0"},
        ))
        rows.extend(export_real_io_pair(
            _mk_messy_task(
                tid="w22b-lean-cbor-err-c", family="w22b-lean-cbor-spool", language="lean",
                entry_file="app/Runner.lean", files=files, argv=["sp3"], stdin="bad_line_no_eq\n",
                initial_world={"env": {"STRICT_MODE": "0"}, "fs": {"spool/01.kv": "k=1\n", "locks/cbor.lock": "1"}},
            ),
            _mk_messy_task(
                tid="w22b-lean-cbor-err-d", family="w22b-lean-cbor-spool", language="lean",
                entry_file="app/Runner.lean", files=files, argv=["sp4"], stdin="",
                initial_world={"env": {"STRICT_MODE": "1"}, "fs": {"locks/cbor.lock": "1"}},
            ),
            oss_meta=oss_meta, oss_files=oss_files, pair_id="w22b-lean-cbor-p2", track="lean4-messy-oss",
            extra_meta={"lean_toolchain": "leanprover/lean4:v4.36.0"},
        ))

    # ---- Lean 4 Repo 3: paulbutcher/lean-json ----
    with clone_oss_repo("paulbutcher/lean-json") as (rdir, oss_meta):
        fmap = {
            "Json/Number.lean": "Json/Number.lean", "Json/Value.lean": "Json/Value.lean",
            "Json/Array.lean": "Json/Array.lean", "Json/Fold.lean": "Json/Fold.lean",
        }
        vend = read_oss_files(rdir, fmap)
        files = {
            **{f"vendor/{k}": _w22_lean._demodule_lean(v) for k, v in vend.items()},
            "lib/AppFs.lean": LEAN_LIB_FS, "lib/AppHttp.lean": LEAN_LIB_HTTP, "tools/JsonPipe.lean": MAIN_JSON_PIPE,
        }
        oss_files = sorted(fmap.values())
        rows.extend(export_real_io_pair(
            _mk_messy_task(
                tid="w22b-lean-json-ok-a", family="w22b-lean-json-pipe", language="lean",
                entry_file="tools/JsonPipe.lean", files=files, argv=["b1"], stdin="lat,350,-2\n",
                initial_world={"env": {"API_BASE_URL": "http://api.local", "MAX_RETRIES": "3"}, "fs": {"shards/01.num": "cpu,820,-2\n", "locks/json.lock": "1"}},
                http_fixtures=[
                    {"method": "GET", "path": "/v1/json-shift", "query": {"batch": "b1"}, "responses": [{"status": 503, "body": "busy"}, {"status": 200, "body": "1"}]},
                    {"method": "POST", "path": "/v1/json-ack", "status": 200, "body": "ok"},
                ],
            ),
            _mk_messy_task(
                tid="w22b-lean-json-ok-b", family="w22b-lean-json-pipe", language="lean",
                entry_file="tools/JsonPipe.lean", files=files, argv=["b2"], stdin="mem,4096,0\ndisk,120,-1\n",
                initial_world={"env": {"API_BASE_URL": "http://api.local", "MAX_RETRIES": "2"}, "fs": {"shards/01.num": "cpu,90,-1\n", "shards/02.num": "io,15,1\n", "locks/json.lock": "1"}},
                http_fixtures=[
                    {"method": "GET", "path": "/v1/json-shift", "query": {"batch": "b2"}, "status": 200, "body": "-1"},
                    {"method": "POST", "path": "/v1/json-ack", "status": 200, "body": "ok"},
                ],
            ),
            oss_meta=oss_meta, oss_files=oss_files, pair_id="w22b-lean-json-p1", track="lean4-messy-oss",
            extra_meta={"lean_toolchain": "leanprover/lean4:v4.36.0"},
        ))
        rows.extend(export_real_io_pair(
            _mk_messy_task(
                tid="w22b-lean-json-err-c", family="w22b-lean-json-pipe", language="lean",
                entry_file="tools/JsonPipe.lean", files=files, argv=["b3"], stdin="cpu,100,0\n",
                initial_world={"env": {"API_BASE_URL": "http://api.local", "MAX_RETRIES": "2"}, "fs": {"shards/01.num": "mem,20,0\n", "locks/json.lock": "1"}},
                http_fixtures=[{"method": "GET", "path": "/v1/json-shift", "query": {"batch": "b3"}, "status": 500, "body": "err"}],
            ),
            _mk_messy_task(
                tid="w22b-lean-json-err-d", family="w22b-lean-json-pipe", language="lean",
                entry_file="tools/JsonPipe.lean", files=files, argv=["b4"], stdin="cpu,not_an_int,0\n",
                initial_world={"env": {"API_BASE_URL": "http://api.local", "MAX_RETRIES": "2"}, "fs": {"shards/01.num": "mem,20,0\n", "locks/json.lock": "1"}},
            ),
            oss_meta=oss_meta, oss_files=oss_files, pair_id="w22b-lean-json-p2", track="lean4-messy-oss",
            extra_meta={"lean_toolchain": "leanprover/lean4:v4.36.0"},
        ))

    # ---- Lean 4 Repo 4: kim-em/lean-zip ----
    with clone_oss_repo("kim-em/lean-zip") as (rdir, oss_meta):
        fmap = {
            "Zip/Spec/Adler32.lean": "Zip/Spec/Adler32.lean",
            "Zip/Spec/Crc32.lean": "Zip/Spec/Crc32.lean",
            "Zip/Native/Adler32.lean": "Zip/Native/Adler32.lean",
            "Zip/Native/Crc32.lean": "Zip/Native/Crc32.lean",
        }
        vend = read_oss_files(rdir, fmap)
        files = {
            **{f"vendor/{k}": _w22_lean._demodule_lean(v) for k, v in vend.items()},
            "lib/AppFs.lean": LEAN_LIB_FS, "lib/AppHttp.lean": LEAN_LIB_HTTP, "cli/Check.lean": MAIN_ZIP_BATCH,
        }
        oss_files = sorted(fmap.values())
        rows.extend(export_real_io_pair(
            _mk_messy_task(
                tid="w22b-lean-zip-ok-a", family="w22b-lean-zip-batch", language="lean",
                entry_file="cli/Check.lean", files=files, argv=["j1"], stdin="hdr-alpha\n",
                initial_world={"env": {"API_BASE_URL": "http://api.local", "MAX_RETRIES": "3"}, "fs": {"blobs/01.dat": "chunkA", "tmp/stale.idx": "old"}},
                http_fixtures=[
                    {"method": "GET", "path": "/v1/zip-salt", "query": {"job": "j1"}, "responses": [{"status": 429, "body": "slow"}, {"status": 200, "body": "salt1"}]},
                    {"method": "POST", "path": "/v1/zip-ack", "status": 200, "body": "ok"},
                ],
            ),
            _mk_messy_task(
                tid="w22b-lean-zip-ok-b", family="w22b-lean-zip-batch", language="lean",
                entry_file="cli/Check.lean", files=files, argv=["j2"], stdin="hdr-beta\nhdr-gamma\n",
                initial_world={"env": {"API_BASE_URL": "http://api.local", "MAX_RETRIES": "2"}, "fs": {"blobs/01.dat": "chunkA", "blobs/02.dat": "chunkB", "tmp/stale.idx": "old"}},
                http_fixtures=[
                    {"method": "GET", "path": "/v1/zip-salt", "query": {"job": "j2"}, "status": 200, "body": "salt22"},
                    {"method": "POST", "path": "/v1/zip-ack", "status": 200, "body": "ok"},
                ],
            ),
            oss_meta=oss_meta, oss_files=oss_files, pair_id="w22b-lean-zip-p1", track="lean4-messy-oss",
            extra_meta={"lean_toolchain": "leanprover/lean4:v4.36.0"},
        ))
        rows.extend(export_real_io_pair(
            _mk_messy_task(
                tid="w22b-lean-zip-err-c", family="w22b-lean-zip-batch", language="lean",
                entry_file="cli/Check.lean", files=files, argv=["j3"], stdin="hdr-err\n",
                initial_world={"env": {"API_BASE_URL": "http://api.local", "MAX_RETRIES": "2"}, "fs": {"blobs/01.dat": "chunkC", "tmp/stale.idx": "old"}},
                http_fixtures=[{"method": "GET", "path": "/v1/zip-salt", "query": {"job": "j3"}, "status": 500, "body": "down"}],
            ),
            _mk_messy_task(
                tid="w22b-lean-zip-err-d", family="w22b-lean-zip-batch", language="lean",
                entry_file="cli/Check.lean", files=files, argv=["j4"], stdin="hdr-chk\n",
                initial_world={"env": {"API_BASE_URL": "http://api.local", "MAX_RETRIES": "2", "EXPECTED_CRC": "12345"}, "fs": {"blobs/01.dat": "chunkD", "tmp/stale.idx": "old"}},
                http_fixtures=[{"method": "GET", "path": "/v1/zip-salt", "query": {"job": "j4"}, "status": 200, "body": "salt4"}],
            ),
            oss_meta=oss_meta, oss_files=oss_files, pair_id="w22b-lean-zip-p2", track="lean4-messy-oss",
            extra_meta={"lean_toolchain": "leanprover/lean4:v4.36.0"},
        ))

    # ---- Dafny Repo 5 (FRESH): dafny-lang/dafny (vstte2012/RingBuffer.dfy) ----
    with _sparse_clone_oss_repo("dafny-lang/dafny", ["Source/IntegrationTests/TestFiles/LitTests/LitTest/vstte2012"]) as (rdir, oss_meta):
        fmap = {"RingBuffer.dfy": "Source/IntegrationTests/TestFiles/LitTests/LitTest/vstte2012/RingBuffer.dfy"}
        vend = read_oss_files(rdir, fmap)
        files = {
            **{f"vendor/{k}": v for k, v in vend.items()},
            "vendor/host_ext.py": DAFNY_HOST_EXT_PY,
            "lib/AppHost.dfy": DAFNY_APP_HOST,
            "cmd/Tool.dfy": MAIN_DFY_RING,
        }
        ok_v, msg_v = verify_dafny_files(files, ["cmd/Tool.dfy"])
        if not ok_v:
            raise RuntimeError(f"Dafny verify failed for cmd/Tool.dfy: {msg_v}")
        oss_files = sorted(fmap.values())
        rows.extend(export_real_io_pair(
            _mk_messy_task(
                tid="w22b-dfy-ring-ok-a", family="w22b-dfy-vstte-ring", language="dafny",
                entry_file="cmd/Tool.dfy", files=files, argv=[], stdin="PUSH 30\nPOP\n",
                initial_world={"env": {"RING_CAP": "4"}, "fs": {"backlog/01.txt": "10\n20\n", "locks/ring.lock": "1"}},
            ),
            _mk_messy_task(
                tid="w22b-dfy-ring-ok-b", family="w22b-dfy-vstte-ring", language="dafny",
                entry_file="cmd/Tool.dfy", files=files, argv=[], stdin="POP\nPUSH 99\nPUSH 77\nPOP\n",
                initial_world={"env": {"RING_CAP": "5"}, "fs": {"backlog/01.txt": "5\n", "backlog/02.txt": "6\n7\n", "locks/ring.lock": "1"}},
            ),
            oss_meta=oss_meta, oss_files=oss_files, pair_id="w22b-dfy-ring-p1", track="dafny-messy-oss",
            extra_meta={"dafny_verified": True, "dafny_verify_summary": msg_v},
        ))
        rows.extend(export_real_io_pair(
            _mk_messy_task(
                tid="w22b-dfy-ring-err-c", family="w22b-dfy-vstte-ring", language="dafny",
                entry_file="cmd/Tool.dfy", files=files, argv=[], stdin="POP\nPOP\n",
                initial_world={"env": {"RING_CAP": "4"}, "fs": {"backlog/01.txt": "10\n", "locks/ring.lock": "1"}},
            ),
            _mk_messy_task(
                tid="w22b-dfy-ring-err-d", family="w22b-dfy-vstte-ring", language="dafny",
                entry_file="cmd/Tool.dfy", files=files, argv=[], stdin="PUSH 1\nPUSH 2\nPUSH 3\n",
                initial_world={"env": {"RING_CAP": "2"}, "fs": {"backlog/01.txt": "9\n", "locks/ring.lock": "1"}},
            ),
            oss_meta=oss_meta, oss_files=oss_files, pair_id="w22b-dfy-ring-p2", track="dafny-messy-oss",
            extra_meta={"dafny_verified": True, "dafny_verify_summary": msg_v},
        ))

    # ---- Dafny Repo 6: dafny-lang/libraries ----
    with clone_oss_repo("dafny-lang/libraries") as (rdir, oss_meta):
        fmap = {
            "Relations.dfy": "src/Relations.dfy",
            "Wrappers.dfy": "src/Wrappers.dfy",
            "Collections/Sequences/MergeSort.dfy": "src/Collections/Sequences/MergeSort.dfy",
            "Collections/Arrays/BinarySearch.dfy": "src/Collections/Arrays/BinarySearch.dfy",
        }
        vend = read_oss_files(rdir, fmap)
        files = {
            **{f"vendor/{k}": v for k, v in vend.items()},
            "vendor/host_ext.py": DAFNY_HOST_EXT_PY,
            "lib/AppHost.dfy": DAFNY_APP_HOST,
            "cli/Verify.dfy": MAIN_DFY_LIBS_SPOOL,
        }
        ok_v, msg_v = verify_dafny_files(files, ["cli/Verify.dfy"])
        if not ok_v:
            raise RuntimeError(f"Dafny verify failed for cli/Verify.dfy: {msg_v}")
        oss_files = sorted(fmap.values())
        rows.extend(export_real_io_pair(
            _mk_messy_task(
                tid="w22b-dfy-libs-ok-a", family="w22b-dfy-libs-spool", language="dafny",
                entry_file="cli/Verify.dfy", files=files, argv=[], stdin="42\n7\n999\n",
                initial_world={"env": {"STRICT_SHARDS": "0"}, "fs": {"shards/01.dat": "50\n12\n42\n", "shards/02.dat": "7\n88\n", "tmp/stale.idx": "1"}},
            ),
            _mk_messy_task(
                tid="w22b-dfy-libs-ok-b", family="w22b-dfy-libs-spool", language="dafny",
                entry_file="cli/Verify.dfy", files=files, argv=[], stdin="12\n88\n",
                initial_world={"env": {"STRICT_SHARDS": "1"}, "fs": {"shards/01.dat": "50\n12\n42\n", "shards/02.dat": "7\n88\n", "tmp/stale.idx": "1"}},
            ),
            oss_meta=oss_meta, oss_files=oss_files, pair_id="w22b-dfy-libs-p1", track="dafny-messy-oss",
            extra_meta={"dafny_verified": True, "dafny_verify_summary": msg_v},
        ))
        rows.extend(export_real_io_pair(
            _mk_messy_task(
                tid="w22b-dfy-libs-err-c", family="w22b-dfy-libs-spool", language="dafny",
                entry_file="cli/Verify.dfy", files=files, argv=[], stdin="\n\n",
                initial_world={"env": {"STRICT_SHARDS": "0"}, "fs": {"shards/01.dat": "10\n", "tmp/stale.idx": "1"}},
            ),
            _mk_messy_task(
                tid="w22b-dfy-libs-err-d", family="w22b-dfy-libs-spool", language="dafny",
                entry_file="cli/Verify.dfy", files=files, argv=[], stdin="10\n",
                initial_world={"env": {"STRICT_SHARDS": "1"}, "fs": {"tmp/stale.idx": "1"}},
            ),
            oss_meta=oss_meta, oss_files=oss_files, pair_id="w22b-dfy-libs-p2", track="dafny-messy-oss",
            extra_meta={"dafny_verified": True, "dafny_verify_summary": msg_v},
        ))

    # ---- Dafny Repo 7: Consensys/dafny-sc-fmics ----
    with clone_oss_repo("Consensys/dafny-sc-fmics") as (rdir, oss_meta):
        fmap = {
            "utils/NonNativeTypes.dfy": "utils/NonNativeTypes.dfy",
            "token/Contract.dfy": "token/Contract.dfy",
            "token/token.dfy": "token/token.dfy",
        }
        raw_vend = read_oss_files(rdir, fmap)
        vend = {k: _w22_dfy._compat_fmics(k, v) for k, v in raw_vend.items()}
        files = {
            **{f"vendor/{k}": v for k, v in vend.items()},
            "vendor/host_ext.py": DAFNY_HOST_EXT_PY,
            "lib/AppHost.dfy": DAFNY_APP_HOST,
            "app/Auditor.dfy": MAIN_DFY_FMICS_AUDIT,
        }
        ok_v, msg_v = verify_dafny_files(files, ["app/Auditor.dfy"])
        if not ok_v:
            raise RuntimeError(f"Dafny verify failed for app/Auditor.dfy: {msg_v}")
        oss_files = sorted(fmap.values())
        rows.extend(export_real_io_pair(
            _mk_messy_task(
                tid="w22b-dfy-fmics-ok-a", family="w22b-dfy-fmics-audit", language="dafny",
                entry_file="app/Auditor.dfy", files=files, argv=["ep1"], stdin="XFER:alice:40\n",
                initial_world={"env": {"API_BASE_URL": "http://api.local", "MAX_RETRIES": "3"}, "fs": {"txs/01.tx": "alice=100\nbob=20\n", "locks/token.lock": "1"}},
                http_fixtures=[
                    {"method": "GET", "path": "/v1/gas-cap", "query": {"epoch": "ep1"}, "responses": [{"status": 503, "body": "busy"}, {"status": 200, "body": "25"}]},
                    {"method": "POST", "path": "/v1/token-ack", "status": 200, "body": "ok"},
                ],
            ),
            _mk_messy_task(
                tid="w22b-dfy-fmics-ok-b", family="w22b-dfy-fmics-audit", language="dafny",
                entry_file="app/Auditor.dfy", files=files, argv=["ep2"], stdin="XFER:alice:50\nXFER:bob:15\n",
                initial_world={"env": {"API_BASE_URL": "http://api.local", "MAX_RETRIES": "2"}, "fs": {"txs/01.tx": "alice=80\n", "txs/02.tx": "bob=30\n", "locks/token.lock": "1"}},
                http_fixtures=[
                    {"method": "GET", "path": "/v1/gas-cap", "query": {"epoch": "ep2"}, "status": 200, "body": "30"},
                    {"method": "POST", "path": "/v1/token-ack", "status": 200, "body": "ok"},
                ],
            ),
            oss_meta=oss_meta, oss_files=oss_files, pair_id="w22b-dfy-fmics-p1", track="dafny-messy-oss",
            extra_meta={"dafny_verified": True, "dafny_verify_summary": msg_v},
        ))
        rows.extend(export_real_io_pair(
            _mk_messy_task(
                tid="w22b-dfy-fmics-err-c", family="w22b-dfy-fmics-audit", language="dafny",
                entry_file="app/Auditor.dfy", files=files, argv=["ep3"], stdin="XFER:alice:10\n",
                initial_world={"env": {"API_BASE_URL": "http://api.local", "MAX_RETRIES": "2"}, "fs": {"txs/01.tx": "alice=50\n", "locks/token.lock": "1"}},
                http_fixtures=[{"method": "GET", "path": "/v1/gas-cap", "query": {"epoch": "ep3"}, "status": 500, "body": "down"}],
            ),
            _mk_messy_task(
                tid="w22b-dfy-fmics-err-d", family="w22b-dfy-fmics-audit", language="dafny",
                entry_file="app/Auditor.dfy", files=files, argv=["ep4"], stdin="XFER:alice:500\n",
                initial_world={"env": {"API_BASE_URL": "http://api.local", "MAX_RETRIES": "2"}, "fs": {"txs/01.tx": "alice=50\n", "locks/token.lock": "1"}},
                http_fixtures=[{"method": "GET", "path": "/v1/gas-cap", "query": {"epoch": "ep4"}, "status": 200, "body": "20"}],
            ),
            oss_meta=oss_meta, oss_files=oss_files, pair_id="w22b-dfy-fmics-p2", track="dafny-messy-oss",
            extra_meta={"dafny_verified": True, "dafny_verify_summary": msg_v},
        ))

    # ---- Dafny Repo 8: wiegerw/minimax ----
    with clone_oss_repo("wiegerw/minimax") as (rdir, oss_meta):
        fmap = {
            "definitions.dfy": "dafny-4.11/definitions.dfy",
            "lemmas.dfy": "dafny-4.11/lemmas.dfy",
            "minimax.dfy": "dafny-4.11/minimax.dfy",
        }
        raw_vend = read_oss_files(rdir, fmap)
        vend = {k: _w22_dfy._compat_minimax(k, v) for k, v in raw_vend.items()}
        files = {
            **{f"vendor/{k}": v for k, v in vend.items()},
            "vendor/host_ext.py": DAFNY_HOST_EXT_PY,
            "lib/AppHost.dfy": DAFNY_APP_HOST,
            "bin/Solver.dfy": MAIN_DFY_MINIMAX_BATCH,
        }
        ok_v, msg_v = verify_dafny_files(files, ["bin/Solver.dfy"])
        if not ok_v:
            raise RuntimeError(f"Dafny verify failed for bin/Solver.dfy: {msg_v}")
        oss_files = sorted(fmap.values())
        rows.extend(export_real_io_pair(
            _mk_messy_task(
                tid="w22b-dfy-minimax-ok-a", family="w22b-dfy-minimax-batch", language="dafny",
                entry_file="bin/Solver.dfy", files=files, argv=["m1"], stdin="3\n9\n",
                initial_world={"env": {"API_BASE_URL": "http://api.local", "MAX_RETRIES": "3"}, "fs": {"boards/01.brd": "5\n-2\n", "tmp/board.cache": "old"}},
                http_fixtures=[
                    {"method": "GET", "path": "/v1/board-policy", "query": {"match": "m1"}, "responses": [{"status": 429, "body": "slow"}, {"status": 200, "body": "white"}]},
                    {"method": "POST", "path": "/v1/board-ack", "status": 200, "body": "ok"},
                ],
            ),
            _mk_messy_task(
                tid="w22b-dfy-minimax-ok-b", family="w22b-dfy-minimax-batch", language="dafny",
                entry_file="bin/Solver.dfy", files=files, argv=["m2"], stdin="-7\n12\n",
                initial_world={"env": {"API_BASE_URL": "http://api.local", "MAX_RETRIES": "2"}, "fs": {"boards/01.brd": "-4\n", "boards/02.brd": "8\n", "tmp/board.cache": "old"}},
                http_fixtures=[
                    {"method": "GET", "path": "/v1/board-policy", "query": {"match": "m2"}, "status": 200, "body": "black"},
                    {"method": "POST", "path": "/v1/board-ack", "status": 200, "body": "ok"},
                ],
            ),
            oss_meta=oss_meta, oss_files=oss_files, pair_id="w22b-dfy-minimax-p1", track="dafny-messy-oss",
            extra_meta={"dafny_verified": True, "dafny_verify_summary": msg_v},
        ))
        rows.extend(export_real_io_pair(
            _mk_messy_task(
                tid="w22b-dfy-minimax-err-c", family="w22b-dfy-minimax-batch", language="dafny",
                entry_file="bin/Solver.dfy", files=files, argv=["m3"], stdin="1\n2\n",
                initial_world={"env": {"API_BASE_URL": "http://api.local", "MAX_RETRIES": "2"}, "fs": {"boards/01.brd": "4\n", "tmp/board.cache": "old"}},
                http_fixtures=[{"method": "GET", "path": "/v1/board-policy", "query": {"match": "m3"}, "status": 500, "body": "down"}],
            ),
            _mk_messy_task(
                tid="w22b-dfy-minimax-err-d", family="w22b-dfy-minimax-batch", language="dafny",
                entry_file="bin/Solver.dfy", files=files, argv=["m4"], stdin="\n",
                initial_world={"env": {"API_BASE_URL": "http://api.local", "MAX_RETRIES": "2"}, "fs": {"boards/01.brd": "4\n", "tmp/board.cache": "old"}},
                http_fixtures=[{"method": "GET", "path": "/v1/board-policy", "query": {"match": "m4"}, "status": 200, "body": "white"}],
            ),
            oss_meta=oss_meta, oss_files=oss_files, pair_id="w22b-dfy-minimax-p2", track="dafny-messy-oss",
            extra_meta={"dafny_verified": True, "dafny_verify_summary": msg_v},
        ))

    return rows


# ---------------------------------------------------------------------------
# Part 2: Formal-Contract `spec_to_exec` Strippers & Row Builder
# ---------------------------------------------------------------------------

def strip_dafny_impl_bodies(src: str) -> str:
    """Strip Dafny method/function/predicate/lemma/constructor bodies while preserving
    all module/class/datatype/trait declarations, signatures, comments, and EVERY
    `requires`, `ensures`, `modifies`, `reads`, `decreases`, `invariant` clause."""
    n = len(src)
    i = 0
    out: list[str] = []
    brace_stack: list[str] = []
    in_sig = False
    sig_brace_depth = 0
    sig_start = 0
    sig_kind = ""
    in_container_hdr = False
    paren = 0
    bracket = 0
    last_sig_tok = ""

    # Preserve `predicate` and `function` bodies verbatim because Dafny `requires`/`ensures`
    # contracts directly invoke them to define formal semantics; strip only imperative
    # `method`/`constructor`/`iterator` bodies that carry an `ensures` contract (plus `lemma` proofs).
    decl_re = re.compile(
        r"(?:(?:ghost|twostate|static|opaque|least|greatest)\s+)*"
        r"(?:method|lemma|constructor|iterator)\b"
    )
    cont_re = re.compile(r"(?:abstract\s+)?(?:module|class|trait)\b")
    non_callable_re = re.compile(r"(?:datatype|codatatype|newtype|type|const|var|import|include|export)\b")
    set_prev_toks = {
        "=", ":=", "==", "!=", "<=", "<", ">=", ">", "+", "-", "*",
        "in", "!in", "||", "&&", "==>", "<==>", "::", ",", "(", "[", "|",
        "then", "else", "return", "assert", "assume", "expect", "calc",
    }

    def skip_comment_or_str(idx: int) -> int | None:
        ch = src[idx]
        if ch == "/" and idx + 1 < n and src[idx + 1] == "/":
            j = src.find("\n", idx)
            return n if j < 0 else j + 1
        if ch == "/" and idx + 1 < n and src[idx + 1] == "*":
            j = src.find("*/", idx + 2)
            return n if j < 0 else j + 2
        if ch == "@" and idx + 1 < n and src[idx + 1] == '"':
            j = idx + 2
            while j < n:
                if src[j] == '"':
                    if j + 1 < n and src[j + 1] == '"':
                        j += 2
                        continue
                    return j + 1
                j += 1
            return n
        if ch == '"':
            j = idx + 1
            while j < n:
                if src[j] == "\\":
                    j += 2
                elif src[j] == '"':
                    return j + 1
                else:
                    j += 1
            return n
        if ch == "'":
            j = idx + 1
            while j < n:
                if src[j] == "\\":
                    j += 2
                elif src[j] == "'":
                    return j + 1
                else:
                    j += 1
            return n
        return None

    while i < n:
        nxt = skip_comment_or_str(i)
        if nxt is not None:
            out.append(src[i:nxt])
            i = nxt
            continue

        ch = src[i]
        if (ch.isalpha() or ch == "_") and (i == 0 or not (src[i - 1].isalnum() or src[i - 1] in "_.")):
            if paren == 0 and bracket == 0:
                mc = cont_re.match(src, i)
                if mc:
                    in_container_hdr = True
                    in_sig = False
                    out.append(mc.group(0))
                    i = mc.end()
                    continue
                md = decl_re.match(src, i)
                if md and not in_container_hdr:
                    in_sig = True
                    sig_brace_depth = len(brace_stack)
                    sig_start = i
                    sig_kind = md.group(0).split()[-1]
                    last_sig_tok = sig_kind
                    out.append(md.group(0))
                    i = md.end()
                    continue
                mn = non_callable_re.match(src, i)
                if mn and not in_container_hdr and len(brace_stack) <= sig_brace_depth:
                    in_sig = False

        if ch == "(":
            paren += 1
            last_sig_tok = "("
            out.append(ch)
            i += 1
            continue
        if ch == ")":
            paren = max(0, paren - 1)
            last_sig_tok = ")"
            out.append(ch)
            i += 1
            continue
        if ch == "[":
            bracket += 1
            last_sig_tok = "["
            out.append(ch)
            i += 1
            continue
        if ch == "]":
            bracket = max(0, bracket - 1)
            last_sig_tok = "]"
            out.append(ch)
            i += 1
            continue
        if ch == ";":
            if paren == 0 and bracket == 0 and len(brace_stack) <= sig_brace_depth:
                in_sig = False
                in_container_hdr = False
            last_sig_tok = ";"
            out.append(ch)
            i += 1
            continue

        if ch == "{":
            is_attr = i + 1 < n and src[i + 1] == ":"
            if in_container_hdr and paren == 0 and bracket == 0 and not is_attr:
                brace_stack.append("container")
                in_container_hdr = False
                out.append(ch)
                i += 1
                continue
            if (
                in_sig
                and len(brace_stack) == sig_brace_depth
                and paren == 0
                and bracket == 0
                and not is_attr
                and last_sig_tok not in set_prev_toks
            ):
                sig_hdr = src[sig_start:i]
                has_contract = sig_kind == "lemma" or bool(re.search(r"\bensures\b", sig_hdr))
                if not has_contract:
                    in_sig = False
                    brace_stack.append("other")
                    out.append(ch)
                    i += 1
                    continue
                depth = 1
                j = i + 1
                while j < n and depth > 0:
                    sn = skip_comment_or_str(j)
                    if sn is not None:
                        j = sn
                        continue
                    if src[j] == "{":
                        depth += 1
                    elif src[j] == "}":
                        depth -= 1
                    j += 1
                out.append("{ /* implementation hidden; execute per formal contract */ }")
                in_sig = False
                last_sig_tok = "}"
                i = j
                continue
            brace_stack.append("other")
            out.append(ch)
            i += 1
            continue

        if ch == "}":
            if brace_stack:
                brace_stack.pop()
            if paren == 0 and bracket == 0 and len(brace_stack) < sig_brace_depth:
                in_sig = False
            last_sig_tok = "}"
            out.append(ch)
            i += 1
            continue

        if in_sig and not ch.isspace():
            if ch.isalnum() or ch == "_":
                j = i + 1
                while j < n and (src[j].isalnum() or src[j] in "_"):
                    j += 1
                last_sig_tok = src[i:j]
                out.append(src[i:j])
                i = j
                continue
            if src[i : i + 4] in ("<==>"):
                last_sig_tok = "<==>"
                out.append(last_sig_tok)
                i += 4
                continue
            if src[i : i + 3] in ("==>", "!in"):
                last_sig_tok = src[i : i + 3]
                out.append(last_sig_tok)
                i += 3
                continue
            if src[i : i + 2] in (":=", "==", "!=", "<=", ">=", "||", "&&", "::"):
                last_sig_tok = src[i : i + 2]
                out.append(last_sig_tok)
                i += 2
                continue
            last_sig_tok = ch

        out.append(ch)
        i += 1
    return "".join(out)


_LEAN_CMD_RE = re.compile(
    r"^(?:/--|"
    r"/-!|"
    r"import\b|open\b|namespace\b|section\b|end\b|variable\b|universe\b|"
    r"attribute\b|@\[|set_option\b|mutual\b|deriving\b|#"
    r"|(?:(?:private|protected|partial|noncomputable|unsafe|opaque|scoped|local)\s+)*"
    r"(?:def|abbrev|theorem|lemma|example|instance|structure|inductive|class)\b)"
)
_LEAN_STRIP_START_RE = re.compile(
    r"^(?:(?:private|protected|partial|noncomputable|unsafe|opaque|scoped|local)\s+)*"
    r"(?:def|theorem|lemma|example|instance)\b"
)


def strip_lean_impl_bodies(src: str) -> str:
    """Keep Lean 4 `structure`, `inductive`, `theorem` statements, `def` type signatures,
    and docstrings, replacing implementation/proof RHS with `sorry -- implementation hidden`."""
    lines = src.splitlines(keepends=True)
    n = len(lines)
    line_start_bc = [0] * n
    line_start_br = [0] * n
    bc = 0
    br = 0
    in_str = False
    for li, ln in enumerate(lines):
        line_start_bc[li] = bc
        line_start_br[li] = br
        i = 0
        m = len(ln)
        while i < m:
            ch = ln[i]
            if in_str:
                if ch == "\\":
                    i += 2
                    continue
                if ch == '"':
                    in_str = False
                i += 1
                continue
            if bc > 0:
                if ch == "/" and i + 1 < m and ln[i + 1] == "-":
                    bc += 1
                    i += 2
                    continue
                if ch == "-" and i + 1 < m and ln[i + 1] == "/":
                    bc -= 1
                    i += 2
                    continue
                i += 1
                continue
            if ch == "-" and i + 1 < m and ln[i + 1] == "-":
                break
            if ch == "/" and i + 1 < m and ln[i + 1] == "-":
                bc += 1
                i += 2
                continue
            if ch == '"':
                in_str = True
                i += 1
                continue
            if ch in "([{⟨":
                br += 1
            elif ch in ")]}⟩":
                br = max(0, br - 1)
            i += 1

    def find_split_in_span(span_lines: list[str]) -> tuple[int, int] | None:
        bc_l = 0
        br_l = 0
        in_s = False
        is_inst = span_lines[0].lstrip().startswith("instance") or " instance " in span_lines[0]
        first_bar: tuple[int, int] | None = None
        for li, ln in enumerate(span_lines):
            stripped = ln.lstrip()
            if li > 0 and bc_l == 0 and br_l == 0 and not in_s and stripped.startswith("|") and first_bar is None:
                first_bar = (li, len(ln) - len(stripped))
            i = 0
            m = len(ln)
            while i < m:
                ch = ln[i]
                if in_s:
                    if ch == "\\":
                        i += 2
                        continue
                    if ch == '"':
                        in_s = False
                    i += 1
                    continue
                if bc_l > 0:
                    if ch == "/" and i + 1 < m and ln[i + 1] == "-":
                        bc_l += 1
                        i += 2
                        continue
                    if ch == "-" and i + 1 < m and ln[i + 1] == "/":
                        bc_l -= 1
                        i += 2
                        continue
                    i += 1
                    continue
                if ch == "-" and i + 1 < m and ln[i + 1] == "-":
                    break
                if ch == "/" and i + 1 < m and ln[i + 1] == "-":
                    bc_l += 1
                    i += 2
                    continue
                if ch == '"':
                    in_s = True
                    i += 1
                    continue
                if br_l == 0:
                    if ch == ":" and i + 1 < m and ln[i + 1] == "=":
                        return (li, i)
                    if (
                        is_inst
                        and ln[i : i + 5] == "where"
                        and (i == 0 or not ln[i - 1].isalnum())
                        and (i + 5 == m or not ln[i + 5].isalnum())
                    ):
                        return (li, i)
                if ch in "([{⟨":
                    br_l += 1
                elif ch in ")]}⟩":
                    br_l = max(0, br_l - 1)
                i += 1
        return first_bar

    out: list[str] = []
    li = 0
    while li < n:
        ln = lines[li]
        stripped = ln.lstrip()
        indent = len(ln) - len(stripped)
        if line_start_bc[li] == 0 and line_start_br[li] == 0 and _LEAN_STRIP_START_RE.match(stripped):
            lj = li + 1
            while lj < n:
                s2 = lines[lj].lstrip()
                ind2 = len(lines[lj]) - len(s2)
                if line_start_bc[lj] == 0 and line_start_br[lj] == 0 and s2.strip():
                    if ind2 <= indent and _LEAN_CMD_RE.match(s2):
                        break
                    if ind2 < indent and s2.startswith("--"):
                        break
                lj += 1
            span = lines[li:lj]
            sp = find_split_in_span(span)
            if sp is not None:
                s_li, s_col = sp
                head = ("".join(span[:s_li]) + span[s_li][:s_col]).rstrip()
                # Preserve exact wire-formatting, display instances (`ToString`/`Repr`),
                # and literal constants so output string formats are never underdetermined.
                keep_fmt = bool(
                    re.search(
                        r"\b(?:ToString|Repr|toString|toHex|format|show|render|print)\b",
                        head,
                    )
                    or re.match(r"^\s*(?:private\s+|protected\s+)?def\s+[A-Z][A-Z0-9_]+\b", head)
                )
                if not keep_fmt:
                    out.append(head + " := sorry -- implementation hidden\n")
                    li = lj
                    continue
        out.append(ln)
        li += 1
    return "".join(out)


def _build_formal_contract_spec_body(task: dict[str, Any]) -> str:
    """Build family-shared formal-contract specification body from `src/*` orchestration
    and body-stripped `vendor/*` formal contracts (NEVER inspects argv/stdin/world/fixtures)."""
    lang = normalize_language(task)
    files = task.get("files") or {}
    entry_file = str(task.get("entryFile") or "")
    fence = "lean" if lang == "lean" else "dafny"
    parts: list[str] = [
        f"Execute the {('Lean 4' if lang == 'lean' else 'Dafny 4')} CLI program according to the "
        f"CLI orchestration below and the formal contracts of the vendored verified modules "
        f"(vendored implementation bodies are intentionally hidden; use their types, signatures, "
        f"and formal contracts/docstrings to determine exact behavior)."
    ]
    if lang == "dafny":
        parts.append(
            "#### Dafny Runtime & Extern Host Contract\n"
            "- Standard Dafny CLI `Main(args: seq<string>)` convention: `args[0]` is the executable name, "
            "and `args[1..]` correspond 1-to-1 to `Command argv` (so `args[1]` is `argv[0]`, `args[2]` is `argv[1]`, etc.).\n"
            "- `HostExt.HttpRequest(baseUrl, meth, path, payload)` issues `http.request` to `baseUrl + path` with method `meth`; "
            "when `payload` is non-empty, it sends `headers: {\"Content-Type\": \"application/json\"}` and `body: payload` "
            "(when `payload` is empty, it omits `Content-Type` and body)."
        )

    # 1. Show CLI orchestration (`src/Main.*` and non-vendor app helpers, excluding Python extern glue)
    app_keys = [k for k in sorted(files.keys()) if not k.startswith("vendor/") and not k.endswith(".py")]
    if entry_file in app_keys:
        app_keys = [entry_file] + [k for k in app_keys if k != entry_file]
    for k in app_keys:
        parts.append(f"#### CLI Orchestration (`{k}`)\n```{fence}\n{files[k].rstrip()}\n```")

    # 2. Show contract-stripped vendored modules (preserving every formal contract & docstring)
    vendor_keys = [k for k in sorted(files.keys()) if k.startswith("vendor/") and not k.endswith(".py")]
    for k in vendor_keys:
        raw_src = str(files[k])
        stripped = strip_lean_impl_bodies(raw_src) if lang == "lean" else strip_dafny_impl_bodies(raw_src)
        parts.append(f"#### Formal Contract (`{k}`)\n```{fence}\n{stripped.rstrip()}\n```")

    return "\n\n".join(parts)


def convert_row_to_formal_spec_to_exec(
    row: dict[str, Any],
    *,
    spec_body: str,
    split_name: str,
    wave_name: str,
    track_prefix: str,
) -> dict[str, Any]:
    """Transform a Wave 22 / FormalExecBench v1 row into a Formal-Contract `spec_to_exec` row."""
    orig_task = row["task"]
    orig_msgs = row["messages"]
    lang = normalize_language(row)
    orig_tools = _extract_tool_declarations(orig_msgs)
    filtered_tools = filter_spec_to_exec_tools(orig_tools)

    prompt_prefix = build_spec_to_exec_prompt_messages(spec_body, orig_task, filtered_tools)

    # Unwrap `code.load` and `context.handover` turns cleanly, preserving external tool turns
    start_idx = next((i + 1 for i, m in enumerate(orig_msgs) if m.get("role") == "user"), 0)
    rebuilt_tail: list[dict[str, Any]] = []
    skipped_tc_ids: set[str] = set()
    skip_next_tool_count = 0
    expect_compacted_user = False
    turn_idx = 0
    saw_final = False

    for msg in orig_msgs[start_idx:]:
        role = msg.get("role")
        if role == "user":
            if expect_compacted_user:
                expect_compacted_user = False
                continue
            raise RuntimeError(f"Unexpected mid-episode user message in {row['id']}")
        if role == "tool":
            tc_id = msg.get("tool_call_id")
            tname = str(msg.get("name") or "")
            if (tc_id and tc_id in skipped_tc_ids) or tname in CODE_BROWSE_TOOLS or skip_next_tool_count > 0:
                if skip_next_tool_count > 0:
                    skip_next_tool_count -= 1
                continue
            rebuilt_tail.append(copy.deepcopy(dict(msg)))
            continue
        if role != "assistant":
            continue

        tcs = msg.get("tool_calls") or []
        tc_names = _tool_call_names(msg)
        if any(n == "context.handover" for n in tc_names):
            for tc in tcs:
                if isinstance(tc, dict) and tc.get("id"):
                    skipped_tc_ids.add(str(tc["id"]))
                else:
                    skip_next_tool_count += 1
            expect_compacted_user = True
            continue
        if tcs:
            if all(n in CODE_BROWSE_TOOLS for n in tc_names):
                for tc in tcs:
                    if isinstance(tc, dict) and tc.get("id"):
                        skipped_tc_ids.add(str(tc["id"]))
                    else:
                        skip_next_tool_count += 1
                continue
            if any(n in CODE_BROWSE_TOOLS for n in tc_names):
                raise RuntimeError(f"Mixed code-browse + external tool batch in {row['id']}")
            raw_thinking, _ = _extract_thinking_and_text(msg)
            plan_hdr = "### Pseudocode Plan\nExecute CLI orchestration per formal vendor contracts.\n\n### Execution\n" if turn_idx == 0 else "### Execution\n"
            trace_snippet = raw_thinking or f"Invoke {', '.join(tc_names)}."
            rebuilt_tail.append({
                "role": "assistant",
                "content": [{"type": "thinking", "thinking": plan_hdr + trace_snippet}],
                "tool_calls": copy.deepcopy(tcs),
            })
            turn_idx += 1
        else:
            raw_thinking, raw_text = _extract_thinking_and_text(msg)
            parsed = _parse_completion_from_assistant_text(raw_text)
            flat = flatten_completion_action(parsed) if parsed else None
            if flat is None:
                raise RuntimeError(f"Missing/invalid completion in {row['id']}")
            plan_hdr = "### Pseudocode Plan\nExecute CLI orchestration per formal vendor contracts.\n\n### Execution\n" if turn_idx == 0 else "### Execution\n"
            trace_snippet = raw_thinking or "Finalize flat semantic CLI output."
            rebuilt_tail.append({
                "role": "assistant",
                "content": [
                    {"type": "thinking", "thinking": plan_hdr + trace_snippet},
                    {"type": "text", "text": f"```json\n{json_compact(flat)}\n```"},
                ],
            })
            turn_idx += 1
            saw_final = True

    if not saw_final:
        raise RuntimeError(f"Never saw final completion in {row['id']}")

    new_id = f"fspec::{row['id']}"
    new_task = copy.deepcopy(orig_task)
    new_task["id"] = new_id
    new_task["enableHandover"] = False

    spec_digest = spec_hash(spec_body)
    shared_meta = {
        "taskMode": "spec_to_exec",
        "specToExec": True,
        "formalContractSpec": True,
        "specHash": spec_digest,
        "specSource": "formal-contract-stripped",
        "specChars": len(spec_body),
        "wave": wave_name,
        "track": f"{track_prefix}-{lang}",
        "sourceWave": row.get("wave") or (row.get("metadata") or {}).get("wave"),
    }

    tmeta = copy.deepcopy(dict(new_task.get("metadata") or {}))
    tmeta.update(shared_meta)
    new_task["metadata"] = tmeta

    rmeta = copy.deepcopy(dict(row.get("metadata") or {}))
    rmeta.update(shared_meta)
    rmeta["enableHandover"] = False
    rmeta.pop("handoverCount", None)
    rmeta["split"] = split_name
    rmeta["externalCalls"] = sum(len(m.get("tool_calls") or []) for m in rebuilt_tail if m.get("role") == "assistant")

    out_row = {
        "schema": row.get("schema") or "tinker-multilang-execution/v1",
        "id": new_id,
        "family": row["family"],
        "sourceHash": row["sourceHash"],
        "language": lang,
        "split": split_name,
        "wave": wave_name,
        "track": f"{track_prefix}-{lang}",
        "pairId": row.get("pairId") or rmeta.get("pairId"),
        "split_component": row.get("split_component"),
        "taskHash": sha256_text(f"fspec::{row.get('taskHash') or sha256_text(json_compact(new_task))}"),
        "task": new_task,
        "messages": prompt_prefix + rebuilt_tail,
        "metadata": rmeta,
    }
    return out_row


def build_formal_spec_to_exec_datasets() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    train_src = _w19._load_jsonl(WAVE22_TRAIN_PATH)
    eval_src = _w19._load_jsonl(FEB_V1_PATH)

    # Select balanced 16 disjoint eval tasks (8 Lean 4 + 8 Dafny 4 across all 6 eval repos, keeping complete pairs!)
    # Per language: 1st repo gets 4 tasks (2 pairs), 2nd repo gets 2 tasks (p1), 3rd repo gets 2 tasks (p1) => 8 + 8 = 16!
    eval_by_repo: dict[str, list[dict[str, Any]]] = {}
    for r in eval_src:
        eval_by_repo.setdefault(extract_oss_repo(r), []).append(r)

    eval_selected: list[dict[str, Any]] = []
    lean_repos = sorted([rp for rp, rs in eval_by_repo.items() if rs[0]["task"]["language"] == "lean"])
    dfy_repos = sorted([rp for rp, rs in eval_by_repo.items() if rs[0]["task"]["language"] == "dafny"])
    for lang_repos in (lean_repos, dfy_repos):
        for idx, rp in enumerate(lang_repos):
            take_n = 4 if idx == 0 else 2
            eval_selected.extend(eval_by_repo[rp][:take_n])

    def _transform_split(src_rows: list[dict[str, Any]], *, split_name: str, wave_name: str, track_prefix: str) -> list[dict[str, Any]]:
        fam_spec_cache: dict[str, str] = {}
        out: list[dict[str, Any]] = []
        for r in src_rows:
            fam = str(r["family"])
            sh = str(r["sourceHash"])
            key = f"{fam}::{sh}"
            if key not in fam_spec_cache:
                fam_spec_cache[key] = _build_formal_contract_spec_body(r["task"])
            out.append(convert_row_to_formal_spec_to_exec(
                r,
                spec_body=fam_spec_cache[key],
                split_name=split_name,
                wave_name=wave_name,
                track_prefix=track_prefix,
            ))
        return out

    train_out = _transform_split(
        train_src,
        split_name="train",
        wave_name="wave22b-formal-spec-to-exec",
        track_prefix="formal-spec-to-exec",
    )
    eval_out = _transform_split(
        eval_selected,
        split_name="test",
        wave_name="formal-spec-bench-v1",
        track_prefix="formal-spec-bench",
    )
    return train_out, eval_out


# ---------------------------------------------------------------------------
# Audits, Diversity Metrics, and Main Orchestration
# ---------------------------------------------------------------------------

def compute_diversity_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    ops = Counter()
    entries = Counter()
    exit_codes = Counter()
    langs = Counter()
    repos = set()
    stdin_nonempty = 0
    stderr_nonempty = 0
    pure_local_no_http = 0
    with_http = 0
    with_readdir = 0
    with_unlink = 0

    for r in rows:
        t = r["task"]
        langs[t.get("language")] += 1
        entries[t.get("entryFile")] += 1
        rp = extract_oss_repo(r)
        if rp:
            repos.add(rp)
        if t.get("stdin"):
            stdin_nonempty += 1
        ec = t.get("expectedCli") or {}
        exit_codes[ec.get("exitCode")] += 1
        if ec.get("stderr"):
            stderr_nonempty += 1
        calls = (t.get("fixture") or {}).get("calls") or []
        row_ops = [c.get("operation") for c in calls]
        for op in row_ops:
            ops[op] += 1
        if "http.request" in row_ops:
            with_http += 1
        else:
            pure_local_no_http += 1
        if "fs.readdir" in row_ops:
            with_readdir += 1
        if "fs.unlink" in row_ops:
            with_unlink += 1

    return {
        "totalTasks": len(rows),
        "byLanguage": dict(sorted(langs.items())),
        "uniqueOssRepos": len(repos),
        "ossRepos": sorted(repos),
        "entryFiles": dict(sorted(entries.items())),
        "opCounts": dict(sorted(ops.items())),
        "exitCodes": {str(k): v for k, v in sorted(exit_codes.items())},
        "tasksWithNonEmptyStdin": stdin_nonempty,
        "tasksWithNonEmptyStderr": stderr_nonempty,
        "tasksWithNonZeroExit": sum(v for k, v in exit_codes.items() if k != 0),
        "tasksWithFsReaddir": with_readdir,
        "tasksWithFsUnlink": with_unlink,
        "tasksPureLocalNoHttp": pure_local_no_http,
        "tasksWithHttp": with_http,
    }


def verify_formal_spec_invariants(rows: list[dict[str, Any]], label: str) -> dict[str, Any]:
    """Verify family-spec invariance, zero code-browse tools, and formal contract preservation."""
    by_family: dict[str, set[str]] = {}
    by_sh: dict[str, set[str]] = {}
    tool_violations: list[str] = []
    missing_marker: list[str] = []

    for r in rows:
        rid = r["id"]
        fam = str(r["family"])
        sh = str(r["sourceHash"])
        lang = normalize_language(r)
        msgs = r["messages"]
        user_msg = next(m for m in msgs if m.get("role") == "user")
        spec_body = extract_spec_body_from_user_message(user_msg["content"])
        sh_spec = spec_hash(spec_body)
        by_family.setdefault(fam, set()).add(sh_spec)
        by_sh.setdefault(sh, set()).add(sh_spec)

        # Ensure stripped marker is present for vendored files
        marker = "sorry -- implementation hidden" if lang == "lean" else "/* implementation hidden; execute per formal contract */"
        if marker not in spec_body:
            missing_marker.append(rid)

        for m in msgs:
            if m.get("role") == "tool_declare":
                decls = json.loads(m["content"])
                for d in decls:
                    name = (d.get("function") or d).get("name")
                    if name in CODE_BROWSE_TOOLS:
                        tool_violations.append(f"{rid}:{name}")

    fam_mismatches = [f for f, s in by_family.items() if len(s) > 1]
    sh_mismatches = [s for s, hs in by_sh.items() if len(hs) > 1]
    passed = not (fam_mismatches or sh_mismatches or tool_violations or missing_marker)
    if not passed:
        raise RuntimeError(
            f"[{label}] formal-spec invariant check failed: fam={fam_mismatches}, sh={sh_mismatches}, "
            f"tools={tool_violations[:5]}, missing_marker={missing_marker[:5]}"
        )
    return {
        "passed": True,
        "uniqueFamilies": len(by_family),
        "uniqueSourceHashes": len(by_sh),
        "familySpecMismatches": fam_mismatches,
        "sourceHashSpecMismatches": sh_mismatches,
        "codeToolViolations": tool_violations,
        "missingContractStrippedMarker": missing_marker,
    }


def _audit_disjoint(train_rows: list[dict[str, Any]], eval_rows: list[dict[str, Any]], axes_fields: tuple[str, ...] = ("id", "family", "sourceHash", "taskHash", "split_component", "oss_repo")) -> dict[str, Any]:
    def _axes(rs: list[dict[str, Any]]) -> dict[str, set[str]]:
        out: dict[str, set[str]] = {k: set() for k in axes_fields}
        for r in rs:
            for k in axes_fields:
                v = extract_oss_repo(r) if k == "oss_repo" else str(r.get(k) or "")
                if v:
                    out[k].add(v)
        return out

    tr = _axes(train_rows)
    ev = _axes(eval_rows)
    overlaps = {k: sorted(tr[k] & ev[k]) for k in axes_fields}
    return {"totalLeaks": sum(len(v) for v in overlaps.values()), "overlaps": overlaps}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-messy", action="store_true")
    ap.add_argument("--skip-spec", action="store_true")
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    messy_path = OUT_DIR / "messy-formal.jsonl"
    fspec_train_path = OUT_DIR / "formal-spec-to-exec.jsonl"

    eval_bench_rows = _w19._load_jsonl(FEB_V1_PATH)
    eval_repos = {extract_oss_repo(r) for r in eval_bench_rows}

    audit_summary: dict[str, Any] = {
        "schema": "wave22b-formal-diversity-audit/v1",
        "createdAt": datetime.now(timezone.utc).isoformat(),
        "passed": True,
    }

    messy_rows: list[dict[str, Any]] = []
    if not args.skip_messy:
        print("[wave22b] Building Part 1: messy-formal.jsonl (32 real-OSS tasks across 8 repos)...", file=sys.stderr, flush=True)
        messy_rows = build_messy_formal_dataset()
        # Strict disjointness check against FormalExecBench v1
        messy_repos = {extract_oss_repo(r) for r in messy_rows}
        if messy_repos & eval_repos:
            raise RuntimeError(f"messy-formal leaked FormalExecBench v1 repos: {sorted(messy_repos & eval_repos)}")
        leak_vs_feb = _audit_disjoint(messy_rows, eval_bench_rows)
        if leak_vs_feb["totalLeaks"] > 0:
            raise RuntimeError(f"messy-formal vs FormalExecBench v1 6-axis leak: {leak_vs_feb}")

        print(f"[wave22b] Live Bridge replay on messy-formal ({len(messy_rows)} rows)...", file=sys.stderr, flush=True)
        messy_replay = _w19.run_live_bridge_replay(messy_rows, label="messy-formal")
        if messy_replay["failed"] > 0:
            raise RuntimeError(f"messy-formal Bridge replay failed: {messy_replay['errors'][:5]}")

        print(f"[wave22b] Exact 65K Inkling preflight on messy-formal...", file=sys.stderr, flush=True)
        messy_65k = _w19.run_inkling_preflight_with_handover_expansion(messy_rows, label="messy-formal", max_context=65536)
        if messy_65k["failed"] > 0:
            raise RuntimeError(f"messy-formal 65K preflight failed: {messy_65k['errors'][:5]}")

        _w19._write_jsonl(messy_rows, messy_path)
        audit_summary["messyFormal"] = {
            "output": str(messy_path),
            "sha256": _w19._sha256_file(messy_path),
            "diversity": compute_diversity_metrics(messy_rows),
            "liveBridgeReplay": messy_replay,
            "inkling65kPreflight": messy_65k,
            "disjointVsFormalExecBenchV1": leak_vs_feb,
        }

    fspec_train: list[dict[str, Any]] = []
    fspec_eval: list[dict[str, Any]] = []
    if not args.skip_spec:
        print("[wave22b] Building Part 2: formal-spec-to-exec (train + disjoint eval)...", file=sys.stderr, flush=True)
        fspec_train, fspec_eval = build_formal_spec_to_exec_datasets()

        inv_train = verify_formal_spec_invariants(fspec_train, "formal-spec-to-exec")
        inv_eval = verify_formal_spec_invariants(fspec_eval, "formal-spec-bench")
        cross_leak = _audit_disjoint(fspec_train, fspec_eval)
        if cross_leak["totalLeaks"] > 0:
            raise RuntimeError(f"formal-spec train/eval cross-split leak: {cross_leak}")
        cross_vs_feb = _audit_disjoint(fspec_train, eval_bench_rows)
        if cross_vs_feb["totalLeaks"] > 0:
            raise RuntimeError(f"formal-spec train vs FormalExecBench v1 leak: {cross_vs_feb}")

        print(f"[wave22b] Live Bridge replay on formal-spec-to-exec ({len(fspec_train)} rows)...", file=sys.stderr, flush=True)
        tr_replay = _w19.run_live_bridge_replay(fspec_train, label="formal-spec-to-exec")
        if tr_replay["failed"] > 0:
            raise RuntimeError(f"formal-spec-to-exec Bridge replay failed: {tr_replay['errors'][:5]}")

        print(f"[wave22b] Live Bridge replay on formal-spec-bench ({len(fspec_eval)} rows)...", file=sys.stderr, flush=True)
        ev_replay = _w19.run_live_bridge_replay(fspec_eval, label="formal-spec-bench")
        if ev_replay["failed"] > 0:
            raise RuntimeError(f"formal-spec-bench Bridge replay failed: {ev_replay['errors'][:5]}")

        print(f"[wave22b] Exact 65K Inkling preflight on formal-spec-to-exec & formal-spec-bench...", file=sys.stderr, flush=True)
        tr_65k = _w19.run_inkling_preflight_with_handover_expansion(fspec_train, label="formal-spec-to-exec", max_context=65536)
        ev_65k = _w19.run_inkling_preflight_with_handover_expansion(fspec_eval, label="formal-spec-bench", max_context=65536)
        if tr_65k["failed"] > 0 or ev_65k["failed"] > 0:
            raise RuntimeError(f"65K preflight failed: train={tr_65k['errors'][:3]}, eval={ev_65k['errors'][:3]}")

        _w19._write_jsonl(fspec_train, fspec_train_path)
        _w19._write_jsonl(fspec_eval, EVAL_SPEC_BENCH_PATH)

        audit_summary["formalSpecToExecTrain"] = {
            "output": str(fspec_train_path),
            "sha256": _w19._sha256_file(fspec_train_path),
            "diversity": compute_diversity_metrics(fspec_train),
            "invariants": inv_train,
            "liveBridgeReplay": tr_replay,
            "inkling65kPreflight": tr_65k,
        }
        audit_summary["formalSpecBenchEval"] = {
            "output": str(EVAL_SPEC_BENCH_PATH),
            "sha256": _w19._sha256_file(EVAL_SPEC_BENCH_PATH),
            "diversity": compute_diversity_metrics(fspec_eval),
            "invariants": inv_eval,
            "liveBridgeReplay": ev_replay,
            "inkling65kPreflight": ev_65k,
        }
        audit_summary["crossSplitZeroLeakage"] = cross_leak

    manifest = {
        "schema": "wave22b-formal-diversity-manifest/v1",
        "createdAt": datetime.now(timezone.utc).isoformat(),
        "messyFormal": {
            "path": str(messy_path),
            "tasks": len(messy_rows),
            "byLanguage": audit_summary.get("messyFormal", {}).get("diversity", {}).get("byLanguage", {}),
        },
        "formalSpecToExecTrain": {
            "path": str(fspec_train_path),
            "tasks": len(fspec_train),
            "byLanguage": audit_summary.get("formalSpecToExecTrain", {}).get("diversity", {}).get("byLanguage", {}),
        },
        "formalSpecBenchEval": {
            "path": str(EVAL_SPEC_BENCH_PATH),
            "tasks": len(fspec_eval),
            "byLanguage": audit_summary.get("formalSpecBenchEval", {}).get("diversity", {}).get("byLanguage", {}),
        },
    }
    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    (OUT_DIR / "audit.json").write_text(json.dumps(audit_summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(audit_summary, indent=2))


if __name__ == "__main__":
    main()
