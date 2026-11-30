#!/usr/bin/env python3
"""Wave 22 — Real-OSS Lean 4 (v4.36.0) Corpus & Disjoint `FormalExecBench v1` Builder.

Train (`wave22-formal-oss`, 6 repos x 4 tasks = 24 tasks, 12 divergent causal pairs, 4 handovers):
  1. paulbutcher/lean-cbor                (RFC 8949 deterministic CBOR codec & proofs) [4 tasks, 2 pairs]
  2. paulbutcher/lean-json                (Verified JSON Number & Fold algebra)       [4 tasks, 2 pairs]
  3. predictable-machines/lean4-base64    (RFC 4648 Base64/Base64URL codec)           [4 tasks, 2 pairs, handover on pair 2]
  4. leanprover/lean4-cli                 (Official Lean 4 CLI flag/arg parser)       [4 tasks, 2 pairs]
  5. fgdorais/lean4-parseit               (Monadic Lean 4 parser combinators)         [4 tasks, 2 pairs, handover on pair 2]
  6. kim-em/lean-zip                      (Verified Adler-32 / CRC-32 / LZ77 native)  [4 tasks, 2 pairs]

Disjoint Held-Out Eval (`formal-exec-bench-v1`, 3 repos x 4 tasks = 12 tasks, 6 pairs):
  7. scidonia/lexpat                      (Verified XML lexer & UTF-8 decoder)        [4 tasks, 2 pairs]
  8. nasa-jpl/L4YAML                      (NASA JPL verified YAML 1.2 algebra)        [4 tasks, 2 pairs]
  9. cedar-policy/cedar-spec              (AWS Cedar IPNet CIDR & Wildcard engine)    [4 tasks, 2 pairs]
"""

from __future__ import annotations

import argparse
from pathlib import Path
import re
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
    write_shard,
)

TRACK_TRAIN = "lean4-formal-oss"
TRACK_EVAL = "formal-exec-bench-lean4"


LEAN_APP_HTTP = r"""namespace AppHttp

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
  let status := codeStr.toNat?.getD 0
  (status, body)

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

LEAN_APP_FS = r"""namespace AppFs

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

def splitLinesClean (s : String) : List String :=
  (s.splitOn "\n").map (fun l =>
    let cs := l.toList.reverse.dropWhile (· == '\r')
    String.ofList cs.reverse
  ) |>.filter (fun l => !l.isEmpty)

end AppFs
"""


def _mk_lean_task(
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
        "language": "lean",
        "executionKind": "cli",
        "worldMode": "stateful",
        "realIo": True,
        "batchCommutativeReads": True,
        "files": files,
        "entryFile": "src/Main.lean",
        "argv": argv,
        "stdin": "",
        "initialWorld": initial_world,
        "timeoutMs": 30000,
    }
    if http_fixtures:
        t["httpFixtures"] = http_fixtures
    return t


# ---------------------------------------------------------------------------
# Train 1: paulbutcher/lean-cbor
# ---------------------------------------------------------------------------
MAIN_CBOR = r"""import Cbor
import AppHttp
import AppFs

def toHexByte (b : UInt8) : String :=
  let d (n : UInt8) : Char := if n < 10 then Char.ofNat (48 + n.toNat) else Char.ofNat (87 + n.toNat)
  String.ofList [d (b >>> 4), d (b &&& 15)]

def bytesToHex (bs : ByteArray) : String :=
  String.join (bs.toList.map toHexByte)

def parseKvLines (raw : String) : List (Cbor.Key × Cbor.Item) :=
  (AppFs.splitLinesClean raw).filterMap fun line =>
    match line.splitOn "=" with
    | [k, v] =>
      let k' := AppHttp.trimStr k
      let v' := AppHttp.trimStr v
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
  let tag := args.headD "pkt1"
  let mode := (args.drop 1).headD "roundtrip"
  let baseUrl := (← IO.getEnv "API_BASE_URL").getD "http://api.local"
  let maxRetries := ((← IO.getEnv "MAX_RETRIES").bind String.toNat?).getD 2
  AppFs.writeAtomic "locks/cbor.lock" "1"
  let localTxt ← AppFs.readText "config/record.txt"
  let resp ← AppHttp.httpGetRetry baseUrl s!"/v1/cbor-entry?tag={tag}" "" maxRetries
  if resp.status != 200 then
    AppFs.removeIfExists "locks/cbor.lock"
    IO.println s!"LEAN_CBOR err={resp.status} tries={resp.tries}"
    return 1
  let entries := parseKvLines localTxt ++ parseKvLines resp.body
  let item := Cbor.Item.map entries
  let encoded := Cbor.Item.encode item
  let hex := bytesToHex encoded
  match Cbor.decode encoded with
  | .error e =>
    AppFs.removeIfExists "locks/cbor.lock"
    IO.println s!"LEAN_CBOR decode_err={e.reason.name}"
    return 2
  | .ok decoded =>
    let mapLen :=
      match decoded.asMap with
      | .ok ms => ms.length
      | .error _ => 0
    let kindName := decoded.kind.name
    let report := s!"tag={tag}\nmode={mode}\nkind={kindName}\nkeys={mapLen}\nbytes={encoded.size}\nhex={hex}\n"
    AppFs.writeAtomic "out/cbor_report.txt" report
    let _ ← AppHttp.httpRequest baseUrl "POST" "/v1/cbor-ack" ""
      s!"\{\"tag\":\"{tag}\",\"keys\":{mapLen},\"bytes\":{encoded.size}}"
    AppFs.removeIfExists "locks/cbor.lock"
    IO.println s!"LEAN_CBOR tag={tag} kind={kindName} keys={mapLen} bytes={encoded.size} tries={resp.tries}"
    return 0
"""

# ---------------------------------------------------------------------------
# Train 2: paulbutcher/lean-json
# ---------------------------------------------------------------------------
MAIN_JSON = r"""import Json.Number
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
  let sensor := args.headD "s1"
  let scaleShift := ((args.drop 1).headD "0").toInt?.getD 0
  let baseUrl := (← IO.getEnv "API_BASE_URL").getD "http://api.local"
  let maxRetries := ((← IO.getEnv "MAX_RETRIES").bind String.toNat?).getD 2
  AppFs.writeAtomic "locks/json.lock" "1"
  let localTxt ← AppFs.readText "config/metrics.csv"
  let resp ← AppHttp.httpGetRetry baseUrl s!"/v1/json-calib?sensor={sensor}" "" maxRetries
  if resp.status != 200 then
    AppFs.removeIfExists "locks/json.lock"
    IO.println s!"LEAN_JSON err={resp.status} tries={resp.tries}"
    return 1
  let localPairs := (AppFs.splitLinesClean localTxt).filterMap parseNumLine
  let remotePairs := (AppFs.splitLinesClean resp.body).filterMap parseNumLine
  let allPairs := (localPairs ++ remotePairs).map fun (k, n) =>
    (k, Json.Number.mulPow10 n scaleShift)
  let fields : Array (String × Json) := allPairs.toArray.map fun (k, n) => (k, Json.num n)
  let doc : Json := Json.obj #[
    ("sensor", Json.str sensor),
    ("readings", Json.obj fields),
    ("count", Json.num (Json.Number.ofNat allPairs.length))
  ]
  let nodes := nodeCountAlg.run doc
  let sorted := allPairs.mergeSort (fun a b => Json.Number.cmp a.2 b.2 != .gt)
  let topLine :=
    match sorted.reverse.head? with
    | some (k, n) => s!"{k}:{n.mantissa}e{n.exponent}"
    | none => "none"
  let minLine :=
    match sorted.head? with
    | some (k, n) => s!"{k}:{n.mantissa}e{n.exponent}"
    | none => "none"
  let outTxt := s!"sensor={sensor}\nnodes={nodes}\nmin={minLine}\nmax={topLine}\n"
  AppFs.writeAtomic "out/json_fold.txt" outTxt
  let _ ← AppHttp.httpRequest baseUrl "POST" "/v1/json-ack" ""
    s!"\{\"sensor\":\"{sensor}\",\"nodes\":{nodes},\"max\":\"{topLine}\"}"
  AppFs.removeIfExists "locks/json.lock"
  IO.println s!"LEAN_JSON sensor={sensor} nodes={nodes} min={minLine} max={topLine} tries={resp.tries}"
  return 0
"""

# ---------------------------------------------------------------------------
# Train 3: predictable-machines/lean4-base64
# ---------------------------------------------------------------------------
MAIN_B64 = r"""import Base64
import AppHttp
import AppFs

def main (args : List String) : IO UInt32 := do
  let mode := args.headD "encode"
  let item := (args.drop 1).headD "tok"
  let baseUrl := (← IO.getEnv "API_BASE_URL").getD "http://api.local"
  let maxRetries := ((← IO.getEnv "MAX_RETRIES").bind String.toNat?).getD 2
  AppFs.writeAtomic "locks/b64.lock" "1"
  let localTxt ← AppFs.readText "config/payload.txt"
  let resp ← AppHttp.httpGetRetry baseUrl s!"/v1/b64-data?item={item}" "" maxRetries
  if resp.status != 200 then
    AppFs.removeIfExists "locks/b64.lock"
    IO.println s!"LEAN_B64 err={resp.status} tries={resp.tries}"
    return 1
  if mode == "encode" then
    let combined := AppHttp.trimStr localTxt ++ ":" ++ AppHttp.trimStr resp.body
    let stdEnc := Base64.encodeString combined
    let urlEnc := Base64.encodeUrl combined.toUTF8
    let outTxt := s!"item={item}\nstd={stdEnc}\nurl={urlEnc}\n"
    AppFs.writeAtomic "out/b64_out.txt" outTxt
    let _ ← AppHttp.httpRequest baseUrl "POST" "/v1/b64-ack" ""
      s!"\{\"item\":\"{item}\",\"mode\":\"encode\",\"len\":{stdEnc.length}}"
    AppFs.removeIfExists "locks/b64.lock"
    IO.println s!"LEAN_B64 mode=encode item={item} std={stdEnc} tries={resp.tries}"
    return 0
  else
    let token := AppHttp.trimStr resp.body
    match Base64.decodeString token with
    | none =>
      AppFs.removeIfExists "locks/b64.lock"
      IO.println s!"LEAN_B64 mode=decode item={item} err=invalid_b64"
      return 2
    | some decoded =>
      let outTxt := s!"item={item}\nprefix={AppHttp.trimStr localTxt}\ndecoded={decoded}\n"
      AppFs.writeAtomic "out/b64_out.txt" outTxt
      let _ ← AppHttp.httpRequest baseUrl "POST" "/v1/b64-ack" ""
        s!"\{\"item\":\"{item}\",\"mode\":\"decode\",\"bytes\":{decoded.utf8ByteSize}}"
      AppFs.removeIfExists "locks/b64.lock"
      IO.println s!"LEAN_B64 mode=decode item={item} decoded={decoded} tries={resp.tries}"
      return 0
"""

# ---------------------------------------------------------------------------
# Train 4: leanprover/lean4-cli
# ---------------------------------------------------------------------------
MAIN_CLI = r"""import Cli
import AppHttp
import AppFs

open Cli

def runDeployCmd (p : Parsed) : IO UInt32 := do
  let profile := p.positionalArg! "profile" |>.as! String
  let strict := p.hasFlag "strict"
  let retries := p.flag! "retries" |>.as! Nat
  let tag := if p.hasFlag "tag" then p.flag! "tag" |>.as! String else "latest"
  let baseUrl := (← IO.getEnv "API_BASE_URL").getD "http://api.local"
  AppFs.writeAtomic "locks/cli.lock" "1"
  let localCfg ← AppFs.readText "config/profile.txt"
  let resp ← AppHttp.httpGetRetry baseUrl s!"/v1/cli-policy?profile={profile}" "" retries
  if resp.status != 200 then
    AppFs.removeIfExists "locks/cli.lock"
    IO.println s!"LEAN_CLI err={resp.status} tries={resp.tries}"
    return 1
  let localLines := AppFs.splitLinesClean localCfg
  let remoteLines := AppFs.splitLinesClean resp.body
  let totalRules := localLines.length + remoteLines.length
  let modeStr := if strict then "strict" else "relaxed"
  let outTxt := s!"profile={profile}\ntag={tag}\nmode={modeStr}\nrules={totalRules}\n"
  AppFs.writeAtomic "out/cli_result.txt" outTxt
  let _ ← AppHttp.httpRequest baseUrl "POST" "/v1/cli-ack" ""
    s!"\{\"profile\":\"{profile}\",\"tag\":\"{tag}\",\"rules\":{totalRules}}"
  AppFs.removeIfExists "locks/cli.lock"
  IO.println s!"LEAN_CLI profile={profile} tag={tag} mode={modeStr} rules={totalRules} tries={resp.tries}"
  return 0

def deployCmd : Cmd := `[Cli|
  deployCmd VIA runDeployCmd; ["0.1.0"]
  "Policy sync CLI built with lean4-cli."

  FLAGS:
    s, strict;           "Enable strict policy checking."
    r, retries : Nat;    "Max HTTP retries."
    t, tag : String;     "Release tag."

  ARGS:
    profile : String;    "Target deployment profile."

  EXTENSIONS:
    defaultValues! #[("retries", "2")]
]

def main (args : List String) : IO UInt32 := do
  deployCmd.validate args
"""

# ---------------------------------------------------------------------------
# Train 5: fgdorais/lean4-parseit
# ---------------------------------------------------------------------------
MAIN_PARSEIT = r"""import ParseIt.Input
import ParseIt.Combinators
import ParseIt.Char.Basic
import ParseIt.Char.Numeric
import AppHttp
import AppFs

open ParseIt ParseIt.Char

abbrev StrParser (α : Type) := Parser Error.Trivial CharIterator Char α

def skipSpaces : StrParser Unit := do
  let _ ← foldl (fun _ _ => ()) () (char ' ')
  return ()

def identParser : StrParser String := do
  let first ← ASCII.alphanum
  let cs ← foldl (fun acc c => acc.push c) #[first] ASCII.alphanum
  return String.ofList cs.toList

def kvIntParser : StrParser (String × Int) := do
  skipSpaces
  let k ← identParser
  skipSpaces
  let _ ← char '='
  skipSpaces
  let v ← ASCII.parseInt
  skipSpaces
  endOfInput
  return (k, v)

def parseRecords (raw : String) : List (String × Int) × Nat :=
  (AppFs.splitLinesClean raw).foldl (fun (acc, bad) line =>
    match kvIntParser.parseString line with
    | .ok kv => (acc ++ [kv], bad)
    | .error _ => (acc, bad + 1)
  ) ([], 0)

def main (args : List String) : IO UInt32 := do
  let job := args.headD "j1"
  let baseUrl := (← IO.getEnv "API_BASE_URL").getD "http://api.local"
  let maxRetries := ((← IO.getEnv "MAX_RETRIES").bind String.toNat?).getD 2
  AppFs.writeAtomic "locks/parseit.lock" "1"
  let localTxt ← AppFs.readText "config/records.txt"
  let resp ← AppHttp.httpGetRetry baseUrl s!"/v1/parse-batch?job={job}" "" maxRetries
  if resp.status != 200 then
    AppFs.removeIfExists "locks/parseit.lock"
    IO.println s!"LEAN_PARSEIT err={resp.status} tries={resp.tries}"
    return 1
  let (locOk, locBad) := parseRecords localTxt
  let (remOk, remBad) := parseRecords resp.body
  let allOk := locOk ++ remOk
  let totalBad := locBad + remBad
  let totalSum := allOk.foldl (fun acc (_, v) => acc + v) (0 : Int)
  let rendered := String.intercalate "," (allOk.map fun (k, v) => s!"{k}:{v}")
  let outTxt := s!"job={job}\nok={allOk.length}\nbad={totalBad}\nsum={totalSum}\nitems={rendered}\n"
  AppFs.writeAtomic "out/parsed_summary.txt" outTxt
  let _ ← AppHttp.httpRequest baseUrl "POST" "/v1/parse-ack" ""
    s!"\{\"job\":\"{job}\",\"ok\":{allOk.length},\"bad\":{totalBad},\"sum\":{totalSum}}"
  AppFs.removeIfExists "locks/parseit.lock"
  IO.println s!"LEAN_PARSEIT job={job} ok={allOk.length} bad={totalBad} sum={totalSum} tries={resp.tries}"
  return 0
"""

# ---------------------------------------------------------------------------
# Train 6: kim-em/lean-zip
# ---------------------------------------------------------------------------
MAIN_ZIP = r"""import Zip.Native.Adler32
import Zip.Native.Crc32
import Zip.Native.CopyWithin
import Zip.Native.ExtendWithin
import AppHttp
import AppFs

def main (args : List String) : IO UInt32 := do
  let streamId := args.headD "s1"
  let repeatLen := ((args.drop 1).headD "4").toNat?.getD 4
  let baseUrl := (← IO.getEnv "API_BASE_URL").getD "http://api.local"
  let maxRetries := ((← IO.getEnv "MAX_RETRIES").bind String.toNat?).getD 2
  AppFs.writeAtomic "locks/zip.lock" "1"
  let localTxt ← AppFs.readText "config/chunk.txt"
  let resp ← AppHttp.httpGetRetry baseUrl s!"/v1/zip-chunk?stream={streamId}" "" maxRetries
  if resp.status != 200 then
    AppFs.removeIfExists "locks/zip.lock"
    IO.println s!"LEAN_ZIP err={resp.status} tries={resp.tries}"
    return 1
  let b1 := localTxt.toUTF8
  let b2 := resp.body.toUTF8
  let a1 := Adler32.Native.adler32 1 b1
  let a2 := Adler32.Native.adler32 1 b2
  let aComb := Adler32.Native.adler32_combine a1 a2 b2.size
  let both := b1 ++ b2
  let crcBoth := Crc32.Native.crc32 0 both
  let expanded := if both.size >= 2 then ByteArray.extendWithin both (both.size - 2) 2 repeatLen else both
  let crcExp := Crc32.Native.crc32 0 expanded
  let outTxt := s!"stream={streamId}\nadler_comb={aComb}\ncrc_both={crcBoth}\ncrc_exp={crcExp}\nexp_size={expanded.size}\n"
  AppFs.writeAtomic "out/checksums.txt" outTxt
  let _ ← AppHttp.httpRequest baseUrl "POST" "/v1/zip-ack" ""
    s!"\{\"stream\":\"{streamId}\",\"adler\":{aComb},\"crc\":{crcBoth}}"
  AppFs.removeIfExists "locks/zip.lock"
  IO.println s!"LEAN_ZIP stream={streamId} adler={aComb} crc={crcBoth} exp_size={expanded.size} tries={resp.tries}"
  return 0
"""

# ---------------------------------------------------------------------------
# Held-Out Eval 1: scidonia/lexpat
# ---------------------------------------------------------------------------
MAIN_LEXPAT = r"""import LexPat.Types
import LexPat.Lexer
import LexPat.Encoding
import LexPat.Grammar
import AppHttp
import AppFs

def countXmlNameChars (s : String) : Nat × Nat :=
  let bytes := s.toUTF8
  let rec go (i validStart validPart : Nat) (fuel : Nat) : Nat × Nat :=
    match fuel with
    | 0 => (validStart, validPart)
    | fuel' + 1 =>
      if i >= bytes.size then (validStart, validPart)
      else
        match LexPat.decodeUtf8One bytes i with
        | .error _ => (validStart, validPart)
        | .ok (sc, nxt) =>
          let vs := if LexPat.isNameStartChar sc.n then validStart + 1 else validStart
          let vp := if LexPat.isNameChar sc.n then validPart + 1 else validPart
          go nxt vs vp fuel'
  go 0 0 0 (bytes.size + 1)

def labelKindName : LexPat.LabelKind → String
  | .utf8 => "utf8"
  | .ascii => "ascii"
  | .latin1 => "latin1"
  | .utf16 => "utf16"
  | .utf16be => "utf16be"
  | .utf16le => "utf16le"
  | .unknown => "unknown"

def main (args : List String) : IO UInt32 := do
  let docId := args.headD "d1"
  let baseUrl := (← IO.getEnv "API_BASE_URL").getD "http://api.local"
  let maxRetries := ((← IO.getEnv "MAX_RETRIES").bind String.toNat?).getD 2
  AppFs.writeAtomic "locks/xml.lock" "1"
  let localXml ← AppFs.readText "config/doc.xml"
  let resp ← AppHttp.httpGetRetry baseUrl s!"/v1/xml-frag?doc={docId}" "" maxRetries
  if resp.status != 200 then
    AppFs.removeIfExists "locks/xml.lock"
    IO.println s!"LEAN_LEXPAT err={resp.status} tries={resp.tries}"
    return 1
  let fullBytes := (localXml ++ resp.body).toUTF8
  let declLbl := (LexPat.scanDeclLabel fullBytes fullBytes.size).getD "none"
  let kindStr := if declLbl == "none" then "none" else labelKindName (LexPat.classifyLabel declLbl)
  let (nStart, nPart) := countXmlNameChars (AppHttp.trimStr resp.body)
  let outTxt := s!"doc={docId}\ndecl={declLbl}\nkind={kindStr}\nname_start={nStart}\nname_chars={nPart}\n"
  AppFs.writeAtomic "out/xml_audit.txt" outTxt
  let _ ← AppHttp.httpRequest baseUrl "POST" "/v1/xml-ack" ""
    s!"\{\"doc\":\"{docId}\",\"kind\":\"{kindStr}\",\"name_chars\":{nPart}}"
  AppFs.removeIfExists "locks/xml.lock"
  IO.println s!"LEAN_LEXPAT doc={docId} decl={declLbl} kind={kindStr} start={nStart} chars={nPart} tries={resp.tries}"
  return 0
"""

# ---------------------------------------------------------------------------
# Held-Out Eval 2: nasa-jpl/L4YAML
# ---------------------------------------------------------------------------
MAIN_L4YAML = r"""import L4YAML.Spec.Types
import L4YAML.Algebra.Position
import L4YAML.Algebra.Indent
import L4YAML.Algebra.AnchorMap
import L4YAML.Indexed.Range
import AppHttp
import AppFs

open L4YAML
open L4YAML.Algebra
open L4YAML.Algebra.Indent

def mkScalarVal (s : String) : YamlValue :=
  YamlValue.scalar { content := s, style := .plain }

def applyAnchorLines (m0 : AnchorMap) (stk0 : IndentStack Nat) (raw : String) : AnchorMap × IndentStack Nat × YamlPos :=
  (AppFs.splitLinesClean raw).foldl (fun (m, stk, pos) line =>
    match line.splitOn ":" with
    | [lvlStr, name, val] =>
      let lvl := (AppHttp.trimStr lvlStr).toNat?.getD 0
      let nm := AppHttp.trimStr name
      let vl := AppHttp.trimStr val
      let stk' := if lvl == 0 then IndentStack.pop stk else IndentStack.push stk lvl
      let m' := AnchorMap.insert m nm (mkScalarVal vl)
      let pos' := YamlPos.add pos ⟨line.utf8ByteSize, 1, lvl⟩
      (m', stk', pos')
    | _ => (m, stk, pos)
  ) (m0, stk0, YamlPos.zero)

def main (args : List String) : IO UInt32 := do
  let docId := args.headD "cfg1"
  let lookupKey := (args.drop 1).headD "host"
  let baseUrl := (← IO.getEnv "API_BASE_URL").getD "http://api.local"
  let maxRetries := ((← IO.getEnv "MAX_RETRIES").bind String.toNat?).getD 2
  AppFs.writeAtomic "locks/yaml.lock" "1"
  let localTxt ← AppFs.readText "config/anchors.txt"
  let resp ← AppHttp.httpGetRetry baseUrl s!"/v1/yaml-anchors?doc={docId}" "" maxRetries
  if resp.status != 200 then
    AppFs.removeIfExists "locks/yaml.lock"
    IO.println s!"LEAN_L4YAML err={resp.status} tries={resp.tries}"
    return 1
  let (m1, stk1, p1) := applyAnchorLines AnchorMap.empty IndentStack.empty localTxt
  let (m2, stk2, p2) := applyAnchorLines m1 stk1 resp.body
  let totalPos := YamlPos.add p1 p2
  let foundStr :=
    match AnchorMap.find? m2 lookupKey with
    | some (.scalar sc) => sc.content
    | some _ => "<compound>"
    | none => "<missing>"
  let eqSelf :=
    match AnchorMap.find? m2 lookupKey with
    | some v => beqYamlValue v v
    | none => false
  let depth := stk2.length
  let outTxt := s!"doc={docId}\nanchors={m2.size}\ndepth={depth}\nlines={totalPos.line}\nlookup={lookupKey}:{foundStr}\nbeq={eqSelf}\n"
  AppFs.writeAtomic "out/yaml_anchors.txt" outTxt
  let _ ← AppHttp.httpRequest baseUrl "POST" "/v1/yaml-ack" ""
    s!"\{\"doc\":\"{docId}\",\"anchors\":{m2.size},\"lookup\":\"{foundStr}\"}"
  AppFs.removeIfExists "locks/yaml.lock"
  IO.println s!"LEAN_L4YAML doc={docId} anchors={m2.size} depth={depth} lookup={foundStr} lines={totalPos.line} tries={resp.tries}"
  return 0
"""

# ---------------------------------------------------------------------------
# Held-Out Eval 3: cedar-policy/cedar-spec
# ---------------------------------------------------------------------------
MAIN_CEDAR = r"""import Cedar.Spec.Ext.IPAddr
import Cedar.Spec.Wildcard
import AppHttp
import AppFs

open Cedar.Spec
open Cedar.Spec.Ext

def parsePattern (s : String) : Pattern :=
  s.toList.map fun c => if c == '*' then PatElem.star else PatElem.justChar c

def evalReq (allowNet : IPAddr.IPNet) (resPat : Pattern) (line : String) : Option (Bool × String) :=
  match line.splitOn "|" with
  | [ipStr, resStr] =>
    match IPAddr.ip (AppHttp.trimStr ipStr) with
    | some reqNet =>
      let res := AppHttp.trimStr resStr
      let okIp := reqNet.inRange allowNet
      let okRes := wildcardMatch res resPat
      let decision := okIp && okRes
      some (decision, s!"{toString reqNet}|{res}|{(if decision then "ALLOW" else "DENY")}")
    | none => none
  | _ => none

def main (args : List String) : IO UInt32 := do
  let tenant := args.headD "t1"
  let baseUrl := (← IO.getEnv "API_BASE_URL").getD "http://api.local"
  let maxRetries := ((← IO.getEnv "MAX_RETRIES").bind String.toNat?).getD 2
  AppFs.writeAtomic "locks/cedar.lock" "1"
  let polTxt ← AppFs.readText "config/policy.txt"
  let polLines := AppFs.splitLinesClean polTxt
  let cidrStr := polLines.headD "10.0.0.0/8"
  let patStr := (polLines.drop 1).headD "app/*"
  let resp ← AppHttp.httpGetRetry baseUrl s!"/v1/cedar-reqs?tenant={tenant}" "" maxRetries
  if resp.status != 200 then
    AppFs.removeIfExists "locks/cedar.lock"
    IO.println s!"LEAN_CEDAR err={resp.status} tries={resp.tries}"
    return 1
  match IPAddr.ip cidrStr with
  | none =>
    AppFs.removeIfExists "locks/cedar.lock"
    IO.println s!"LEAN_CEDAR bad_cidr={cidrStr}"
    return 2
  | some allowNet =>
    let pat := parsePattern patStr
    let results := (AppFs.splitLinesClean resp.body).filterMap (evalReq allowNet pat)
    let allowed := (results.filter (·.1)).length
    let denied := results.length - allowed
    let outTxt := String.intercalate "\n" (results.map (·.2)) ++ "\n"
    AppFs.writeAtomic "out/cedar_decisions.txt" outTxt
    let _ ← AppHttp.httpRequest baseUrl "POST" "/v1/cedar-ack" ""
      s!"\{\"tenant\":\"{tenant}\",\"allow\":{allowed},\"deny\":{denied}}"
    AppFs.removeIfExists "locks/cedar.lock"
    IO.println s!"LEAN_CEDAR tenant={tenant} v4={allowNet.isV4} allow={allowed} deny={denied} tries={resp.tries}"
    return 0
"""


TRAIN_REPO_SPECS: list[dict[str, Any]] = [
    {
        "repo": "paulbutcher/lean-cbor",
        "file_map": {
            "Cbor/Error.lean": "Cbor/Error.lean",
            "Cbor/Head.lean": "Cbor/Head.lean",
            "Cbor/Order.lean": "Cbor/Order.lean",
            "Cbor/Value.lean": "Cbor/Value.lean",
            "Cbor/Encode.lean": "Cbor/Encode.lean",
            "Cbor/Decode.lean": "Cbor/Decode.lean",
            "Cbor/Query.lean": "Cbor/Query.lean",
            "Cbor.lean": "Cbor.lean",
        },
        "main_src": MAIN_CBOR,
        "pairs": [
            {
                "pair_id": "w22-lean-cbor-p1",
                "family": "w22-lean-cbor",
                "id_a": "w22-lean-cbor-pkt1-a",
                "id_b": "w22-lean-cbor-pkt2-b",
                "argv_a": ["pkt1", "roundtrip"],
                "argv_b": ["pkt2", "roundtrip"],
                "world_a": {"fs": {"config/record.txt": "ver=1\nenv=prod\n"}, "env": {"API_BASE_URL": "http://api.local", "MAX_RETRIES": "3"}},
                "world_b": {"fs": {"config/record.txt": "ver=2\nenv=stage\n"}, "env": {"API_BASE_URL": "http://api.local", "MAX_RETRIES": "3"}},
                "http_a": [
                    {
                        "method": "GET",
                        "path": "/v1/cbor-entry",
                        "query": {"tag": "pkt1"},
                        "responses": [
                            {"status": 503, "body": "busy"},
                            {"status": 200, "body": "seq=42\nregion=us\n"},
                        ],
                    },
                    {"method": "POST", "path": "/v1/cbor-ack", "status": 200, "body": "ok"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/cbor-entry", "query": {"tag": "pkt2"}, "status": 200, "body": "seq=-7\nregion=eu\nmode=canary\n"},
                    {"method": "POST", "path": "/v1/cbor-ack", "status": 200, "body": "ok"},
                ],
            },
            {
                "pair_id": "w22-lean-cbor-p2",
                "family": "w22-lean-cbor",
                "id_a": "w22-lean-cbor-neg-c",
                "id_b": "w22-lean-cbor-err-d",
                "argv_a": ["pkt3", "canonical"],
                "argv_b": ["pkt4", "canonical"],
                "world_a": {"fs": {"config/record.txt": "z=100\na=-1\n"}, "env": {"API_BASE_URL": "http://api.local", "MAX_RETRIES": "2"}},
                "world_b": {"fs": {"config/record.txt": "z=100\na=-1\n"}, "env": {"API_BASE_URL": "http://api.local", "MAX_RETRIES": "2"}},
                "http_a": [
                    {"method": "GET", "path": "/v1/cbor-entry", "query": {"tag": "pkt3"}, "status": 200, "body": "m=999\n"},
                    {"method": "POST", "path": "/v1/cbor-ack", "status": 200, "body": "ok"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/cbor-entry", "query": {"tag": "pkt4"}, "status": 500, "body": "down"},
                ],
            },
        ],
    },
    {
        "repo": "paulbutcher/lean-json",
        "file_map": {
            "Json/Number.lean": "Json/Number.lean",
            "Json/Value.lean": "Json/Value.lean",
            "Json/Array.lean": "Json/Array.lean",
            "Json/Fold.lean": "Json/Fold.lean",
        },
        "main_src": MAIN_JSON,
        "pairs": [
            {
                "pair_id": "w22-lean-json-p1",
                "family": "w22-lean-json",
                "id_a": "w22-lean-json-s1-a",
                "id_b": "w22-lean-json-s2-b",
                "argv_a": ["s1", "0"],
                "argv_b": ["s2", "2"],
                "world_a": {"fs": {"config/metrics.csv": "temp,2500,-2\nhum,600,-1\n"}, "env": {"API_BASE_URL": "http://api.local", "MAX_RETRIES": "3"}},
                "world_b": {"fs": {"config/metrics.csv": "temp,1850,-2\nhum,420,-1\n"}, "env": {"API_BASE_URL": "http://api.local", "MAX_RETRIES": "3"}},
                "http_a": [
                    {
                        "method": "GET",
                        "path": "/v1/json-calib",
                        "query": {"sensor": "s1"},
                        "responses": [
                            {"status": 503, "body": "retry"},
                            {"status": 200, "body": "press,101325,-2\n"},
                        ],
                    },
                    {"method": "POST", "path": "/v1/json-ack", "status": 200, "body": "ok"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/json-calib", "query": {"sensor": "s2"}, "status": 200, "body": "press,9900,-1\nvolt,3300,-3\n"},
                    {"method": "POST", "path": "/v1/json-ack", "status": 200, "body": "ok"},
                ],
            },
            {
                "pair_id": "w22-lean-json-p2",
                "family": "w22-lean-json",
                "id_a": "w22-lean-json-neg-c",
                "id_b": "w22-lean-json-zero-d",
                "argv_a": ["s3", "-1"],
                "argv_b": ["s4", "1"],
                "world_a": {"fs": {"config/metrics.csv": "bias,-500,-2\ngain,1200,-3\n"}, "env": {"API_BASE_URL": "http://api.local", "MAX_RETRIES": "2"}},
                "world_b": {"fs": {"config/metrics.csv": "bias,0,5\ngain,7500,-2\n"}, "env": {"API_BASE_URL": "http://api.local", "MAX_RETRIES": "2"}},
                "http_a": [
                    {"method": "GET", "path": "/v1/json-calib", "query": {"sensor": "s3"}, "status": 200, "body": "drift,-10,-1\n"},
                    {"method": "POST", "path": "/v1/json-ack", "status": 200, "body": "ok"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/json-calib", "query": {"sensor": "s4"}, "status": 200, "body": "drift,400,-2\n"},
                    {"method": "POST", "path": "/v1/json-ack", "status": 200, "body": "ok"},
                ],
            },
        ],
    },
    {
        "repo": "predictable-machines/lean4-base64",
        "file_map": {
            "Base64/Encode.lean": "Base64/Encode.lean",
            "Base64/Decode.lean": "Base64/Decode.lean",
            "Base64/Index.lean": "Base64/Index.lean",
            "Base64.lean": "Base64.lean",
        },
        "main_src": MAIN_B64,
        "pairs": [
            {
                "pair_id": "w22-lean-b64-p1",
                "family": "w22-lean-base64",
                "id_a": "w22-lean-b64-enc-a",
                "id_b": "w22-lean-b64-enc-b",
                "argv_a": ["encode", "alpha"],
                "argv_b": ["encode", "beta"],
                "world_a": {"fs": {"config/payload.txt": "hdr1\n"}, "env": {"API_BASE_URL": "http://api.local", "MAX_RETRIES": "3"}},
                "world_b": {"fs": {"config/payload.txt": "hdr22\n"}, "env": {"API_BASE_URL": "http://api.local", "MAX_RETRIES": "3"}},
                "http_a": [
                    {
                        "method": "GET",
                        "path": "/v1/b64-data",
                        "query": {"item": "alpha"},
                        "responses": [
                            {"status": 503, "body": "wait"},
                            {"status": 200, "body": "saltA"},
                        ],
                    },
                    {"method": "POST", "path": "/v1/b64-ack", "status": 200, "body": "ok"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/b64-data", "query": {"item": "beta"}, "status": 200, "body": "saltBB+9"},
                    {"method": "POST", "path": "/v1/b64-ack", "status": 200, "body": "ok"},
                ],
            },
            {
                "pair_id": "w22-lean-b64-p2",
                "family": "w22-lean-base64",
                "id_a": "w22-lean-b64-dec-c",
                "id_b": "w22-lean-b64-dec-d",
                "argv_a": ["decode", "tok1"],
                "argv_b": ["decode", "tok2"],
                "handover_a": True,
                "handover_b": True,
                "world_a": {"fs": {"config/payload.txt": "ns1\n"}, "env": {"API_BASE_URL": "http://api.local", "MAX_RETRIES": "2"}},
                "world_b": {"fs": {"config/payload.txt": "ns2\n"}, "env": {"API_BASE_URL": "http://api.local", "MAX_RETRIES": "2"}},
                "http_a": [
                    {"method": "GET", "path": "/v1/b64-data", "query": {"item": "tok1"}, "status": 200, "body": "bGVhbjQ="},
                    {"method": "POST", "path": "/v1/b64-ack", "status": 200, "body": "ok"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/b64-data", "query": {"item": "tok2"}, "status": 200, "body": "Zm9ybWFs"},
                    {"method": "POST", "path": "/v1/b64-ack", "status": 200, "body": "ok"},
                ],
            },
        ],
    },
    {
        "repo": "leanprover/lean4-cli",
        "file_map": {
            "Cli/Basic.lean": "Cli/Basic.lean",
            "Cli/Extensions.lean": "Cli/Extensions.lean",
            "Cli.lean": "Cli.lean",
        },
        "main_src": MAIN_CLI,
        "pairs": [
            {
                "pair_id": "w22-lean-cli-p1",
                "family": "w22-lean-cli",
                "id_a": "w22-lean-cli-strict-a",
                "id_b": "w22-lean-cli-relax-b",
                "argv_a": ["-s", "-r", "3", "-t", "v1.2", "prod"],
                "argv_b": ["-r", "2", "-t", "v2.0", "stage"],
                "world_a": {"fs": {"config/profile.txt": "allow:read\nallow:list\n"}, "env": {"API_BASE_URL": "http://api.local"}},
                "world_b": {"fs": {"config/profile.txt": "allow:read\n"}, "env": {"API_BASE_URL": "http://api.local"}},
                "http_a": [
                    {
                        "method": "GET",
                        "path": "/v1/cli-policy",
                        "query": {"profile": "prod"},
                        "responses": [
                            {"status": 503, "body": "busy"},
                            {"status": 200, "body": "deny:delete\nallow:audit\n"},
                        ],
                    },
                    {"method": "POST", "path": "/v1/cli-ack", "status": 200, "body": "ok"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/cli-policy", "query": {"profile": "stage"}, "status": 200, "body": "allow:write\n"},
                    {"method": "POST", "path": "/v1/cli-ack", "status": 200, "body": "ok"},
                ],
            },
            {
                "pair_id": "w22-lean-cli-p2",
                "family": "w22-lean-cli",
                "id_a": "w22-lean-cli-def-c",
                "id_b": "w22-lean-cli-err-d",
                "argv_a": ["canary"],
                "argv_b": ["--strict", "dev"],
                "world_a": {"fs": {"config/profile.txt": "allow:ping\n"}, "env": {"API_BASE_URL": "http://api.local"}},
                "world_b": {"fs": {"config/profile.txt": "allow:ping\n"}, "env": {"API_BASE_URL": "http://api.local"}},
                "http_a": [
                    {"method": "GET", "path": "/v1/cli-policy", "query": {"profile": "canary"}, "status": 200, "body": "allow:metrics\ndeny:admin\n"},
                    {"method": "POST", "path": "/v1/cli-ack", "status": 200, "body": "ok"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/cli-policy", "query": {"profile": "dev"}, "status": 502, "body": "bad gw"},
                ],
            },
        ],
    },
    {
        "repo": "fgdorais/lean4-parseit",
        "file_map": {
            "ParseIt/Prelude.lean": "ParseIt/Prelude.lean",
            "ParseIt/Error.lean": "ParseIt/Error.lean",
            "ParseIt/Basic.lean": "ParseIt/Basic.lean",
            "ParseIt/Combinators.lean": "ParseIt/Combinators.lean",
            "ParseIt/Input.lean": "ParseIt/Input.lean",
            "ParseIt/Char/Basic.lean": "ParseIt/Char/Basic.lean",
            "ParseIt/Char/Numeric.lean": "ParseIt/Char/Numeric.lean",
        },
        "main_src": MAIN_PARSEIT,
        "pairs": [
            {
                "pair_id": "w22-lean-parseit-p1",
                "family": "w22-lean-parseit",
                "id_a": "w22-lean-parseit-j1-a",
                "id_b": "w22-lean-parseit-j2-b",
                "argv_a": ["j1"],
                "argv_b": ["j2"],
                "world_a": {"fs": {"config/records.txt": "cpu = 12\nmem = 40\n"}, "env": {"API_BASE_URL": "http://api.local", "MAX_RETRIES": "3"}},
                "world_b": {"fs": {"config/records.txt": "cpu = 8\nbad line!\nmem = -5\n"}, "env": {"API_BASE_URL": "http://api.local", "MAX_RETRIES": "3"}},
                "http_a": [
                    {
                        "method": "GET",
                        "path": "/v1/parse-batch",
                        "query": {"job": "j1"},
                        "responses": [
                            {"status": 503, "body": "retry"},
                            {"status": 200, "body": "disk = 100\nnet = -12\n"},
                        ],
                    },
                    {"method": "POST", "path": "/v1/parse-ack", "status": 200, "body": "ok"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/parse-batch", "query": {"job": "j2"}, "status": 200, "body": "disk = 55\nio = +15\n"},
                    {"method": "POST", "path": "/v1/parse-ack", "status": 200, "body": "ok"},
                ],
            },
            {
                "pair_id": "w22-lean-parseit-p2",
                "family": "w22-lean-parseit",
                "id_a": "w22-lean-parseit-ho-c",
                "id_b": "w22-lean-parseit-ho-d",
                "argv_a": ["j3"],
                "argv_b": ["j4"],
                "handover_a": True,
                "handover_b": True,
                "world_a": {"fs": {"config/records.txt": "x1 = 7\ny2 = 13\n"}, "env": {"API_BASE_URL": "http://api.local", "MAX_RETRIES": "2"}},
                "world_b": {"fs": {"config/records.txt": "x1 = -20\n"}, "env": {"API_BASE_URL": "http://api.local", "MAX_RETRIES": "2"}},
                "http_a": [
                    {"method": "GET", "path": "/v1/parse-batch", "query": {"job": "j3"}, "status": 200, "body": "z3 = 20\n"},
                    {"method": "POST", "path": "/v1/parse-ack", "status": 200, "body": "ok"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/parse-batch", "query": {"job": "j4"}, "status": 200, "body": "z3 = 5\nerr==9\nw4 = 15\n"},
                    {"method": "POST", "path": "/v1/parse-ack", "status": 200, "body": "ok"},
                ],
            },
        ],
    },
    {
        "repo": "kim-em/lean-zip",
        "file_map": {
            "Zip/Spec/Adler32.lean": "Zip/Spec/Adler32.lean",
            "Zip/Native/Adler32.lean": "Zip/Native/Adler32.lean",
            "Zip/Spec/Crc32.lean": "Zip/Spec/Crc32.lean",
            "Zip/Native/Crc32.lean": "Zip/Native/Crc32.lean",
            "Zip/Native/CopyWithin.lean": "Zip/Native/CopyWithin.lean",
            "Zip/Native/ExtendWithin.lean": "Zip/Native/ExtendWithin.lean",
        },
        "main_src": MAIN_ZIP,
        "pairs": [
            {
                "pair_id": "w22-lean-zip-p1",
                "family": "w22-lean-zip",
                "id_a": "w22-lean-zip-s1-a",
                "id_b": "w22-lean-zip-s2-b",
                "argv_a": ["s1", "4"],
                "argv_b": ["s2", "6"],
                "world_a": {"fs": {"config/chunk.txt": "header-01:"}, "env": {"API_BASE_URL": "http://api.local", "MAX_RETRIES": "3"}},
                "world_b": {"fs": {"config/chunk.txt": "header-02:"}, "env": {"API_BASE_URL": "http://api.local", "MAX_RETRIES": "3"}},
                "http_a": [
                    {
                        "method": "GET",
                        "path": "/v1/zip-chunk",
                        "query": {"stream": "s1"},
                        "responses": [
                            {"status": 503, "body": "busy"},
                            {"status": 200, "body": "ABCD"},
                        ],
                    },
                    {"method": "POST", "path": "/v1/zip-ack", "status": 200, "body": "ok"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/zip-chunk", "query": {"stream": "s2"}, "status": 200, "body": "XYZ123"},
                    {"method": "POST", "path": "/v1/zip-ack", "status": 200, "body": "ok"},
                ],
            },
            {
                "pair_id": "w22-lean-zip-p2",
                "family": "w22-lean-zip",
                "id_a": "w22-lean-zip-s3-c",
                "id_b": "w22-lean-zip-s4-d",
                "argv_a": ["s3", "3"],
                "argv_b": ["s4", "8"],
                "world_a": {"fs": {"config/chunk.txt": "lz77:"}, "env": {"API_BASE_URL": "http://api.local", "MAX_RETRIES": "2"}},
                "world_b": {"fs": {"config/chunk.txt": "lz77:"}, "env": {"API_BASE_URL": "http://api.local", "MAX_RETRIES": "2"}},
                "http_a": [
                    {"method": "GET", "path": "/v1/zip-chunk", "query": {"stream": "s3"}, "status": 200, "body": "ab"},
                    {"method": "POST", "path": "/v1/zip-ack", "status": 200, "body": "ok"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/zip-chunk", "query": {"stream": "s4"}, "status": 200, "body": "pqrs"},
                    {"method": "POST", "path": "/v1/zip-ack", "status": 200, "body": "ok"},
                ],
            },
        ],
    },
]

EVAL_REPO_SPECS: list[dict[str, Any]] = [
    {
        "repo": "scidonia/lexpat",
        "file_map": {
            "LexPat/Types.lean": "LexPat/Types.lean",
            "LexPat/Lexer.lean": "LexPat/Lexer.lean",
            "LexPat/Encoding.lean": "LexPat/Encoding.lean",
            "LexPat/Grammar.lean": "LexPat/Grammar.lean",
        },
        "main_src": MAIN_LEXPAT,
        "pairs": [
            {
                "pair_id": "feb-lean-lexpat-p1",
                "family": "feb-lean-lexpat",
                "id_a": "feb-lean-lexpat-utf8-a",
                "id_b": "feb-lean-lexpat-latin-b",
                "argv_a": ["d1"],
                "argv_b": ["d2"],
                "world_a": {"fs": {"config/doc.xml": "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n"}, "env": {"API_BASE_URL": "http://api.local", "MAX_RETRIES": "3"}},
                "world_b": {"fs": {"config/doc.xml": "<?xml version=\"1.0\" encoding=\"ISO-8859-1\"?>\n"}, "env": {"API_BASE_URL": "http://api.local", "MAX_RETRIES": "3"}},
                "http_a": [
                    {
                        "method": "GET",
                        "path": "/v1/xml-frag",
                        "query": {"doc": "d1"},
                        "responses": [
                            {"status": 503, "body": "retry"},
                            {"status": 200, "body": "<item_1>ok</item_1>"},
                        ],
                    },
                    {"method": "POST", "path": "/v1/xml-ack", "status": 200, "body": "ok"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/xml-frag", "query": {"doc": "d2"}, "status": 200, "body": "<note-2>hi!</note-2>"},
                    {"method": "POST", "path": "/v1/xml-ack", "status": 200, "body": "ok"},
                ],
            },
            {
                "pair_id": "feb-lean-lexpat-p2",
                "family": "feb-lean-lexpat",
                "id_a": "feb-lean-lexpat-ascii-c",
                "id_b": "feb-lean-lexpat-unsup-d",
                "argv_a": ["d3"],
                "argv_b": ["d4"],
                "world_a": {"fs": {"config/doc.xml": "<?xml version=\"1.0\" encoding=\"US-ASCII\"?>\n"}, "env": {"API_BASE_URL": "http://api.local", "MAX_RETRIES": "2"}},
                "world_b": {"fs": {"config/doc.xml": "<?xml version=\"1.0\" encoding=\"Shift_JIS\"?>\n"}, "env": {"API_BASE_URL": "http://api.local", "MAX_RETRIES": "2"}},
                "http_a": [
                    {"method": "GET", "path": "/v1/xml-frag", "query": {"doc": "d3"}, "status": 200, "body": "<a:b/>"},
                    {"method": "POST", "path": "/v1/xml-ack", "status": 200, "body": "ok"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/xml-frag", "query": {"doc": "d4"}, "status": 200, "body": "<x99>123</x99>"},
                    {"method": "POST", "path": "/v1/xml-ack", "status": 200, "body": "ok"},
                ],
            },
        ],
    },
    {
        "repo": "nasa-jpl/L4YAML",
        "file_map": {
            "L4YAML/CapstoneAttr.lean": "L4YAML/CapstoneAttr.lean",
            "L4YAML/Init.lean": "L4YAML/Init.lean",
            "L4YAML/Spec/Types.lean": "L4YAML/Spec/Types.lean",
            "L4YAML/Algebra/Position.lean": "L4YAML/Algebra/Position.lean",
            "L4YAML/Algebra/Indent.lean": "L4YAML/Algebra/Indent.lean",
            "L4YAML/Algebra/AnchorMap.lean": "L4YAML/Algebra/AnchorMap.lean",
            "L4YAML/Indexed/Range.lean": "L4YAML/Indexed/Range.lean",
        },
        "main_src": MAIN_L4YAML,
        "pairs": [
            {
                "pair_id": "feb-lean-l4yaml-p1",
                "family": "feb-lean-l4yaml",
                "id_a": "feb-lean-l4yaml-cfg1-a",
                "id_b": "feb-lean-l4yaml-cfg2-b",
                "argv_a": ["cfg1", "host"],
                "argv_b": ["cfg2", "host"],
                "world_a": {"fs": {"config/anchors.txt": "2:host:db1.local\n4:port:5432\n"}, "env": {"API_BASE_URL": "http://api.local", "MAX_RETRIES": "3"}},
                "world_b": {"fs": {"config/anchors.txt": "2:host:db1.local\n4:port:5432\n"}, "env": {"API_BASE_URL": "http://api.local", "MAX_RETRIES": "3"}},
                "http_a": [
                    {
                        "method": "GET",
                        "path": "/v1/yaml-anchors",
                        "query": {"doc": "cfg1"},
                        "responses": [
                            {"status": 503, "body": "retry"},
                            {"status": 200, "body": "4:region:us-west\n"},
                        ],
                    },
                    {"method": "POST", "path": "/v1/yaml-ack", "status": 200, "body": "ok"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/yaml-anchors", "query": {"doc": "cfg2"}, "status": 200, "body": "0:host:db2.prod\n2:tls:on\n"},
                    {"method": "POST", "path": "/v1/yaml-ack", "status": 200, "body": "ok"},
                ],
            },
            {
                "pair_id": "feb-lean-l4yaml-p2",
                "family": "feb-lean-l4yaml",
                "id_a": "feb-lean-l4yaml-hit-c",
                "id_b": "feb-lean-l4yaml-miss-d",
                "argv_a": ["cfg3", "mode"],
                "argv_b": ["cfg4", "missing_key"],
                "world_a": {"fs": {"config/anchors.txt": "2:mode:safe\n"}, "env": {"API_BASE_URL": "http://api.local", "MAX_RETRIES": "2"}},
                "world_b": {"fs": {"config/anchors.txt": "2:mode:safe\n"}, "env": {"API_BASE_URL": "http://api.local", "MAX_RETRIES": "2"}},
                "http_a": [
                    {"method": "GET", "path": "/v1/yaml-anchors", "query": {"doc": "cfg3"}, "status": 200, "body": "4:mode:fast\n0:log:info\n"},
                    {"method": "POST", "path": "/v1/yaml-ack", "status": 200, "body": "ok"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/yaml-anchors", "query": {"doc": "cfg4"}, "status": 200, "body": "2:log:debug\n"},
                    {"method": "POST", "path": "/v1/yaml-ack", "status": 200, "body": "ok"},
                ],
            },
        ],
    },
    {
        "repo": "cedar-policy/cedar-spec",
        "file_map": {
            "Cedar/Spec/Ext/Util.lean": "cedar-lean/Cedar/Spec/Ext/Util.lean",
            "Cedar/Spec/Ext/IPAddr.lean": "cedar-lean/Cedar/Spec/Ext/IPAddr.lean",
            "Cedar/Spec/Wildcard.lean": "cedar-lean/Cedar/Spec/Wildcard.lean",
        },
        "main_src": MAIN_CEDAR,
        "pairs": [
            {
                "pair_id": "feb-lean-cedar-p1",
                "family": "feb-lean-cedar",
                "id_a": "feb-lean-cedar-v4-a",
                "id_b": "feb-lean-cedar-v4-b",
                "argv_a": ["t1"],
                "argv_b": ["t2"],
                "world_a": {"fs": {"config/policy.txt": "10.20.0.0/16\napp/*/read\n"}, "env": {"API_BASE_URL": "http://api.local", "MAX_RETRIES": "3"}},
                "world_b": {"fs": {"config/policy.txt": "192.168.1.0/24\nsvc/admin/*\n"}, "env": {"API_BASE_URL": "http://api.local", "MAX_RETRIES": "3"}},
                "http_a": [
                    {
                        "method": "GET",
                        "path": "/v1/cedar-reqs",
                        "query": {"tenant": "t1"},
                        "responses": [
                            {"status": 503, "body": "retry"},
                            {"status": 200, "body": "10.20.5.9|app/billing/read\n10.21.0.1|app/billing/read\n10.20.9.1|app/billing/write\n"},
                        ],
                    },
                    {"method": "POST", "path": "/v1/cedar-ack", "status": 200, "body": "ok"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/cedar-reqs", "query": {"tenant": "t2"}, "status": 200, "body": "192.168.1.44|svc/admin/keys\n192.168.1.88|svc/admin/logs\n10.0.0.1|svc/admin/keys\n"},
                    {"method": "POST", "path": "/v1/cedar-ack", "status": 200, "body": "ok"},
                ],
            },
            {
                "pair_id": "feb-lean-cedar-p2",
                "family": "feb-lean-cedar",
                "id_a": "feb-lean-cedar-v6-c",
                "id_b": "feb-lean-cedar-v6-d",
                "argv_a": ["t3"],
                "argv_b": ["t4"],
                "world_a": {"fs": {"config/policy.txt": "2001:db8::/32\ndoc/*.json\n"}, "env": {"API_BASE_URL": "http://api.local", "MAX_RETRIES": "2"}},
                "world_b": {"fs": {"config/policy.txt": "fd00::/8\ndoc/public/*\n"}, "env": {"API_BASE_URL": "http://api.local", "MAX_RETRIES": "2"}},
                "http_a": [
                    {"method": "GET", "path": "/v1/cedar-reqs", "query": {"tenant": "t3"}, "status": 200, "body": "2001:db8::42|doc/a.json\n2001:db9::1|doc/a.json\n"},
                    {"method": "POST", "path": "/v1/cedar-ack", "status": 200, "body": "ok"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/cedar-reqs", "query": {"tenant": "t4"}, "status": 200, "body": "fd12::1|doc/public/index\nfd12::2|doc/private/key\n"},
                    {"method": "POST", "path": "/v1/cedar-ack", "status": 200, "body": "ok"},
                ],
            },
        ],
    },
]


def _demodule_lean(src: str) -> str:
    """Convert Lean 4.22+ experimental `module` visibility modifiers to classic Lean 4
    so `lean -o` produces self-contained `.olean` files with zero `.olean.server` sidecars."""
    lines = src.splitlines(keepends=True)
    if not any(ln.strip() == "module" for ln in lines[:40]):
        return src
    out: list[str] = []
    for ln in lines:
        s = ln.strip()
        if s == "module":
            continue
        ln = re.sub(r"^(\s*)(?:@\[expose\]\s+)?public\s+section\b", r"\1section", ln)
        ln = re.sub(r"^(\s*)(?:public\s+|private\s+|meta\s+)+import\s+(?:all\s+)?", r"\1import ", ln)
        ln = re.sub(r"^(\s*)import\s+all\s+", r"\1import ", ln)
        ln = re.sub(
            r"^(\s*)(?:@\[expose\]\s+)?public\s+"
            r"(def|inductive|structure|abbrev|theorem|lemma|instance|class|opaque|axiom|"
            r"macro|syntax|elab|partial|noncomputable|unsafe|protected|scoped|local|"
            r"mutual|deriving|namespace|variable|open)\b",
            r"\1\2",
            ln,
        )
        ln = re.sub(r"^(\s*)@\[expose\]\s+", r"\1", ln)
        ln = re.sub(r"^(\s*)meta\s+(def|inductive|structure|abbrev|instance|mutual)\b", r"\1\2", ln)
        out.append(ln)
    return "".join(out)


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
                vendored = {f"vendor/{k}": _demodule_lean(v) for k, v in vendored_raw.items()}
                oss_files = list(rspec["file_map"].values())
                base_files = {
                    **vendored,
                    "src/AppHttp.lean": LEAN_APP_HTTP,
                    "src/AppFs.lean": LEAN_APP_FS,
                    "src/Main.lean": rspec["main_src"],
                }
                for p in rspec["pairs"]:
                    ta = _mk_lean_task(
                        tid=p["id_a"],
                        family=p["family"],
                        files=base_files,
                        argv=p["argv_a"],
                        initial_world=p["world_a"],
                        http_fixtures=p.get("http_a"),
                    )
                    tb = _mk_lean_task(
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
                            extra_meta={"split": split, "lean_toolchain": "leanprover/lean4:v4.36.0"},
                        )
                        rows.extend(pair_rows)
                        print(f"[w22/lean/{split}] OK {p['pair_id']} ({repo})", file=sys.stderr, flush=True)
                    except Exception as exc:
                        errors.append({"repo": repo, "pair_id": p["pair_id"], "error": str(exc)[:400]})
                        print(f"[w22/lean/{split}] FAIL {p['pair_id']}: {exc}", file=sys.stderr, flush=True)
        except Exception as exc:
            errors.append({"repo": repo, "pair_id": "*", "error": str(exc)[:400]})
            print(f"[w22/lean/{split}] REPO FAIL {repo}: {exc}", file=sys.stderr, flush=True)

    write_shard(rows, out_path)
    return {"language": "lean", "split": split, "rows": len(rows), "errors": errors, "out": str(out_path)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=("all", "train", "eval"), default="all")
    ap.add_argument("--train-out", type=Path, default=TRAIN_SHARDS_DIR / "lean.jsonl")
    ap.add_argument("--eval-out", type=Path, default=EVAL_SHARDS_DIR / "lean.jsonl")
    args = ap.parse_args()

    if args.split in ("all", "train"):
        res_tr = _build_split(
            TRAIN_REPO_SPECS,
            out_path=args.train_out,
            wave=WAVE22_TRAIN_NAME,
            track=TRACK_TRAIN,
            split="train",
        )
        print(f"[w22/lean/train] DONE rows={res_tr['rows']} errors={len(res_tr['errors'])} -> {res_tr['out']}")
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
        print(f"[w22/lean/eval]  DONE rows={res_ev['rows']} errors={len(res_ev['errors'])} -> {res_ev['out']}")
        for e in res_ev["errors"]:
            print("  ERR:", e)


if __name__ == "__main__":
    main()
