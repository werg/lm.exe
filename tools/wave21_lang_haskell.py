#!/usr/bin/env python3
"""Wave 21 — Real-OSS Haskell (GHC 9.10.1) Targeted Weak-Language Builder (`strace -f` + `_RecordingHttpProxy`).

6 brand-new disjoint GitHub OSS repos x 4 tasks = 24 tasks (12 divergent causal pairs, 4 live handovers):
  1. haskell/base64-bytestring   (RFC 4648 ByteString Base64 codec)     [4 tasks, 2 pairs]
  2. haskell/base16-bytestring   (ByteString Hex / Base16 codec)         [4 tasks, 2 pairs]
  3. glguy/utf8-string           (UTF-8 ByteString / String codec)       [4 tasks, 2 pairs, handover on pair 2]
  4. byorgey/split               (Combinator list splitting library)     [4 tasks, 2 pairs, handover on pair 2]
  5. seereason/Diff              (O(ND) sequence diff algorithm)         [4 tasks, 2 pairs]
  6. haskell/fgl                 (Inductive functional graph library)    [4 tasks, 2 pairs]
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

from wave17a_lang_haskell import HS_FS_STORE, HS_HTTP_CLIENT  # noqa: E402
from wave21_oss_lib import (  # noqa: E402
    DEFAULT_SHARDS_DIR,
    WAVE21_NAME,
    clone_oss_repo,
    export_real_io_pair,
    read_oss_files,
    write_shard,
)

TRACK = "haskell-fp-hard"


def _mk_hs_task(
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
        "language": "haskell",
        "executionKind": "cli",
        "worldMode": "stateful",
        "realIo": True,
        "batchCommutativeReads": True,
        "files": files,
        "entryFile": "src/Main.hs",
        "argv": argv,
        "stdin": "",
        "initialWorld": initial_world,
    }
    if http_fixtures:
        t["httpFixtures"] = http_fixtures
    return t


# ---------------------------------------------------------------------------
# 1. haskell/base64-bytestring
# ---------------------------------------------------------------------------
MAIN_B64 = r"""module Main where

import qualified Data.ByteString as B
import qualified Data.ByteString.Char8 as C8
import qualified Data.ByteString.Base64 as B64
import System.Environment (getArgs, lookupEnv)
import System.Exit (exitWith, ExitCode(..))
import AppHttpClient
import AppFsStore

main :: IO ()
main = do
  args <- getArgs
  let mode = case args of { (m:_) -> m; [] -> "encode" }
      item = case args of { (_:k:_) -> k; _ -> "token" }
  baseUrl <- maybe "http://api.local" id <$> lookupEnv "API_BASE_URL"
  maxRetries <- maybe 2 read <$> lookupEnv "MAX_RETRIES"
  writeAtomic "locks/b64.lock" "1"
  raw <- readText "config/payload.txt"
  let localBytes = C8.pack raw
  resp <- httpGetRetry baseUrl ("/v1/b64-salt?item=" ++ item) "" maxRetries
  if respStatus resp /= 200
    then do
      removeIfExists "locks/b64.lock"
      putStrLn ("HS_B64 err=" ++ show (respStatus resp) ++ " tries=" ++ show (respTries resp))
      exitWith (ExitFailure 1)
    else do
      let remoteBytes = C8.pack (respBody resp)
      case mode of
        "encode" -> do
          let combined = B.append localBytes remoteBytes
              enc = C8.unpack (B64.encode combined)
              indexBody = "local:" ++ show (B.length localBytes) ++ "\nremote:" ++ show (B.length remoteBytes) ++ "\nencoded:" ++ enc ++ "\n"
          writeAtomic "out/b64_index.txt" indexBody
          _ <- httpRequest baseUrl "POST" "/v1/b64-commit" "" ("{\"item\":\"" ++ item ++ "\",\"bytes\":" ++ show (B.length combined) ++ "}")
          removeIfExists "locks/b64.lock"
          putStrLn ("HS_B64 mode=encode item=" ++ item ++ " bytes=" ++ show (B.length combined) ++ " b64len=" ++ show (length enc) ++ " tries=" ++ show (respTries resp))
        _ -> do
          let decRes = B64.decode (C8.pack (filter (\c -> c /= '\n' && c /= '\r') (respBody resp)))
          case decRes of
            Left _ -> do
              removeIfExists "locks/b64.lock"
              putStrLn ("HS_B64 mode=decode item=" ++ item ++ " err=bad_b64")
              exitWith (ExitFailure 2)
            Right dec -> do
              let outStr = C8.unpack dec
              writeAtomic "out/decoded.txt" outStr
              removeIfExists "locks/b64.lock"
              putStrLn ("HS_B64 mode=decode item=" ++ item ++ " bytes=" ++ show (B.length dec) ++ " local=" ++ show (B.length localBytes) ++ " tries=" ++ show (respTries resp))
"""

# ---------------------------------------------------------------------------
# 2. haskell/base16-bytestring
# ---------------------------------------------------------------------------
MAIN_B16 = r"""module Main where

import qualified Data.ByteString as B
import qualified Data.ByteString.Char8 as C8
import qualified Data.ByteString.Base16 as B16
import System.Environment (getArgs, lookupEnv)
import AppHttpClient
import AppFsStore

main :: IO ()
main = do
  args <- getArgs
  let tag = case args of { (t:_) -> t; [] -> "rel1" }
      action = case args of { (_:a:_) -> a; _ -> "hex" }
  baseUrl <- maybe "http://api.local" id <$> lookupEnv "API_BASE_URL"
  writeAtomic "locks/b16.lock" "1"
  localStr <- readText "config/header.txt"
  resp <- httpRequest baseUrl "GET" ("/v1/hex-note?tag=" ++ tag) "" ""
  let localBs = C8.pack localStr
      remoteBs = C8.pack (respBody resp)
  if action == "hex"
    then do
      let hx = C8.unpack (B16.encode remoteBs)
          report = "header:" ++ show (B.length localBs) ++ "\nnote:" ++ show (B.length remoteBs) ++ "\nhex:" ++ hx ++ "\n"
      writeAtomic "out/hex_report.txt" report
      _ <- httpRequest baseUrl "POST" "/v1/hex-ack" "" ("{\"tag\":\"" ++ tag ++ "\",\"hex_len\":" ++ show (length hx) ++ "}")
      removeIfExists "locks/b16.lock"
      putStrLn ("HS_B16 tag=" ++ tag ++ " header=" ++ show (B.length localBs) ++ " note=" ++ show (B.length remoteBs) ++ " hex=" ++ hx)
    else do
      let stripped = C8.pack (filter (\c -> c /= '\n' && c /= '\r' && c /= ' ') (respBody resp))
      case B16.decode stripped of
        Left err -> do
          removeIfExists "locks/b16.lock"
          putStrLn ("HS_B16 tag=" ++ tag ++ " err=" ++ err)
        Right dec -> do
          writeAtomic "out/unhex.txt" (C8.unpack dec ++ "\n")
          removeIfExists "locks/b16.lock"
          putStrLn ("HS_B16 tag=" ++ tag ++ " decoded=" ++ show (B.length dec) ++ " text=" ++ C8.unpack dec)
"""

# ---------------------------------------------------------------------------
# 3. glguy/utf8-string
# ---------------------------------------------------------------------------
MAIN_UTF8 = r"""module Main where

import qualified Data.ByteString as B
import qualified Data.ByteString.UTF8 as U8
import qualified Codec.Binary.UTF8.String as US
import System.Environment (getArgs, lookupEnv)
import AppHttpClient
import AppFsStore

main :: IO ()
main = do
  args <- getArgs
  let doc = case args of { (d:_) -> d; [] -> "alpha" }
  baseUrl <- maybe "http://api.local" id <$> lookupEnv "API_BASE_URL"
  maxRetries <- maybe 2 read <$> lookupEnv "MAX_RETRIES"
  writeAtomic "locks/utf8.lock" "1"
  localTxt <- readText "config/label.txt"
  resp <- httpGetRetry baseUrl ("/v1/i18n?doc=" ++ doc) "" maxRetries
  let localBytes = U8.fromString localTxt
      remoteBytes = U8.fromString (respBody resp)
      combined = B.append localBytes remoteBytes
      chars = U8.length combined
      byteLen = B.length combined
      octets = length (US.encode (respBody resp))
      summary = "doc=" ++ doc ++ "\nlocal_bytes=" ++ show (B.length localBytes) ++ "\nremote_bytes=" ++ show octets ++ "\ntotal_bytes=" ++ show byteLen ++ "\ntotal_chars=" ++ show chars ++ "\n"
  writeAtomic "out/utf8_stats.txt" summary
  _ <- httpRequest baseUrl "POST" "/v1/i18n-log" "" ("{\"doc\":\"" ++ doc ++ "\",\"bytes\":" ++ show byteLen ++ ",\"chars\":" ++ show chars ++ "}")
  removeIfExists "locks/utf8.lock"
  putStrLn ("HS_UTF8 doc=" ++ doc ++ " bytes=" ++ show byteLen ++ " chars=" ++ show chars ++ " tries=" ++ show (respTries resp))
"""

# ---------------------------------------------------------------------------
# 4. byorgey/split
# ---------------------------------------------------------------------------
MAIN_SPLIT = r"""module Main where

import Data.List (intercalate)
import Data.List.Split (splitOn, chunksOf, wordsBy)
import System.Environment (getArgs, lookupEnv)
import AppHttpClient
import AppFsStore

main :: IO ()
main = do
  args <- getArgs
  let batchId = case args of { (b:_) -> b; [] -> "b1" }
      chunkSize = case args of { (_:n:_) -> read n; _ -> 2 }
  baseUrl <- maybe "http://api.local" id <$> lookupEnv "API_BASE_URL"
  writeAtomic "locks/split.lock" "1"
  rawCfg <- readText "config/items.csv"
  resp <- httpRequest baseUrl "GET" ("/v1/extra-items?batch=" ++ batchId) "" ""
  let localItems = filter (not . null) (wordsBy (\c -> c == ',' || c == '\n' || c == ' ') rawCfg)
      remoteItems = filter (not . null) (splitOn "|" (filter (/= '\n') (respBody resp)))
      allItems = localItems ++ remoteItems
      groups = chunksOf chunkSize allItems
      rendered = unlines (map (intercalate "+") groups)
  writeAtomic "out/chunks.txt" rendered
  _ <- httpRequest baseUrl "POST" "/v1/batch-ack" "" ("{\"batch\":\"" ++ batchId ++ "\",\"groups\":" ++ show (length groups) ++ ",\"items\":" ++ show (length allItems) ++ "}")
  removeIfExists "locks/split.lock"
  putStrLn ("HS_SPLIT batch=" ++ batchId ++ " items=" ++ show (length allItems) ++ " groups=" ++ show (length groups) ++ " first=" ++ (if null groups then "" else intercalate "+" (head groups)))
"""

# ---------------------------------------------------------------------------
# 5. seereason/Diff
# ---------------------------------------------------------------------------
MAIN_DIFF = r"""module Main where

import Data.Algorithm.Diff (getDiff, PolyDiff(..))
import System.Environment (getArgs, lookupEnv)
import AppHttpClient
import AppFsStore

formatDiff :: PolyDiff String String -> String
formatDiff (First s)  = "- " ++ s
formatDiff (Second s) = "+ " ++ s
formatDiff (Both s _) = "  " ++ s

main :: IO ()
main = do
  args <- getArgs
  let envName = case args of { (e:_) -> e; [] -> "prod" }
  baseUrl <- maybe "http://api.local" id <$> lookupEnv "API_BASE_URL"
  maxRetries <- maybe 2 read <$> lookupEnv "MAX_RETRIES"
  writeAtomic "locks/diff.lock" "1"
  localCfg <- readText "config/current.cfg"
  resp <- httpGetRetry baseUrl ("/v1/desired-cfg?env=" ++ envName) "" maxRetries
  let diffs = getDiff (lines localCfg) (lines (respBody resp))
      added = length [() | Second _ <- diffs]
      removed = length [() | First _ <- diffs]
      kept = length [() | Both _ _ <- diffs]
      patchTxt = unlines (map formatDiff diffs)
  writeAtomic "out/config.patch" patchTxt
  _ <- httpRequest baseUrl "POST" "/v1/diff-report" "" ("{\"env\":\"" ++ envName ++ "\",\"add\":" ++ show added ++ ",\"del\":" ++ show removed ++ "}")
  removeIfExists "locks/diff.lock"
  putStrLn ("HS_DIFF env=" ++ envName ++ " add=" ++ show added ++ " del=" ++ show removed ++ " kept=" ++ show kept ++ " tries=" ++ show (respTries resp))
"""

# ---------------------------------------------------------------------------
# 6. haskell/fgl
# ---------------------------------------------------------------------------
MAIN_FGL = r"""module Main where

import Data.Graph.Inductive.Graph (mkGraph, noNodes, size)
import Data.Graph.Inductive.PatriciaTree (Gr)
import Data.Graph.Inductive.Query.DFS (reachable, topsort)
import Data.List (intercalate)
import System.Environment (getArgs, lookupEnv)
import AppHttpClient
import AppFsStore

parsePairs :: String -> [(Int, Int)]
parsePairs txt =
  [ (read a, read b)
  | line <- lines txt
  , not (null line)
  , let (a, rest) = break (== '>') line
  , not (null rest)
  , let b = drop 1 rest
  ]

main :: IO ()
main = do
  args <- getArgs
  let rootId = case args of { (r:_) -> read r; [] -> 1 }
      svc = case args of { (_:s:_) -> s; _ -> "core" }
  baseUrl <- maybe "http://api.local" id <$> lookupEnv "API_BASE_URL"
  writeAtomic "locks/fgl.lock" "1"
  baseEdgesTxt <- readText "config/deps.txt"
  resp <- httpRequest baseUrl "GET" ("/v1/extra-deps?svc=" ++ svc) "" ""
  let edgePairs = parsePairs baseEdgesTxt ++ parsePairs (respBody resp)
      nodeIds = foldr (\(u, v) acc -> (if u `elem` acc then acc else u : acc)) [] edgePairs
      allIds = foldr (\(_, v) acc -> (if v `elem` acc then acc else v : acc)) nodeIds edgePairs
      nodes = [(n, "n" ++ show n) | n <- allIds]
      edges = [(u, v, ()) | (u, v) <- edgePairs]
      g :: Gr String ()
      g = mkGraph nodes edges
      reach = reachable rootId g
      order = topsort g
      outTxt = "nodes=" ++ show (noNodes g) ++ "\nedges=" ++ show (size g) ++ "\nreach=" ++ intercalate "," (map show reach) ++ "\ntopsort=" ++ intercalate "," (map show order) ++ "\n"
  writeAtomic "out/graph_plan.txt" outTxt
  _ <- httpRequest baseUrl "POST" "/v1/graph-ack" "" ("{\"svc\":\"" ++ svc ++ "\",\"reach\":" ++ show (length reach) ++ "}")
  removeIfExists "locks/fgl.lock"
  putStrLn ("HS_FGL svc=" ++ svc ++ " nodes=" ++ show (noNodes g) ++ " edges=" ++ show (size g) ++ " reach=" ++ show (length reach))
"""


REPO_SPECS: list[dict[str, Any]] = [
    {
        "repo": "haskell/base64-bytestring",
        "file_map": {
            "Data/ByteString/Base64.hs": "Data/ByteString/Base64.hs",
            "Data/ByteString/Base64/Internal.hs": "Data/ByteString/Base64/Internal.hs",
        },
        "main_src": MAIN_B64,
        "pairs": [
            {
                "pair_id": "w21-hs-b64-p1",
                "family": "w21-hs-base64",
                "id_a": "w21-hs-b64-enc-a",
                "id_b": "w21-hs-b64-enc-b",
                "argv_a": ["encode", "alpha"],
                "argv_b": ["encode", "beta"],
                "world_a": {"fs": {"config/payload.txt": "hdr:1\n"}, "env": {"API_BASE_URL": "http://api.local", "MAX_RETRIES": "3"}},
                "world_b": {"fs": {"config/payload.txt": "hdr:22\n"}, "env": {"API_BASE_URL": "http://api.local", "MAX_RETRIES": "3"}},
                "http_a": [
                    {
                        "method": "GET",
                        "path": "/v1/b64-salt",
                        "query": {"item": "alpha"},
                        "responses": [
                            {"status": 503, "body": "busy"},
                            {"status": 200, "body": "saltA\n"},
                        ],
                    },
                    {"method": "POST", "path": "/v1/b64-commit", "status": 200, "body": "ok"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/b64-salt", "query": {"item": "beta"}, "status": 200, "body": "saltBB\n"},
                    {"method": "POST", "path": "/v1/b64-commit", "status": 200, "body": "ok"},
                ],
            },
            {
                "pair_id": "w21-hs-b64-p2",
                "family": "w21-hs-base64",
                "id_a": "w21-hs-b64-dec-c",
                "id_b": "w21-hs-b64-dec-d",
                "argv_a": ["decode", "tok1"],
                "argv_b": ["decode", "tok2"],
                "world_a": {"fs": {"config/payload.txt": "k=1\n"}, "env": {"API_BASE_URL": "http://api.local", "MAX_RETRIES": "2"}},
                "world_b": {"fs": {"config/payload.txt": "k=22\n"}, "env": {"API_BASE_URL": "http://api.local", "MAX_RETRIES": "2"}},
                "http_a": [
                    {"method": "GET", "path": "/v1/b64-salt", "query": {"item": "tok1"}, "status": 200, "body": "aGVsbG8K"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/b64-salt", "query": {"item": "tok2"}, "status": 200, "body": "d29ybGQhCg=="},
                ],
            },
        ],
    },
    {
        "repo": "haskell/base16-bytestring",
        "file_map": {
            "Data/ByteString/Base16.hs": "Data/ByteString/Base16.hs",
            "Data/ByteString/Base16/Internal.hs": "Data/ByteString/Base16/Internal.hs",
        },
        "main_src": MAIN_B16,
        "pairs": [
            {
                "pair_id": "w21-hs-b16-p1",
                "family": "w21-hs-base16",
                "id_a": "w21-hs-b16-hex-a",
                "id_b": "w21-hs-b16-hex-b",
                "argv_a": ["v1", "hex"],
                "argv_b": ["v2", "hex"],
                "world_a": {"fs": {"config/header.txt": "v=1\n"}, "env": {"API_BASE_URL": "http://api.local"}},
                "world_b": {"fs": {"config/header.txt": "v=20\n"}, "env": {"API_BASE_URL": "http://api.local"}},
                "http_a": [
                    {"method": "GET", "path": "/v1/hex-note", "query": {"tag": "v1"}, "status": 200, "body": "AB\n"},
                    {"method": "POST", "path": "/v1/hex-ack", "status": 200, "body": "ok"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/hex-note", "query": {"tag": "v2"}, "status": 200, "body": "XYZ\n"},
                    {"method": "POST", "path": "/v1/hex-ack", "status": 200, "body": "ok"},
                ],
            },
            {
                "pair_id": "w21-hs-b16-p2",
                "family": "w21-hs-base16",
                "id_a": "w21-hs-b16-unhex-c",
                "id_b": "w21-hs-b16-unhex-d",
                "argv_a": ["d1", "unhex"],
                "argv_b": ["d2", "unhex"],
                "world_a": {"fs": {"config/header.txt": "h1\n"}, "env": {"API_BASE_URL": "http://api.local"}},
                "world_b": {"fs": {"config/header.txt": "h2\n"}, "env": {"API_BASE_URL": "http://api.local"}},
                "http_a": [
                    {"method": "GET", "path": "/v1/hex-note", "query": {"tag": "d1"}, "status": 200, "body": "4f4b21"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/hex-note", "query": {"tag": "d2"}, "status": 200, "body": "484932"},
                ],
            },
        ],
    },
    {
        "repo": "glguy/utf8-string",
        "file_map": {
            "Codec/Binary/UTF8/String.hs": "Codec/Binary/UTF8/String.hs",
            "Codec/Binary/UTF8/Generic.hs": "Codec/Binary/UTF8/Generic.hs",
            "Data/ByteString/UTF8.hs": "Data/ByteString/UTF8.hs",
        },
        "main_src": MAIN_UTF8,
        "pairs": [
            {
                "pair_id": "w21-hs-utf8-p1",
                "family": "w21-hs-utf8",
                "id_a": "w21-hs-utf8-ascii-a",
                "id_b": "w21-hs-utf8-multi-b",
                "argv_a": ["en"],
                "argv_b": ["fr"],
                "world_a": {"fs": {"config/label.txt": "ok:\n"}, "env": {"API_BASE_URL": "http://api.local", "MAX_RETRIES": "3"}},
                "world_b": {"fs": {"config/label.txt": "caf\u00e9\n"}, "env": {"API_BASE_URL": "http://api.local", "MAX_RETRIES": "3"}},
                "http_a": [
                    {"method": "GET", "path": "/v1/i18n", "query": {"doc": "en"}, "status": 200, "body": "hello\n"},
                    {"method": "POST", "path": "/v1/i18n-log", "status": 200, "body": "ok"},
                ],
                "http_b": [
                    {
                        "method": "GET",
                        "path": "/v1/i18n",
                        "query": {"doc": "fr"},
                        "responses": [
                            {"status": 503, "body": "retry"},
                            {"status": 200, "body": "\u00e9t\u00e9\n"},
                        ],
                    },
                    {"method": "POST", "path": "/v1/i18n-log", "status": 200, "body": "ok"},
                ],
            },
            {
                "pair_id": "w21-hs-utf8-p2",
                "family": "w21-hs-utf8",
                "id_a": "w21-hs-utf8-de-c",
                "id_b": "w21-hs-utf8-jp-d",
                "argv_a": ["de"],
                "argv_b": ["jp"],
                "handover_a": True,
                "handover_b": True,
                "world_a": {"fs": {"config/label.txt": "tag=\n"}, "env": {"API_BASE_URL": "http://api.local", "MAX_RETRIES": "2"}},
                "world_b": {"fs": {"config/label.txt": "tag=\n"}, "env": {"API_BASE_URL": "http://api.local", "MAX_RETRIES": "2"}},
                "http_a": [
                    {"method": "GET", "path": "/v1/i18n", "query": {"doc": "de"}, "status": 200, "body": "\u00fcber\n"},
                    {"method": "POST", "path": "/v1/i18n-log", "status": 200, "body": "ok"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/i18n", "query": {"doc": "jp"}, "status": 200, "body": "\u65e5\u672c\n"},
                    {"method": "POST", "path": "/v1/i18n-log", "status": 200, "body": "ok"},
                ],
            },
        ],
    },
    {
        "repo": "byorgey/split",
        "file_map": {
            "Data/List/Split.hs": "src/Data/List/Split.hs",
            "Data/List/Split/Internals.hs": "src/Data/List/Split/Internals.hs",
        },
        "main_src": MAIN_SPLIT,
        "pairs": [
            {
                "pair_id": "w21-hs-split-p1",
                "family": "w21-hs-split",
                "id_a": "w21-hs-split-c2-a",
                "id_b": "w21-hs-split-c3-b",
                "argv_a": ["b1", "2"],
                "argv_b": ["b2", "3"],
                "world_a": {"fs": {"config/items.csv": "a,b,c\n"}, "env": {"API_BASE_URL": "http://api.local"}},
                "world_b": {"fs": {"config/items.csv": "a,b,c,d\n"}, "env": {"API_BASE_URL": "http://api.local"}},
                "http_a": [
                    {"method": "GET", "path": "/v1/extra-items", "query": {"batch": "b1"}, "status": 200, "body": "d|e\n"},
                    {"method": "POST", "path": "/v1/batch-ack", "status": 200, "body": "ok"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/extra-items", "query": {"batch": "b2"}, "status": 200, "body": "e|f|g\n"},
                    {"method": "POST", "path": "/v1/batch-ack", "status": 200, "body": "ok"},
                ],
            },
            {
                "pair_id": "w21-hs-split-p2",
                "family": "w21-hs-split",
                "id_a": "w21-hs-split-ho-c",
                "id_b": "w21-hs-split-ho-d",
                "argv_a": ["b3", "2"],
                "argv_b": ["b4", "4"],
                "handover_a": True,
                "handover_b": True,
                "world_a": {"fs": {"config/items.csv": "x,y\n"}, "env": {"API_BASE_URL": "http://api.local"}},
                "world_b": {"fs": {"config/items.csv": "x,y,z\n"}, "env": {"API_BASE_URL": "http://api.local"}},
                "http_a": [
                    {"method": "GET", "path": "/v1/extra-items", "query": {"batch": "b3"}, "status": 200, "body": "p|q|r\n"},
                    {"method": "POST", "path": "/v1/batch-ack", "status": 200, "body": "ok"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/extra-items", "query": {"batch": "b4"}, "status": 200, "body": "p|q\n"},
                    {"method": "POST", "path": "/v1/batch-ack", "status": 200, "body": "ok"},
                ],
            },
        ],
    },
    {
        "repo": "seereason/Diff",
        "file_map": {
            "Data/Algorithm/Diff.hs": "src/Data/Algorithm/Diff.hs",
            "Data/Algorithm/Diff/Type.hs": "src/Data/Algorithm/Diff/Type.hs",
            "Data/Algorithm/Diff/Refinement.hs": "src/Data/Algorithm/Diff/Refinement.hs",
        },
        "main_src": MAIN_DIFF,
        "pairs": [
            {
                "pair_id": "w21-hs-diff-p1",
                "family": "w21-hs-diff",
                "id_a": "w21-hs-diff-prod-a",
                "id_b": "w21-hs-diff-stage-b",
                "argv_a": ["prod"],
                "argv_b": ["stage"],
                "world_a": {"fs": {"config/current.cfg": "port=80\ntls=off\nmode=fast\n"}, "env": {"API_BASE_URL": "http://api.local", "MAX_RETRIES": "3"}},
                "world_b": {"fs": {"config/current.cfg": "port=80\ntls=off\nmode=fast\n"}, "env": {"API_BASE_URL": "http://api.local", "MAX_RETRIES": "3"}},
                "http_a": [
                    {
                        "method": "GET",
                        "path": "/v1/desired-cfg",
                        "query": {"env": "prod"},
                        "responses": [
                            {"status": 503, "body": "retry"},
                            {"status": 200, "body": "port=443\ntls=on\nmode=fast\n"},
                        ],
                    },
                    {"method": "POST", "path": "/v1/diff-report", "status": 200, "body": "ok"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/desired-cfg", "query": {"env": "stage"}, "status": 200, "body": "port=80\ntls=off\nmode=debug\nworkers=2\n"},
                    {"method": "POST", "path": "/v1/diff-report", "status": 200, "body": "ok"},
                ],
            },
            {
                "pair_id": "w21-hs-diff-p2",
                "family": "w21-hs-diff",
                "id_a": "w21-hs-diff-same-c",
                "id_b": "w21-hs-diff-drop-d",
                "argv_a": ["canary"],
                "argv_b": ["dev"],
                "world_a": {"fs": {"config/current.cfg": "a=1\nb=2\n"}, "env": {"API_BASE_URL": "http://api.local", "MAX_RETRIES": "2"}},
                "world_b": {"fs": {"config/current.cfg": "a=1\nb=2\nc=3\n"}, "env": {"API_BASE_URL": "http://api.local", "MAX_RETRIES": "2"}},
                "http_a": [
                    {"method": "GET", "path": "/v1/desired-cfg", "query": {"env": "canary"}, "status": 200, "body": "a=1\nb=2\n"},
                    {"method": "POST", "path": "/v1/diff-report", "status": 200, "body": "ok"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/desired-cfg", "query": {"env": "dev"}, "status": 200, "body": "a=1\n"},
                    {"method": "POST", "path": "/v1/diff-report", "status": 200, "body": "ok"},
                ],
            },
        ],
    },
    {
        "repo": "haskell/fgl",
        "file_map": {
            "Data/Graph/Inductive/Graph.hs": "Data/Graph/Inductive/Graph.hs",
            "Data/Graph/Inductive/PatriciaTree.hs": "Data/Graph/Inductive/PatriciaTree.hs",
            "Data/Graph/Inductive/Basic.hs": "Data/Graph/Inductive/Basic.hs",
            "Data/Graph/Inductive/Internal/Thread.hs": "Data/Graph/Inductive/Internal/Thread.hs",
            "Data/Graph/Inductive/Query/DFS.hs": "Data/Graph/Inductive/Query/DFS.hs",
        },
        "main_src": MAIN_FGL,
        "pairs": [
            {
                "pair_id": "w21-hs-fgl-p1",
                "family": "w21-hs-fgl",
                "id_a": "w21-hs-fgl-core-a",
                "id_b": "w21-hs-fgl-edge-b",
                "argv_a": ["1", "core"],
                "argv_b": ["2", "edge"],
                "world_a": {"fs": {"config/deps.txt": "1>2\n2>3\n"}, "env": {"API_BASE_URL": "http://api.local"}},
                "world_b": {"fs": {"config/deps.txt": "1>2\n2>3\n"}, "env": {"API_BASE_URL": "http://api.local"}},
                "http_a": [
                    {"method": "GET", "path": "/v1/extra-deps", "query": {"svc": "core"}, "status": 200, "body": "3>4\n"},
                    {"method": "POST", "path": "/v1/graph-ack", "status": 200, "body": "ok"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/extra-deps", "query": {"svc": "edge"}, "status": 200, "body": "3>5\n5>6\n"},
                    {"method": "POST", "path": "/v1/graph-ack", "status": 200, "body": "ok"},
                ],
            },
            {
                "pair_id": "w21-hs-fgl-p2",
                "family": "w21-hs-fgl",
                "id_a": "w21-hs-fgl-br-c",
                "id_b": "w21-hs-fgl-iso-d",
                "argv_a": ["1", "br"],
                "argv_b": ["3", "iso"],
                "world_a": {"fs": {"config/deps.txt": "1>2\n1>3\n"}, "env": {"API_BASE_URL": "http://api.local"}},
                "world_b": {"fs": {"config/deps.txt": "1>2\n3>4\n"}, "env": {"API_BASE_URL": "http://api.local"}},
                "http_a": [
                    {"method": "GET", "path": "/v1/extra-deps", "query": {"svc": "br"}, "status": 200, "body": "2>4\n3>4\n"},
                    {"method": "POST", "path": "/v1/graph-ack", "status": 200, "body": "ok"},
                ],
                "http_b": [
                    {"method": "GET", "path": "/v1/extra-deps", "query": {"svc": "iso"}, "status": 200, "body": "4>5\n"},
                    {"method": "POST", "path": "/v1/graph-ack", "status": 200, "body": "ok"},
                ],
            },
        ],
    },
]


def build_haskell_shard(out_path: Path) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    for rspec in REPO_SPECS:
        repo = rspec["repo"]
        try:
            with clone_oss_repo(repo) as (rdir, oss_meta):
                vendored_raw = read_oss_files(rdir, rspec["file_map"])
                vendored = {f"vendor/{k}": v for k, v in vendored_raw.items()}
                oss_files = list(rspec["file_map"].values())
                base_files = {
                    **vendored,
                    "src/AppHttpClient.hs": HS_HTTP_CLIENT,
                    "src/AppFsStore.hs": HS_FS_STORE,
                    "src/Main.hs": rspec["main_src"],
                }
                for p in rspec["pairs"]:
                    ta = _mk_hs_task(
                        tid=p["id_a"],
                        family=p["family"],
                        files=base_files,
                        argv=p["argv_a"],
                        initial_world=p["world_a"],
                        http_fixtures=p.get("http_a"),
                    )
                    tb = _mk_hs_task(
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
                            track=TRACK,
                            wave=WAVE21_NAME,
                            handover_a=bool(p.get("handover_a", False)),
                            handover_b=bool(p.get("handover_b", False)),
                        )
                        rows.extend(pair_rows)
                        print(f"[w21/haskell] OK {p['pair_id']} ({repo})", file=sys.stderr, flush=True)
                    except Exception as exc:
                        errors.append({"repo": repo, "pair_id": p["pair_id"], "error": str(exc)[:400]})
                        print(f"[w21/haskell] FAIL {p['pair_id']}: {exc}", file=sys.stderr, flush=True)
        except Exception as exc:
            errors.append({"repo": repo, "pair_id": "*", "error": str(exc)[:400]})
            print(f"[w21/haskell] REPO FAIL {repo}: {exc}", file=sys.stderr, flush=True)

    write_shard(rows, out_path)
    return {"language": "haskell", "rows": len(rows), "errors": errors, "out": str(out_path)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=DEFAULT_SHARDS_DIR / "haskell.jsonl")
    args = ap.parse_args()
    res = build_haskell_shard(args.out)
    print(f"[w21/haskell] DONE rows={res['rows']} errors={len(res['errors'])} -> {res['out']}")
    if res["errors"]:
        for e in res["errors"]:
            print("  ERR:", e)


if __name__ == "__main__":
    main()
