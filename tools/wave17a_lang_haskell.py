"""Wave 17A & RealPolyglotBench v2 Part 1 — Real-OSS Haskell (GHC 9.10.1) Messy Real-I/O Builder.

Wave 17A Training (6 real GitHub OSS repos x 4 tasks = 24 tasks, 12 causal pairs, 6 families):
  1. haskell/network-uri        (RFC 3986 URI parser/resolver)           [4 tasks, 2 pairs, handover on pair 2]
  2. haskell/pretty             (HughesPJ Wadler pretty-printer)         [4 tasks, 2 pairs, handover on pair 2]
  3. ndmitchell/safe            (Total safe list/fold combinators)       [4 tasks, 2 pairs]
  4. vincenthz/hs-pem           (PEM block parser & writer)              [4 tasks, 2 pairs]
  5. sjakobi/bsb-http-chunked   (HTTP/1.1 chunked framing builder)       [4 tasks, 2 pairs]
  6. haskell/xhtml              (Pure FP XHTML combinator library)       [4 tasks, 2 pairs]

RealPolyglotBench v2 Part 1 Held-Out (`haskell-fp-hard`, 3 DISJOINT real GitHub OSS repos -> 10 tasks, 5 pairs):
  1. hvr/HsYAML                 (Full YAML 1.2 monadic parser)           [4 tasks, 2 pairs, handover on pair 2]
  2. haskell/tar                (POSIX TAR archive codec)                [4 tasks, 2 pairs]
  3. ndmitchell/extra           (FP Either/List/Monad combinators)       [2 tasks, 1 pair]
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

from wave17a_oss_lib import (
    build_and_export_oss_task,
    clone_oss_repo,
    verify_pair_divergence,
)

HS_HTTP_CLIENT = r"""module AppHttpClient
  ( HttpResp(..)
  , httpRequest
  , httpGetRetry
  ) where

import Data.Char (isDigit, isSpace)
import Data.List (dropWhileEnd)
import System.Process (readProcessWithExitCode)

data HttpResp = HttpResp
  { respStatus :: !Int
  , respBody   :: !String
  , respTries  :: !Int
  } deriving (Show, Eq)

trim :: String -> String
trim = dropWhile isSpace . dropWhileEnd isSpace

splitStatusBody :: String -> (Int, String)
splitStatusBody raw =
  let rev = reverse raw
      (codeRev, restRev) = break (== '\n') rev
      codeStr = trim (reverse codeRev)
      body = case restRev of
        ('\n':xs) -> reverse xs
        _         -> ""
      code = if not (null codeStr) && all isDigit codeStr then read codeStr else 0
  in (code, body)

httpRequest :: String -> String -> String -> String -> String -> IO HttpResp
httpRequest baseUrl method path authHeader payload = do
  let url = baseUrl ++ path
      authArgs = if null authHeader then [] else ["-H", "Authorization: " ++ authHeader]
      bodyArgs = if null payload then [] else ["-H", "Content-Type: application/json", "--data-raw", payload]
      args = ["-sS", "-X", method] ++ authArgs ++ bodyArgs ++ ["-w", "\n%{http_code}", url]
  (_, out, _) <- readProcessWithExitCode "curl" args ""
  let (st, bd) = splitStatusBody out
  pure (HttpResp st bd 1)

httpGetRetry :: String -> String -> String -> Int -> IO HttpResp
httpGetRetry baseUrl path authHeader maxAttempts = go 1 (max 1 maxAttempts)
  where
    go n cap = do
      r <- httpRequest baseUrl "GET" path authHeader ""
      if (respStatus r == 503 || respStatus r == 429) && n < cap
        then go (n + 1) cap
        else pure (r { respTries = n })
"""

HS_FS_STORE = r"""module AppFsStore
  ( readText
  , writeAtomic
  , appendLine
  , removeIfExists
  ) where

import System.Directory (createDirectoryIfMissing, doesFileExist, removeFile, renameFile)
import System.FilePath (takeDirectory)

readText :: FilePath -> IO String
readText path = do
  s <- readFile path
  seq (length s) (pure s)

writeAtomic :: FilePath -> String -> IO ()
writeAtomic path content = do
  let dir = takeDirectory path
  if not (null dir) && dir /= "."
    then createDirectoryIfMissing True dir
    else pure ()
  let tmp = path ++ ".tmp"
  writeFile tmp content
  renameFile tmp path

appendLine :: FilePath -> String -> IO ()
appendLine path line = do
  let dir = takeDirectory path
  if not (null dir) && dir /= "."
    then createDirectoryIfMissing True dir
    else pure ()
  appendFile path (line ++ "\n")

removeIfExists :: FilePath -> IO ()
removeIfExists path = do
  ex <- doesFileExist path
  if ex then removeFile path else pure ()
"""

HS_POLICY = r"""module AppPolicy
  ( RuntimePolicy(..)
  , loadPolicy
  , trim
  ) where

import Data.Char (isSpace)
import Data.List (dropWhileEnd)
import System.Environment (lookupEnv)
import Text.Read (readMaybe)

data RuntimePolicy = RuntimePolicy
  { polApiBase    :: !String
  , polAppEnv     :: !String
  , polApiToken   :: !String
  , polMaxRetries :: !Int
  , polStrictMode :: !Bool
  } deriving (Show, Eq)

trim :: String -> String
trim = dropWhile isSpace . dropWhileEnd isSpace

envOr :: String -> String -> IO String
envOr k def = do
  mv <- lookupEnv k
  pure $ case mv of
    Just v | not (null v) -> v
    _                     -> def

loadPolicy :: IO RuntimePolicy
loadPolicy = do
  base <- envOr "API_BASE_URL" "http://127.0.0.1:80"
  env <- envOr "APP_ENV" "dev"
  tok <- envOr "API_TOKEN" ""
  retRaw <- envOr "MAX_RETRIES" "2"
  strictRaw <- envOr "STRICT_MODE" "0"
  let ret = max 1 (maybe 2 id (readMaybe retRaw))
      strict = strictRaw `elem` ["1", "true", "TRUE"]
  pure (RuntimePolicy base env tok ret strict)
"""

HS_REPORT = r"""module AppReport
  ( kvLine
  , renderLines
  ) where

kvLine :: String -> String -> String
kvLine k v = k ++ "=" ++ v

renderLines :: [String] -> String
renderLines = unlines
"""


def _collect_hs_files(
    repo_dir: Path,
    src_root: str,
    *,
    include_rels: list[str] | None = None,
) -> dict[str, str]:
    root = repo_dir / src_root if src_root else repo_dir
    out: dict[str, str] = {}
    if include_rels is not None:
        for rel in include_rels:
            p = root / rel
            if not p.is_file():
                raise FileNotFoundError(f"Missing Haskell OSS file: {p}")
            out[f"vendor/{rel}"] = p.read_text(encoding="utf-8", errors="replace")
        return out
    for p in sorted(root.rglob("*.hs")):
        if not p.is_file() or p.name == "Setup.hs" or "Test" in p.name:
            continue
        rel = p.relative_to(root).as_posix()
        out[f"vendor/{rel}"] = p.read_text(encoding="utf-8", errors="replace")
    return out


def _run_hs_repo_specs(
    repo: str,
    src_root: str,
    family: str,
    main_hs: str,
    pairs: list[dict[str, Any]],
    *,
    split: str,
    split_prefix: str,
    ref: str | None = None,
    include_rels: list[str] | None = None,
    track: str | None = None,
    benchmark: str | None = None,
    features: list[str] | None = None,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with clone_oss_repo(repo, ref=ref) as (repo_dir, oss_meta):
        oss_texts = _collect_hs_files(repo_dir, src_root, include_rels=include_rels)
        files = {
            **oss_texts,
            "src/AppHttpClient.hs": HS_HTTP_CLIENT,
            "src/AppFsStore.hs": HS_FS_STORE,
            "src/AppPolicy.hs": HS_POLICY,
            "src/AppReport.hs": HS_REPORT,
            "src/Main.hs": main_hs,
        }
        oss_file_list = sorted(oss_texts.keys())
        for pair in pairs:
            pair_rows: list[dict[str, Any]] = []
            for role, item in (("base", pair["a"]), ("counterfactual", pair["b"])):
                task: dict[str, Any] = {
                    "id": item["id"],
                    "family": family,
                    "language": "haskell",
                    "executionKind": "cli",
                    "worldMode": "stateful",
                    "realIo": True,
                    "batchCommutativeReads": True,
                    "files": files,
                    "entryFile": "src/Main.hs",
                    "entry": "main",
                    "argv": item.get("argv", []),
                    "stdin": item.get("stdin", ""),
                    "initialWorld": item["initialWorld"],
                    "httpFixtures": item.get("httpFixtures", []),
                    "timeoutMs": 30000,
                }
                row = build_and_export_oss_task(
                    task,
                    oss_meta=oss_meta,
                    oss_files=oss_file_list,
                    split=split,
                    split_component=f"{split_prefix}:haskell:{family}",
                    pair_id=pair["pair_id"],
                    pair_role=role,
                    features=[*(features or []), *(pair.get("features") or [])],
                    tier=5,
                    track=track,
                    benchmark=benchmark,
                    enable_handover=bool(pair.get("enable_handover", False)),
                    handover_summary=pair.get("handover_summary", ""),
                )
                pair_rows.append(row)
            verify_pair_divergence(pair_rows[0], pair_rows[1])
            rows.extend(pair_rows)
    return rows


# ---------------------------------------------------------------------------
# Wave 17A Haskell Training Builder (6 real OSS repos -> 24 tasks, 12 pairs)
# ---------------------------------------------------------------------------

def build_wave17a_haskell_tasks() -> list[dict[str, Any]]:
    all_rows: list[dict[str, Any]] = []
    errors: list[str] = []

    # 1. haskell/network-uri — RFC 3986 relative URI resolution & canonicalization pipeline
    uri_main = r"""module Main where

import AppFsStore
import AppHttpClient
import AppPolicy
import AppReport
import Network.URI (parseURI, parseURIReference, relativeTo, uriScheme, uriToString)
import System.Environment (getArgs)
import System.Exit (exitWith, ExitCode(..))

resolveOne :: String -> String -> Either String String
resolveOne baseStr relStr =
  case (parseURI baseStr, parseURIReference relStr) of
    (Just b, Just r) ->
      let resolved = relativeTo r b
      in if uriScheme resolved `elem` ["http:", "https:"]
           then Right (uriToString id resolved "")
           else Left ("blocked-scheme:" ++ uriScheme resolved)
    _ -> Left ("invalid-uri:" ++ relStr)

main :: IO ()
main = do
  pol <- loadPolicy
  args <- getArgs
  let tenant = case args of { (x:_) -> x; [] -> "core" }
  baseStr <- trim <$> readText "config/base_uri.txt"
  let auth = if null (polApiToken pol) then "" else "Bearer " ++ polApiToken pol
      path = "/v1/links?tenant=" ++ tenant ++ "&env=" ++ polAppEnv pol
  r1 <- httpGetRetry (polApiBase pol) path auth (polMaxRetries pol)
  (resp, authFinal, tries) <-
    if respStatus r1 == 401
      then do
        ref <- httpRequest (polApiBase pol) "POST" "/v1/auth/refresh" "" "{\"scope\":\"links\"}"
        let newAuth = "Bearer " ++ trim (respBody ref)
        r2 <- httpGetRetry (polApiBase pol) path newAuth (polMaxRetries pol)
        pure (r2, newAuth, respTries r1 + respTries r2)
      else pure (r1, auth, respTries r1)
  if respStatus resp /= 200
    then exitWith (ExitFailure 4)
    else do
      let rawLinks = filter (not . null) (map trim (lines (respBody resp)))
          results = map (resolveOne baseStr) rawLinks
          oks = [u | Right u <- results]
          errs = [e | Left e <- results]
      writeAtomic "out/resolved_uris.txt" (renderLines oks)
      if not (null errs)
        then appendLine "wal/uri_errors.log" (unwords errs)
        else removeIfExists "locks/uri.lock"
      ack <- httpRequest (polApiBase pol) "POST" "/v1/links/ack" authFinal
               ("{\"ok\":" ++ show (length oks) ++ ",\"err\":" ++ show (length errs) ++ "}")
      putStrLn ("NETWORK_URI tenant=" ++ tenant ++ " ok=" ++ show (length oks)
                ++ " err=" ++ show (length errs) ++ " tries=" ++ show tries ++ " ack=" ++ show (respStatus ack))
      if polStrictMode pol && not (null errs)
        then exitWith (ExitFailure 6)
        else pure ()
"""
    try:
        all_rows.extend(_run_hs_repo_specs(
            "haskell/network-uri",
            "",
            "w17a-hs-network-uri-resolver",
            uri_main,
            [
                {
                    "pair_id": "w17a-hs-uri-pair-retry-auth",
                    "features": ["network-uri", "http-retry", "auth-refresh", "lock-unlink"],
                    "a": {
                        "id": "w17a-hs-uri-retry-a",
                        "argv": ["docs"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local", "APP_ENV": "prod", "API_TOKEN": "t-ok", "MAX_RETRIES": "3"},
                            "fs": {"config/base_uri.txt": "https://docs.acme.io/v2/guide/intro.html\n", "locks/uri.lock": "1"},
                        },
                        "httpFixtures": [
                            {
                                "method": "GET", "path": "/v1/links", "query": {"tenant": "docs", "env": "prod"},
                                "headers": {"Authorization": "Bearer t-ok"},
                                "responses": [
                                    {"status": 503, "body": "busy"},
                                    {"status": 200, "responseHeaders": {"Content-Type": "text/plain"}, "body": "../api/ref.html\n/changelog\n"},
                                ],
                            },
                            {"method": "POST", "path": "/v1/links/ack", "status": 200, "body": "ok"},
                        ],
                    },
                    "b": {
                        "id": "w17a-hs-uri-auth-b",
                        "argv": ["docs"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local", "APP_ENV": "prod", "API_TOKEN": "t-old", "MAX_RETRIES": "2"},
                            "fs": {"config/base_uri.txt": "https://docs.acme.io/v2/guide/intro.html\n", "locks/uri.lock": "1"},
                        },
                        "httpFixtures": [
                            {"method": "GET", "path": "/v1/links", "query": {"tenant": "docs", "env": "prod"}, "headers": {"Authorization": "Bearer t-old"}, "status": 401, "body": "expired"},
                            {"method": "POST", "path": "/v1/auth/refresh", "status": 200, "responseHeaders": {"Content-Type": "text/plain"}, "body": "t-fresh"},
                            {"method": "GET", "path": "/v1/links", "query": {"tenant": "docs", "env": "prod"}, "headers": {"Authorization": "Bearer t-fresh"}, "status": 200, "responseHeaders": {"Content-Type": "text/plain"}, "body": "../api/ref.html\njavascript:alert(1)\n"},
                            {"method": "POST", "path": "/v1/links/ack", "status": 200, "body": "ok"},
                        ],
                    },
                },
                {
                    "pair_id": "w17a-hs-uri-pair-strict",
                    "enable_handover": True,
                    "handover_summary": "Resolved RFC 3986 relative URIs via haskell/network-uri; enforce scheme gate under STRICT_MODE and POST ack.",
                    "features": ["network-uri", "strict-gate"],
                    "a": {
                        "id": "w17a-hs-uri-strict-pass-c",
                        "argv": ["web"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local", "APP_ENV": "stage", "STRICT_MODE": "1"},
                            "fs": {"config/base_uri.txt": "https://app.local/a/b/c\n"},
                        },
                        "httpFixtures": [
                            {"method": "GET", "path": "/v1/links", "query": {"tenant": "web", "env": "stage"}, "status": 200, "responseHeaders": {"Content-Type": "text/plain"}, "body": "../d?x=1\n./e#top\n"},
                            {"method": "POST", "path": "/v1/links/ack", "status": 202, "body": "ok"},
                        ],
                    },
                    "b": {
                        "id": "w17a-hs-uri-strict-fail-d",
                        "argv": ["web"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local", "APP_ENV": "stage", "STRICT_MODE": "1"},
                            "fs": {"config/base_uri.txt": "https://app.local/a/b/c\n"},
                        },
                        "httpFixtures": [
                            {"method": "GET", "path": "/v1/links", "query": {"tenant": "web", "env": "stage"}, "status": 200, "responseHeaders": {"Content-Type": "text/plain"}, "body": "../d?x=1\nftp://legacy/file\n"},
                            {"method": "POST", "path": "/v1/links/ack", "status": 202, "body": "ok"},
                        ],
                    },
                },
            ],
            split="train",
            split_prefix="wave17a",
            include_rels=["Network/URI.hs"],
            features=["haskell-network-uri"],
        ))
    except Exception as exc:
        errors.append(f"hs/network-uri: {exc}")

    # 2. haskell/pretty — HughesPJ pretty-printer formatting structured HTTP config into sandbox FS
    pretty_main = r"""module Main where

import AppFsStore
import AppHttpClient
import AppPolicy
import qualified Text.PrettyPrint.HughesPJ as PP
import System.Environment (getArgs)
import System.Exit (exitWith, ExitCode(..))

parsePairs :: String -> [(String, String)]
parsePairs s =
  [ (trim k, trim (drop 1 v))
  | ln <- lines s
  , let (k, v) = break (== '=') ln
  , not (null v)
  ]

buildDoc :: String -> [(String, String)] -> PP.Doc
buildDoc title kvs =
  PP.text ("[" ++ title ++ "]")
  PP.$$ PP.nest 2 (PP.vcat [PP.text k PP.<+> PP.equals PP.<+> PP.text v | (k, v) <- kvs])

main :: IO ()
main = do
  pol <- loadPolicy
  args <- getArgs
  let svc = case args of { (x:_) -> x; [] -> "core" }
  widthRaw <- trim <$> readText "config/width.txt"
  let width = read widthRaw :: Int
  resp <- httpGetRetry (polApiBase pol) ("/v1/pretty-cfg?svc=" ++ svc) "" (polMaxRetries pol)
  if respStatus resp /= 200
    then exitWith (ExitFailure 4)
    else do
      let kvs = parsePairs (respBody resp)
          doc = buildDoc svc kvs
          style = PP.Style PP.PageMode width 1.5
          rendered = PP.renderStyle style doc ++ "\n"
      writeAtomic "out/formatted.cfg" rendered
      removeIfExists "locks/pretty.lock"
      putStrLn ("PRETTY_DOC svc=" ++ svc ++ " width=" ++ show width ++ " keys=" ++ show (length kvs) ++ " bytes=" ++ show (length rendered))
"""
    try:
        all_rows.extend(_run_hs_repo_specs(
            "haskell/pretty",
            "src",
            "w17a-hs-pretty-formatter",
            pretty_main,
            [
                {
                    "pair_id": "w17a-hs-pretty-pair-width",
                    "features": ["hughespj-pretty", "http-retry"],
                    "a": {
                        "id": "w17a-hs-pretty-wide-a",
                        "argv": ["router"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local", "MAX_RETRIES": "3"},
                            "fs": {"config/width.txt": "80\n", "locks/pretty.lock": "1"},
                        },
                        "httpFixtures": [
                            {
                                "method": "GET", "path": "/v1/pretty-cfg", "query": {"svc": "router"},
                                "responses": [{"status": 503, "body": "wait"}, {"status": 200, "responseHeaders": {"Content-Type": "text/plain"}, "body": "host=api.internal\nport=8443\ntls=true\n"}],
                            }
                        ],
                    },
                    "b": {
                        "id": "w17a-hs-pretty-extra-b",
                        "argv": ["router"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local", "MAX_RETRIES": "3"},
                            "fs": {"config/width.txt": "40\n", "locks/pretty.lock": "1"},
                        },
                        "httpFixtures": [
                            {"method": "GET", "path": "/v1/pretty-cfg", "query": {"svc": "router"}, "status": 200, "responseHeaders": {"Content-Type": "text/plain"}, "body": "host=api.internal\nport=8443\ntls=false\nmode=canary\n"},
                        ],
                    },
                },
                {
                    "pair_id": "w17a-hs-pretty-pair-handover",
                    "enable_handover": True,
                    "handover_summary": "Loaded haskell/pretty HughesPJ combinators and fetched remote key-value config; emit out/formatted.cfg.",
                    "features": ["hughespj-pretty"],
                    "a": {
                        "id": "w17a-hs-pretty-svc1-c",
                        "argv": ["auth"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local"},
                            "fs": {"config/width.txt": "60\n"},
                        },
                        "httpFixtures": [
                            {"method": "GET", "path": "/v1/pretty-cfg", "query": {"svc": "auth"}, "status": 200, "responseHeaders": {"Content-Type": "text/plain"}, "body": "issuer=acme\nttl=3600\n"},
                        ],
                    },
                    "b": {
                        "id": "w17a-hs-pretty-svc2-d",
                        "argv": ["billing"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local"},
                            "fs": {"config/width.txt": "60\n"},
                        },
                        "httpFixtures": [
                            {"method": "GET", "path": "/v1/pretty-cfg", "query": {"svc": "billing"}, "status": 200, "responseHeaders": {"Content-Type": "text/plain"}, "body": "currency=EUR\ntax=19\nretry=3\n"},
                        ],
                    },
                },
            ],
            split="train",
            split_prefix="wave17a",
            include_rels=["Text/PrettyPrint/HughesPJ.hs", "Text/PrettyPrint.hs"],
            features=["haskell-pretty"],
        ))
    except Exception as exc:
        errors.append(f"hs/pretty: {exc}")

    # 3. ndmitchell/safe — Total safe list/fold/read analytics on messy sandbox + HTTP samples
    safe_main = r"""module Main where

import AppFsStore
import AppHttpClient
import AppPolicy
import AppReport
import Data.List (foldl')
import Data.Maybe (mapMaybe)
import Safe (headDef, lastDef, maximumDef, minimumDef, readMay)
import System.Environment (getArgs)
import System.Exit (exitWith, ExitCode(..))

main :: IO ()
main = do
  pol <- loadPolicy
  args <- getArgs
  let metric = case args of { (x:_) -> x; [] -> "latency" }
  localRaw <- readText "data/samples.txt"
  resp <- httpGetRetry (polApiBase pol) ("/v1/samples?metric=" ++ metric) "" (polMaxRetries pol)
  if respStatus resp /= 200
    then exitWith (ExitFailure 4)
    else do
      let tokens = words (localRaw ++ " " ++ respBody resp)
          nums = mapMaybe readMay tokens :: [Int]
          total = foldl' (+) 0 nums
          mn = minimumDef 0 nums
          mx = maximumDef 0 nums
          hd = headDef 0 nums
          lt = lastDef 0 nums
          bad = length tokens - length nums
          out = renderLines
            [ kvLine "metric" metric
            , kvLine "valid" (show (length nums))
            , kvLine "invalid" (show bad)
            , kvLine "sum" (show total)
            , kvLine "min" (show mn)
            , kvLine "max" (show mx)
            , kvLine "first" (show hd)
            , kvLine "last" (show lt)
            ]
      writeAtomic "out/stats.txt" out
      if bad > 0 then appendLine "wal/parse_warn.log" (metric ++ ":bad=" ++ show bad) else pure ()
      putStrLn ("SAFE_STATS metric=" ++ metric ++ " valid=" ++ show (length nums) ++ " bad=" ++ show bad ++ " sum=" ++ show total ++ " max=" ++ show mx)
      if polStrictMode pol && bad > 0
        then exitWith (ExitFailure 7)
        else pure ()
"""
    try:
        all_rows.extend(_run_hs_repo_specs(
            "ndmitchell/safe",
            "",
            "w17a-hs-safe-telemetry",
            safe_main,
            [
                {
                    "pair_id": "w17a-hs-safe-pair-corrupt",
                    "features": ["safe", "strict-foldl", "wal-append"],
                    "a": {
                        "id": "w17a-hs-safe-clean-a",
                        "argv": ["p95"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local", "STRICT_MODE": "1"},
                            "fs": {"data/samples.txt": "12 18 25\n"},
                        },
                        "httpFixtures": [
                            {"method": "GET", "path": "/v1/samples", "query": {"metric": "p95"}, "status": 200, "responseHeaders": {"Content-Type": "text/plain"}, "body": "30 15"},
                        ],
                    },
                    "b": {
                        "id": "w17a-hs-safe-corrupt-b",
                        "argv": ["p95"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local", "STRICT_MODE": "1"},
                            "fs": {"data/samples.txt": "12 NaN 25\n"},
                        },
                        "httpFixtures": [
                            {"method": "GET", "path": "/v1/samples", "query": {"metric": "p95"}, "status": 200, "responseHeaders": {"Content-Type": "text/plain"}, "body": "30 err"},
                        ],
                    },
                },
                {
                    "pair_id": "w17a-hs-safe-pair-empty",
                    "features": ["safe", "total-defaults"],
                    "a": {
                        "id": "w17a-hs-safe-nonempty-c",
                        "argv": ["qps"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local"},
                            "fs": {"data/samples.txt": "100 200\n"},
                        },
                        "httpFixtures": [
                            {"method": "GET", "path": "/v1/samples", "query": {"metric": "qps"}, "status": 200, "responseHeaders": {"Content-Type": "text/plain"}, "body": "50"},
                        ],
                    },
                    "b": {
                        "id": "w17a-hs-safe-empty-d",
                        "argv": ["qps"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local"},
                            "fs": {"data/samples.txt": "\n"},
                        },
                        "httpFixtures": [
                            {"method": "GET", "path": "/v1/samples", "query": {"metric": "qps"}, "status": 200, "responseHeaders": {"Content-Type": "text/plain"}, "body": ""},
                        ],
                    },
                },
            ],
            split="train",
            split_prefix="wave17a",
            include_rels=["Safe.hs", "Safe/Util.hs", "Safe/Exact.hs", "Safe/Foldable.hs", "Safe/Partial.hs"],
            features=["ndmitchell-safe"],
        ))
    except Exception as exc:
        errors.append(f"hs/safe: {exc}")

    # 4. haskell/filepath — Real POSIX filepath normalizer/router for sandbox + HTTP asset manifests
    fp_main = r"""module Main where

import AppFsStore
import AppHttpClient
import AppPolicy
import AppReport
import qualified System.FilePath.Posix as FP
import System.Environment (getArgs)
import System.Exit (exitWith, ExitCode(..))

main :: IO ()
main = do
  pol <- loadPolicy
  args <- getArgs
  let bundle = case args of { (x:_) -> x; [] -> "assets" }
  rootDir <- trim <$> readText "config/root_dir.txt"
  resp <- httpGetRetry (polApiBase pol) ("/v1/paths?bundle=" ++ bundle) "" (polMaxRetries pol)
  if respStatus resp /= 200
    then exitWith (ExitFailure 4)
    else do
      let rawPaths = filter (not . null) (map trim (lines (respBody resp)))
          normalized = [FP.normalise (rootDir FP.</> p) | p <- rawPaths]
          exts = [FP.takeExtension p | p <- normalized]
          jsCount = length [e | e <- exts, e == ".js"]
          out = renderLines normalized
      writeAtomic "out/resolved_paths.txt" out
      removeIfExists "locks/fp.lock"
      putStrLn ("HS_FILEPATH bundle=" ++ bundle ++ " count=" ++ show (length normalized)
                ++ " js=" ++ show jsCount ++ " tries=" ++ show (respTries resp))
"""
    try:
        all_rows.extend(_run_hs_repo_specs(
            "haskell/filepath",
            "",
            "w17a-hs-filepath-normalizer",
            fp_main,
            [
                {
                    "pair_id": "w17a-hs-fp-pair-normalize",
                    "features": ["haskell-filepath", "lock-unlink"],
                    "a": {
                        "id": "w17a-hs-fp-js-a",
                        "argv": ["web"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local"},
                            "fs": {"config/root_dir.txt": "/srv/cdn/\n", "locks/fp.lock": "1"},
                        },
                        "httpFixtures": [
                            {"method": "GET", "path": "/v1/paths", "query": {"bundle": "web"}, "status": 200, "responseHeaders": {"Content-Type": "text/plain"}, "body": "./app//main.js\nstatic/./logo.svg\nlib/util.js\n"},
                        ],
                    },
                    "b": {
                        "id": "w17a-hs-fp-css-b",
                        "argv": ["web"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local"},
                            "fs": {"config/root_dir.txt": "/var/www/\n", "locks/fp.lock": "1"},
                        },
                        "httpFixtures": [
                            {"method": "GET", "path": "/v1/paths", "query": {"bundle": "web"}, "status": 200, "responseHeaders": {"Content-Type": "text/plain"}, "body": "styles//theme.css\nfonts/inter.woff2\n"},
                        ],
                    },
                },
                {
                    "pair_id": "w17a-hs-fp-pair-retry",
                    "features": ["haskell-filepath", "http-retry"],
                    "a": {
                        "id": "w17a-hs-fp-retry-c",
                        "argv": ["edge"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local", "MAX_RETRIES": "3"},
                            "fs": {"config/root_dir.txt": "/opt/edge\n"},
                        },
                        "httpFixtures": [
                            {
                                "method": "GET", "path": "/v1/paths", "query": {"bundle": "edge"},
                                "responses": [{"status": 503, "body": "wait"}, {"status": 200, "responseHeaders": {"Content-Type": "text/plain"}, "body": "a/b/../c.js\n"}],
                            }
                        ],
                    },
                    "b": {
                        "id": "w17a-hs-fp-multi-d",
                        "argv": ["edge"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local", "MAX_RETRIES": "3"},
                            "fs": {"config/root_dir.txt": "/opt/edge\n"},
                        },
                        "httpFixtures": [
                            {"method": "GET", "path": "/v1/paths", "query": {"bundle": "edge"}, "status": 200, "responseHeaders": {"Content-Type": "text/plain"}, "body": "x.js\ny.js\nz.txt\n"},
                        ],
                    },
                },
            ],
            split="train",
            split_prefix="wave17a",
            include_rels=["System/FilePath/Posix.hs", "System/FilePath/Internal.hs"],
            features=["haskell-filepath"],
        ))
    except Exception as exc:
        errors.append(f"hs/filepath: {exc}")

    # 5. sjakobi/bsb-http-chunked — HTTP/1.1 Transfer-Encoding chunked encoder on sandbox + HTTP frames
    chunk_main = r"""module Main where

import AppFsStore
import AppHttpClient
import AppPolicy
import qualified Data.ByteString.Builder as BSB
import Data.ByteString.Builder.HTTP.Chunked (chunkedTransferEncoding, chunkedTransferTerminator)
import qualified Data.ByteString.Lazy.Char8 as BL
import System.Environment (getArgs)
import System.Exit (exitWith, ExitCode(..))

main :: IO ()
main = do
  pol <- loadPolicy
  args <- getArgs
  let stream = case args of { (x:_) -> x; [] -> "s1" }
  localPart <- trim <$> readText "data/part1.txt"
  resp <- httpGetRetry (polApiBase pol) ("/v1/chunk-part?s=" ++ stream) "" (polMaxRetries pol)
  if respStatus resp /= 200
    then exitWith (ExitFailure 4)
    else do
      let b1 = chunkedTransferEncoding (BSB.string7 localPart)
          b2 = chunkedTransferEncoding (BSB.string7 (trim (respBody resp)))
          wire = BL.unpack (BSB.toLazyByteString (b1 <> b2 <> chunkedTransferTerminator))
      writeAtomic "out/chunked.wire" wire
      ack <- httpRequest (polApiBase pol) "POST" "/v1/chunk-ack" "" ("{\"stream\":\"" ++ stream ++ "\",\"bytes\":" ++ show (length wire) ++ "}")
      putStrLn ("HTTP_CHUNKED stream=" ++ stream ++ " wire_bytes=" ++ show (length wire) ++ " ack=" ++ show (respStatus ack))
"""
    try:
        all_rows.extend(_run_hs_repo_specs(
            "sjakobi/bsb-http-chunked",
            "",
            "w17a-hs-bsb-chunked-framer",
            chunk_main,
            [
                {
                    "pair_id": "w17a-hs-chunk-pair-len",
                    "features": ["bsb-http-chunked", "http-post"],
                    "a": {
                        "id": "w17a-hs-chunk-short-a",
                        "argv": ["s1"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local"},
                            "fs": {"data/part1.txt": "hello\n"},
                        },
                        "httpFixtures": [
                            {"method": "GET", "path": "/v1/chunk-part", "query": {"s": "s1"}, "status": 200, "responseHeaders": {"Content-Type": "text/plain"}, "body": "world"},
                            {"method": "POST", "path": "/v1/chunk-ack", "status": 200, "body": "ok"},
                        ],
                    },
                    "b": {
                        "id": "w17a-hs-chunk-long-b",
                        "argv": ["s1"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local"},
                            "fs": {"data/part1.txt": "hello\n"},
                        },
                        "httpFixtures": [
                            {"method": "GET", "path": "/v1/chunk-part", "query": {"s": "s1"}, "status": 200, "responseHeaders": {"Content-Type": "text/plain"}, "body": "0123456789abcdef"},
                            {"method": "POST", "path": "/v1/chunk-ack", "status": 200, "body": "ok"},
                        ],
                    },
                },
                {
                    "pair_id": "w17a-hs-chunk-pair-empty",
                    "features": ["bsb-http-chunked", "http-retry"],
                    "a": {
                        "id": "w17a-hs-chunk-two-c",
                        "argv": ["s2"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local", "MAX_RETRIES": "3"},
                            "fs": {"data/part1.txt": "alpha\n"},
                        },
                        "httpFixtures": [
                            {
                                "method": "GET", "path": "/v1/chunk-part", "query": {"s": "s2"},
                                "responses": [{"status": 503, "body": "wait"}, {"status": 200, "responseHeaders": {"Content-Type": "text/plain"}, "body": "beta"}],
                            },
                            {"method": "POST", "path": "/v1/chunk-ack", "status": 202, "body": "ok"},
                        ],
                    },
                    "b": {
                        "id": "w17a-hs-chunk-one-d",
                        "argv": ["s2"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local", "MAX_RETRIES": "3"},
                            "fs": {"data/part1.txt": "alpha\n"},
                        },
                        "httpFixtures": [
                            {"method": "GET", "path": "/v1/chunk-part", "query": {"s": "s2"}, "status": 200, "responseHeaders": {"Content-Type": "text/plain"}, "body": ""},
                            {"method": "POST", "path": "/v1/chunk-ack", "status": 202, "body": "ok"},
                        ],
                    },
                },
            ],
            split="train",
            split_prefix="wave17a",
            include_rels=["Data/ByteString/Builder/HTTP/Chunked.hs"],
            features=["bsb-http-chunked"],
        ))
    except Exception as exc:
        errors.append(f"hs/bsb-http-chunked: {exc}")

    # 6. haskell/xhtml — Functional XHTML combinator dashboard generator from HTTP status feed
    xhtml_main = r"""module Main where

import AppFsStore
import AppHttpClient
import AppPolicy
import qualified Data.ByteString.Builder as BSB
import qualified Data.ByteString.Lazy.Char8 as BLC
import System.Environment (getArgs)
import System.Exit (exitWith, ExitCode(..))
import Text.XHtml.Strict

parseRow :: String -> Html
parseRow ln =
  let (svc, st) = break (== ':') ln
      val = drop 1 st
  in tr << (td << svc +++ td << val)

main :: IO ()
main = do
  pol <- loadPolicy
  args <- getArgs
  let cluster = case args of { (x:_) -> x; [] -> "prod" }
  title <- trim <$> readText "config/title.txt"
  resp <- httpGetRetry (polApiBase pol) ("/v1/status-table?cluster=" ++ cluster) "" (polMaxRetries pol)
  if respStatus resp /= 200
    then exitWith (ExitFailure 4)
    else do
      let rows = filter (not . null) (map trim (lines (respBody resp)))
          page = header << thetitle << title
                 +++ body << (h1 << (title ++ " (" ++ cluster ++ ")")
                              +++ table << concatHtml (map parseRow rows))
          rendered = BLC.unpack (BSB.toLazyByteString (showHtmlFragment page)) ++ "\n"
      writeAtomic "out/dashboard.html" rendered
      removeIfExists "locks/dash.lock"
      putStrLn ("XHTML_DASH cluster=" ++ cluster ++ " rows=" ++ show (length rows) ++ " bytes=" ++ show (length rendered))
"""
    try:
        all_rows.extend(_run_hs_repo_specs(
            "haskell/xhtml",
            "",
            "w17a-hs-xhtml-dashboard",
            xhtml_main,
            [
                {
                    "pair_id": "w17a-hs-xhtml-pair-rows",
                    "features": ["xhtml", "html-escape", "lock-unlink"],
                    "a": {
                        "id": "w17a-hs-xhtml-2rows-a",
                        "argv": ["eu"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local"},
                            "fs": {"config/title.txt": "Ops Status\n", "locks/dash.lock": "1"},
                        },
                        "httpFixtures": [
                            {"method": "GET", "path": "/v1/status-table", "query": {"cluster": "eu"}, "status": 200, "responseHeaders": {"Content-Type": "text/plain"}, "body": "api:OK\ndb:OK\n"},
                        ],
                    },
                    "b": {
                        "id": "w17a-hs-xhtml-escaped-b",
                        "argv": ["eu"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local"},
                            "fs": {"config/title.txt": "Ops & Alerts\n", "locks/dash.lock": "1"},
                        },
                        "httpFixtures": [
                            {"method": "GET", "path": "/v1/status-table", "query": {"cluster": "eu"}, "status": 200, "responseHeaders": {"Content-Type": "text/plain"}, "body": "api:ERR<500>\ndb:OK\ncache:WARN\n"},
                        ],
                    },
                },
                {
                    "pair_id": "w17a-hs-xhtml-pair-cluster",
                    "features": ["xhtml", "http-retry"],
                    "a": {
                        "id": "w17a-hs-xhtml-us-c",
                        "argv": ["us"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local", "MAX_RETRIES": "3"},
                            "fs": {"config/title.txt": "Fleet\n"},
                        },
                        "httpFixtures": [
                            {
                                "method": "GET", "path": "/v1/status-table", "query": {"cluster": "us"},
                                "responses": [{"status": 503, "body": "wait"}, {"status": 200, "responseHeaders": {"Content-Type": "text/plain"}, "body": "edge:UP\n"}],
                            }
                        ],
                    },
                    "b": {
                        "id": "w17a-hs-xhtml-ap-d",
                        "argv": ["ap"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local", "MAX_RETRIES": "3"},
                            "fs": {"config/title.txt": "Fleet\n"},
                        },
                        "httpFixtures": [
                            {"method": "GET", "path": "/v1/status-table", "query": {"cluster": "ap"}, "status": 200, "responseHeaders": {"Content-Type": "text/plain"}, "body": "edge:UP\nauth:UP\n"},
                        ],
                    },
                },
            ],
            split="train",
            split_prefix="wave17a",
            include_rels=[
                "Text/XHtml/Internals.hs",
                "Text/XHtml/Strict/Elements.hs",
                "Text/XHtml/Strict/Attributes.hs",
                "Text/XHtml/Strict.hs",
                "Text/XHtml/BlockTable.hs",
                "Text/XHtml/Extras.hs",
            ],
            features=["haskell-xhtml"],
        ))
    except Exception as exc:
        errors.append(f"hs/xhtml: {exc}")

    if errors:
        print(f"[wave17a-haskell] warnings/errors: {errors}", file=sys.stderr)
    return all_rows


# ---------------------------------------------------------------------------
# RealPolyglotBench v2 Part 1 (`haskell-fp-hard`, 3 DISJOINT OSS repos -> 10 tasks)
# ---------------------------------------------------------------------------

def build_bench_v2_haskell_tasks() -> list[dict[str, Any]]:
    all_rows: list[dict[str, Any]] = []
    errors: list[str] = []

    # 1. hvr/HsYAML — Full YAML 1.2 monadic parser merging sandbox + HTTP YAML configs (4 tasks, 2 pairs)
    hsyaml_main = r"""module Main where

import AppFsStore
import AppHttpClient
import AppPolicy
import qualified Data.ByteString.Lazy.Char8 as BL
import qualified Data.Map.Strict as M
import qualified Data.Text as T
import qualified Data.YAML as Y
import System.Environment (getArgs)
import System.Exit (exitWith, ExitCode(..))

extractMap :: Y.Node Y.Pos -> M.Map String String
extractMap (Y.Mapping _ _ m) =
  M.fromList
    [ (T.unpack k, showVal v)
    | (Y.Scalar _ (Y.SStr k), v) <- M.toList m
    ]
extractMap _ = M.empty

showVal :: Y.Node Y.Pos -> String
showVal (Y.Scalar _ (Y.SStr t)) = T.unpack t
showVal (Y.Scalar _ (Y.SInt i)) = show i
showVal (Y.Scalar _ (Y.SBool b)) = if b then "true" else "false"
showVal _ = "null"

main :: IO ()
main = do
  pol <- loadPolicy
  args <- getArgs
  let svc = case args of { (x:_) -> x; [] -> "api" }
  localRaw <- readText "config/base.yaml"
  let baseMap = case Y.decodeNode (BL.pack localRaw) of
        Right (Y.Doc n : _) -> extractMap n
        _                   -> M.empty
  resp <- httpGetRetry (polApiBase pol) ("/v1/yaml-overlay?svc=" ++ svc) "" (polMaxRetries pol)
  let remoteMap = if respStatus resp == 200
        then case Y.decodeNode (BL.pack (respBody resp)) of
               Right (Y.Doc n : _) -> extractMap n
               _                   -> M.empty
        else M.empty
      merged = M.union remoteMap baseMap
      out = unlines [k ++ "=" ++ v | (k, v) <- M.toAscList merged]
  writeAtomic "out/merged.cfg" out
  removeIfExists "locks/yaml.lock"
  ack <- httpRequest (polApiBase pol) "POST" "/v1/yaml/ack" "" ("{\"svc\":\"" ++ svc ++ "\",\"keys\":" ++ show (M.size merged) ++ "}")
  putStrLn ("HSYAML svc=" ++ svc ++ " keys=" ++ show (M.size merged) ++ " tries=" ++ show (respTries resp) ++ " ack=" ++ show (respStatus ack))
"""
    try:
        all_rows.extend(_run_hs_repo_specs(
            "hvr/HsYAML",
            "src",
            "rpbv2-hs-hsyaml-overlay",
            hsyaml_main,
            [
                {
                    "pair_id": "rpbv2-hs-hsyaml-pair-merge",
                    "features": ["hsyaml", "monadic-parser", "http-retry", "http-post"],
                    "a": {
                        "id": "rpbv2-hs-hsyaml-override-a",
                        "argv": ["gateway"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local", "MAX_RETRIES": "3"},
                            "fs": {"config/base.yaml": "workers: 2\ntls: false\nregion: eu\n", "locks/yaml.lock": "1"},
                        },
                        "httpFixtures": [
                            {
                                "method": "GET", "path": "/v1/yaml-overlay", "query": {"svc": "gateway"},
                                "responses": [{"status": 503, "body": "wait"}, {"status": 200, "responseHeaders": {"Content-Type": "text/yaml"}, "body": "workers: 8\ntls: true\n"}],
                            },
                            {"method": "POST", "path": "/v1/yaml/ack", "status": 200, "body": "ok"},
                        ],
                    },
                    "b": {
                        "id": "rpbv2-hs-hsyaml-extend-b",
                        "argv": ["gateway"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local", "MAX_RETRIES": "3"},
                            "fs": {"config/base.yaml": "workers: 2\ntls: false\nregion: eu\n", "locks/yaml.lock": "1"},
                        },
                        "httpFixtures": [
                            {"method": "GET", "path": "/v1/yaml-overlay", "query": {"svc": "gateway"}, "status": 200, "responseHeaders": {"Content-Type": "text/yaml"}, "body": "canary: true\nreplicas: 4\n"},
                            {"method": "POST", "path": "/v1/yaml/ack", "status": 200, "body": "ok"},
                        ],
                    },
                },
                {
                    "pair_id": "rpbv2-hs-hsyaml-pair-handover",
                    "enable_handover": True,
                    "handover_summary": "Parsed base.yaml and remote YAML overlay via hvr/HsYAML monadic parser; write merged.cfg and POST ack.",
                    "features": ["hsyaml"],
                    "a": {
                        "id": "rpbv2-hs-hsyaml-hit-c",
                        "argv": ["billing"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local"},
                            "fs": {"config/base.yaml": "timeout: 30\nretries: 2\n"},
                        },
                        "httpFixtures": [
                            {"method": "GET", "path": "/v1/yaml-overlay", "query": {"svc": "billing"}, "status": 200, "responseHeaders": {"Content-Type": "text/yaml"}, "body": "timeout: 90\n"},
                            {"method": "POST", "path": "/v1/yaml/ack", "status": 202, "body": "ok"},
                        ],
                    },
                    "b": {
                        "id": "rpbv2-hs-hsyaml-miss-d",
                        "argv": ["billing"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local"},
                            "fs": {"config/base.yaml": "timeout: 30\nretries: 2\n"},
                        },
                        "httpFixtures": [
                            {"method": "GET", "path": "/v1/yaml-overlay", "query": {"svc": "billing"}, "status": 404, "body": "none"},
                            {"method": "POST", "path": "/v1/yaml/ack", "status": 202, "body": "ok"},
                        ],
                    },
                },
            ],
            split="test",
            split_prefix="real-polyglot-bench-v2",
            track="haskell-fp-hard",
            benchmark="real-polyglot-bench-v2",
            features=["hvr-hsyaml"],
        ))
    except Exception as exc:
        errors.append(f"bench-hs/hsyaml: {exc}")

    # 2. haskell/tar — POSIX TAR archive codec packing sandbox files + HTTP release metadata (4 tasks, 2 pairs)
    tar_main = r"""module Main where

import AppFsStore
import AppHttpClient
import AppPolicy
import qualified Codec.Archive.Tar.Entry as TarE
import qualified Codec.Archive.Tar.Read as TarR
import qualified Codec.Archive.Tar.Types as TarT
import qualified Codec.Archive.Tar.Write as TarW
import qualified Data.ByteString.Lazy as BL
import qualified Data.ByteString.Lazy.Char8 as BLC
import System.Environment (getArgs)
import System.Exit (exitWith, ExitCode(..))

makeFileEntry :: FilePath -> String -> Either String TarE.Entry
makeFileEntry path content = do
  tp <- TarE.toTarPath False path
  pure (TarE.fileEntry tp (BLC.pack content))

countEntries :: TarT.Entries TarR.FormatError -> [(FilePath, Int)]
countEntries (TarT.Next e rest) =
  let sz = case TarE.entryContent e of
             TarE.NormalFile bs _ -> fromIntegral (BL.length bs)
             _                    -> 0
  in (TarE.entryPath e, sz) : countEntries rest
countEntries TarT.Done = []
countEntries (TarT.Fail _) = []

main :: IO ()
main = do
  pol <- loadPolicy
  args <- getArgs
  let rel = case args of { (x:_) -> x; [] -> "v1" }
  cfgTxt <- readText "config/manifest.txt"
  resp <- httpGetRetry (polApiBase pol) ("/v1/tar-notes?rel=" ++ rel) "" (polMaxRetries pol)
  if respStatus resp /= 200
    then exitWith (ExitFailure 4)
    else do
      let Right e1 = makeFileEntry "config/manifest.txt" cfgTxt
          Right e2 = makeFileEntry "NOTES.txt" (respBody resp)
          archiveBytes = TarW.write [e1, e2]
          parsed = countEntries (TarR.read archiveBytes)
          indexOut = unlines [p ++ ":" ++ show sz | (p, sz) <- parsed]
      writeAtomic "out/tar_index.txt" indexOut
      removeIfExists "locks/tar.lock"
      putStrLn ("HS_TAR rel=" ++ rel ++ " entries=" ++ show (length parsed) ++ " tar_bytes=" ++ show (BL.length archiveBytes))
"""
    try:
        all_rows.extend(_run_hs_repo_specs(
            "haskell/tar",
            "",
            "rpbv2-hs-tar-packager",
            tar_main,
            [
                {
                    "pair_id": "rpbv2-hs-tar-pair-content",
                    "features": ["haskell-tar", "lazy-bytestring", "lock-unlink"],
                    "a": {
                        "id": "rpbv2-hs-tar-small-a",
                        "argv": ["v1.0"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local"},
                            "fs": {"config/manifest.txt": "name=app\nver=1.0\n", "locks/tar.lock": "1"},
                        },
                        "httpFixtures": [
                            {"method": "GET", "path": "/v1/tar-notes", "query": {"rel": "v1.0"}, "status": 200, "responseHeaders": {"Content-Type": "text/plain"}, "body": "initial release\n"},
                        ],
                    },
                    "b": {
                        "id": "rpbv2-hs-tar-large-b",
                        "argv": ["v2.0"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local"},
                            "fs": {"config/manifest.txt": "name=app\nver=2.0\n", "locks/tar.lock": "1"},
                        },
                        "httpFixtures": [
                            {"method": "GET", "path": "/v1/tar-notes", "query": {"rel": "v2.0"}, "status": 200, "responseHeaders": {"Content-Type": "text/plain"}, "body": "major release with extra notes\n" * 20},
                        ],
                    },
                },
                {
                    "pair_id": "rpbv2-hs-tar-pair-retry",
                    "features": ["haskell-tar", "http-retry"],
                    "a": {
                        "id": "rpbv2-hs-tar-retry-c",
                        "argv": ["v3.1"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local", "MAX_RETRIES": "3"},
                            "fs": {"config/manifest.txt": "pkg=core\n"},
                        },
                        "httpFixtures": [
                            {
                                "method": "GET", "path": "/v1/tar-notes", "query": {"rel": "v3.1"},
                                "responses": [{"status": 503, "body": "wait"}, {"status": 200, "responseHeaders": {"Content-Type": "text/plain"}, "body": "hotfix-ok\n"}],
                            }
                        ],
                    },
                    "b": {
                        "id": "rpbv2-hs-tar-alt-d",
                        "argv": ["v3.1"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local", "MAX_RETRIES": "3"},
                            "fs": {"config/manifest.txt": "pkg=core-extended-build\n"},
                        },
                        "httpFixtures": [
                            {"method": "GET", "path": "/v1/tar-notes", "query": {"rel": "v3.1"}, "status": 200, "responseHeaders": {"Content-Type": "text/plain"}, "body": "hotfix-v2-signed\n"},
                        ],
                    },
                },
            ],
            split="test",
            split_prefix="real-polyglot-bench-v2",
            ref="0.5.1.1",
            include_rels=[
                "Codec/Archive/Tar/Entry.hs",
                "Codec/Archive/Tar/Read.hs",
                "Codec/Archive/Tar/Write.hs",
                "Codec/Archive/Tar/Types.hs",
                "Codec/Archive/Tar/Pack.hs",
                "Codec/Archive/Tar/Check.hs",
            ],
            track="haskell-fp-hard",
            benchmark="real-polyglot-bench-v2",
            features=["haskell-tar"],
        ))
    except Exception as exc:
        errors.append(f"bench-hs/tar: {exc}")

    # 3. ndmitchell/extra — Pure FP List/Either/Tuple combinators on sandbox + HTTP pipeline (2 tasks, 1 pair)
    extra_main = r"""module Main where

import AppFsStore
import AppHttpClient
import AppPolicy
import Data.Either.Extra (eitherToMaybe)
import Data.List.Extra (chunksOf, groupSort, nubOrd, splitOn)
import System.Environment (getArgs)
import System.Exit (exitWith, ExitCode(..))

parseTag :: String -> Either String (String, String)
parseTag s = case splitOn ":" s of
  [k, v] | not (null k) && not (null v) -> Right (k, v)
  _                                     -> Left s

main :: IO ()
main = do
  pol <- loadPolicy
  args <- getArgs
  let ns = case args of { (x:_) -> x; [] -> "svc" }
  localTags <- readText "data/tags.txt"
  resp <- httpGetRetry (polApiBase pol) ("/v1/tags?ns=" ++ ns) "" (polMaxRetries pol)
  if respStatus resp /= 200
    then exitWith (ExitFailure 4)
    else do
      let allRaw = filter (not . null) (map trim (lines (localTags ++ "\n" ++ respBody resp)))
          parsed = map parseTag allRaw
          good = [p | Right p <- parsed]
          grouped = [(k, nubOrd vs) | (k, vs) <- groupSort good]
          batched = chunksOf 2 grouped
          out = unlines [k ++ "=" ++ unwords vs | (k, vs) <- grouped]
      writeAtomic "out/tags_grouped.txt" out
      appendLine "wal/tags.log" (ns ++ ":groups=" ++ show (length grouped) ++ ":batches=" ++ show (length batched))
      putStrLn ("EXTRA_TAGS ns=" ++ ns ++ " groups=" ++ show (length grouped) ++ " batches=" ++ show (length batched))
"""
    try:
        all_rows.extend(_run_hs_repo_specs(
            "ndmitchell/extra",
            "src",
            "rpbv2-hs-extra-tags",
            extra_main,
            [
                {
                    "pair_id": "rpbv2-hs-extra-pair-group",
                    "features": ["ndmitchell-extra", "groupsort", "wal-append"],
                    "a": {
                        "id": "rpbv2-hs-extra-dedup-a",
                        "argv": ["prod"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local"},
                            "fs": {"data/tags.txt": "env:prod\nrole:api\nrole:api\n"},
                        },
                        "httpFixtures": [
                            {"method": "GET", "path": "/v1/tags", "query": {"ns": "prod"}, "status": 200, "responseHeaders": {"Content-Type": "text/plain"}, "body": "role:worker\ntier:gold\n"},
                        ],
                    },
                    "b": {
                        "id": "rpbv2-hs-extra-extra-b",
                        "argv": ["prod"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local"},
                            "fs": {"data/tags.txt": "env:prod\nrole:api\n"},
                        },
                        "httpFixtures": [
                            {"method": "GET", "path": "/v1/tags", "query": {"ns": "prod"}, "status": 200, "responseHeaders": {"Content-Type": "text/plain"}, "body": "zone:eu\ntier:silver\nowner:sre\n"},
                        ],
                    },
                },
            ],
            split="test",
            split_prefix="real-polyglot-bench-v2",
            include_rels=[
                "Partial.hs",
                "Data/Either/Extra.hs",
                "Data/List/Extra.hs",
                "Data/List/NonEmpty/Extra.hs",
                "Data/Tuple/Extra.hs",
            ],
            track="haskell-fp-hard",
            benchmark="real-polyglot-bench-v2",
            features=["ndmitchell-extra"],
        ))
    except Exception as exc:
        errors.append(f"bench-hs/extra: {exc}")

    if errors:
        print(f"[bench-v2-haskell] warnings/errors: {errors}", file=sys.stderr)
    return all_rows
