#!/usr/bin/env python3
"""Wave 38 Haskell (GHC / runghc) real-OSS task specifications.

3 strictly disjoint permissive OSS Haskell repositories (10 rows total):
  - Train (2 repos x 4 tasks = 8 rows: 2 exec_json + 2 native_bugfix per repo):
      1. tsoding/haskell-json (MIT) — applicative JSON parser combinator
      2. slovnicki/pLam (MIT)       — pure lambda-calculus parser, capture-avoiding
                                      substitution, beta-reduction & stateful evaluator
  - Eval (1 repo x 2 tasks = 2 rows: 1 exec_json + 1 native_bugfix):
      3. devonhollowood/search-algorithms (BSD-3-Clause) — BFS/DFS/Dijkstra/A* graph search
"""

from __future__ import annotations

from typing import Any

from wave38_prolog_functional_rtl_jq import (
    build_bugfix_row,
    build_exec_row,
    read_repo_file,
)


def _hs_tsoding_json_rows() -> list[dict[str, Any]]:
    repo = "tsoding/haskell-json"
    main_hs = read_repo_file("haskell", repo, "Main.hs")
    ghc_flags = ["--ghc-arg=-main-is", "--ghc-arg=Driver.run", "--ghc-arg=-Wno-x-partial"]

    # 1. exec_json: file I/O parse of nested JSON document with escapes & scientific notation
    sample_json = (
        '{\n'
        '  "service": "ledger\\u002dcore",\n'
        '  "active": true,\n'
        '  "backup": false,\n'
        '  "note": null,\n'
        '  "rates": [0.5, -2.25, 1.5e2, 4e-1],\n'
        '  "meta": {"label": "line1\\n\\"ok\\"", "slots": [10, 20, 30]}\n'
        '}\n'
    )
    driver_exec_1 = """module Driver where

import Data.Char (ord)
import Data.List (intercalate)
import System.Exit (exitFailure)
import qualified Main as J

jStr :: String -> String
jStr s = "\\"" ++ concatMap esc s ++ "\\""
  where
    esc '"'  = "\\\\\\""
    esc '\\\\' = "\\\\\\\\"
    esc '\\n' = "\\\\n"
    esc '\\t' = "\\\\t"
    esc c    = [c]

countNodes :: J.JsonValue -> Int
countNodes (J.JsonArray xs)  = 1 + sum (map countNodes xs)
countNodes (J.JsonObject kv) = 1 + sum (map (countNodes . snd) kv)
countNodes _                 = 1

sumNums :: J.JsonValue -> Double
sumNums (J.JsonNumber d)  = d
sumNums (J.JsonArray xs)  = sum (map sumNums xs)
sumNums (J.JsonObject kv) = sum (map (sumNums . snd) kv)
sumNums _                 = 0.0

lookupObj :: String -> J.JsonValue -> Maybe J.JsonValue
lookupObj k (J.JsonObject kv) = lookup k kv
lookupObj _ _                 = Nothing

run :: IO ()
run = do
  res <- J.parseFile "payload.json" J.jsonValue
  case res of
    Left err -> putStrLn ("PARSE_FAIL: " ++ show err) >> exitFailure
    Right ast -> do
      let svc = case lookupObj "service" ast of
                  Just (J.JsonString s) -> s
                  _ -> ""
          act = case lookupObj "active" ast of
                  Just (J.JsonBool b) -> b
                  _ -> False
          noteNull = lookupObj "note" ast == Just J.JsonNull
          lblCodes = case lookupObj "meta" ast >>= lookupObj "label" of
                       Just (J.JsonString s) -> map ord s
                       _ -> []
          slotsLen = case lookupObj "meta" ast >>= lookupObj "slots" of
                       Just (J.JsonArray xs) -> length xs
                       _ -> -1
          topKeys = case ast of
                      J.JsonObject kv -> map fst kv
                      _ -> []
          totalSum = round (sumNums ast * 100.0) :: Int
      putStrLn $ "{"
        ++ "\\"service\\":" ++ jStr svc
        ++ ",\\"active\\":" ++ (if act then "true" else "false")
        ++ ",\\"note_is_null\\":" ++ (if noteNull then "true" else "false")
        ++ ",\\"node_count\\":" ++ show (countNodes ast)
        ++ ",\\"slots_len\\":" ++ show slotsLen
        ++ ",\\"sum_scaled_100\\":" ++ show totalSum
        ++ ",\\"label_len\\":" ++ show (length lblCodes)
        ++ ",\\"label_first_last\\":[" ++ show (head lblCodes) ++ "," ++ show (last lblCodes) ++ "]"
        ++ ",\\"top_keys\\":[" ++ intercalate "," (map jStr topKeys) ++ "]"
        ++ "}"
"""

    row_exec_1 = build_exec_row(
        task_id="wave38_haskell_tsoding_json_exec_1",
        split="train",
        language="haskell",
        oss_repo=repo,
        oss_files=["Main.hs"],
        workspace_files={
            "Main.hs": main_hs,
            "Driver.hs": driver_exec_1,
            "payload.json": sample_json,
        },
        run_config={
            "entry": "Driver.hs",
            "include_dirs": ["."],
            "ghc_flags": ghc_flags,
        },
        initial_input_files=["payload.json"],
        schema_description=(
            "Flat JSON object with keys: `service` (string), `active` (bool), "
            "`note_is_null` (bool), `node_count` (int), `slots_len` (int), "
            "`sum_scaled_100` (int), `label_len` (int), `label_first_last` (array of 2 ints), "
            "`top_keys` (array of strings)."
        ),
        subtopic="applicative_json_parser_file_io",
    )

    # 2. exec_json: ParserError locations, remaining Input state, unicode & edge cases
    driver_exec_2 = r"""module Driver where

import Data.Char (ord)
import Data.List (intercalate)
import qualified Main as J

jStr :: String -> String
jStr s = "\"" ++ concatMap esc s ++ "\""
  where
    esc '"'  = "\\\""
    esc '\\' = "\\\\"
    esc '\n' = "\\n"
    esc c    = [c]

runCase :: String -> (Bool, Int, String)
runCase txt = case J.runParser J.jsonValue (J.Input 0 txt) of
  Right (remIn, _)             -> (True, J.inputLoc remIn, J.inputStr remIn)
  Left (J.ParserError loc msg) -> (False, loc, take 18 msg)

run :: IO ()
run = do
  let (ok1, loc1, rem1) = runCase "[1, 2, 3]TAIL"
      (ok2, loc2, rem2) = runCase "{\"k\": \"\\u0041\\u007a\"}"
      (ok3, loc3, _)    = runCase "[1, true, ]"
      (ok4, loc4, _)    = runCase "{\"x\": tru}"
      uniStr = case J.runParser J.stringLiteral (J.Input 0 "\"\\u0041\\t\\u0039\"") of
                 Right (_, s) -> map ord s
                 Left _       -> []
      numVal = case J.runParser J.doubleLiteral (J.Input 0 "-12.5e+1") of
                 Right (r, d) -> (round (d * 10) :: Int, J.inputLoc r)
                 Left _       -> (0, -1)
  putStrLn $ "{"
    ++ "\"c1_ok\":" ++ (if ok1 then "true" else "false")
    ++ ",\"c1_loc\":" ++ show loc1
    ++ ",\"c1_rem\":" ++ jStr rem1
    ++ ",\"c2_ok\":" ++ (if ok2 then "true" else "false")
    ++ ",\"c2_loc\":" ++ show loc2
    ++ ",\"c2_rem\":" ++ jStr rem2
    ++ ",\"c3_ok\":" ++ (if ok3 then "true" else "false")
    ++ ",\"c3_err_loc\":" ++ show loc3
    ++ ",\"c4_ok\":" ++ (if ok4 then "true" else "false")
    ++ ",\"c4_err_loc\":" ++ show loc4
    ++ ",\"uni_codes\":[" ++ intercalate "," (map show uniStr) ++ "]"
    ++ ",\"num_x10\":" ++ show (fst numVal)
    ++ ",\"num_loc\":" ++ show (snd numVal)
    ++ "}"
"""

    row_exec_2 = build_exec_row(
        task_id="wave38_haskell_tsoding_json_exec_2",
        split="train",
        language="haskell",
        oss_repo=repo,
        oss_files=["Main.hs"],
        workspace_files={
            "Main.hs": main_hs,
            "Driver.hs": driver_exec_2,
        },
        run_config={
            "entry": "Driver.hs",
            "include_dirs": ["."],
            "ghc_flags": ghc_flags,
        },
        schema_description=(
            "Flat JSON object with keys: `c1_ok` (bool), `c1_loc` (int), `c1_rem` (string), "
            "`c2_ok` (bool), `c2_loc` (int), `c2_rem` (string), `c3_ok` (bool), `c3_err_loc` (int), "
            "`c4_ok` (bool), `c4_err_loc` (int), `uni_codes` (array of ints), "
            "`num_x10` (int), `num_loc` (int)."
        ),
        subtopic="parser_error_locations_and_escapes",
    )

    # 3. native_bugfix (json_patch): decimal sign bug in doubleFromParts
    driver_bf_1 = """module Driver where

import System.Exit (exitFailure)
import qualified Main as J

checkNum :: String -> Double -> IO ()
checkNum s expected = case J.runParser J.jsonNumber (J.Input 0 s) of
  Right (J.Input _ "", J.JsonNumber got)
    | abs (got - expected) < 1e-9 -> pure ()
    | otherwise -> do
        putStrLn ("FAIL: input " ++ s ++ " got=" ++ show got ++ " expected=" ++ show expected)
        exitFailure
  other -> do
    putStrLn ("FAIL: input " ++ s ++ " unexpected=" ++ show other)
    exitFailure

run :: IO ()
run = do
  checkNum "3.1415" 3.1415
  checkNum "-2.75" (-2.75)
  checkNum "0.125e+2" 12.5
  checkNum "-0.5e-1" (-0.05)
  checkNum "42" 42.0
  putStrLn "WAVE38_PASS"
"""

    row_bf_1 = build_bugfix_row(
        task_id="wave38_haskell_tsoding_json_bugfix_1",
        split="train",
        language="haskell",
        oss_repo=repo,
        oss_files=["Main.hs"],
        clean_workspace_files={"Main.hs": main_hs, "Driver.hs": driver_bf_1},
        bug_file="Main.hs",
        bug_old="  fromIntegral sign * (fromIntegral int + dec) * (10 ^^ expo)",
        bug_new="  fromIntegral sign * (fromIntegral int - dec) * (10 ^^ expo)",
        run_config={
            "entry": "Driver.hs",
            "include_dirs": ["."],
            "ghc_flags": ghc_flags,
        },
        subtopic="double_literal_fractional_assembly",
    )

    # 4. native_bugfix (json_patch): sepBy drops trailing elements after first separator
    driver_bf_2 = """module Driver where

import System.Exit (exitFailure)
import qualified Main as J

expectEq :: (Eq a, Show a) => String -> a -> a -> IO ()
expectEq label got expected
  | got == expected = pure ()
  | otherwise = do
      putStrLn ("FAIL [" ++ label ++ "]: got=" ++ show got ++ " expected=" ++ show expected)
      exitFailure

run :: IO ()
run = do
  case J.runParser J.jsonValue (J.Input 0 "[10, 20, 30]") of
    Right (J.Input _ "", v) ->
      expectEq "array3" v (J.JsonArray [J.JsonNumber 10, J.JsonNumber 20, J.JsonNumber 30])
    other -> putStrLn ("FAIL array3: " ++ show other) >> exitFailure
  case J.runParser J.jsonValue (J.Input 0 "{\\"a\\": 1, \\"b\\": true, \\"c\\": null}") of
    Right (J.Input _ "", v) ->
      expectEq "obj3" v (J.JsonObject [("a", J.JsonNumber 1), ("b", J.JsonBool True), ("c", J.JsonNull)])
    other -> putStrLn ("FAIL obj3: " ++ show other) >> exitFailure
  case J.runParser J.jsonValue (J.Input 0 "[]") of
    Right (J.Input _ "", v) -> expectEq "empty_arr" v (J.JsonArray [])
    other -> putStrLn ("FAIL empty_arr: " ++ show other) >> exitFailure
  putStrLn "WAVE38_PASS"
"""

    row_bf_2 = build_bugfix_row(
        task_id="wave38_haskell_tsoding_json_bugfix_2",
        split="train",
        language="haskell",
        oss_repo=repo,
        oss_files=["Main.hs"],
        clean_workspace_files={"Main.hs": main_hs, "Driver.hs": driver_bf_2},
        bug_file="Main.hs",
        bug_old="sepBy sep element = (:) <$> element <*> many (sep *> element) <|> pure []",
        bug_new="sepBy sep element = (:) <$> element <*> pure [] <|> pure []",
        run_config={
            "entry": "Driver.hs",
            "include_dirs": ["."],
            "ghc_flags": ghc_flags,
        },
        subtopic="sepby_combinator_repetition",
    )

    return [row_exec_1, row_exec_2, row_bf_1, row_bf_2]


def _hs_plam_rows() -> list[dict[str, Any]]:
    repo = "slovnicki/pLam"
    syntax_hs = read_repo_file("haskell", repo, "src/Syntax.hs")
    parser_hs = read_repo_file("haskell", repo, "src/Parser.hs")
    reducer_hs = read_repo_file("haskell", repo, "src/Reducer.hs")
    evaluator_hs = read_repo_file("haskell", repo, "src/Evaluator.hs")
    base_ws = {
        "Syntax.hs": syntax_hs,
        "Parser.hs": parser_hs,
        "Reducer.hs": reducer_hs,
        "Evaluator.hs": evaluator_hs,
    }
    oss_files = ["src/Syntax.hs", "src/Parser.hs", "src/Reducer.hs", "src/Evaluator.hs"]
    ghc_flags = ["-XLambdaCase"]

    # 1. exec_json: load .plam script file, evaluate Church arithmetic & booleans
    plam_script = (
        "SUCC = \\n f x. f (n f x)\n"
        "ADD = \\m n f x. m f (n f x)\n"
        "MUL = \\m n f. m (n f)\n"
        "TRUE = \\x y. x\n"
        "FALSE = \\x y. y\n"
        "AND = \\p q. p q FALSE\n"
        "PAIR = \\x y p. p x y\n"
        "FST = \\p. p TRUE\n"
        "SND = \\p. p FALSE\n"
    )
    driver_exec_1 = """module Main where

import Control.Monad.State (evalState, get)
import Data.List (intercalate)
import System.Exit (exitFailure)
import Syntax
import Parser
import Reducer
import Evaluator

execProgram :: [String] -> Program [Either String (Expression, Int)]
execProgram defs = do
  mapM_ loadDef defs
  mapM evalQuery
    [ "ADD 2 3"
    , "MUL 2 3"
    , "SUCC (ADD 1 2)"
    , "FST (PAIR TRUE FALSE)"
    , "SND (PAIR 1 2)"
    , "AND TRUE FALSE"
    ]
  where
    loadDef ln = case readLine ln of
      Right (Define k e) -> evalDefine k e >> pure ()
      _ -> pure ()
    evalQuery q = case readLine q of
      Right (Evaluate _ _ e) -> do
        r <- evalExp e
        case r of
          Left err -> pure (Left (show err))
          Right ex -> pure (Right (betaNF None 0 ex))
      other -> pure (Left (show other))

parseLit :: String -> Expression
parseLit s = case readLine s of
  Right (Evaluate _ _ e) -> e
  _ -> error ("bad literal: " ++ s)

main :: IO ()
main = do
  defs <- lines <$> readFile "church.plam"
  let results = evalState (execProgram defs) []
  case sequence results of
    Left err -> putStrLn ("FAIL: " ++ err) >> exitFailure
    Right [(eAdd, sAdd), (eMul, sMul), (eSucc, sSucc), (eFst, sFst), (eSnd, sSnd), (eAnd, sAnd)] -> do
      let bAdd  = alphaEquiv eAdd  (parseLit "5")
          bMul  = alphaEquiv eMul  (parseLit "6")
          bSucc = alphaEquiv eSucc (parseLit "4")
          bFst  = alphaEquiv eFst  true
          bSnd  = alphaEquiv eSnd  (parseLit "2")
          bAnd  = alphaEquiv eAnd  false
          steps = [sAdd, sMul, sSucc, sFst, sSnd, sAnd]
      putStrLn $ "{"
        ++ "\\"add_eq_5\\":" ++ (if bAdd then "true" else "false")
        ++ ",\\"mul_eq_6\\":" ++ (if bMul then "true" else "false")
        ++ ",\\"succ_eq_4\\":" ++ (if bSucc then "true" else "false")
        ++ ",\\"fst_is_true\\":" ++ (if bFst then "true" else "false")
        ++ ",\\"snd_eq_2\\":" ++ (if bSnd then "true" else "false")
        ++ ",\\"and_is_false\\":" ++ (if bAnd then "true" else "false")
        ++ ",\\"steps\\":[" ++ intercalate "," (map show steps) ++ "]"
        ++ ",\\"total_steps\\":" ++ show (sum steps)
        ++ "}"
    _ -> exitFailure
"""

    row_exec_1 = build_exec_row(
        task_id="wave38_haskell_plam_exec_1",
        split="train",
        language="haskell",
        oss_repo=repo,
        oss_files=oss_files,
        workspace_files={**base_ws, "Main.hs": driver_exec_1, "church.plam": plam_script},
        run_config={"entry": "Main.hs", "include_dirs": ["."], "ghc_flags": ghc_flags},
        initial_input_files=["church.plam"],
        schema_description=(
            "Flat JSON object with keys: `add_eq_5` (bool), `mul_eq_6` (bool), "
            "`succ_eq_4` (bool), `fst_is_true` (bool), `snd_eq_2` (bool), "
            "`and_is_false` (bool), `steps` (array of 6 ints), `total_steps` (int)."
        ),
        subtopic="church_numerals_beta_reduction_file_io",
    )

    # 2. exec_json: freeVars/boundVars, capture-avoiding sub, binary/list syntax & redex count
    driver_exec_2 = r"""module Main where

import qualified Data.Set as Set
import Data.List (intercalate)
import Syntax
import Parser
import Reducer

mustExpr :: String -> Expression
mustExpr s = case readLine s of
  Right (Evaluate _ _ e) -> e
  other -> error ("parse failed: " ++ show other)

jStr :: String -> String
jStr s = "\"" ++ concatMap esc s ++ "\""
  where
    esc '"'  = "\\\""
    esc '\\' = "\\\\"
    esc c    = [c]

main :: IO ()
main = do
  let e1 = mustExpr "(\\x y. x y z) y"
      fv1 = map show (Set.toAscList (freeVars e1))
      bv1 = map show (Set.toAscList (boundVars e1))
      (nf1, st1) = betaNF None 0 e1
      nf1Fv = map show (Set.toAscList (freeVars nf1))
      e2 = mustExpr "((\\x. \\y. x) y) w"
      red2 = length (betaRedexes e2)
      (nf2, st2) = betaNF None 0 e2
      eBin = mustExpr "5b"
      (nfBin, stBin) = betaNF None 0 eBin
      eLst = mustExpr "[1, 2]"
      fvLst = Set.size (freeVars eLst)
      bvLst = Set.size (boundVars eLst)
      alphaSame = alphaEquiv (mustExpr "\\a b. a b") (mustExpr "\\x y. x y")
      alphaDiff = alphaEquiv (mustExpr "\\a b. a b") (mustExpr "\\x y. y x")
  putStrLn $ "{"
    ++ "\"e1_free\":[" ++ intercalate "," (map jStr fv1) ++ "]"
    ++ ",\"e1_bound\":[" ++ intercalate "," (map jStr bv1) ++ "]"
    ++ ",\"nf1_steps\":" ++ show st1
    ++ ",\"nf1_free\":[" ++ intercalate "," (map jStr nf1Fv) ++ "]"
    ++ ",\"e2_redex_count\":" ++ show red2
    ++ ",\"nf2_steps\":" ++ show st2
    ++ ",\"nf2_str\":" ++ jStr (show nf2)
    ++ ",\"bin5_steps\":" ++ show stBin
    ++ ",\"bin5_has_redex\":" ++ (if hasBetaRedex nfBin then "true" else "false")
    ++ ",\"list_free_count\":" ++ show fvLst
    ++ ",\"list_bound_count\":" ++ show bvLst
    ++ ",\"alpha_same\":" ++ (if alphaSame then "true" else "false")
    ++ ",\"alpha_diff\":" ++ (if alphaDiff then "true" else "false")
    ++ "}"
"""

    row_exec_2 = build_exec_row(
        task_id="wave38_haskell_plam_exec_2",
        split="train",
        language="haskell",
        oss_repo=repo,
        oss_files=oss_files,
        workspace_files={**base_ws, "Main.hs": driver_exec_2},
        run_config={"entry": "Main.hs", "include_dirs": ["."], "ghc_flags": ghc_flags},
        schema_description=(
            "Flat JSON object with keys: `e1_free` (array of strings), `e1_bound` (array of strings), "
            "`nf1_steps` (int), `nf1_free` (array of strings), `e2_redex_count` (int), "
            "`nf2_steps` (int), `nf2_str` (string), `bin5_steps` (int), `bin5_has_redex` (bool), "
            "`list_free_count` (int), `list_bound_count` (int), `alpha_same` (bool), `alpha_diff` (bool)."
        ),
        subtopic="capture_avoiding_sub_and_alpha_equiv",
    )

    # 3. native_bugfix (json_patch on Reducer.hs): variable capture defect in sub
    driver_bf_1 = r"""module Main where

import qualified Data.Set as Set
import System.Exit (exitFailure)
import Syntax
import Parser
import Reducer

mustExpr :: String -> Expression
mustExpr s = case readLine s of
  Right (Evaluate _ _ e) -> e
  other -> error ("parse failed: " ++ show other)

assertTrue :: String -> Bool -> IO ()
assertTrue msg True = pure ()
assertTrue msg False = putStrLn ("FAIL: " ++ msg) >> exitFailure

main :: IO ()
main = do
  -- (\x y. x) y  must beta-reduce to (\y'. y) so free y is NOT captured by inner binder!
  let (nf1, _) = betaNF None 0 (mustExpr "(\\x y. x) y")
  assertTrue ("free variable y captured in " ++ show nf1)
    (Set.member (LambdaVar 'y' 0) (freeVars nf1))
  -- Applying (\y'. y) to z must yield free y, NOT z!
  let (nf2, _) = betaNF None 0 (mustExpr "((\\x y. x) y) z")
  assertTrue ("expected free y, got " ++ show nf2)
    (nf2 == Variable (LambdaVar 'y' 0))
  -- Nested capture check: (\x y. x y) (y z) applied to w -> y z w
  let (nf3, _) = betaNF None 0 (mustExpr "((\\x y. x y) (y z)) w")
      exp3 = mustExpr "y z w"
  assertTrue ("expected (y z w), got " ++ show nf3) (nf3 == exp3)
  putStrLn "WAVE38_PASS"
"""

    row_bf_1 = build_bugfix_row(
        task_id="wave38_haskell_plam_bugfix_1",
        split="train",
        language="haskell",
        oss_repo=repo,
        oss_files=oss_files,
        clean_workspace_files={**base_ws, "Main.hs": driver_bf_1},
        bug_file="Reducer.hs",
        bug_old=(
            "  | member x (freeVars p) && member y (freeVars n) =\n"
            "    let new = LambdaVar name (num + 1)\n"
            "     in Abstraction new $ sub x n $ sub y (Variable new) p"
        ),
        bug_new=(
            "  | member x (freeVars p) && member y (freeVars n) =\n"
            "    Abstraction y $ sub x n p"
        ),
        run_config={"entry": "Main.hs", "include_dirs": ["."], "ghc_flags": ghc_flags},
        subtopic="capture_avoiding_alpha_renaming",
    )

    # 4. native_bugfix (full_file on Evaluator.hs, 1303B <= 3700B!): shadowing broken by appending
    driver_bf_2 = """module Main where

import Control.Monad.State (evalState)
import System.Exit (exitFailure)
import Syntax
import Parser
import Reducer
import Evaluator

mustExpr :: String -> Expression
mustExpr s = case readLine s of
  Right (Evaluate _ _ e) -> e
  other -> error ("parse failed: " ++ show other)

assertEq :: (Eq a, Show a) => String -> a -> a -> IO ()
assertEq msg got expected
  | got == expected = pure ()
  | otherwise = putStrLn ("FAIL [" ++ msg ++ "]: got=" ++ show got ++ " expected=" ++ show expected) >> exitFailure

main :: IO ()
main = do
  let prog :: Program (Failable Expression, Failable Expression)
      prog = do
        _ <- evalDefine "VAL" (mustExpr "1")
        r1 <- evalExp (EnvironmentVar "VAL")
        _ <- evalDefine "VAL" (mustExpr "3")
        r2 <- evalExp (EnvironmentVar "VAL")
        pure (r1, r2)
      (res1, res2) = evalState prog []
  case (res1, res2) of
    (Right e1, Right e2) -> do
      assertEq "initial_def" (alphaEquiv e1 (mustExpr "1")) True
      assertEq "redefined_shadow" (alphaEquiv e2 (mustExpr "3")) True
      assertEq "not_stale" (alphaEquiv e2 (mustExpr "1")) False
      putStrLn "WAVE38_PASS"
    other -> putStrLn ("FAIL eval: " ++ show other) >> exitFailure
"""

    row_bf_2 = build_bugfix_row(
        task_id="wave38_haskell_plam_bugfix_2",
        split="train",
        language="haskell",
        oss_repo=repo,
        oss_files=oss_files,
        clean_workspace_files={**base_ws, "Main.hs": driver_bf_2},
        bug_file="Evaluator.hs",
        bug_old="            Right f -> modify ((x, f) :) >> pure (Right f)",
        bug_new="            Right f -> modify (++ [(x, f)]) >> pure (Right f)",
        run_config={"entry": "Main.hs", "include_dirs": ["."], "ghc_flags": ghc_flags},
        subtopic="environment_variable_redefinition_shadowing",
    )

    return [row_exec_1, row_exec_2, row_bf_1, row_bf_2]


def _hs_search_algorithms_rows() -> list[dict[str, Any]]:
    repo = "devonhollowood/search-algorithms"
    search_hs = read_repo_file("haskell", repo, "src/Algorithm/Search.hs")

    # 1. eval exec_json: BFS, DFS, Dijkstra, A* + pruning + incrementalCosts on graph & 2D grid
    driver_exec = """module Main where

import qualified Data.Map as Map
import Data.List (intercalate)
import Algorithm.Search

graph :: Map.Map String [(String, Int)]
graph = Map.fromList
  [ ("S", [("A", 2), ("B", 5), ("C", 1)])
  , ("A", [("D", 6), ("E", 3)])
  , ("B", [("E", 1), ("G", 8)])
  , ("C", [("A", 1), ("F", 7)])
  , ("D", [("G", 2)])
  , ("E", [("D", 1), ("G", 4)])
  , ("F", [("G", 2)])
  , ("G", [])
  ]

jStr :: String -> String
jStr s = "\\"" ++ s ++ "\\""

gridNext :: (Int, Int) -> [(Int, Int)]
gridNext (x, y) = [(x + 1, y), (x, y + 1), (x - 1, y), (x, y - 1)]

isBlocked :: (Int, Int) -> Bool
isBlocked (x, y) = x < 0 || y < 0 || x > 3 || y > 3 || (x, y) `elem` [(1, 0), (1, 1), (1, 2), (2, 2)]

manhattan :: (Int, Int) -> (Int, Int) -> Int
manhattan (x1, y1) (x2, y2) = abs (x2 - x1) + abs (y2 - y1)

main :: IO ()
main = do
  let bfsRes = bfs (map fst . (graph Map.!)) (== "G") "S"
      dfsRes = dfs (map fst . (graph Map.!)) (== "G") "S"
      dijRes = dijkstraAssoc (graph Map.!) (== "G") "S"
      unreach = bfs (map fst . (graph Map.!)) (== "Z") "S"
      aRes = aStar (gridNext `pruning` isBlocked) manhattan (manhattan (3, 0)) (== (3, 0)) (0, 0)
      edgeCost a b = maybe 999 id (lookup b (graph Map.! a))
      (dijCost, dijPath) = maybe (-1, []) id dijRes
      incCosts = incrementalCosts edgeCost ("S" : dijPath)
      (aCost, aPath) = maybe (-1, []) id aRes
  putStrLn $ "{"
    ++ "\\"bfs_path\\":[" ++ intercalate "," (map jStr (maybe [] id bfsRes)) ++ "]"
    ++ ",\\"dfs_path\\":[" ++ intercalate "," (map jStr (maybe [] id dfsRes)) ++ "]"
    ++ ",\\"dijkstra_cost\\":" ++ show dijCost
    ++ ",\\"dijkstra_path\\":[" ++ intercalate "," (map jStr dijPath) ++ "]"
    ++ ",\\"dijkstra_inc_costs\\":[" ++ intercalate "," (map show incCosts) ++ "]"
    ++ ",\\"unreachable_is_null\\":" ++ (if unreach == Nothing then "true" else "false")
    ++ ",\\"astar_cost\\":" ++ show aCost
    ++ ",\\"astar_steps\\":" ++ show (length aPath)
    ++ "}"
"""

    row_exec = build_exec_row(
        task_id="wave38_haskell_search_exec_1",
        split="eval",
        language="haskell",
        oss_repo=repo,
        oss_files=["src/Algorithm/Search.hs"],
        workspace_files={"Algorithm/Search.hs": search_hs, "Main.hs": driver_exec},
        run_config={"entry": "Main.hs", "include_dirs": ["."]},
        schema_description=(
            "Flat JSON object with keys: `bfs_path` (array of strings), `dfs_path` (array of strings), "
            "`dijkstra_cost` (int), `dijkstra_path` (array of strings), "
            "`dijkstra_inc_costs` (array of ints), `unreachable_is_null` (bool), "
            "`astar_cost` (int), `astar_steps` (int)."
        ),
        subtopic="graph_bfs_dfs_dijkstra_astar_pruning",
    )

    # 2. eval native_bugfix (json_patch on Algorithm/Search.hs): A* drops g-score (new_cost) from f-score
    driver_bf = """module Main where

import qualified Data.Map as Map
import System.Exit (exitFailure)
import Algorithm.Search

-- Trap graph: S -> A has high actual cost 10 but tiny heuristic h(A)=1, A -> G costs 10 (total 20).
-- S -> B has cost 2, h(B)=4, B -> C costs 2, h(C)=2, C -> G costs 2 (optimal total 6).
-- True A* expands B -> C -> G (cost 6); greedy best-first (f = h only) picks A -> G (cost 20).
trapGraph :: Map.Map String [(String, Int)]
trapGraph = Map.fromList
  [ ("S", [("A", 10), ("B", 2)])
  , ("A", [("G", 10)])
  , ("B", [("C", 2)])
  , ("C", [("G", 2)])
  , ("G", [])
  ]

heur :: String -> Int
heur "S" = 5
heur "A" = 1
heur "B" = 4
heur "C" = 2
heur _   = 0

main :: IO ()
main = do
  let res = aStarAssoc (trapGraph Map.!) heur (== "G") "S"
  case res of
    Just (6, ["B", "C", "G"]) -> do
      let res2 = dijkstraAssoc (trapGraph Map.!) (== "G") "S"
      case res2 of
        Just (6, ["B", "C", "G"]) -> putStrLn "WAVE38_PASS"
        other -> putStrLn ("FAIL dijkstra: " ++ show other) >> exitFailure
    other -> putStrLn ("FAIL aStarAssoc: got=" ++ show other ++ " expected=Just (6,[B,C,G])") >> exitFailure
"""

    row_bf = build_bugfix_row(
        task_id="wave38_haskell_search_bugfix_1",
        split="eval",
        language="haskell",
        oss_repo=repo,
        oss_files=["src/Algorithm/Search.hs"],
        clean_workspace_files={"Algorithm/Search.hs": search_hs, "Main.hs": driver_bf},
        bug_file="Algorithm/Search.hs",
        bug_old=(
            "          let new_cost = old_cost + (snd new_st)\n"
            "              new_est = new_cost + remaining"
        ),
        bug_new=(
            "          let new_cost = old_cost + (snd new_st)\n"
            "              new_est = remaining"
        ),
        run_config={"entry": "Main.hs", "include_dirs": ["."]},
        subtopic="astar_f_score_g_plus_h",
    )

    return [row_exec, row_bf]


def build_haskell_rows() -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, str]]]:
    train_rows: list[dict[str, Any]] = []
    eval_rows: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []

    for label, fn in (
        ("tsoding/haskell-json", _hs_tsoding_json_rows),
        ("slovnicki/pLam", _hs_plam_rows),
        ("devonhollowood/search-algorithms", _hs_search_algorithms_rows),
    ):
        try:
            for row in fn():
                if row["split"] == "eval":
                    eval_rows.append(row)
                else:
                    train_rows.append(row)
        except Exception as exc:
            errors.append({"task_id": f"haskell::{label}", "error": f"{type(exc).__name__}: {exc}"})

    return train_rows, eval_rows, errors
