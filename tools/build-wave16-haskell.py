#!/usr/bin/env python3
"""Wave 16 — Language #18 (Native Haskell GHC 9.10.1 via `runghc`) Dataset Builder.

Builds 120 verified Native Haskell tasks across 30 distinct families and 60 divergent
counterfactual pairs, covering genuine pure-FP Haskell idioms:
  - Algebraic `data` types (`Tree`, `Expr`, `JsonVal`, `Graph`, `StateMachine`, `Zipper`)
  - Exhaustive pattern matching + guards + `where`/`let` + as-patterns
  - `Maybe` / `Either` monadic `do`-notation validation & short-circuit pipelines
  - Custom `Functor` / `Applicative` / `Foldable` instances + `foldl'`/`foldr`/`scanl`/`unfoldr`
  - Lazy infinite streams (`take`, `iterate`, `zipWith`, primes, Fibonacci, Hamming, Collatz)
  - `Data.Map.Strict` / `Data.Set` / `Data.List` algorithms (toposort, BFS, intervals, union-find)
  - Pure monadic parser combinators (`newtype Parser a`)
  - Expression & lambda-calculus evaluators / closures / environment substitution
  - Multi-file `import ModName` repos with parallel `code.load`
  - CLI (`System.Environment.getArgs`, stdin, stdout, stderr, exitWith)
  - Stateful host RPC (`Host.hs`: env/fs/kv/http)

Strictly sequential (`workers=1`, low RAM) with 100% 2x native determinism,
100% untraced-vs-traced semantic parity, and strict counterfactual divergence checks.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
_TRAINING_DIR = str(_REPO_ROOT / "training")
if _TRAINING_DIR not in sys.path:
    sys.path.insert(0, _TRAINING_DIR)

from tinker_multilang.execution import export_multilang_example  # noqa: E402

DEFAULT_OUT_DIR = _REPO_ROOT / "runs" / "wave16-typedfp-longpolyglot"


def _sha256(val: Any) -> str:
    txt = val if isinstance(val, str) else json.dumps(val, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(txt.encode("utf-8")).hexdigest()


def _json_compact(val: Any) -> str:
    return json.dumps(val, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def _final_sig(exported: dict[str, Any]) -> str:
    task = exported["task"]
    if task.get("executionKind") == "cli":
        return _json_compact({
            "cli": task.get("expectedCli"),
            "world": task.get("expectedFinalWorld"),
        })
    return _json_compact({
        "outcome": task.get("expectedOutcome"),
        "world": task.get("expectedFinalWorld"),
    })


def build_haskell_specs() -> list[dict[str, Any]]:
    specs: list[dict[str, Any]] = []
    pair_seq = 0
    task_seq = 0

    def add_pair(
        family: str,
        pair_kind: str,
        a: dict[str, Any],
        b: dict[str, Any],
        *,
        tier: int = 4,
        features: list[str] | None = None,
    ) -> None:
        nonlocal pair_seq, task_seq
        pair_seq += 1
        pid = f"wave16-haskell-pair:{pair_kind}:{pair_seq:03d}"
        base_feats = sorted(set(["haskell", "wave16", *(features or [])]))
        for role, item in (("base", a), ("counterfactual", b)):
            task_seq += 1
            slug = family.replace("wave16-haskell-", "")
            tid = item.get("id") or f"haskell-w16-{slug}-{task_seq:03d}"
            meta = {
                "track": "wave16-haskell",
                "language": "haskell",
                "pairId": pid,
                "pairRole": role,
                "pairKind": pair_kind,
                "tier": tier,
                "features": base_feats,
                **(item.get("metadata") or {}),
            }
            specs.append({
                **item,
                "id": tid,
                "family": family,
                "language": "haskell",
                "tier": tier,
                "features": base_feats,
                "metadata": meta,
            })

    # -------------------------------------------------------------------------
    # 1. Algebraic Expr ADT + Either Evaluator (2 pairs = 4)
    # -------------------------------------------------------------------------
    src_expr = """module Solution where

data Expr
  = Lit Int
  | Add Expr Expr
  | Mul Expr Expr
  | Div Expr Expr
  | Neg Expr
  deriving (Eq, Show)

evalExpr :: Expr -> Either String Int
evalExpr (Lit n) = Right n
evalExpr (Neg e) = negate <$> evalExpr e
evalExpr (Add a b) = (+) <$> evalExpr a <*> evalExpr b
evalExpr (Mul a b) = (*) <$> evalExpr a <*> evalExpr b
evalExpr (Div a b) = do
  x <- evalExpr a
  y <- evalExpr b
  if y == 0 then Left "div-by-zero" else Right (x `div` y)

runExpr :: Int -> Int -> Int -> Either String Int
runExpr a b mode
  | mode == 0 = evalExpr (Add (Mul (Lit a) (Lit b)) (Neg (Lit (a - b))))
  | mode == 1 = evalExpr (Div (Add (Lit (a * 10)) (Lit b)) (Lit (a - 4)))
  | otherwise = evalExpr (Mul (Add (Lit a) (Lit 3)) (Div (Lit (b * 5)) (Lit (a + 1))))
"""
    add_pair(
        "wave16-haskell-expr-adt",
        "expr-mode",
        {"entry": "runExpr", "args": [6, 5, 0], "source": src_expr},
        {"entry": "runExpr", "args": [6, 5, 2], "source": src_expr},
        features=["adt", "either-monad"],
    )
    add_pair(
        "wave16-haskell-expr-adt",
        "expr-divzero",
        {"entry": "runExpr", "args": [6, 12, 1], "source": src_expr},
        {"entry": "runExpr", "args": [4, 12, 1], "source": src_expr},
        features=["adt", "either-monad"],
    )

    # -------------------------------------------------------------------------
    # 2. Binary Search Tree ADT: Insert, Mirror, Range Sum (2 pairs = 4)
    # -------------------------------------------------------------------------
    src_bst = """module Solution where
import Data.List (foldl')

data Tree a = Empty | Node a (Tree a) (Tree a)
  deriving (Eq, Show)

insertBST :: Ord a => Tree a -> a -> Tree a
insertBST Empty x = Node x Empty Empty
insertBST t@(Node v l r) x
  | x < v     = Node v (insertBST l x) r
  | x > v     = Node v l (insertBST r x)
  | otherwise = t

rangeSum :: Tree Int -> Int -> Int -> Int
rangeSum Empty _ _ = 0
rangeSum (Node v l r) lo hi
  | v < lo    = rangeSum r lo hi
  | v > hi    = rangeSum l lo hi
  | otherwise = v + rangeSum l lo hi + rangeSum r lo hi

treeHeight :: Tree a -> Int
treeHeight Empty = 0
treeHeight (Node _ l r) = 1 + max (treeHeight l) (treeHeight r)

bstStats :: [Int] -> Int -> Int -> (Int, Int)
bstStats xs lo hi = (rangeSum tr lo hi, treeHeight tr)
  where tr = foldl' insertBST Empty xs
"""
    add_pair(
        "wave16-haskell-bst-tree",
        "bst-range",
        {"entry": "bstStats", "args": [[10, 5, 15, 3, 7, 18, 12], 5, 15], "source": src_bst},
        {"entry": "bstStats", "args": [[10, 5, 15, 3, 7, 18, 12], 8, 18], "source": src_bst},
        features=["adt", "tree", "foldl-prime"],
    )
    add_pair(
        "wave16-haskell-bst-tree",
        "bst-skew",
        {"entry": "bstStats", "args": [[8, 4, 12, 2, 6, 10, 14], 4, 12], "source": src_bst},
        {"entry": "bstStats", "args": [[2, 4, 6, 8, 10, 12, 14], 4, 12], "source": src_bst},
        features=["adt", "tree", "foldl-prime"],
    )

    # -------------------------------------------------------------------------
    # 3. Lazy Infinite Streams: Sieve of Eratosthenes & Fibonacci ZipWith (2 pairs = 4)
    # -------------------------------------------------------------------------
    src_streams = """module Solution where

fibs :: [Integer]
fibs = 0 : 1 : zipWith (+) fibs (tail fibs)

primes :: [Int]
primes = sieve [2..]
  where
    sieve (p:xs) = p : sieve [x | x <- xs, x `mod` p /= 0]
    sieve [] = []

streamSummary :: Int -> Int -> (Integer, Int, Int)
streamSummary k fibLim =
  let firstKPrimes = take k primes
      evenFibSum = sum [f | f <- takeWhile (<= fromIntegral fibLim) fibs, even f]
      primeSum = sum firstKPrimes
      lastPrime = last firstKPrimes
  in (evenFibSum, primeSum, lastPrime)
"""
    add_pair(
        "wave16-haskell-lazy-streams",
        "streams-k",
        {"entry": "streamSummary", "args": [8, 100], "source": src_streams},
        {"entry": "streamSummary", "args": [10, 100], "source": src_streams},
        features=["lazy-streams", "zipWith", "infinite-list"],
    )
    add_pair(
        "wave16-haskell-lazy-streams",
        "streams-fiblim",
        {"entry": "streamSummary", "args": [6, 50], "source": src_streams},
        {"entry": "streamSummary", "args": [6, 200], "source": src_streams},
        features=["lazy-streams", "zipWith", "infinite-list"],
    )

    # -------------------------------------------------------------------------
    # 4. Lazy Infinite Hamming Numbers (2^a * 3^b * 5^c) (2 pairs = 4)
    # -------------------------------------------------------------------------
    src_hamming = """module Solution where

mergeUniq :: Ord a => [a] -> [a] -> [a]
mergeUniq xs [] = xs
mergeUniq [] ys = ys
mergeUniq (x:xs) (y:ys)
  | x < y     = x : mergeUniq xs (y:ys)
  | x > y     = y : mergeUniq (x:xs) ys
  | otherwise = x : mergeUniq xs ys

hamming :: [Int]
hamming = 1 : mergeUniq (map (*2) hamming) (mergeUniq (map (*3) hamming) (map (*5) hamming))

hammingSlice :: Int -> Int -> [Int]
hammingSlice start count = take count (drop start hamming)
"""
    add_pair(
        "wave16-haskell-lazy-hamming",
        "hamming-slice1",
        {"entry": "hammingSlice", "args": [0, 10], "source": src_hamming},
        {"entry": "hammingSlice", "args": [5, 10], "source": src_hamming},
        tier=5,
        features=["lazy-streams", "corecursion"],
    )
    add_pair(
        "wave16-haskell-lazy-hamming",
        "hamming-slice2",
        {"entry": "hammingSlice", "args": [10, 6], "source": src_hamming},
        {"entry": "hammingSlice", "args": [12, 6], "source": src_hamming},
        tier=5,
        features=["lazy-streams", "corecursion"],
    )

    # -------------------------------------------------------------------------
    # 5. Pure Monadic Parser Combinators: Arithmetic Expression Parser (2 pairs = 4)
    # -------------------------------------------------------------------------
    src_parser = """module Solution where
import Data.Char (isDigit, isSpace)

newtype Parser a = Parser { runParser :: String -> Maybe (a, String) }

instance Functor Parser where
  fmap f (Parser p) = Parser $ \\s -> case p s of
    Nothing -> Nothing
    Just (a, r) -> Just (f a, r)

instance Applicative Parser where
  pure x = Parser $ \\s -> Just (x, s)
  (Parser pf) <*> (Parser pa) = Parser $ \\s -> case pf s of
    Nothing -> Nothing
    Just (f, r1) -> case pa r1 of
      Nothing -> Nothing
      Just (a, r2) -> Just (f a, r2)

instance Monad Parser where
  (Parser p) >>= f = Parser $ \\s -> case p s of
    Nothing -> Nothing
    Just (a, r) -> runParser (f a) r

alt :: Parser a -> Parser a -> Parser a
alt (Parser p1) (Parser p2) = Parser $ \\s -> case p1 s of
  Just res -> Just res
  Nothing -> p2 s

spaces :: Parser ()
spaces = Parser $ \\s -> Just ((), dropWhile isSpace s)

charP :: Char -> Parser Char
charP c = spaces >> Parser go
  where
    go (x:xs) | x == c = Just (c, xs)
    go _ = Nothing

intP :: Parser Int
intP = spaces >> Parser go
  where
    go s = case span isDigit s of
      ("", _) -> Nothing
      (ds, r) -> Just (read ds, r)

exprP :: Parser Int
exprP = termP >>= restAdd
  where
    restAdd acc =
      alt (do _ <- charP '+'; t <- termP; restAdd (acc + t))
      (alt (do _ <- charP '-'; t <- termP; restAdd (acc - t))
           (return acc))

termP :: Parser Int
termP = factorP >>= restMul
  where
    restMul acc =
      alt (do _ <- charP '*'; f <- factorP; restMul (acc * f))
          (return acc)

factorP :: Parser Int
factorP =
  alt (do _ <- charP '('; e <- exprP; _ <- charP ')'; return e)
      intP

parseAndEval :: String -> Either String Int
parseAndEval src =
  case runParser (exprP <* spaces) src of
    Just (v, "") -> Right v
    Just (_, remStr) -> Left ("trailing:" ++ remStr)
    Nothing -> Left "parse-error"
"""
    add_pair(
        "wave16-haskell-parser-comb",
        "parser-prec",
        {"entry": "parseAndEval", "args": ["3 + 4 * (10 - 6)"], "source": src_parser},
        {"entry": "parseAndEval", "args": ["(3 + 4) * 10 - 6"], "source": src_parser},
        tier=5,
        features=["parser-combinators", "monad", "applicative"],
    )
    add_pair(
        "wave16-haskell-parser-comb",
        "parser-err",
        {"entry": "parseAndEval", "args": ["20 - 5 - 3 + 2 * 4"], "source": src_parser},
        {"entry": "parseAndEval", "args": ["20 - (5 + 3"], "source": src_parser},
        tier=5,
        features=["parser-combinators", "monad", "applicative"],
    )

    # -------------------------------------------------------------------------
    # 6. Maybe / Either Monadic Validation Pipeline (2 pairs = 4)
    # -------------------------------------------------------------------------
    src_monad = """module Solution where
import qualified Data.Map.Strict as M

lookupNonEmpty :: String -> M.Map String String -> Either String String
lookupNonEmpty k m =
  case M.lookup k m of
    Nothing -> Left ("missing:" ++ k)
    Just "" -> Left ("empty:" ++ k)
    Just v  -> Right v

parsePosInt :: String -> String -> Either String Int
parsePosInt field s =
  case reads s of
    [(n, "")] | n > 0 -> Right n
    _ -> Left ("bad-int:" ++ field)

validateOrder :: M.Map String String -> Either String (String, Int)
validateOrder m = do
  sku <- lookupNonEmpty "sku" m
  qtyStr <- lookupNonEmpty "qty" m
  priceStr <- lookupNonEmpty "price" m
  qty <- parsePosInt "qty" qtyStr
  price <- parsePosInt "price" priceStr
  let subtotal = qty * price
  let finalTotal = if qty >= 5 then subtotal - (subtotal `div` 10) else subtotal
  return (sku, finalTotal)
"""
    add_pair(
        "wave16-haskell-monad-validate",
        "monad-discount",
        {"entry": "validateOrder", "args": [{"sku": "A1", "qty": "4", "price": "250"}], "source": src_monad},
        {"entry": "validateOrder", "args": [{"sku": "A1", "qty": "5", "price": "250"}], "source": src_monad},
        features=["either-monad", "do-notation", "data-map"],
    )
    add_pair(
        "wave16-haskell-monad-validate",
        "monad-shortcircuit",
        {"entry": "validateOrder", "args": [{"sku": "B2", "qty": "0", "price": "100"}], "source": src_monad},
        {"entry": "validateOrder", "args": [{"sku": "", "qty": "3", "price": "100"}], "source": src_monad},
        features=["either-monad", "do-notation", "data-map"],
    )

    # -------------------------------------------------------------------------
    # 7. Custom Functor / Foldable Rose Tree (2 pairs = 4)
    # -------------------------------------------------------------------------
    src_rose = """module Solution where
import Data.Foldable (foldl', toList)

data Rose a = Rose a [Rose a]
  deriving (Eq, Show)

instance Functor Rose where
  fmap f (Rose x cs) = Rose (f x) (map (fmap f) cs)

instance Foldable Rose where
  foldMap f (Rose x cs) = f x <> mconcat (map (foldMap f) cs)

roseDepth :: Rose a -> Int
roseDepth (Rose _ []) = 1
roseDepth (Rose _ cs) = 1 + maximum (map roseDepth cs)

runRose :: Int -> Int -> (Int, Int, [Int])
runRose scale bias =
  let tree = Rose 2 [Rose 3 [Rose 5 [], Rose 7 []], Rose 4 [Rose 6 []]]
      mapped = fmap (\\x -> x * scale + bias) tree
      total = foldl' (+) 0 mapped
  in (total, roseDepth mapped, toList mapped)
"""
    add_pair(
        "wave16-haskell-functor-foldable",
        "rose-scale",
        {"entry": "runRose", "args": [2, 1], "source": src_rose},
        {"entry": "runRose", "args": [3, -2], "source": src_rose},
        features=["functor", "foldable", "adt"],
    )
    add_pair(
        "wave16-haskell-functor-foldable",
        "rose-zero",
        {"entry": "runRose", "args": [1, 0], "source": src_rose},
        {"entry": "runRose", "args": [0, 5], "source": src_rose},
        features=["functor", "foldable", "adt"],
    )

    # -------------------------------------------------------------------------
    # 8. Data.Map.Strict & Data.Set: Kahn Topological Sort (2 pairs = 4)
    # -------------------------------------------------------------------------
    src_topo = """module Solution where
import Data.List (foldl')
import qualified Data.Map.Strict as M
import qualified Data.Set as S

topoSort :: [String] -> [(String, String)] -> Either String [String]
topoSort nodes edges = go initReady initInDeg []
  where
    adj :: M.Map String [String]
    adj = foldl' (\\m (u, v) -> M.insertWith (++) u [v] m) M.empty edges

    initInDeg :: M.Map String Int
    initInDeg =
      let base = M.fromList [(n, 0) | n <- nodes]
      in foldl' (\\m (_, v) -> M.insertWith (+) v 1 m) base edges

    initReady :: S.Set String
    initReady = S.fromList [n | (n, d) <- M.toList initInDeg, d == 0]

    go ready indeg acc =
      case S.minView ready of
        Nothing ->
          if length acc == length nodes
            then Right (reverse acc)
            else Left "cycle-detected"
        Just (u, ready') ->
          let nbs = M.findWithDefault [] u adj
              (indeg', ready'') = foldl' step (indeg, ready') nbs
              step (im, rd) v =
                let nd = M.findWithDefault 0 v im - 1
                    im' = M.insert v nd im
                    rd' = if nd == 0 then S.insert v rd else rd
                in (im', rd')
          in go ready'' indeg' (u : acc)
"""
    add_pair(
        "wave16-haskell-topo-sort",
        "topo-dag-vs-cycle",
        {"entry": "topoSort", "args": [["a", "b", "c", "d"], [["a", "b"], ["a", "c"], ["b", "d"], ["c", "d"]]], "source": src_topo},
        {"entry": "topoSort", "args": [["a", "b", "c", "d"], [["a", "b"], ["b", "c"], ["c", "a"], ["c", "d"]]], "source": src_topo},
        tier=5,
        features=["graph", "data-map", "data-set"],
    )
    add_pair(
        "wave16-haskell-topo-sort",
        "topo-lex-tiebreak",
        {"entry": "topoSort", "args": [["a", "b", "c", "d"], [["d", "b"], ["b", "a"]]], "source": src_topo},
        {"entry": "topoSort", "args": [["a", "b", "c", "d"], [["c", "a"], ["d", "b"]]], "source": src_topo},
        tier=5,
        features=["graph", "data-map", "data-set"],
    )

    # -------------------------------------------------------------------------
    # 9. Graph Shortest Path BFS with Data.Map & Data.Set (2 pairs = 4)
    # -------------------------------------------------------------------------
    src_bfs = """module Solution where
import Data.List (foldl')
import qualified Data.Map.Strict as M
import qualified Data.Set as S

bfsDist :: [(Int, Int)] -> Int -> Int -> Int
bfsDist edges src dst = go [(src, 0)] (S.singleton src)
  where
    adj = foldl' (\\m (u, v) -> M.insertWith (++) u [v] m) M.empty edges
    go [] _ = -1
    go ((u, d):q) vis
      | u == dst = d
      | otherwise =
          let nbs = [v | v <- M.findWithDefault [] u adj, not (S.member v vis)]
              vis' = foldl' (flip S.insert) vis nbs
              q' = q ++ [(v, d + 1) | v <- nbs]
          in go q' vis'
"""
    add_pair(
        "wave16-haskell-graph-bfs",
        "bfs-reach",
        {"entry": "bfsDist", "args": [[[0, 1], [0, 2], [1, 3], [2, 4], [4, 3], [3, 5]], 0, 5], "source": src_bfs},
        {"entry": "bfsDist", "args": [[[0, 1], [0, 2], [1, 3], [2, 4], [4, 3], [3, 5]], 4, 1], "source": src_bfs},
        features=["graph", "data-map", "data-set"],
    )
    add_pair(
        "wave16-haskell-graph-bfs",
        "bfs-pathlen",
        {"entry": "bfsDist", "args": [[[1, 2], [2, 3], [3, 4], [1, 4]], 1, 4], "source": src_bfs},
        {"entry": "bfsDist", "args": [[[1, 2], [2, 3], [3, 4]], 1, 4], "source": src_bfs},
        features=["graph", "data-map", "data-set"],
    )

    # -------------------------------------------------------------------------
    # 10. Untyped Lambda-Calculus Environment Closure Evaluator (2 pairs = 4)
    # -------------------------------------------------------------------------
    src_lam = """module Solution where
import qualified Data.Map.Strict as M

data Term
  = TInt Int
  | TVar String
  | TAdd Term Term
  | TLam String Term
  | TApp Term Term
  deriving (Eq, Show)

data Val
  = VInt Int
  | VClos String Term (M.Map String Val)
  deriving (Eq, Show)

eval :: M.Map String Val -> Term -> Either String Val
eval _ (TInt n) = Right (VInt n)
eval env (TVar x) = maybe (Left ("unbound:" ++ x)) Right (M.lookup x env)
eval env (TAdd a b) = do
  va <- eval env a
  vb <- eval env b
  case (va, vb) of
    (VInt x, VInt y) -> Right (VInt (x + y))
    _ -> Left "add-non-int"
eval env (TLam x body) = Right (VClos x body env)
eval env (TApp fn arg) = do
  vf <- eval env fn
  va <- eval env arg
  case vf of
    VClos x body cenv -> eval (M.insert x va cenv) body
    _ -> Left "apply-non-fn"

runClosure :: Int -> Int -> Bool -> Either String Int
runClosure outer inner shadow =
  let prog =
        if shadow
          then TApp (TApp (TLam "x" (TLam "x" (TAdd (TVar "x") (TInt 1)))) (TInt outer)) (TInt inner)
          else TApp (TApp (TLam "x" (TLam "y" (TAdd (TVar "x") (TVar "y")))) (TInt outer)) (TInt inner)
  in case eval M.empty prog of
       Right (VInt n) -> Right n
       Right _ -> Left "closure-result"
       Left err -> Left err
"""
    add_pair(
        "wave16-haskell-lambda-closures",
        "lam-shadow",
        {"entry": "runClosure", "args": [10, 7, False], "source": src_lam},
        {"entry": "runClosure", "args": [10, 7, True], "source": src_lam},
        tier=5,
        features=["lambda-calculus", "closures", "adt"],
    )
    add_pair(
        "wave16-haskell-lambda-closures",
        "lam-values",
        {"entry": "runClosure", "args": [25, -4, False], "source": src_lam},
        {"entry": "runClosure", "args": [25, -4, True], "source": src_lam},
        tier=5,
        features=["lambda-calculus", "closures", "adt"],
    )

    # -------------------------------------------------------------------------
    # 11. Scanl / Foldl' / Unfoldr Financial Running Balance & Max Drawdown (2 pairs = 4)
    # -------------------------------------------------------------------------
    src_scan = """module Solution where
import Data.List (foldl', unfoldr)

drawdownStats :: Int -> [Int] -> (Int, Int, Int)
drawdownStats start deltas =
  let curve = scanl (+) start deltas
      step (peak, maxDd) val =
        let peak' = max peak val
            dd = peak' - val
        in (peak', max maxDd dd)
      (finalPeak, worstDd) = foldl' step (start, 0) curve
  in (last curve, finalPeak, worstDd)

halvingSteps :: Int -> [Int]
halvingSteps = unfoldr go
  where
    go n | n <= 0    = Nothing
         | even n    = Just (n, n `div` 2)
         | otherwise = Just (n, (n - 1) `div` 2)
"""
    add_pair(
        "wave16-haskell-scanl-drawdown",
        "scanl-dd",
        {"entry": "drawdownStats", "args": [100, [20, -35, 10, 50, -40, 15]], "source": src_scan},
        {"entry": "drawdownStats", "args": [100, [20, -10, 10, 50, -65, 15]], "source": src_scan},
        features=["scanl", "foldl-prime", "unfoldr"],
    )
    add_pair(
        "wave16-haskell-scanl-drawdown",
        "unfoldr-halving",
        {"entry": "halvingSteps", "args": [29], "source": src_scan},
        {"entry": "halvingSteps", "args": [32], "source": src_scan},
        features=["scanl", "foldl-prime", "unfoldr"],
    )

    # -------------------------------------------------------------------------
    # 12. Pure State Machine (Traffic / Order Lifecycle FSM) (2 pairs = 4)
    # -------------------------------------------------------------------------
    src_fsm = """module Solution where
import Data.List (foldl')

data OrderState = Draft | Paid | Shipped | Cancelled | Refunded
  deriving (Eq, Show)

stepOrder :: OrderState -> String -> Either String OrderState
stepOrder Draft "pay" = Right Paid
stepOrder Draft "cancel" = Right Cancelled
stepOrder Paid "ship" = Right Shipped
stepOrder Paid "refund" = Right Refunded
stepOrder Shipped "refund" = Right Refunded
stepOrder st ev = Left ("invalid:" ++ show st ++ ":" ++ ev)

replayOrder :: [String] -> Either String String
replayOrder events = show <$> foldl' go (Right Draft) events
  where
    go (Left err) _ = Left err
    go (Right st) ev = stepOrder st ev
"""
    add_pair(
        "wave16-haskell-order-fsm",
        "fsm-valid-vs-invalid",
        {"entry": "replayOrder", "args": [["pay", "ship", "refund"]], "source": src_fsm},
        {"entry": "replayOrder", "args": [["pay", "cancel", "ship"]], "source": src_fsm},
        features=["adt", "fsm", "either-monad"],
    )
    add_pair(
        "wave16-haskell-order-fsm",
        "fsm-draft-cancel",
        {"entry": "replayOrder", "args": [["cancel"]], "source": src_fsm},
        {"entry": "replayOrder", "args": [["cancel", "pay"]], "source": src_fsm},
        features=["adt", "fsm", "either-monad"],
    )

    # -------------------------------------------------------------------------
    # 13. Interval Merging & Gap Sum (2 pairs = 4)
    # -------------------------------------------------------------------------
    src_iv = """module Solution where
import Data.List (foldl', sort)

mergeIntervals :: [(Int, Int)] -> [(Int, Int)]
mergeIntervals [] = []
mergeIntervals raw = reverse (foldl' step [head sorted] (tail sorted))
  where
    sorted = sort raw
    step acc@((a, b):rest) (c, d)
      | c <= b    = (a, max b d) : rest
      | otherwise = (c, d) : acc
    step [] p = [p]

intervalSummary :: [(Int, Int)] -> ([(Int, Int)], Int)
intervalSummary raw =
  let merged = mergeIntervals raw
      covered = sum [b - a | (a, b) <- merged]
  in (merged, covered)
"""
    add_pair(
        "wave16-haskell-intervals",
        "iv-overlap",
        {"entry": "intervalSummary", "args": [[[5, 9], [1, 4], [4, 6], [12, 15]]], "source": src_iv},
        {"entry": "intervalSummary", "args": [[[5, 9], [1, 3], [4, 6], [12, 15]]], "source": src_iv},
        features=["data-list", "foldl-prime", "tuples"],
    )
    add_pair(
        "wave16-haskell-intervals",
        "iv-contained",
        {"entry": "intervalSummary", "args": [[[2, 10], [3, 5], [7, 9], [10, 14]]], "source": src_iv},
        {"entry": "intervalSummary", "args": [[[2, 8], [3, 5], [9, 11], [12, 14]]], "source": src_iv},
        features=["data-list", "foldl-prime", "tuples"],
    )

    # -------------------------------------------------------------------------
    # 14. Pure Functional Zipper over Lists (2 pairs = 4)
    # -------------------------------------------------------------------------
    src_zip = """module Solution where
import Data.List (foldl')

data Zipper a = Zipper [a] [a]
  deriving (Eq, Show)

applyOp :: Zipper Int -> (String, Int) -> Zipper Int
applyOp (Zipper ls (r:rs)) ("R", _) = Zipper (r:ls) rs
applyOp (Zipper (l:ls) rs) ("L", _) = Zipper ls (l:rs)
applyOp (Zipper ls rs) ("INS", v)   = Zipper (v:ls) rs
applyOp (Zipper (_:ls) rs) ("DEL", _) = Zipper ls rs
applyOp z _ = z

runZipper :: [Int] -> [(String, Int)] -> [Int]
runZipper initXs ops =
  let Zipper ls rs = foldl' applyOp (Zipper [] initXs) ops
  in reverse ls ++ rs
"""
    add_pair(
        "wave16-haskell-zipper",
        "zip-edits",
        {"entry": "runZipper", "args": [[1, 2, 3, 4], [["R", 0], ["R", 0], ["INS", 9], ["L", 0], ["DEL", 0]]], "source": src_zip},
        {"entry": "runZipper", "args": [[1, 2, 3, 4], [["R", 0], ["DEL", 0], ["R", 0], ["INS", 9]]], "source": src_zip},
        features=["adt", "zipper", "pattern-match"],
    )
    add_pair(
        "wave16-haskell-zipper",
        "zip-bounds",
        {"entry": "runZipper", "args": [[7, 8], [["L", 0], ["DEL", 0], ["INS", 1], ["R", 0], ["INS", 2]]], "source": src_zip},
        {"entry": "runZipper", "args": [[7, 8], [["R", 0], ["R", 0], ["R", 0], ["DEL", 0], ["INS", 3]]], "source": src_zip},
        features=["adt", "zipper", "pattern-match"],
    )

    # -------------------------------------------------------------------------
    # 15. Functional Union-Find / Connected Components (2 pairs = 4)
    # -------------------------------------------------------------------------
    src_uf = """module Solution where
import Data.List (foldl', sort)
import qualified Data.Map.Strict as M

findRoot :: M.Map Int Int -> Int -> Int
findRoot parent x =
  case M.lookup x parent of
    Just p | p /= x -> findRoot parent p
    _ -> x

unionNodes :: M.Map Int Int -> (Int, Int) -> M.Map Int Int
unionNodes parent (a, b) =
  let ra = findRoot parent a
      rb = findRoot parent b
  in if ra == rb then parent else M.insert (max ra rb) (min ra rb) parent

componentSizes :: Int -> [(Int, Int)] -> [Int]
componentSizes n edges =
  let initP = M.fromList [(i, i) | i <- [0..n-1]]
      finalP = foldl' unionNodes initP edges
      counts = foldl' (\\m i -> M.insertWith (+) (findRoot finalP i) 1 m) M.empty [0..n-1]
  in sort (M.elems counts)
"""
    add_pair(
        "wave16-haskell-union-find",
        "uf-merge",
        {"entry": "componentSizes", "args": [6, [[0, 1], [1, 2], [3, 4]]], "source": src_uf},
        {"entry": "componentSizes", "args": [6, [[0, 1], [1, 2], [2, 3], [3, 4]]], "source": src_uf},
        features=["data-map", "graph", "recursion"],
    )
    add_pair(
        "wave16-haskell-union-find",
        "uf-redundant",
        {"entry": "componentSizes", "args": [5, [[0, 2], [2, 4], [0, 4]]], "source": src_uf},
        {"entry": "componentSizes", "args": [5, [[0, 2], [2, 4], [1, 3]]], "source": src_uf},
        features=["data-map", "graph", "recursion"],
    )

    # -------------------------------------------------------------------------
    # 16. Run-Length Encoding & GroupBy with Data.List.group (2 pairs = 4)
    # -------------------------------------------------------------------------
    src_rle = """module Solution where
import Data.List (group)

rleEncode :: String -> [(String, Int)]
rleEncode s = [([head g], length g) | g <- group s]

rleWeight :: String -> Int
rleWeight s = sum [if n >= 3 then n * 2 else n | (_, n) <- rleEncode s]
"""
    add_pair(
        "wave16-haskell-list-group-rle",
        "rle-runs",
        {"entry": "rleEncode", "args": ["aaabbcdddd"], "source": src_rle},
        {"entry": "rleEncode", "args": ["aabbbccdd"], "source": src_rle},
        features=["data-list", "list-comprehension"],
    )
    add_pair(
        "wave16-haskell-list-group-rle",
        "rle-weight",
        {"entry": "rleWeight", "args": ["aaabbcdddd"], "source": src_rle},
        {"entry": "rleWeight", "args": ["aabbccdd"], "source": src_rle},
        features=["data-list", "list-comprehension"],
    )

    # -------------------------------------------------------------------------
    # 17. Inverted Index & Boolean Query Intersection with Data.Set (2 pairs = 4)
    # -------------------------------------------------------------------------
    src_inv = """module Solution where
import Data.Char (toLower)
import Data.List (foldl')
import qualified Data.Map.Strict as M
import qualified Data.Set as S

buildIndex :: [(Int, String)] -> M.Map String (S.Set Int)
buildIndex docs = foldl' addDoc M.empty docs
  where
    addDoc m (docId, text) =
      let ws = map (map toLower) (words text)
      in foldl' (\\acc w -> M.insertWith S.union w (S.singleton docId) acc) m ws

queryAnd :: [(Int, String)] -> [String] -> [Int]
queryAnd _ [] = []
queryAnd docs terms =
  let idx = buildIndex docs
      sets = [M.findWithDefault S.empty (map toLower t) idx | t <- terms]
  in S.toAscList (foldl1 S.intersection sets)
"""
    docs_sample = [
        [1, "Haskell lazy functional types"],
        [2, "Racket typed functional macros"],
        [3, "Haskell strict map types monad"],
        [4, "Rust ownership systems types"],
    ]
    add_pair(
        "wave16-haskell-inverted-index",
        "inv-and",
        {"entry": "queryAnd", "args": [docs_sample, ["Haskell", "types"]], "source": src_inv},
        {"entry": "queryAnd", "args": [docs_sample, ["functional", "types"]], "source": src_inv},
        features=["data-map", "data-set", "string-processing"],
    )
    add_pair(
        "wave16-haskell-inverted-index",
        "inv-empty",
        {"entry": "queryAnd", "args": [docs_sample, ["types", "monad"]], "source": src_inv},
        {"entry": "queryAnd", "args": [docs_sample, ["macros", "monad"]], "source": src_inv},
        features=["data-map", "data-set", "string-processing"],
    )

    # -------------------------------------------------------------------------
    # 18. Pure Functional Merge Sort with Inversion Count (2 pairs = 4)
    # -------------------------------------------------------------------------
    src_invcount = """module Solution where

mergeCount :: [Int] -> [Int] -> ([Int], Int)
mergeCount xs [] = (xs, 0)
mergeCount [] ys = (ys, 0)
mergeCount l@(x:xs) r@(y:ys)
  | x <= y =
      let (m, c) = mergeCount xs r
      in (x : m, c)
  | otherwise =
      let (m, c) = mergeCount l ys
      in (y : m, c + length l)

sortCount :: [Int] -> ([Int], Int)
sortCount xs
  | length xs <= 1 = (xs, 0)
  | otherwise =
      let mid = length xs `div` 2
          (ls, lc) = sortCount (take mid xs)
          (rs, rc) = sortCount (drop mid xs)
          (ms, mc) = mergeCount ls rs
      in (ms, lc + rc + mc)
"""
    add_pair(
        "wave16-haskell-merge-inversions",
        "msort-perm",
        {"entry": "sortCount", "args": [[4, 1, 3, 2, 5]], "source": src_invcount},
        {"entry": "sortCount", "args": [[5, 4, 3, 2, 1]], "source": src_invcount},
        tier=5,
        features=["divide-and-conquer", "recursion", "as-patterns"],
    )
    add_pair(
        "wave16-haskell-merge-inversions",
        "msort-dups",
        {"entry": "sortCount", "args": [[3, 1, 2, 1, 3]], "source": src_invcount},
        {"entry": "sortCount", "args": [[1, 1, 2, 3, 3]], "source": src_invcount},
        tier=5,
        features=["divide-and-conquer", "recursion", "as-patterns"],
    )

    # -------------------------------------------------------------------------
    # 19. Pure Functional Dynamic Programming: 0/1 Knapsack via Map (2 pairs = 4)
    # -------------------------------------------------------------------------
    src_knap = """module Solution where
import Data.List (foldl')
import qualified Data.Map.Strict as M

knapsack :: Int -> [(Int, Int)] -> Int
knapsack cap items = maximum (0 : M.elems finalMap)
  where
    initMap = M.singleton 0 0
    step dp (w, v) =
      let updates = [(cw + w, cv + v) | (cw, cv) <- M.toList dp, cw + w <= cap]
      in foldl' (\\m (nw, nv) -> M.insertWith max nw nv m) dp updates
    finalMap = foldl' step initMap items
"""
    add_pair(
        "wave16-haskell-dp-knapsack",
        "knap-cap",
        {"entry": "knapsack", "args": [7, [[3, 4], [4, 5], [2, 3], [5, 7]]], "source": src_knap},
        {"entry": "knapsack", "args": [9, [[3, 4], [4, 5], [2, 3], [5, 7]]], "source": src_knap},
        tier=5,
        features=["dp", "data-map", "foldl-prime"],
    )
    add_pair(
        "wave16-haskell-dp-knapsack",
        "knap-items",
        {"entry": "knapsack", "args": [6, [[2, 3], [3, 4], [4, 6]]], "source": src_knap},
        {"entry": "knapsack", "args": [6, [[2, 3], [3, 5], [4, 6]]], "source": src_knap},
        tier=5,
        features=["dp", "data-map", "foldl-prime"],
    )

    # -------------------------------------------------------------------------
    # 20. Polynomial Derivative & Horner Evaluation (2 pairs = 4)
    # -------------------------------------------------------------------------
    src_poly = """module Solution where
import Data.List (foldl')

deriv :: [Int] -> [Int]
deriv [] = []
deriv (_:cs) = zipWith (*) [1..] cs

evalHorner :: [Int] -> Int -> Int
evalHorner coeffs x = foldr (\\c acc -> c + x * acc) 0 coeffs

polyReport :: [Int] -> Int -> (Int, Int, [Int])
polyReport coeffs x =
  let d = deriv coeffs
  in (evalHorner coeffs x, evalHorner d x, d)
"""
    add_pair(
        "wave16-haskell-polynomial",
        "poly-x",
        {"entry": "polyReport", "args": [[3, -2, 4, 1], 2], "source": src_poly},
        {"entry": "polyReport", "args": [[3, -2, 4, 1], 3], "source": src_poly},
        features=["foldr", "zipWith", "math"],
    )
    add_pair(
        "wave16-haskell-polynomial",
        "poly-coeffs",
        {"entry": "polyReport", "args": [[5, 0, -3, 2], -2], "source": src_poly},
        {"entry": "polyReport", "args": [[5, 1, -3, 2], -2], "source": src_poly},
        features=["foldr", "zipWith", "math"],
    )

    # -------------------------------------------------------------------------
    # 21. Propositional Formula NNF Simplifier & Evaluator (2 pairs = 4)
    # -------------------------------------------------------------------------
    src_prop = """module Solution where
import qualified Data.Map.Strict as M

data Prop
  = PVar String
  | PNot Prop
  | PAnd Prop Prop
  | POr Prop Prop
  deriving (Eq, Show)

toNNF :: Prop -> Prop
toNNF p@(PVar _) = p
toNNF (PAnd a b) = PAnd (toNNF a) (toNNF b)
toNNF (POr a b) = POr (toNNF a) (toNNF b)
toNNF p@(PNot (PVar _)) = p
toNNF (PNot (PNot x)) = toNNF x
toNNF (PNot (PAnd a b)) = POr (toNNF (PNot a)) (toNNF (PNot b))
toNNF (PNot (POr a b)) = PAnd (toNNF (PNot a)) (toNNF (PNot b))

evalProp :: M.Map String Bool -> Prop -> Bool
evalProp env (PVar k) = M.findWithDefault False k env
evalProp env (PNot x) = not (evalProp env x)
evalProp env (PAnd a b) = evalProp env a && evalProp env b
evalProp env (POr a b) = evalProp env a || evalProp env b

countNots :: Prop -> Int
countNots (PVar _) = 0
countNots (PNot x) = 1 + countNots x
countNots (PAnd a b) = countNots a + countNots b
countNots (POr a b) = countNots a + countNots b

checkNNF :: Bool -> Bool -> Bool -> (Bool, Bool, Int)
checkNNF p q r =
  let env = M.fromList [("p", p), ("q", q), ("r", r)]
      f = PNot (PAnd (POr (PVar "p") (PNot (PVar "q"))) (PNot (PVar "r")))
      nf = toNNF f
  in (evalProp env f, evalProp env nf, countNots nf)
"""
    add_pair(
        "wave16-haskell-prop-nnf",
        "nnf-eval1",
        {"entry": "checkNNF", "args": [True, False, False], "source": src_prop},
        {"entry": "checkNNF", "args": [True, False, True], "source": src_prop},
        features=["adt", "pattern-match", "recursion"],
    )
    add_pair(
        "wave16-haskell-prop-nnf",
        "nnf-eval2",
        {"entry": "checkNNF", "args": [False, True, False], "source": src_prop},
        {"entry": "checkNNF", "args": [False, False, False], "source": src_prop},
        features=["adt", "pattern-match", "recursion"],
    )

    # -------------------------------------------------------------------------
    # 22. Pure Stack Bytecode VM with Either Underflow Errors (2 pairs = 4)
    # -------------------------------------------------------------------------
    src_vm = """module Solution where
import Control.Monad (foldM)

data Instr = IPush Int | IAdd | ISub | IDup | ISwap
  deriving (Eq, Show)

stepVM :: [Int] -> Instr -> Either String [Int]
stepVM stk (IPush n) = Right (n : stk)
stepVM (a:stk) IDup = Right (a : a : stk)
stepVM (a:b:stk) ISwap = Right (b : a : stk)
stepVM (a:b:stk) IAdd = Right ((b + a) : stk)
stepVM (a:b:stk) ISub = Right ((b - a) : stk)
stepVM _ op = Left ("underflow:" ++ show op)

runProg :: Int -> Int -> Int -> Either String [Int]
runProg a b mode
  | mode == 0 = foldM stepVM [] [IPush a, IPush b, IDup, IAdd, ISub]
  | mode == 1 = foldM stepVM [] [IPush a, IPush b, ISwap, IDup, IAdd, ISub]
  | otherwise = foldM stepVM [] [IPush a, ISub]
"""
    add_pair(
        "wave16-haskell-stack-vm",
        "vm-swap",
        {"entry": "runProg", "args": [12, 4, 0], "source": src_vm},
        {"entry": "runProg", "args": [12, 4, 1], "source": src_vm},
        features=["adt", "foldM", "either-monad"],
    )
    add_pair(
        "wave16-haskell-stack-vm",
        "vm-underflow",
        {"entry": "runProg", "args": [9, 3, 0], "source": src_vm},
        {"entry": "runProg", "args": [9, 3, 2], "source": src_vm},
        features=["adt", "foldM", "either-monad"],
    )

    # -------------------------------------------------------------------------
    # 23. Collatz Lazy Iterate & Longest Chain (2 pairs = 4)
    # -------------------------------------------------------------------------
    src_collatz = """module Solution where
import Data.List (foldl')

collatzNext :: Int -> Int
collatzNext n
  | even n    = n `div` 2
  | otherwise = 3 * n + 1

collatzLen :: Int -> Int
collatzLen n = length (takeWhile (/= 1) (iterate collatzNext n)) + 1

longestCollatz :: Int -> Int -> (Int, Int)
longestCollatz lo hi = foldl' pick (lo, collatzLen lo) [lo+1..hi]
  where
    pick best@(_, bl) k =
      let kl = collatzLen k
      in if kl > bl then (k, kl) else best
"""
    add_pair(
        "wave16-haskell-collatz-iterate",
        "collatz-range1",
        {"entry": "longestCollatz", "args": [1, 12], "source": src_collatz},
        {"entry": "longestCollatz", "args": [1, 20], "source": src_collatz},
        features=["lazy-streams", "iterate", "foldl-prime"],
    )
    add_pair(
        "wave16-haskell-collatz-iterate",
        "collatz-range2",
        {"entry": "longestCollatz", "args": [10, 18], "source": src_collatz},
        {"entry": "longestCollatz", "args": [19, 27], "source": src_collatz},
        features=["lazy-streams", "iterate", "foldl-prime"],
    )

    # -------------------------------------------------------------------------
    # 24. Exception / Partial Function Error Handling (2 pairs = 4)
    # -------------------------------------------------------------------------
    src_err = """module Solution where

checkedRatio :: Int -> Int -> Int
checkedRatio num den
  | den == 0  = error "zero denominator"
  | den < 0   = error "negative denominator"
  | otherwise = (num * 100) `div` den
"""
    add_pair(
        "wave16-haskell-exceptions",
        "exn-divzero",
        {"entry": "checkedRatio", "args": [35, 7], "source": src_err},
        {"entry": "checkedRatio", "args": [35, 0], "source": src_err},
        features=["exception", "guards"],
    )
    add_pair(
        "wave16-haskell-exceptions",
        "exn-negden",
        {"entry": "checkedRatio", "args": [18, 4], "source": src_err},
        {"entry": "checkedRatio", "args": [18, -4], "source": src_err},
        features=["exception", "guards"],
    )

    # -------------------------------------------------------------------------
    # 25. Multi-File Haskell Repo: Billing & Discount Calculator (2 pairs = 4)
    # -------------------------------------------------------------------------
    mf_bill_types = """module Types where

data Item = Item
  { itemSku :: String
  , itemQty :: Int
  , itemCents :: Int
  } deriving (Eq, Show)

lineTotal :: Item -> Int
lineTotal it = itemQty it * itemCents it
"""
    mf_bill_promo = """module Promo where
import Types (Item(..), lineTotal)

applyDiscount :: Int -> Int -> Item -> Int
applyDiscount minQty pct it =
  let base = lineTotal it
  in if itemQty it >= minQty
       then base - (base * pct) `div` 100
       else base
"""
    mf_bill_main = """module Solution where
import Types (Item(..))
import Promo (applyDiscount)

checkoutTotal :: [(String, Int, Int)] -> Int -> Int -> Int
checkoutTotal rawItems minQty pct =
  sum [applyDiscount minQty pct (Item s q c) | (s, q, c) <- rawItems]
"""
    add_pair(
        "wave16-haskell-mf-billing",
        "mf-bill-threshold",
        {
            "entry": "checkoutTotal",
            "entryFile": "Solution.hs",
            "files": {"Solution.hs": mf_bill_main, "Types.hs": mf_bill_types, "Promo.hs": mf_bill_promo},
            "args": [[["A", 3, 400], ["B", 2, 700], ["C", 5, 200]], 3, 10],
            "codeLoadPlan": [{"path": "Types.hs"}, {"path": "Promo.hs"}],
        },
        {
            "entry": "checkoutTotal",
            "entryFile": "Solution.hs",
            "files": {"Solution.hs": mf_bill_main, "Types.hs": mf_bill_types, "Promo.hs": mf_bill_promo},
            "args": [[["A", 3, 400], ["B", 2, 700], ["C", 5, 200]], 4, 25],
            "codeLoadPlan": [{"path": "Types.hs"}, {"path": "Promo.hs"}],
        },
        tier=5,
        features=["multifile", "parallel-code-load"],
    )
    add_pair(
        "wave16-haskell-mf-billing",
        "mf-bill-qty",
        {
            "entry": "checkoutTotal",
            "entryFile": "Solution.hs",
            "files": {"Solution.hs": mf_bill_main, "Types.hs": mf_bill_types, "Promo.hs": mf_bill_promo},
            "args": [[["X", 2, 1000], ["Y", 6, 300]], 2, 15],
            "codeLoadPlan": [{"path": "Types.hs"}, {"path": "Promo.hs"}],
        },
        {
            "entry": "checkoutTotal",
            "entryFile": "Solution.hs",
            "files": {"Solution.hs": mf_bill_main, "Types.hs": mf_bill_types, "Promo.hs": mf_bill_promo},
            "args": [[["X", 1, 1000], ["Y", 6, 300]], 2, 15],
            "codeLoadPlan": [{"path": "Types.hs"}, {"path": "Promo.hs"}],
        },
        tier=5,
        features=["multifile", "parallel-code-load"],
    )

    # -------------------------------------------------------------------------
    # 26. Multi-File Haskell Repo: RBAC Policy Engine (2 pairs = 4)
    # -------------------------------------------------------------------------
    mf_rbac_model = """module Model where

data Request = Request
  { reqRole :: String
  , reqLevel :: Int
  , reqAction :: String
  } deriving (Eq, Show)

data Rule = Rule
  { ruleRole :: String
  , ruleMinLevel :: Int
  , ruleEffect :: String
  } deriving (Eq, Show)
"""
    mf_rbac_eval = """module PolicyEval where
import Model (Request(..), Rule(..))

matchRule :: Request -> Rule -> Maybe String
matchRule req rule
  | (ruleRole rule == "*" || ruleRole rule == reqRole req)
    && reqLevel req >= ruleMinLevel rule = Just (ruleEffect rule)
  | otherwise = Nothing

decide :: Request -> [Rule] -> String
decide _ [] = "deny"
decide req (r:rs) =
  case matchRule req r of
    Just eff -> eff
    Nothing -> decide req rs
"""
    mf_rbac_main = """module Solution where
import Model (Request(..), Rule(..))
import PolicyEval (decide)

evaluateAccess :: String -> Int -> String -> String
evaluateAccess role lvl action =
  let rules =
        [ Rule "banned" 0 "deny"
        , Rule "admin" 5 "allow"
        , Rule "editor" 3 (if action == "delete" then "deny" else "allow")
        , Rule "*" 10 "allow"
        ]
  in decide (Request role lvl action) rules
"""
    add_pair(
        "wave16-haskell-mf-rbac",
        "mf-rbac-editor",
        {
            "entry": "evaluateAccess",
            "entryFile": "Solution.hs",
            "files": {"Solution.hs": mf_rbac_main, "Model.hs": mf_rbac_model, "PolicyEval.hs": mf_rbac_eval},
            "args": ["editor", 4, "write"],
            "codeLoadPlan": [{"path": "Model.hs"}, {"path": "PolicyEval.hs"}],
        },
        {
            "entry": "evaluateAccess",
            "entryFile": "Solution.hs",
            "files": {"Solution.hs": mf_rbac_main, "Model.hs": mf_rbac_model, "PolicyEval.hs": mf_rbac_eval},
            "args": ["editor", 4, "delete"],
            "codeLoadPlan": [{"path": "Model.hs"}, {"path": "PolicyEval.hs"}],
        },
        tier=5,
        features=["multifile", "parallel-code-load"],
    )
    add_pair(
        "wave16-haskell-mf-rbac",
        "mf-rbac-wild",
        {
            "entry": "evaluateAccess",
            "entryFile": "Solution.hs",
            "files": {"Solution.hs": mf_rbac_main, "Model.hs": mf_rbac_model, "PolicyEval.hs": mf_rbac_eval},
            "args": ["guest", 10, "read"],
            "codeLoadPlan": [{"path": "Model.hs"}, {"path": "PolicyEval.hs"}],
        },
        {
            "entry": "evaluateAccess",
            "entryFile": "Solution.hs",
            "files": {"Solution.hs": mf_rbac_main, "Model.hs": mf_rbac_model, "PolicyEval.hs": mf_rbac_eval},
            "args": ["banned", 12, "read"],
            "codeLoadPlan": [{"path": "Model.hs"}, {"path": "PolicyEval.hs"}],
        },
        tier=5,
        features=["multifile", "parallel-code-load"],
    )

    # -------------------------------------------------------------------------
    # 27. CLI Haskell: CSV Column Aggregator (2 pairs = 4)
    # -------------------------------------------------------------------------
    src_cli_csv = """module Main where
import Data.List (foldl')
import qualified Data.Map.Strict as M
import System.Environment (getArgs)
import System.Exit (ExitCode(..), exitWith)
import System.IO (hPutStrLn, stderr)

splitComma :: String -> (String, String)
splitComma s =
  case break (== ',') s of
    (k, ',':v) -> (k, v)
    (k, _)     -> (k, "0")

main :: IO ()
main = do
  args <- getArgs
  let mode = case args of (m:_) -> m; [] -> "sum"
  raw <- getContents
  let pairs = [splitComma ln | ln <- lines raw, not (null ln)]
  let combine = case mode of
        "sum" -> (+)
        "max" -> max
        _     -> (+)
  if mode /= "sum" && mode /= "max"
    then do
      hPutStrLn stderr ("unknown mode: " ++ mode)
      exitWith (ExitFailure 2)
    else do
      let agg = foldl' (\\m (k, vs) -> M.insertWith combine k (read vs :: Int) m) M.empty pairs
      mapM_ (\\(k, v) -> putStrLn (k ++ "=" ++ show v)) (M.toAscList agg)
"""
    add_pair(
        "wave16-haskell-cli-csv",
        "cli-sum-vs-max",
        {"executionKind": "cli", "argv": ["sum"], "stdin": "eng,12\nops,5\neng,8\nops,9\n", "source": src_cli_csv},
        {"executionKind": "cli", "argv": ["max"], "stdin": "eng,12\nops,5\neng,8\nops,9\n", "source": src_cli_csv},
        features=["cli", "data-map"],
    )
    add_pair(
        "wave16-haskell-cli-csv",
        "cli-bad-mode",
        {"executionKind": "cli", "argv": ["sum"], "stdin": "a,3\na,7\nb,4\n", "source": src_cli_csv},
        {"executionKind": "cli", "argv": ["avg"], "stdin": "a,3\na,7\nb,4\n", "source": src_cli_csv},
        features=["cli", "exit-code"],
    )

    # -------------------------------------------------------------------------
    # 28. CLI Haskell: Log Alert Counter with ExitCode (2 pairs = 4)
    # -------------------------------------------------------------------------
    src_cli_log = """module Main where
import Data.List (isPrefixOf)
import System.Environment (getArgs)
import System.Exit (ExitCode(..), exitWith)
import System.IO (hPutStrLn, stderr)

main :: IO ()
main = do
  args <- getArgs
  let limit = case args of (s:_) -> read s :: Int; [] -> 1
  raw <- getContents
  let ls = lines raw
      errs = length (filter ("ERROR:" `isPrefixOf`) ls)
      warns = length (filter ("WARN:" `isPrefixOf`) ls)
  putStrLn ("errors=" ++ show errs ++ " warns=" ++ show warns)
  if errs > limit
    then do
      hPutStrLn stderr ("threshold exceeded (" ++ show errs ++ " > " ++ show limit ++ ")")
      exitWith (ExitFailure 1)
    else return ()
"""
    add_pair(
        "wave16-haskell-cli-log",
        "cli-log-threshold",
        {"executionKind": "cli", "argv": ["2"], "stdin": "INFO:boot\nWARN:disk\nERROR:db\nERROR:net\n", "source": src_cli_log},
        {"executionKind": "cli", "argv": ["1"], "stdin": "INFO:boot\nWARN:disk\nERROR:db\nERROR:net\n", "source": src_cli_log},
        features=["cli", "exit-code"],
    )
    add_pair(
        "wave16-haskell-cli-log",
        "cli-log-clean",
        {"executionKind": "cli", "argv": ["0"], "stdin": "INFO:ok\nWARN:slow\n", "source": src_cli_log},
        {"executionKind": "cli", "argv": ["0"], "stdin": "INFO:ok\nERROR:crash\n", "source": src_cli_log},
        features=["cli", "exit-code"],
    )

    # -------------------------------------------------------------------------
    # 29. Stateful Host RPC Haskell: Config-Driven KV/FS Ledger Sync (2 pairs = 4)
    # -------------------------------------------------------------------------
    src_host_sync = """module Solution where
import qualified Host

syncLedger :: String -> IO Int
syncLedger key = do
  mmode <- Host.envGet "SYNC_MODE"
  let mode = maybe "add" id mmode
  mcur <- Host.kvGetInt key
  let cur = maybe 0 id mcur
  hasDelta <- Host.fsExists "/delta.txt"
  delta <- if hasDelta
    then read <$> Host.fsReadText "/delta.txt"
    else return 0
  let nxt = if mode == "mul" then cur * max 1 delta else cur + delta
  Host.kvSet key nxt
  Host.fsWriteText "/audit.log" (mode ++ ":" ++ show cur ++ "->" ++ show nxt)
  return nxt
"""
    add_pair(
        "wave16-haskell-host-sync",
        "host-sync-mode",
        {
            "entry": "syncLedger",
            "args": ["bal"],
            "worldMode": "stateful",
            "initialWorld": {"env": {"SYNC_MODE": "add"}, "kv": {"bal": 12}, "fs": {"/delta.txt": "5"}},
            "source": src_host_sync,
        },
        {
            "entry": "syncLedger",
            "args": ["bal"],
            "worldMode": "stateful",
            "initialWorld": {"env": {"SYNC_MODE": "mul"}, "kv": {"bal": 12}, "fs": {"/delta.txt": "5"}},
            "source": src_host_sync,
        },
        tier=5,
        features=["stateful-world", "host-rpc", "io-monad"],
    )
    add_pair(
        "wave16-haskell-host-sync",
        "host-sync-missing-file",
        {
            "entry": "syncLedger",
            "args": ["bal"],
            "worldMode": "stateful",
            "initialWorld": {"env": {"SYNC_MODE": "add"}, "kv": {"bal": 9}, "fs": {"/delta.txt": "7"}},
            "source": src_host_sync,
        },
        {
            "entry": "syncLedger",
            "args": ["bal"],
            "worldMode": "stateful",
            "initialWorld": {"env": {"SYNC_MODE": "add"}, "kv": {"bal": 9}, "fs": {}},
            "source": src_host_sync,
        },
        tier=5,
        features=["stateful-world", "host-rpc", "io-monad"],
    )

    # -------------------------------------------------------------------------
    # 30. Stateful Host RPC Haskell: Cache-Aside HTTP Fetcher (2 pairs = 4)
    # -------------------------------------------------------------------------
    src_host_cache = """module Solution where
import qualified Host

fetchCached :: String -> String -> IO String
fetchCached key url = do
  mhit <- Host.kvGetStr key
  case mhit of
    Just val -> do
      Host.fsWriteText "/cache.status" "HIT"
      return ("cached:" ++ val)
    Nothing -> do
      (st, body) <- Host.httpGet url
      if st == 200
        then do
          Host.kvSet key body
          Host.fsWriteText "/cache.status" "MISS-STORED"
          return ("fetched:" ++ body)
        else do
          Host.fsWriteText "/cache.status" "MISS-ERR"
          return ("err:" ++ show st)
"""
    add_pair(
        "wave16-haskell-host-cache",
        "host-cache-hit-vs-miss",
        {
            "entry": "fetchCached",
            "args": ["user:1", "https://api.example/u/1"],
            "worldMode": "stateful",
            "initialWorld": {"kv": {"user:1": "alice"}, "fs": {}},
            "fixture": {"calls": []},
            "source": src_host_cache,
        },
        {
            "entry": "fetchCached",
            "args": ["user:1", "https://api.example/u/1"],
            "worldMode": "stateful",
            "initialWorld": {"kv": {}, "fs": {}},
            "fixture": {
                "calls": [
                    {
                        "operation": "http.request",
                        "arguments": [{"method": "GET", "url": "https://api.example/u/1"}],
                        "status": "fulfilled",
                        "result": {"status": 200, "body": "bob"},
                    }
                ]
            },
            "source": src_host_cache,
        },
        tier=5,
        features=["stateful-world", "host-rpc", "http", "io-monad"],
    )
    add_pair(
        "wave16-haskell-host-cache",
        "host-cache-200-vs-503",
        {
            "entry": "fetchCached",
            "args": ["item:9", "https://api.example/i/9"],
            "worldMode": "stateful",
            "initialWorld": {"kv": {}, "fs": {}},
            "fixture": {
                "calls": [
                    {
                        "operation": "http.request",
                        "arguments": [{"method": "GET", "url": "https://api.example/i/9"}],
                        "status": "fulfilled",
                        "result": {"status": 200, "body": "widget"},
                    }
                ]
            },
            "source": src_host_cache,
        },
        {
            "entry": "fetchCached",
            "args": ["item:9", "https://api.example/i/9"],
            "worldMode": "stateful",
            "initialWorld": {"kv": {}, "fs": {}},
            "fixture": {
                "calls": [
                    {
                        "operation": "http.request",
                        "arguments": [{"method": "GET", "url": "https://api.example/i/9"}],
                        "status": "fulfilled",
                        "result": {"status": 503, "body": "down"},
                    }
                ]
            },
            "source": src_host_cache,
        },
        tier=5,
        features=["stateful-world", "host-rpc", "http", "io-monad"],
    )

    return specs


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.out_dir / "haskell.jsonl"
    specs = build_haskell_specs()

    exported_rows: list[dict[str, Any]] = []
    by_pair: dict[str, list[dict[str, Any]]] = {}

    for idx, spec in enumerate(specs, start=1):
        ex = export_multilang_example(spec, trace_format="compact", reasoning_channel="thinking")
        ex["split"] = "train"
        ex["split_component"] = f"wave16:haskell:{spec['family']}"
        ex["taskHash"] = _sha256(_json_compact(ex["task"]))
        exported_rows.append(ex)
        pid = (spec.get("metadata") or {}).get("pairId")
        if pid:
            by_pair.setdefault(pid, []).append(ex)
        if idx % 20 == 0 or idx == len(specs):
            print(f"[wave16-haskell] exported {idx}/{len(specs)}", file=sys.stderr, flush=True)

    non_divergent: list[str] = []
    for pid, members in sorted(by_pair.items()):
        if len(members) >= 2:
            sigs = {_final_sig(m) for m in members}
            if len(sigs) < 2:
                non_divergent.append(pid)
    if non_divergent:
        raise RuntimeError(f"Non-divergent Haskell counterfactual pairs: {non_divergent}")

    with out_path.open("w", encoding="utf-8") as fh:
        for row in exported_rows:
            fh.write(_json_compact(row) + "\n")

    fams = sorted({r["family"] for r in exported_rows})
    summary = {
        "language": "haskell",
        "output": str(out_path),
        "totalTasks": len(exported_rows),
        "uniqueFamilies": len(fams),
        "causalPairs": len(by_pair),
        "allPairsDiverged": True,
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
