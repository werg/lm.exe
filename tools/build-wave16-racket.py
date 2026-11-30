#!/usr/bin/env python3
"""Wave 16 — Language #17 (Native Typed Racket / Racket 8.15) Dataset Builder.

Builds 120 verified Racket tasks (>= 80% `#lang typed/racket`, plus `#lang racket` macros/DSLs)
across 30 distinct families and 60 divergent counterfactual pairs:
  - Algebraic `define-type` unions + `struct` + exhaustive `match`
  - Occurrence typing (`exact-integer?`, `string?`, `list?`, nested refinements)
  - Polymorphic `(All (a b) ...)` higher-order folds, maps, zip-with, partitions
  - Immutable `hash` / `vector` / `list` pipelines (`for/fold`, `for/list`, `for/hash`)
  - AST evaluators, STLC typecheckers, state machines, lambda-calculus substitution
  - Tail recursion & named `let` (RLE, bracket parser, BFS shortest path, DP, merge sort)
  - `with-handlers` exception handling (recovered vs uncaught throw)
  - `#lang racket` macros (`define-syntax-rule`, `syntax-rules` with `...`, pipeline DSL)
  - Multi-file `(require "mod.rkt")` repos with parallel `code.load`
  - CLI (`current-command-line-arguments`, stdin, stdout, stderr, exitCode)
  - Stateful virtual host RPC (`host.rkt`: env/fs/kv/http)

Strictly sequential (`workers=1`, low RAM) with 100% 2x native determinism,
100% untraced-vs-traced semantic parity, and strict counterfactual divergence checks.
"""

from __future__ import annotations

import argparse
from collections import Counter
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


def build_racket_specs() -> list[dict[str, Any]]:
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
        pid = f"wave16-racket-pair:{pair_kind}:{pair_seq:03d}"
        base_feats = sorted(set(["racket", "wave16", *(features or [])]))
        for role, item in (("base", a), ("counterfactual", b)):
            task_seq += 1
            slug = family.replace("wave16-racket-", "")
            tid = item.get("id") or f"racket-w16-{slug}-{task_seq:03d}"
            meta = {
                "track": "wave16-racket",
                "language": "racket",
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
                "language": "racket",
                "tier": tier,
                "features": base_feats,
                "metadata": meta,
            })

    # -------------------------------------------------------------------------
    # 1. Algebraic define-type + struct AST Arithmetic Evaluator (2 pairs = 4)
    # -------------------------------------------------------------------------
    src_ast = """#lang typed/racket
(struct Lit ([v : Integer]) #:transparent)
(struct Add ([l : Expr] [r : Expr]) #:transparent)
(struct Mul ([l : Expr] [r : Expr]) #:transparent)
(struct Neg ([e : Expr]) #:transparent)
(struct Div ([l : Expr] [r : Expr]) #:transparent)
(define-type Expr (U Lit Add Mul Neg Div))

(: eval-expr (-> Expr Integer))
(define (eval-expr e)
  (match e
    [(Lit v) v]
    [(Add l r) (+ (eval-expr l) (eval-expr r))]
    [(Mul l r) (* (eval-expr l) (eval-expr r))]
    [(Neg x) (- (eval-expr x))]
    [(Div l r)
     (define denom (eval-expr r))
     (if (= denom 0)
         (error 'eval-expr "division by zero")
         (quotient (eval-expr l) denom))]))

(: build-and-eval (-> Integer Integer Integer Integer))
(define (build-and-eval a b mode)
  (define tree : Expr
    (cond
      [(= mode 0) (Add (Mul (Lit a) (Lit b)) (Neg (Lit (- a b))))]
      [(= mode 1) (Div (Add (Lit (* a 10)) (Lit b)) (Lit (- a 3)))]
      [else (Mul (Add (Lit a) (Lit 2)) (Div (Lit (* b 6)) (Lit (+ a 1))))]))
  (eval-expr tree))
"""
    add_pair(
        "wave16-racket-ast-eval",
        "ast-mode",
        {"entry": "build-and-eval", "args": [7, 4, 0], "source": src_ast},
        {"entry": "build-and-eval", "args": [7, 4, 2], "source": src_ast},
        features=["typed-racket", "algebraic-types", "pattern-match"],
    )
    add_pair(
        "wave16-racket-ast-eval",
        "ast-divzero",
        {"entry": "build-and-eval", "args": [5, 12, 1], "source": src_ast},
        {"entry": "build-and-eval", "args": [3, 12, 1], "source": src_ast},
        features=["typed-racket", "algebraic-types", "exception"],
    )

    # -------------------------------------------------------------------------
    # 2. Occurrence Typing Heterogeneous Normalizer (2 pairs = 4)
    # -------------------------------------------------------------------------
    src_occ = """#lang typed/racket
(define-type Atom (U Integer String Boolean (Listof Integer)))

(: score-atom (-> Atom Integer))
(define (score-atom x)
  (cond
    [(exact-integer? x) (if (< x 0) (* (- x) 3) (+ x 5))]
    [(string? x) (* (string-length x) 4)]
    [(boolean? x) (if x 17 -9)]
    [else (for/fold ([acc : Integer 0]) ([n (in-list x)]) (+ acc (* n n)))]))

(: score-stream (-> (Listof Any) Integer))
(define (score-stream xs)
  (for/fold ([total : Integer 0]) ([item (in-list xs)])
    (cond
      [(exact-integer? item) (+ total (score-atom item))]
      [(string? item) (+ total (score-atom item))]
      [(boolean? item) (+ total (score-atom item))]
      [(and (list? item) (andmap exact-integer? item))
       (+ total (score-atom (cast item (Listof Integer))))]
      [else (- total 1)])))
"""
    add_pair(
        "wave16-racket-occurrence-typing",
        "occ-hetero",
        {"entry": "score-stream", "args": [[4, "racket", True, [1, 2, 3]]], "source": src_occ},
        {"entry": "score-stream", "args": [[-4, "racket", False, [1, 2, 3]]], "source": src_occ},
        features=["typed-racket", "occurrence-typing"],
    )
    add_pair(
        "wave16-racket-occurrence-typing",
        "occ-nested",
        {"entry": "score-stream", "args": [[[2, 4, 6], "fp", True, 0]], "source": src_occ},
        {"entry": "score-stream", "args": [[[2, 4, 6], "typed-fp", False, -5]], "source": src_occ},
        features=["typed-racket", "occurrence-typing"],
    )

    # -------------------------------------------------------------------------
    # 3. Polymorphic (All (a b) ...) Higher-Order Pipelines (2 pairs = 4)
    # -------------------------------------------------------------------------
    src_poly = """#lang typed/racket
(: my-foldl (All (a b) (-> (-> a b b) b (Listof a) b)))
(define (my-foldl f init xs)
  (let loop : b ([rest : (Listof a) xs] [acc : b init])
    (match rest
      ['() acc]
      [(cons h t) (loop t (f h acc))])))

(: my-zip-with (All (a b c) (-> (-> a b c) (Listof a) (Listof b) (Listof c))))
(define (my-zip-with f xs ys)
  (match* (xs ys)
    [('() _) '()]
    [(_ '()) '()]
    [((cons x xr) (cons y yr)) (cons (f x y) (my-zip-with f xr yr))]))

(: my-partition (All (a) (-> (-> a Boolean) (Listof a) (Pairof (Listof a) (Listof a)))))
(define (my-partition pred xs)
  (let loop : (Pairof (Listof a) (Listof a))
       ([rest : (Listof a) xs] [yes : (Listof a) '()] [no : (Listof a) '()])
    (match rest
      ['() (cons (reverse yes) (reverse no))]
      [(cons h t)
       (if (pred h)
           (loop t (cons h yes) no)
           (loop t yes (cons h no)))])))

(: poly-pipeline (-> (Listof Integer) (Listof Integer) Integer (Listof Integer)))
(define (poly-pipeline xs ys thresh)
  (define combined (my-zip-with (lambda ([a : Integer] [b : Integer]) (+ (* a 2) b)) xs ys))
  (define parted (my-partition (lambda ([v : Integer]) (>= v thresh)) combined))
  (define hi (car parted))
  (define lo (cdr parted))
  (list (my-foldl (lambda ([v : Integer] [acc : Integer]) (+ acc v)) 0 hi)
        (my-foldl (lambda ([v : Integer] [acc : Integer]) (+ acc v)) 0 lo)
        (length hi)
        (length lo)))
"""
    add_pair(
        "wave16-racket-polymorphic-hof",
        "poly-thresh",
        {"entry": "poly-pipeline", "args": [[1, 4, 2, 7, 3], [5, 1, 8, 0, 4], 10], "source": src_poly},
        {"entry": "poly-pipeline", "args": [[1, 4, 2, 7, 3], [5, 1, 8, 0, 4], 12], "source": src_poly},
        features=["typed-racket", "polymorphism", "higher-order"],
    )
    add_pair(
        "wave16-racket-polymorphic-hof",
        "poly-unequal-len",
        {"entry": "poly-pipeline", "args": [[3, 6, 9], [1, 2, 3, 99, 100], 8], "source": src_poly},
        {"entry": "poly-pipeline", "args": [[3, 6, 9, 2], [1, 2, 3, 9], 8], "source": src_poly},
        features=["typed-racket", "polymorphism", "higher-order"],
    )

    # -------------------------------------------------------------------------
    # 4. Binary Search Tree Insert, Delete-Min, Range Sum (2 pairs = 4)
    # -------------------------------------------------------------------------
    src_bst = """#lang typed/racket
(struct Empty () #:transparent)
(struct Node ([val : Integer] [left : BST] [right : BST]) #:transparent)
(define-type BST (U Empty Node))

(: bst-insert (-> BST Integer BST))
(define (bst-insert t x)
  (match t
    [(Empty) (Node x (Empty) (Empty))]
    [(Node v l r)
     (cond
       [(< x v) (Node v (bst-insert l x) r)]
       [(> x v) (Node v l (bst-insert r x))]
       [else t])]))

(: bst-range-sum (-> BST Integer Integer Integer))
(define (bst-range-sum t lo hi)
  (match t
    [(Empty) 0]
    [(Node v l r)
     (cond
       [(< v lo) (bst-range-sum r lo hi)]
       [(> v hi) (bst-range-sum l lo hi)]
       [else (+ v (bst-range-sum l lo hi) (bst-range-sum r lo hi))])]))

(: bst-height (-> BST Integer))
(define (bst-height t)
  (match t
    [(Empty) 0]
    [(Node _ l r) (+ 1 (max (bst-height l) (bst-height r)))]))

(: bst-stats (-> (Listof Integer) Integer Integer (Listof Integer)))
(define (bst-stats nums lo hi)
  (define tree : BST
    (for/fold ([acc : BST (Empty)]) ([n (in-list nums)]) (bst-insert acc n)))
  (list (bst-range-sum tree lo hi) (bst-height tree)))
"""
    add_pair(
        "wave16-racket-bst-adt",
        "bst-range",
        {"entry": "bst-stats", "args": [[10, 5, 15, 3, 7, 18, 7, 12], 5, 15], "source": src_bst},
        {"entry": "bst-stats", "args": [[10, 5, 15, 3, 7, 18, 7, 12], 6, 17], "source": src_bst},
        features=["typed-racket", "algebraic-types", "tree"],
    )
    add_pair(
        "wave16-racket-bst-adt",
        "bst-shape",
        {"entry": "bst-stats", "args": [[8, 4, 12, 2, 6, 10, 14], 4, 12], "source": src_bst},
        {"entry": "bst-stats", "args": [[2, 4, 6, 8, 10, 12, 14], 4, 12], "source": src_bst},
        features=["typed-racket", "algebraic-types", "tree"],
    )

    # -------------------------------------------------------------------------
    # 5. Simply-Typed Lambda Calculus (STLC) Typechecker (2 pairs = 4)
    # -------------------------------------------------------------------------
    src_stlc = """#lang typed/racket
(struct TInt () #:transparent)
(struct TBool () #:transparent)
(struct TArr ([dom : Ty] [cod : Ty]) #:transparent)
(define-type Ty (U TInt TBool TArr))

(struct EInt ([n : Integer]) #:transparent)
(struct EBool ([b : Boolean]) #:transparent)
(struct EVar ([x : String]) #:transparent)
(struct EAdd ([a : Term] [b : Term]) #:transparent)
(struct EIf ([c : Term] [t : Term] [e : Term]) #:transparent)
(struct ELam ([x : String] [ty : Ty] [body : Term]) #:transparent)
(struct EApp ([fn : Term] [arg : Term]) #:transparent)
(define-type Term (U EInt EBool EVar EAdd EIf ELam EApp))
(define-type Env (Immutable-HashTable String Ty))

(: ty->str (-> Ty String))
(define (ty->str t)
  (match t
    [(TInt) "Int"]
    [(TBool) "Bool"]
    [(TArr a b) (format "(~a->~a)" (ty->str a) (ty->str b))]))

(: typecheck (-> Env Term (U Ty String)))
(define (typecheck env e)
  (match e
    [(EInt _) (TInt)]
    [(EBool _) (TBool)]
    [(EVar x) (hash-ref env x (lambda () (format "unbound:~a" x)))]
    [(EAdd a b)
     (define ta (typecheck env a))
     (define tb (typecheck env b))
     (cond
       [(string? ta) ta]
       [(string? tb) tb]
       [(and (TInt? ta) (TInt? tb)) (TInt)]
       [else "add-type-err"])]
    [(EIf c t f)
     (define tc (typecheck env c))
     (cond
       [(string? tc) tc]
       [(not (TBool? tc)) "cond-not-bool"]
       [else
        (define tt (typecheck env t))
        (define tf (typecheck env f))
        (cond
          [(string? tt) tt]
          [(string? tf) tf]
          [(equal? tt tf) tt]
          [else "branch-mismatch"])])]
    [(ELam x ty body)
     (define tb (typecheck (hash-set env x ty) body))
     (if (string? tb) tb (TArr ty tb))]
    [(EApp fn arg)
     (define tf (typecheck env fn))
     (define ta (typecheck env arg))
     (cond
       [(string? tf) tf]
       [(string? ta) ta]
       [(TArr? tf)
        (if (equal? (TArr-dom tf) ta) (TArr-cod tf) "arg-mismatch")]
       [else "not-a-function"])]))

(: check-program (-> Integer String))
(define (check-program prog-id)
  (define empty-env : Env (hash))
  (define term : Term
    (cond
      [(= prog-id 0)
       (EApp (ELam "x" (TInt) (EAdd (EVar "x") (EInt 5))) (EInt 10))]
      [(= prog-id 1)
       (EApp (ELam "x" (TInt) (EAdd (EVar "x") (EInt 5))) (EBool #t))]
      [(= prog-id 2)
       (ELam "f" (TArr (TInt) (TBool))
             (EIf (EApp (EVar "f") (EInt 1)) (EInt 2) (EInt 3)))]
      [else
       (ELam "f" (TArr (TInt) (TBool))
             (EIf (EApp (EVar "f") (EInt 1)) (EInt 2) (EBool #f)))]))
  (define res (typecheck empty-env term))
  (if (string? res) (string-append "ERR:" res) (string-append "OK:" (ty->str res))))
"""
    add_pair(
        "wave16-racket-stlc-typecheck",
        "stlc-app",
        {"entry": "check-program", "args": [0], "source": src_stlc},
        {"entry": "check-program", "args": [1], "source": src_stlc},
        tier=5,
        features=["typed-racket", "algebraic-types", "typechecker"],
    )
    add_pair(
        "wave16-racket-stlc-typecheck",
        "stlc-if-branch",
        {"entry": "check-program", "args": [2], "source": src_stlc},
        {"entry": "check-program", "args": [3], "source": src_stlc},
        tier=5,
        features=["typed-racket", "algebraic-types", "typechecker"],
    )

    # -------------------------------------------------------------------------
    # 6. Tail-Recursive Named-Let Run-Length Encoder/Decoder (2 pairs = 4)
    # -------------------------------------------------------------------------
    src_rle = """#lang typed/racket
(: rle-encode (-> String (Listof (List String Integer))))
(define (rle-encode s)
  (define n (string-length s))
  (if (= n 0)
      '()
      (let loop : (Listof (List String Integer))
           ([i : Integer 1]
            [cur : Char (string-ref s 0)]
            [cnt : Integer 1]
            [acc : (Listof (List String Integer)) '()])
        (cond
          [(= i n) (reverse (cons (list (string cur) cnt) acc))]
          [(char=? (string-ref s i) cur)
           (loop (+ i 1) cur (+ cnt 1) acc)]
          [else
           (loop (+ i 1) (string-ref s i) 1 (cons (list (string cur) cnt) acc))]))))

(: rle-score (-> String Integer))
(define (rle-score s)
  (define runs (rle-encode s))
  (for/fold ([acc : Integer 0]) ([r (in-list runs)])
    (define cnt (cadr r))
    (+ acc (if (>= cnt 3) (* cnt 2) cnt))))
"""
    add_pair(
        "wave16-racket-named-let-rle",
        "rle-runs",
        {"entry": "rle-encode", "args": ["aaabbcdddd"], "source": src_rle},
        {"entry": "rle-encode", "args": ["aabbbccddd"], "source": src_rle},
        features=["typed-racket", "tail-recursion", "named-let"],
    )
    add_pair(
        "wave16-racket-named-let-rle",
        "rle-score",
        {"entry": "rle-score", "args": ["aaabbcdddd"], "source": src_rle},
        {"entry": "rle-score", "args": ["aabbccdd"], "source": src_rle},
        features=["typed-racket", "tail-recursion", "named-let"],
    )

    # -------------------------------------------------------------------------
    # 7. Immutable Hash Frequency & Group-By Pipeline (2 pairs = 4)
    # -------------------------------------------------------------------------
    src_hash = """#lang typed/racket
(: word-histogram (-> (Listof String) Integer (Listof (List String Integer))))
(define (word-histogram words min-count)
  (define counts : (Immutable-HashTable String Integer)
    (for/fold ([h : (Immutable-HashTable String Integer) (hash)])
              ([w (in-list words)])
      (define key (string-downcase w))
      (hash-update h key (lambda ([c : Integer]) (+ c 1)) (lambda () 0))))
  (define filtered : (Listof (List String Integer))
    (for/list ([pair (in-list (hash->list counts))]
               #:when (>= (cdr pair) min-count))
      (list (car pair) (cdr pair))))
  (sort filtered
        (lambda ([a : (List String Integer)] [b : (List String Integer)])
          (if (= (cadr a) (cadr b))
              (string<? (car a) (car b))
              (> (cadr a) (cadr b))))))
"""
    add_pair(
        "wave16-racket-immutable-hash",
        "hash-mincount",
        {"entry": "word-histogram", "args": [["Go", "rust", "go", "Racket", "GO", "rust", "hs"], 2], "source": src_hash},
        {"entry": "word-histogram", "args": [["Go", "rust", "go", "Racket", "GO", "rust", "hs"], 3], "source": src_hash},
        features=["typed-racket", "immutable-hash"],
    )
    add_pair(
        "wave16-racket-immutable-hash",
        "hash-tiebreak",
        {"entry": "word-histogram", "args": [["beta", "alpha", "beta", "alpha", "gamma"], 1], "source": src_hash},
        {"entry": "word-histogram", "args": [["beta", "alpha", "gamma", "gamma", "beta"], 2], "source": src_hash},
        features=["typed-racket", "immutable-hash"],
    )

    # -------------------------------------------------------------------------
    # 8. with-handlers Exception Recovery vs Uncaught Propagation (2 pairs = 4)
    # -------------------------------------------------------------------------
    src_exn = """#lang typed/racket
(: safe-parse-and-div (-> String String Boolean Integer))
(define (safe-parse-and-div a-str b-str recover?)
  (: work (-> Integer))
  (define (work)
    (define a (string->number a-str))
    (define b (string->number b-str))
    (unless (and (exact-integer? a) (exact-integer? b))
      (raise-user-error 'parse "non-integer input"))
    (when (= b 0)
      (raise-user-error 'div "zero denominator"))
    (+ (quotient a b) (remainder a b)))
  (if recover?
      (with-handlers ([exn:fail:user? (lambda ([e : exn:fail:user])
                                        (if (regexp-match? #rx"zero" (exn-message e)) -100 -200))])
        (work))
      (work)))
"""
    add_pair(
        "wave16-racket-with-handlers",
        "exn-recover-vs-throw",
        {"entry": "safe-parse-and-div", "args": ["42", "0", True], "source": src_exn},
        {"entry": "safe-parse-and-div", "args": ["42", "0", False], "source": src_exn},
        features=["typed-racket", "exception", "with-handlers"],
    )
    add_pair(
        "wave16-racket-with-handlers",
        "exn-parse-vs-ok",
        {"entry": "safe-parse-and-div", "args": ["29", "6", True], "source": src_exn},
        {"entry": "safe-parse-and-div", "args": ["29x", "6", True], "source": src_exn},
        features=["typed-racket", "exception", "with-handlers"],
    )

    # -------------------------------------------------------------------------
    # 9. Stack-Based Balanced Bracket & Depth Validator (2 pairs = 4)
    # -------------------------------------------------------------------------
    src_brackets = """#lang typed/racket
(: matching-close (-> Char (U Char False)))
(define (matching-close ch)
  (match ch
    [#\\( #\\)]
    [#\\[ #\\]]
    [#\\{ #\\}]
    [_ #f]))

(: check-brackets (-> String (Listof Any)))
(define (check-brackets s)
  (define n (string-length s))
  (let loop : (Listof Any)
       ([i : Integer 0] [stk : (Listof Char) '()] [max-d : Integer 0])
    (cond
      [(= i n)
       (if (null? stk)
           (list #t max-d -1)
           (list #f max-d n))]
      [else
       (define ch (string-ref s i))
       (define expected-close (matching-close ch))
       (cond
         [expected-close
          (define next-stk (cons expected-close stk))
          (loop (+ i 1) next-stk (max max-d (length next-stk)))]
         [(or (char=? ch #\\)) (char=? ch #\\]) (char=? ch #\\}))
          (match stk
            [(cons top rest)
             (if (char=? top ch)
                 (loop (+ i 1) rest max-d)
                 (list #f max-d i))]
            ['() (list #f max-d i)])]
         [else (loop (+ i 1) stk max-d)])])))
"""
    add_pair(
        "wave16-racket-bracket-stack",
        "brackets-valid-vs-mismatch",
        {"entry": "check-brackets", "args": ["({[a+b]*(c-d)})"], "source": src_brackets},
        {"entry": "check-brackets", "args": ["({[a+b]*(c-d}])"], "source": src_brackets},
        features=["typed-racket", "tail-recursion", "stack"],
    )
    add_pair(
        "wave16-racket-bracket-stack",
        "brackets-unclosed",
        {"entry": "check-brackets", "args": ["(([]))"], "source": src_brackets},
        {"entry": "check-brackets", "args": ["(([])"], "source": src_brackets},
        features=["typed-racket", "tail-recursion", "stack"],
    )

    # -------------------------------------------------------------------------
    # 10. Graph BFS Shortest Path with Immutable Visited Hash (2 pairs = 4)
    # -------------------------------------------------------------------------
    src_bfs = """#lang typed/racket
(: build-adj (-> (Listof (Listof Integer)) (Immutable-HashTable Integer (Listof Integer))))
(define (build-adj edges)
  (for/fold ([g : (Immutable-HashTable Integer (Listof Integer)) (hash)])
            ([e (in-list edges)])
    (define u (car e))
    (define v (cadr e))
    (hash-update g u (lambda ([ns : (Listof Integer)]) (cons v ns)) (lambda () '()))))

(: shortest-path (-> (Listof (Listof Integer)) Integer Integer Integer))
(define (shortest-path edges src dst)
  (define g (build-adj edges))
  (let loop : Integer
       ([queue : (Listof (Pairof Integer Integer)) (list (cons src 0))]
        [seen : (Immutable-HashTable Integer Boolean) (hash src #t)])
    (match queue
      ['() -1]
      [(cons (cons node dist) rest)
       (if (= node dst)
           dist
           (let-values ([(next-q next-seen)
                         (for/fold ([q : (Listof (Pairof Integer Integer)) rest]
                                    [s : (Immutable-HashTable Integer Boolean) seen])
                                   ([nb (in-list (hash-ref g node (lambda () '())))])
                           (if (hash-has-key? s nb)
                               (values q s)
                               (values (append q (list (cons nb (+ dist 1))))
                                       (hash-set s nb #t))))])
             (loop next-q next-seen)))])))
"""
    edges_g = [[0, 1], [0, 2], [1, 3], [2, 4], [4, 3], [3, 5]]
    add_pair(
        "wave16-racket-graph-bfs",
        "bfs-reach",
        {"entry": "shortest-path", "args": [edges_g, 0, 5], "source": src_bfs},
        {"entry": "shortest-path", "args": [edges_g, 2, 1], "source": src_bfs},
        tier=5,
        features=["typed-racket", "graph", "immutable-hash"],
    )
    add_pair(
        "wave16-racket-graph-bfs",
        "bfs-shortcut",
        {"entry": "shortest-path", "args": [edges_g, 0, 3], "source": src_bfs},
        {"entry": "shortest-path", "args": [[[0, 2], [2, 4], [4, 3], [3, 5]], 0, 3], "source": src_bfs},
        tier=5,
        features=["typed-racket", "graph", "immutable-hash"],
    )

    # -------------------------------------------------------------------------
    # 11. Functional Vector Prefix-Sum & Window Max (2 pairs = 4)
    # -------------------------------------------------------------------------
    src_vec = """#lang typed/racket
(: sliding-window-stats (-> (Listof Integer) Integer (Listof Integer)))
(define (sliding-window-stats xs k)
  (define vec : (Vectorof Integer) (list->vector xs))
  (define n (vector-length vec))
  (define pref : (Vectorof Integer) (make-vector (+ n 1) 0))
  (for ([i (in-range n)])
    (vector-set! pref (+ i 1) (+ (vector-ref pref i) (vector-ref vec i))))
  (if (or (<= k 0) (> k n))
      (list 0 0)
      (let loop : (Listof Integer)
           ([i : Integer 0] [best-sum : Integer -999999] [best-idx : Integer 0])
        (if (> (+ i k) n)
            (list best-sum best-idx)
            (let ([cur (- (vector-ref pref (+ i k)) (vector-ref pref i))])
              (if (> cur best-sum)
                  (loop (+ i 1) cur i)
                  (loop (+ i 1) best-sum best-idx)))))))
"""
    add_pair(
        "wave16-racket-vector-window",
        "vec-window-k",
        {"entry": "sliding-window-stats", "args": [[2, -1, 5, 3, -2, 6, 1], 3], "source": src_vec},
        {"entry": "sliding-window-stats", "args": [[2, -1, 5, 3, -2, 6, 1], 4], "source": src_vec},
        features=["typed-racket", "vector"],
    )
    add_pair(
        "wave16-racket-vector-window",
        "vec-window-neg",
        {"entry": "sliding-window-stats", "args": [[-5, -2, -8, -1, -3], 2], "source": src_vec},
        {"entry": "sliding-window-stats", "args": [[-5, 4, -8, 1, 3], 2], "source": src_vec},
        features=["typed-racket", "vector"],
    )

    # -------------------------------------------------------------------------
    # 12. Deterministic Finite Automaton (DFA) State Machine (2 pairs = 4)
    # -------------------------------------------------------------------------
    src_dfa = """#lang typed/racket
(define-type State (U 'Start 'Sign 'Int 'Dot 'Frac 'Dead))

(: step-dfa (-> State Char State))
(define (step-dfa st ch)
  (define digit? (and (char>=? ch #\\0) (char<=? ch #\\9)))
  (match st
    ['Start (cond [(or (char=? ch #\\+) (char=? ch #\\-)) 'Sign]
                  [digit? 'Int]
                  [else 'Dead])]
    ['Sign  (if digit? 'Int 'Dead)]
    ['Int   (cond [digit? 'Int]
                  [(char=? ch #\\.) 'Dot]
                  [else 'Dead])]
    ['Dot   (if digit? 'Frac 'Dead)]
    ['Frac  (if digit? 'Frac 'Dead)]
    ['Dead  'Dead]))

(: parse-number-state (-> String (Listof Any)))
(define (parse-number-state s)
  (define final : State
    (for/fold ([st : State 'Start]) ([ch (in-string s)])
      (step-dfa st ch)))
  (define valid? (or (eq? final 'Int) (eq? final 'Frac)))
  (list valid? (symbol->string final)))
"""
    add_pair(
        "wave16-racket-dfa-fsm",
        "dfa-decimal",
        {"entry": "parse-number-state", "args": ["-42.75"], "source": src_dfa},
        {"entry": "parse-number-state", "args": ["-42."], "source": src_dfa},
        features=["typed-racket", "algebraic-types", "fsm"],
    )
    add_pair(
        "wave16-racket-dfa-fsm",
        "dfa-int-vs-dead",
        {"entry": "parse-number-state", "args": ["+108"], "source": src_dfa},
        {"entry": "parse-number-state", "args": ["+-108"], "source": src_dfa},
        features=["typed-racket", "algebraic-types", "fsm"],
    )

    # -------------------------------------------------------------------------
    # 13. Memoized Dynamic Programming: Coin Change Min Coins (2 pairs = 4)
    # -------------------------------------------------------------------------
    src_dp = """#lang typed/racket
(: min-coins (-> (Listof Integer) Integer Integer))
(define (min-coins coins amount)
  (define inf (+ amount 1))
  (define dp : (Vectorof Integer) (make-vector (+ amount 1) inf))
  (vector-set! dp 0 0)
  (for ([a (in-range 1 (+ amount 1))])
    (for ([c (in-list coins)])
      (when (<= c a)
        (define cand (+ 1 (vector-ref dp (- a c))))
        (when (< cand (vector-ref dp a))
          (vector-set! dp a cand)))))
  (define ans (vector-ref dp amount))
  (if (> ans amount) -1 ans))
"""
    add_pair(
        "wave16-racket-dp-coins",
        "dp-greedy-trap",
        {"entry": "min-coins", "args": [[1, 3, 4], 6], "source": src_dp},
        {"entry": "min-coins", "args": [[1, 3, 4], 7], "source": src_dp},
        features=["typed-racket", "dp", "vector"],
    )
    add_pair(
        "wave16-racket-dp-coins",
        "dp-unreachable",
        {"entry": "min-coins", "args": [[3, 5], 11], "source": src_dp},
        {"entry": "min-coins", "args": [[3, 5], 7], "source": src_dp},
        features=["typed-racket", "dp", "vector"],
    )

    # -------------------------------------------------------------------------
    # 14. Pure Functional Merge Sort with Inversion Count (2 pairs = 4)
    # -------------------------------------------------------------------------
    src_msort = """#lang typed/racket
(: merge-count (-> (Listof Integer) (Listof Integer) (Pairof (Listof Integer) Integer)))
(define (merge-count left right)
  (let loop : (Pairof (Listof Integer) Integer)
       ([l : (Listof Integer) left]
        [r : (Listof Integer) right]
        [acc : (Listof Integer) '()]
        [inv : Integer 0])
    (match* (l r)
      [('() _) (cons (append (reverse acc) r) inv)]
      [(_ '()) (cons (append (reverse acc) l) inv)]
      [((cons lh lt) (cons rh rt))
       (if (<= lh rh)
           (loop lt r (cons lh acc) inv)
           (loop l rt (cons rh acc) (+ inv (length l))))])))

(: sort-and-count (-> (Listof Integer) (Pairof (Listof Integer) Integer)))
(define (sort-and-count xs)
  (define n (length xs))
  (if (<= n 1)
      (cons xs 0)
      (let* ([mid (quotient n 2)]
             [left-res (sort-and-count (take xs mid))]
             [right-res (sort-and-count (drop xs mid))]
             [merged (merge-count (car left-res) (car right-res))])
        (cons (car merged) (+ (cdr left-res) (cdr right-res) (cdr merged))))))

(: inversion-summary (-> (Listof Integer) (Listof Any)))
(define (inversion-summary xs)
  (define res (sort-and-count xs))
  (list (cdr res) (car res)))
"""
    add_pair(
        "wave16-racket-merge-inversions",
        "inv-perm",
        {"entry": "inversion-summary", "args": [[4, 1, 3, 2, 5]], "source": src_msort},
        {"entry": "inversion-summary", "args": [[5, 4, 3, 2, 1]], "source": src_msort},
        tier=5,
        features=["typed-racket", "divide-and-conquer", "recursion"],
    )
    add_pair(
        "wave16-racket-merge-inversions",
        "inv-dups",
        {"entry": "inversion-summary", "args": [[2, 4, 1, 2, 3]], "source": src_msort},
        {"entry": "inversion-summary", "args": [[1, 2, 2, 3, 4]], "source": src_msort},
        tier=5,
        features=["typed-racket", "divide-and-conquer", "recursion"],
    )

    # -------------------------------------------------------------------------
    # 15. Boolean Formula Evaluator & CNF/NNF Simplifier (2 pairs = 4)
    # -------------------------------------------------------------------------
    src_bool = """#lang typed/racket
(struct BVar ([name : String]) #:transparent)
(struct BNot ([e : BExpr]) #:transparent)
(struct BAnd ([a : BExpr] [b : BExpr]) #:transparent)
(struct BOr  ([a : BExpr] [b : BExpr]) #:transparent)
(define-type BExpr (U BVar BNot BAnd BOr))

(: to-nnf (-> BExpr BExpr))
(define (to-nnf e)
  (match e
    [(BVar _) e]
    [(BAnd a b) (BAnd (to-nnf a) (to-nnf b))]
    [(BOr a b) (BOr (to-nnf a) (to-nnf b))]
    [(BNot (BVar _)) e]
    [(BNot (BNot x)) (to-nnf x)]
    [(BNot (BAnd a b)) (BOr (to-nnf (BNot a)) (to-nnf (BNot b)))]
    [(BNot (BOr a b)) (BAnd (to-nnf (BNot a)) (to-nnf (BNot b)))]))

(: eval-bool (-> BExpr (Immutable-HashTable String Boolean) Boolean))
(define (eval-bool e env)
  (match e
    [(BVar x) (hash-ref env x (lambda () #f))]
    [(BNot x) (not (eval-bool x env))]
    [(BAnd a b) (and (eval-bool a env) (eval-bool b env))]
    [(BOr a b) (or (eval-bool a env) (eval-bool b env))]))

(: count-nots (-> BExpr Integer))
(define (count-nots e)
  (match e
    [(BVar _) 0]
    [(BNot x) (+ 1 (count-nots x))]
    [(BAnd a b) (+ (count-nots a) (count-nots b))]
    [(BOr a b) (+ (count-nots a) (count-nots b))]))

(: nnf-check (-> Boolean Boolean Boolean (Listof Any)))
(define (nnf-check p q r)
  (define env : (Immutable-HashTable String Boolean) (hash "p" p "q" q "r" r))
  (define f : BExpr (BNot (BAnd (BOr (BVar "p") (BNot (BVar "q"))) (BNot (BVar "r")))))
  (define nf (to-nnf f))
  (list (eval-bool f env) (eval-bool nf env) (count-nots nf)))
"""
    add_pair(
        "wave16-racket-nnf-logic",
        "nnf-assign1",
        {"entry": "nnf-check", "args": [True, False, False], "source": src_bool},
        {"entry": "nnf-check", "args": [True, False, True], "source": src_bool},
        features=["typed-racket", "algebraic-types", "pattern-match"],
    )
    add_pair(
        "wave16-racket-nnf-logic",
        "nnf-assign2",
        {"entry": "nnf-check", "args": [False, True, False], "source": src_bool},
        {"entry": "nnf-check", "args": [False, False, False], "source": src_bool},
        features=["typed-racket", "algebraic-types", "pattern-match"],
    )

    # -------------------------------------------------------------------------
    # 16. Stack VM Bytecode Interpreter (2 pairs = 4)
    # -------------------------------------------------------------------------
    src_vm = """#lang typed/racket
(struct Push ([n : Integer]) #:transparent)
(struct AddOp () #:transparent)
(struct SubOp () #:transparent)
(struct DupOp () #:transparent)
(struct SwapOp () #:transparent)
(define-type Op (U Push AddOp SubOp DupOp SwapOp))

(: run-vm (-> (Listof Op) (Listof Integer)))
(define (run-vm ops)
  (let loop : (Listof Integer) ([prog : (Listof Op) ops] [stk : (Listof Integer) '()])
    (match prog
      ['() stk]
      [(cons op rest)
       (match op
         [(Push n) (loop rest (cons n stk))]
         [(DupOp)
          (match stk
            [(cons a _) (loop rest (cons a stk))]
            ['() (error 'vm "stack underflow on dup")])]
         [(SwapOp)
          (match stk
            [(cons a (cons b tail)) (loop rest (cons b (cons a tail)))]
            [_ (error 'vm "stack underflow on swap")])]
         [(AddOp)
          (match stk
            [(cons a (cons b tail)) (loop rest (cons (+ b a) tail))]
            [_ (error 'vm "stack underflow on add")])]
         [(SubOp)
          (match stk
            [(cons a (cons b tail)) (loop rest (cons (- b a) tail))]
            [_ (error 'vm "stack underflow on sub")])])])))

(: exec-program (-> Integer Integer Boolean (Listof Integer)))
(define (exec-program a b swap?)
  (define prog : (Listof Op)
    (if swap?
        (list (Push a) (Push b) (SwapOp) (DupOp) (AddOp) (SubOp))
        (list (Push a) (Push b) (DupOp) (AddOp) (SubOp))))
  (run-vm prog))
"""
    add_pair(
        "wave16-racket-stack-vm",
        "vm-swap",
        {"entry": "exec-program", "args": [10, 3, False], "source": src_vm},
        {"entry": "exec-program", "args": [10, 3, True], "source": src_vm},
        features=["typed-racket", "algebraic-types", "interpreter"],
    )
    add_pair(
        "wave16-racket-stack-vm",
        "vm-neg",
        {"entry": "exec-program", "args": [4, 9, False], "source": src_vm},
        {"entry": "exec-program", "args": [4, 9, True], "source": src_vm},
        features=["typed-racket", "algebraic-types", "interpreter"],
    )

    # -------------------------------------------------------------------------
    # 17. Interval Merging & Coverage Length (2 pairs = 4)
    # -------------------------------------------------------------------------
    src_intervals = """#lang typed/racket
(struct Span ([lo : Integer] [hi : Integer]) #:transparent)

(: merge-spans (-> (Listof (Listof Integer)) (Listof (Listof Integer))))
(define (merge-spans raw)
  (define spans : (Listof Span)
    (sort (for/list : (Listof Span) ([p (in-list raw)]) (Span (car p) (cadr p)))
          (lambda ([a : Span] [b : Span])
            (if (= (Span-lo a) (Span-lo b))
                (< (Span-hi a) (Span-hi b))
                (< (Span-lo a) (Span-lo b))))))
  (define merged : (Listof Span)
    (for/fold ([acc : (Listof Span) '()]) ([cur (in-list spans)])
      (match acc
        ['() (list cur)]
        [(cons top rest)
         (if (<= (Span-lo cur) (+ (Span-hi top) 1))
             (cons (Span (Span-lo top) (max (Span-hi top) (Span-hi cur))) rest)
             (cons cur acc))])))
  (for/list : (Listof (Listof Integer)) ([s (in-list (reverse merged))])
    (list (Span-lo s) (Span-hi s))))
"""
    add_pair(
        "wave16-racket-intervals",
        "intervals-adjacent",
        {"entry": "merge-spans", "args": [[[5, 8], [1, 3], [4, 6], [10, 12]]], "source": src_intervals},
        {"entry": "merge-spans", "args": [[[6, 8], [1, 3], [5, 7], [10, 12]]], "source": src_intervals},
        features=["typed-racket", "struct", "sort"],
    )
    add_pair(
        "wave16-racket-intervals",
        "intervals-nested",
        {"entry": "merge-spans", "args": [[[2, 10], [3, 5], [7, 9], [12, 14]]], "source": src_intervals},
        {"entry": "merge-spans", "args": [[[2, 6], [3, 5], [8, 9], [10, 14]]], "source": src_intervals},
        features=["typed-racket", "struct", "sort"],
    )

    # -------------------------------------------------------------------------
    # 18. Exact Rational Arithmetic vs Integer Floor (2 pairs = 4)
    # -------------------------------------------------------------------------
    src_rat = """#lang typed/racket
(: harmonic-weighted (-> (Listof Integer) Integer (Listof Integer)))
(define (harmonic-weighted nums scale)
  (define sum-rat : Exact-Rational
    (for/fold ([acc : Exact-Rational 0]) ([n (in-list nums)])
      (if (= n 0) acc (+ acc (/ 1 n)))))
  (define scaled : Exact-Rational (* sum-rat scale))
  (list (numerator sum-rat) (denominator sum-rat) (exact-floor scaled)))
"""
    add_pair(
        "wave16-racket-exact-rationals",
        "rat-harmonic",
        {"entry": "harmonic-weighted", "args": [[2, 3, 6], 60], "source": src_rat},
        {"entry": "harmonic-weighted", "args": [[2, 3, 4], 60], "source": src_rat},
        features=["typed-racket", "exact-rationals"],
    )
    add_pair(
        "wave16-racket-exact-rationals",
        "rat-zero-skip",
        {"entry": "harmonic-weighted", "args": [[3, 0, 5, 15], 30], "source": src_rat},
        {"entry": "harmonic-weighted", "args": [[3, 4, 5, 15], 30], "source": src_rat},
        features=["typed-racket", "exact-rationals"],
    )

    # -------------------------------------------------------------------------
    # 19. Functional Zipper List Editor (2 pairs = 4)
    # -------------------------------------------------------------------------
    src_zipper = """#lang typed/racket
(struct Zipper ([left : (Listof Integer)] [right : (Listof Integer)]) #:transparent)

(: apply-cmd (-> Zipper (Listof Any) Zipper))
(define (apply-cmd z cmd)
  (define op (car cmd))
  (match op
    ["R" (match (Zipper-right z)
           ['() z]
           [(cons h t) (Zipper (cons h (Zipper-left z)) t)])]
    ["L" (match (Zipper-left z)
           ['() z]
           [(cons h t) (Zipper t (cons h (Zipper-right z)))])]
    ["INS" (define v (cast (cadr cmd) Integer))
           (Zipper (cons v (Zipper-left z)) (Zipper-right z))]
    ["DEL" (match (Zipper-left z)
             ['() z]
             [(cons _ t) (Zipper t (Zipper-right z))])]
    [_ z]))

(: run-zipper (-> (Listof Integer) (Listof (Listof Any)) (Listof Integer)))
(define (run-zipper init cmds)
  (define final : Zipper
    (for/fold ([z : Zipper (Zipper '() init)]) ([c (in-list cmds)])
      (apply-cmd z c)))
  (append (reverse (Zipper-left final)) (Zipper-right final)))
"""
    add_pair(
        "wave16-racket-zipper",
        "zipper-edit1",
        {"entry": "run-zipper", "args": [[1, 2, 3, 4], [["R"], ["R"], ["INS", 99], ["L"], ["DEL"]]], "source": src_zipper},
        {"entry": "run-zipper", "args": [[1, 2, 3, 4], [["R"], ["R"], ["DEL"], ["INS", 99], ["R"]]], "source": src_zipper},
        features=["typed-racket", "algebraic-types", "zipper"],
    )
    add_pair(
        "wave16-racket-zipper",
        "zipper-boundary",
        {"entry": "run-zipper", "args": [[10, 20], [["L"], ["DEL"], ["INS", 5], ["R"], ["INS", 15]]], "source": src_zipper},
        {"entry": "run-zipper", "args": [[10, 20], [["R"], ["R"], ["R"], ["DEL"], ["INS", 25]]], "source": src_zipper},
        features=["typed-racket", "algebraic-types", "zipper"],
    )

    # -------------------------------------------------------------------------
    # 20. Closure-Based Bank Ledger / Continuation Accumulator (2 pairs = 4)
    # -------------------------------------------------------------------------
    src_closure = """#lang typed/racket
(define-type Tx (List String Integer))

(: make-ledger (-> Integer (-> Tx (Pairof Boolean Integer))))
(define (make-ledger start-bal)
  (define bal : Integer start-bal)
  (lambda ([tx : Tx])
    (define kind (car tx))
    (define amt (cadr tx))
    (cond
      [(string=? kind "dep")
       (set! bal (+ bal amt))
       (cons #t bal)]
      [(string=? kind "wd")
       (if (>= bal amt)
           (begin (set! bal (- bal amt)) (cons #t bal))
           (cons #f bal))]
      [(string=? kind "fee")
       (set! bal (- bal amt))
       (cons #t bal)]
      [else (cons #f bal)])))

(: replay-ledger (-> Integer (Listof (List String Integer)) (Listof Any)))
(define (replay-ledger start txs)
  (define apply-tx (make-ledger start))
  (let loop : (Listof Any)
       ([rest : (Listof (List String Integer)) txs] [ok : Integer 0] [rej : Integer 0] [last : Integer start])
    (match rest
      ['() (list last ok rej)]
      [(cons tx tail)
       (define res (apply-tx tx))
       (if (car res)
           (loop tail (+ ok 1) rej (cdr res))
           (loop tail ok (+ rej 1) (cdr res)))])))
"""
    add_pair(
        "wave16-racket-closure-ledger",
        "ledger-overdraft",
        {"entry": "replay-ledger", "args": [50, [["dep", 30], ["wd", 60], ["wd", 25], ["fee", 5]]], "source": src_closure},
        {"entry": "replay-ledger", "args": [50, [["dep", 30], ["wd", 60], ["wd", 15], ["fee", 5]]], "source": src_closure},
        features=["typed-racket", "closures", "stateful-local"],
    )
    add_pair(
        "wave16-racket-closure-ledger",
        "ledger-fee-neg",
        {"entry": "replay-ledger", "args": [20, [["fee", 25], ["dep", 10], ["wd", 5]]], "source": src_closure},
        {"entry": "replay-ledger", "args": [20, [["dep", 10], ["fee", 25], ["wd", 5]]], "source": src_closure},
        features=["typed-racket", "closures", "stateful-local"],
    )

    # -------------------------------------------------------------------------
    # 21. Continuation-Passing Style (CPS) Tree Flattener & Early Exit (2 pairs = 4)
    # -------------------------------------------------------------------------
    src_cps = """#lang typed/racket
(struct Leaf ([v : Integer]) #:transparent)
(struct Branch ([l : Tree] [r : Tree]) #:transparent)
(define-type Tree (U Leaf Branch))

(: build-tree (-> (Listof Integer) Tree))
(define (build-tree xs)
  (match xs
    [(list x) (Leaf x)]
    [_ (define mid (quotient (length xs) 2))
       (Branch (build-tree (take xs mid)) (build-tree (drop xs mid)))]))

(: product-cps (-> Tree (-> Integer Integer) Integer))
(define (product-cps t k)
  (match t
    [(Leaf 0) 0]
    [(Leaf v) (k v)]
    [(Branch l r)
     (product-cps l (lambda ([lv : Integer])
                      (product-cps r (lambda ([rv : Integer])
                                       (k (* lv rv))))))]))

(: tree-product (-> (Listof Integer) Integer))
(define (tree-product xs)
  (if (null? xs) 1 (product-cps (build-tree xs) (lambda ([x : Integer]) x))))
"""
    add_pair(
        "wave16-racket-cps-tree",
        "cps-zero-shortcircuit",
        {"entry": "tree-product", "args": [[2, 3, 4, 5]], "source": src_cps},
        {"entry": "tree-product", "args": [[2, 0, 4, 5]], "source": src_cps},
        tier=5,
        features=["typed-racket", "cps", "algebraic-types"],
    )
    add_pair(
        "wave16-racket-cps-tree",
        "cps-neg",
        {"entry": "tree-product", "args": [[-2, 3, -5]], "source": src_cps},
        {"entry": "tree-product", "args": [[-2, 3, 5]], "source": src_cps},
        tier=5,
        features=["typed-racket", "cps", "algebraic-types"],
    )

    # -------------------------------------------------------------------------
    # 22. #lang racket Macros: Threading Pipeline `~>` & `when-let` (2 pairs = 4)
    # -------------------------------------------------------------------------
    src_macro_pipe = """#lang racket
(define-syntax ~>
  (syntax-rules ()
    [(~> x) x]
    [(~> x (fn arg ...) more ...) (~> (fn x arg ...) more ...)]
    [(~> x fn more ...) (~> (fn x) more ...)]))

(define-syntax-rule (when-pos expr body)
  (let ([v expr])
    (if (> v 0) (body v) 0)))

(define (scale-add x factor offset)
  (+ (* x factor) offset))

(define (run-pipeline x factor offset)
  (when-pos (~> x
                (scale-add factor offset)
                (quotient 2)
                (- 3))
            (lambda (v) (* v v))))
"""
    add_pair(
        "wave16-racket-macro-pipeline",
        "macro-pos-vs-zero",
        {"entry": "run-pipeline", "args": [5, 3, 1], "source": src_macro_pipe},
        {"entry": "run-pipeline", "args": [1, 3, 1], "source": src_macro_pipe},
        features=["racket-macros", "syntax-rules"],
    )
    add_pair(
        "wave16-racket-macro-pipeline",
        "macro-factor",
        {"entry": "run-pipeline", "args": [4, 4, 2], "source": src_macro_pipe},
        {"entry": "run-pipeline", "args": [4, 2, 2], "source": src_macro_pipe},
        features=["racket-macros", "syntax-rules"],
    )

    # -------------------------------------------------------------------------
    # 23. #lang racket Macros: Mini State-Guard Rule DSL (2 pairs = 4)
    # -------------------------------------------------------------------------
    src_macro_dsl = """#lang racket
(define-syntax define-router
  (syntax-rules (=> default)
    [(define-router name (pat => handler) ... (default def-handler))
     (define (name cmd arg)
       (cond
         [(equal? cmd pat) (handler arg)] ...
         [else (def-handler arg)]))]))

(define-router dispatch-metric
  ("double" => (lambda (x) (* x 2)))
  ("square" => (lambda (x) (* x x)))
  ("clamp"  => (lambda (x) (max 0 (min 100 x))))
  (default     (lambda (x) (- x))))

(define (eval-commands cmds)
  (for/fold ([acc 0]) ([c (in-list cmds)])
    (+ acc (dispatch-metric (car c) (cadr c)))))
"""
    add_pair(
        "wave16-racket-macro-router",
        "router-ops",
        {"entry": "eval-commands", "args": [[["double", 7], ["square", 4], ["clamp", 140]]], "source": src_macro_dsl},
        {"entry": "eval-commands", "args": [[["double", 7], ["square", 4], ["unknown", 15]]], "source": src_macro_dsl},
        features=["racket-macros", "syntax-rules", "dsl"],
    )
    add_pair(
        "wave16-racket-macro-router",
        "router-clamp-neg",
        {"entry": "eval-commands", "args": [[["clamp", -20], ["square", 5], ["double", -3]]], "source": src_macro_dsl},
        {"entry": "eval-commands", "args": [[["clamp", 20], ["square", 5], ["double", -3]]], "source": src_macro_dsl},
        features=["racket-macros", "syntax-rules", "dsl"],
    )

    # -------------------------------------------------------------------------
    # 24. #lang racket Macros: Algebraic Pattern Rewriter (2 pairs = 4)
    # -------------------------------------------------------------------------
    src_macro_rew = """#lang racket
(define-syntax-rule (rewrite-step expr [pat rhs] ...)
  (match expr
    [pat rhs] ...
    [other other]))

(define (simplify e)
  (define reduced
    (match e
      [(list op a b) (list op (simplify a) (simplify b))]
      [x x]))
  (rewrite-step reduced
    [(list '+ 0 x) x]
    [(list '+ x 0) x]
    [(list '* 0 _) 0]
    [(list '* _ 0) 0]
    [(list '* 1 x) x]
    [(list '* x 1) x]
    [(list '+ (? number? a) (? number? b)) (+ a b)]
    [(list '* (? number? a) (? number? b)) (* a b)]))

(define (simplify-case which x)
  (define expr
    (cond
      [(= which 0) `(+ (* ,x 1) (+ 0 (* 2 3)))]
      [(= which 1) `(* (+ ,x 4) (* 0 9))]
      [else `(+ (* 1 (+ ,x 2)) (* 0 ,x))]))
  (format "~a" (simplify expr)))
"""
    add_pair(
        "wave16-racket-macro-rewriter",
        "rewrite-const",
        {"entry": "simplify-case", "args": [0, 5], "source": src_macro_rew},
        {"entry": "simplify-case", "args": [1, 5], "source": src_macro_rew},
        features=["racket-macros", "pattern-match"],
    )
    add_pair(
        "wave16-racket-macro-rewriter",
        "rewrite-sym",
        {"entry": "simplify-case", "args": [0, "x"], "source": src_macro_rew},
        {"entry": "simplify-case", "args": [2, "x"], "source": src_macro_rew},
        features=["racket-macros", "pattern-match"],
    )

    # -------------------------------------------------------------------------
    # 25. Multi-File Typed Racket Repo: Pricing & Discount Engine (2 pairs = 4)
    # -------------------------------------------------------------------------
    mf_price_types = """#lang typed/racket
(provide (struct-out LineItem) (struct-out PromoRule) line-subtotal)
(struct LineItem ([sku : String] [qty : Integer] [unit-cents : Integer]) #:transparent)
(struct PromoRule ([min-qty : Integer] [pct-off : Integer]) #:transparent)

(: line-subtotal (-> LineItem Integer))
(define (line-subtotal item)
  (* (LineItem-qty item) (LineItem-unit-cents item)))
"""
    mf_price_promo = """#lang typed/racket
(require "types.rkt")
(provide apply-promo)

(: apply-promo (-> LineItem PromoRule Integer))
(define (apply-promo item rule)
  (define base (line-subtotal item))
  (if (>= (LineItem-qty item) (PromoRule-min-qty rule))
      (- base (quotient (* base (PromoRule-pct-off rule)) 100))
      base))
"""
    mf_price_main = """#lang typed/racket
(require "types.rkt" "promo.rkt")
(provide checkout-total)

(: checkout-total (-> (Listof (List String Integer Integer)) Integer Integer Integer))
(define (checkout-total raw-items min-qty pct-off)
  (define rule (PromoRule min-qty pct-off))
  (for/fold ([sum : Integer 0]) ([row (in-list raw-items)])
    (define item (LineItem (car row) (cadr row) (caddr row)))
    (+ sum (apply-promo item rule))))
"""
    add_pair(
        "wave16-racket-mf-pricing",
        "mf-promo-threshold",
        {
            "entry": "checkout-total",
            "entryFile": "main.rkt",
            "files": {"main.rkt": mf_price_main, "types.rkt": mf_price_types, "promo.rkt": mf_price_promo},
            "args": [[["A", 3, 400], ["B", 2, 700], ["C", 5, 200]], 3, 10],
            "codeLoadPlan": [{"path": "types.rkt"}, {"path": "promo.rkt"}],
        },
        {
            "entry": "checkout-total",
            "entryFile": "main.rkt",
            "files": {"main.rkt": mf_price_main, "types.rkt": mf_price_types, "promo.rkt": mf_price_promo},
            "args": [[["A", 3, 400], ["B", 2, 700], ["C", 5, 200]], 4, 25],
            "codeLoadPlan": [{"path": "types.rkt"}, {"path": "promo.rkt"}],
        },
        tier=5,
        features=["typed-racket", "multifile", "parallel-code-load"],
    )
    add_pair(
        "wave16-racket-mf-pricing",
        "mf-promo-qty",
        {
            "entry": "checkout-total",
            "entryFile": "main.rkt",
            "files": {"main.rkt": mf_price_main, "types.rkt": mf_price_types, "promo.rkt": mf_price_promo},
            "args": [[["X", 2, 1000], ["Y", 6, 300]], 2, 15],
            "codeLoadPlan": [{"path": "types.rkt"}, {"path": "promo.rkt"}],
        },
        {
            "entry": "checkout-total",
            "entryFile": "main.rkt",
            "files": {"main.rkt": mf_price_main, "types.rkt": mf_price_types, "promo.rkt": mf_price_promo},
            "args": [[["X", 1, 1000], ["Y", 6, 300]], 2, 15],
            "codeLoadPlan": [{"path": "types.rkt"}, {"path": "promo.rkt"}],
        },
        tier=5,
        features=["typed-racket", "multifile", "parallel-code-load"],
    )

    # -------------------------------------------------------------------------
    # 26. Multi-File Typed Racket Repo: Policy Evaluator (2 pairs = 4)
    # -------------------------------------------------------------------------
    mf_pol_ast = """#lang typed/racket
(provide (struct-out Req) (struct-out Rule) match-rule)
(struct Req ([role : String] [level : Integer] [action : String]) #:transparent)
(struct Rule ([role : String] [min-level : Integer] [effect : String]) #:transparent)

(: match-rule (-> Req Rule (U String False)))
(define (match-rule req rule)
  (if (and (or (string=? (Rule-role rule) "*")
               (string=? (Rule-role rule) (Req-role req)))
           (>= (Req-level req) (Rule-min-level rule)))
      (Rule-effect rule)
      #f))
"""
    mf_pol_eval = """#lang typed/racket
(require "ast.rkt")
(provide decide-policy)

(: decide-policy (-> Req (Listof Rule) String))
(define (decide-policy req rules)
  (let loop : String ([rs : (Listof Rule) rules])
    (match rs
      ['() "deny"]
      [(cons r tail)
       (define eff (match-rule req r))
       (if eff eff (loop tail))])))
"""
    mf_pol_main = """#lang typed/racket
(require "ast.rkt" "eval.rkt")
(provide evaluate-access)

(: evaluate-access (-> String Integer String String))
(define (evaluate-access role level action)
  (define rules : (Listof Rule)
    (list (Rule "banned" 0 "deny")
          (Rule "admin" 5 "allow")
          (Rule "editor" 3 (if (string=? action "delete") "deny" "allow"))
          (Rule "*" 10 "allow")))
  (decide-policy (Req role level action) rules))
"""
    add_pair(
        "wave16-racket-mf-policy",
        "mf-pol-editor",
        {
            "entry": "evaluate-access",
            "entryFile": "main.rkt",
            "files": {"main.rkt": mf_pol_main, "ast.rkt": mf_pol_ast, "eval.rkt": mf_pol_eval},
            "args": ["editor", 4, "write"],
            "codeLoadPlan": [{"path": "ast.rkt"}, {"path": "eval.rkt"}],
        },
        {
            "entry": "evaluate-access",
            "entryFile": "main.rkt",
            "files": {"main.rkt": mf_pol_main, "ast.rkt": mf_pol_ast, "eval.rkt": mf_pol_eval},
            "args": ["editor", 4, "delete"],
            "codeLoadPlan": [{"path": "ast.rkt"}, {"path": "eval.rkt"}],
        },
        tier=5,
        features=["typed-racket", "multifile", "parallel-code-load"],
    )
    add_pair(
        "wave16-racket-mf-policy",
        "mf-pol-wildcard",
        {
            "entry": "evaluate-access",
            "entryFile": "main.rkt",
            "files": {"main.rkt": mf_pol_main, "ast.rkt": mf_pol_ast, "eval.rkt": mf_pol_eval},
            "args": ["guest", 10, "read"],
            "codeLoadPlan": [{"path": "ast.rkt"}, {"path": "eval.rkt"}],
        },
        {
            "entry": "evaluate-access",
            "entryFile": "main.rkt",
            "files": {"main.rkt": mf_pol_main, "ast.rkt": mf_pol_ast, "eval.rkt": mf_pol_eval},
            "args": ["banned", 12, "read"],
            "codeLoadPlan": [{"path": "ast.rkt"}, {"path": "eval.rkt"}],
        },
        tier=5,
        features=["typed-racket", "multifile", "parallel-code-load"],
    )

    # -------------------------------------------------------------------------
    # 27. CLI Typed Racket: CSV Column Aggregator (2 pairs = 4)
    # -------------------------------------------------------------------------
    src_cli_csv = """#lang typed/racket
(define args : (Listof String) (vector->list (current-command-line-arguments)))
(define mode : String (if (pair? args) (car args) "sum"))
(define raw : String (port->string (current-input-port)))
(define lines : (Listof String)
  (filter (lambda ([s : String]) (> (string-length s) 0))
          (string-split raw "\\n")))

(: parse-int (-> String Integer))
(define (parse-int s)
  (define v (string->number (string-trim s)))
  (if (exact-integer? v) v 0))

(define totals : (Immutable-HashTable String Integer)
  (for/fold ([h : (Immutable-HashTable String Integer) (hash)]) ([ln (in-list lines)])
    (define parts (string-split ln ","))
    (if (>= (length parts) 2)
        (let ([k (string-trim (car parts))]
              [v (parse-int (cadr parts))])
          (cond
            [(string=? mode "sum")
             (hash-update h k (lambda ([cur : Integer]) (+ cur v)) (lambda () 0))]
            [(string=? mode "max")
             (hash-update h k (lambda ([cur : Integer]) (max cur v)) (lambda () v))]
            [else
             (eprintf "unknown mode: ~a\\n" mode)
             (exit 2)]))
        h)))

(for ([k (in-list (sort (hash-keys totals) string<?))])
  (printf "~a=~a\\n" k (hash-ref totals k)))
"""
    add_pair(
        "wave16-racket-cli-csv",
        "cli-sum-vs-max",
        {"executionKind": "cli", "argv": ["sum"], "stdin": "eng,12\nops,5\neng,8\nops,9\n", "source": src_cli_csv},
        {"executionKind": "cli", "argv": ["max"], "stdin": "eng,12\nops,5\neng,8\nops,9\n", "source": src_cli_csv},
        features=["typed-racket", "cli"],
    )
    add_pair(
        "wave16-racket-cli-csv",
        "cli-bad-mode",
        {"executionKind": "cli", "argv": ["sum"], "stdin": "a,3\na,7\nb,4\n", "source": src_cli_csv},
        {"executionKind": "cli", "argv": ["avg"], "stdin": "a,3\na,7\nb,4\n", "source": src_cli_csv},
        features=["typed-racket", "cli", "exit-code"],
    )

    # -------------------------------------------------------------------------
    # 28. CLI #lang racket: Log Filter & Threshold Exit Code (2 pairs = 4)
    # -------------------------------------------------------------------------
    src_cli_log = """#lang racket
(define args (vector->list (current-command-line-arguments)))
(define limit (if (pair? args) (or (string->number (car args)) 1) 1))
(define lines (filter non-empty-string? (string-split (port->string (current-input-port)) "\\n")))

(define-values (errs warns)
  (for/fold ([e 0] [w 0]) ([ln (in-list lines)])
    (cond
      [(string-prefix? ln "ERROR:") (values (+ e 1) w)]
      [(string-prefix? ln "WARN:")  (values e (+ w 1))]
      [else (values e w)])))

(printf "errors=~a warns=~a\\n" errs warns)
(when (> errs limit)
  (eprintf "threshold exceeded (~a > ~a)\\n" errs limit)
  (exit 1))
"""
    add_pair(
        "wave16-racket-cli-logfilter",
        "cli-log-threshold",
        {"executionKind": "cli", "argv": ["2"], "stdin": "INFO:boot\nWARN:disk\nERROR:db\nERROR:net\n", "source": src_cli_log},
        {"executionKind": "cli", "argv": ["1"], "stdin": "INFO:boot\nWARN:disk\nERROR:db\nERROR:net\n", "source": src_cli_log},
        features=["racket", "cli", "exit-code"],
    )
    add_pair(
        "wave16-racket-cli-logfilter",
        "cli-log-clean",
        {"executionKind": "cli", "argv": ["0"], "stdin": "INFO:ok\nWARN:slow\n", "source": src_cli_log},
        {"executionKind": "cli", "argv": ["0"], "stdin": "INFO:ok\nERROR:crash\n", "source": src_cli_log},
        features=["racket", "cli", "exit-code"],
    )

    # -------------------------------------------------------------------------
    # 29. Stateful Host RPC Typed Racket: Config-Driven KV/FS Sync (2 pairs = 4)
    # -------------------------------------------------------------------------
    src_host_sync = """#lang typed/racket
(require/typed "host.rkt"
  [host-env-get (-> String (U String False))]
  [host-fs-exists (-> String Boolean)]
  [host-fs-read-text (-> String String)]
  [host-fs-write-text (-> String String Void)]
  [host-kv-get-int (-> String (U Integer False))]
  [host-kv-set (-> String Any Void)])

(: sync-ledger (-> String Integer))
(define (sync-ledger key)
  (define mode (or (host-env-get "SYNC_MODE") "add"))
  (define cur (or (host-kv-get-int key) 0))
  (define delta : Integer
    (if (host-fs-exists "/delta.txt")
        (let ([parsed (string->number (string-trim (host-fs-read-text "/delta.txt")))])
          (if (exact-integer? parsed) parsed 0))
        0))
  (define nxt : Integer
    (if (string=? mode "mul") (* cur (max 1 delta)) (+ cur delta)))
  (host-kv-set key nxt)
  (host-fs-write-text "/audit.log" (format "~a:~a->~a" mode cur nxt))
  nxt)
"""
    add_pair(
        "wave16-racket-host-sync",
        "host-sync-mode",
        {
            "entry": "sync-ledger",
            "args": ["bal"],
            "worldMode": "stateful",
            "initialWorld": {"env": {"SYNC_MODE": "add"}, "kv": {"bal": 12}, "fs": {"/delta.txt": "5"}},
            "source": src_host_sync,
        },
        {
            "entry": "sync-ledger",
            "args": ["bal"],
            "worldMode": "stateful",
            "initialWorld": {"env": {"SYNC_MODE": "mul"}, "kv": {"bal": 12}, "fs": {"/delta.txt": "5"}},
            "source": src_host_sync,
        },
        tier=5,
        features=["typed-racket", "stateful-world", "host-rpc"],
    )
    add_pair(
        "wave16-racket-host-sync",
        "host-sync-missing-file",
        {
            "entry": "sync-ledger",
            "args": ["bal"],
            "worldMode": "stateful",
            "initialWorld": {"env": {"SYNC_MODE": "add"}, "kv": {"bal": 9}, "fs": {"/delta.txt": "7"}},
            "source": src_host_sync,
        },
        {
            "entry": "sync-ledger",
            "args": ["bal"],
            "worldMode": "stateful",
            "initialWorld": {"env": {"SYNC_MODE": "add"}, "kv": {"bal": 9}, "fs": {}},
            "source": src_host_sync,
        },
        tier=5,
        features=["typed-racket", "stateful-world", "host-rpc"],
    )

    # -------------------------------------------------------------------------
    # 30. Stateful Host RPC Typed Racket: Cache-Aside HTTP Fetcher (2 pairs = 4)
    # -------------------------------------------------------------------------
    src_host_cache = """#lang typed/racket
(require/typed "host.rkt"
  [host-kv-get-str (-> String (U String False))]
  [host-kv-set (-> String Any Void)]
  [host-http-get (-> String (HashTable Symbol Any))]
  [host-fs-write-text (-> String String Void)])

(: fetch-cached (-> String String String))
(define (fetch-cached key url)
  (define hit (host-kv-get-str key))
  (cond
    [hit
     (host-fs-write-text "/cache.status" "HIT")
     (string-append "cached:" hit)]
    [else
     (define resp (host-http-get url))
     (define status (hash-ref resp 'status (lambda () 0)))
     (define body (format "~a" (hash-ref resp 'body (lambda () ""))))
     (cond
       [(equal? status 200)
        (host-kv-set key body)
        (host-fs-write-text "/cache.status" "MISS-STORED")
        (string-append "fetched:" body)]
       [else
        (host-fs-write-text "/cache.status" "MISS-ERR")
        (format "err:~a" status)])]))
"""
    add_pair(
        "wave16-racket-host-cache",
        "host-cache-hit-vs-miss",
        {
            "entry": "fetch-cached",
            "args": ["user:1", "https://api.example/u/1"],
            "worldMode": "stateful",
            "initialWorld": {"kv": {"user:1": "alice"}, "fs": {}},
            "fixture": {"calls": []},
            "source": src_host_cache,
        },
        {
            "entry": "fetch-cached",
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
        features=["typed-racket", "stateful-world", "host-rpc", "http"],
    )
    add_pair(
        "wave16-racket-host-cache",
        "host-cache-200-vs-503",
        {
            "entry": "fetch-cached",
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
            "entry": "fetch-cached",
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
        features=["typed-racket", "stateful-world", "host-rpc", "http"],
    )

    return specs


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.out_dir / "racket.jsonl"
    ckpt_path = args.out_dir / ".racket-ckpt.jsonl"
    specs = build_racket_specs()

    cached_by_id: dict[str, dict[str, Any]] = {}
    if ckpt_path.is_file():
        with ckpt_path.open("r", encoding="utf-8") as cfh:
            for line in cfh:
                s = line.strip()
                if s:
                    obj = json.loads(s)
                    cached_by_id[str(obj["id"])] = obj

    exported_rows: list[dict[str, Any]] = []
    by_pair: dict[str, list[dict[str, Any]]] = {}
    typed_count = 0

    with ckpt_path.open("a", encoding="utf-8") as cfh:
        for idx, spec in enumerate(specs, start=1):
            src = spec.get("source") or (spec.get("files") or {}).get(spec.get("entryFile", ""), "")
            if "#lang typed/racket" in src:
                typed_count += 1
            if spec["id"] in cached_by_id:
                ex = cached_by_id[spec["id"]]
            else:
                ex = export_multilang_example(spec, trace_format="compact", reasoning_channel="thinking")
                ex["split"] = "train"
                ex["split_component"] = f"wave16:racket:{spec['family']}"
                ex["taskHash"] = _sha256(_json_compact(ex["task"]))
                cfh.write(_json_compact(ex) + "\n")
                cfh.flush()
            exported_rows.append(ex)
            pid = (spec.get("metadata") or {}).get("pairId")
            if pid:
                by_pair.setdefault(pid, []).append(ex)
            if idx % 20 == 0 or idx == len(specs):
                print(f"[wave16-racket] exported {idx}/{len(specs)} (typed={typed_count})", file=sys.stderr, flush=True)

    # Verify strict counterfactual divergence on every pair
    non_divergent: list[str] = []
    for pid, members in sorted(by_pair.items()):
        if len(members) >= 2:
            sigs = {_final_sig(m) for m in members}
            if len(sigs) < 2:
                non_divergent.append(pid)
    if non_divergent:
        raise RuntimeError(f"Non-divergent Racket counterfactual pairs: {non_divergent}")

    with out_path.open("w", encoding="utf-8") as fh:
        for row in exported_rows:
            fh.write(_json_compact(row) + "\n")
    ckpt_path.unlink(missing_ok=True)

    fams = sorted({r["family"] for r in exported_rows})
    summary = {
        "language": "racket",
        "output": str(out_path),
        "totalTasks": len(exported_rows),
        "typedRacketTasks": typed_count,
        "typedRacketPct": round(100.0 * typed_count / max(1, len(exported_rows)), 1),
        "uniqueFamilies": len(fams),
        "causalPairs": len(by_pair),
        "allPairsDiverged": True,
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
