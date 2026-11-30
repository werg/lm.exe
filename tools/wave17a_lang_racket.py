"""Wave 17A & RealPolyglotBench v2 Part 1 — Real-OSS Racket / Typed Racket (v8.15) Messy Real-I/O Builder.

Wave 17A Training (6 real GitHub OSS repos x 4 tasks = 24 tasks, 12 causal pairs, 6 families):
  1. takikawa/tr-pfds           (#lang typed/racket PFDS heaps/queues)  [4 tasks, 2 pairs, handover on pair 2]
  2. racket/math                (#lang typed/racket statistics/numth)   [4 tasks, 2 pairs, handover on pair 2]
  3. racket/data                (Racket OSS interval-map/heap/queue)    [4 tasks, 2 pairs]
  4. racket/net                 (Racket OSS RFC-822 head/uri-codec)     [4 tasks, 2 pairs]
  5. greghendershott/rackjure   (Clojure-style threading & dict utils)  [4 tasks, 2 pairs]
  6. lexi-lambda/threading      (Racket threading macro library)        [4 tasks, 2 pairs]

RealPolyglotBench v2 Part 1 Held-Out (`racket-fp-hard`, 3 DISJOINT real GitHub OSS repos -> 10 tasks, 5 pairs):
  1. bennn/gtp-benchmarks       (#lang typed/racket multi-file apps)    [4 tasks, 2 pairs, handover on pair 2]
  2. greghendershott/markdown   (Multi-file Markdown parser/renderer)   [4 tasks, 2 pairs]
  3. racket/srfi                (Real SRFI FP list/string libraries)    [2 tasks, 1 pair]
"""

from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Any

from wave17a_oss_lib import (
    build_and_export_oss_task,
    clone_oss_repo,
    verify_pair_divergence,
)

RKT_HTTP_CLIENT = r"""#lang racket/base
(require net/url
         racket/port
         racket/string
         racket/list)

(provide http-resp
         http-resp?
         http-resp-status
         http-resp-body
         http-resp-tries
         http-request
         http-get-retry)

(struct http-resp (status body tries) #:transparent)

(define (parse-status-code header-str)
  (define m (regexp-match #rx"^HTTP/[0-9.]+ ([0-9]+)" header-str))
  (if m (string->number (cadr m)) 0))

(define (http-request base-url method path [auth ""] [payload ""])
  (define full-url (string->url (string-append base-url path)))
  (define headers
    (append
     (if (non-empty-string? auth) (list (string-append "Authorization: " auth)) '())
     (if (non-empty-string? payload) (list "Content-Type: application/json") '())))
  (define-values (status body)
    (cond
      [(string=? method "POST")
       (define p (post-impure-port full-url (string->bytes/utf-8 payload) headers))
       (define raw (port->string p))
       (close-input-port p)
       (define parts (regexp-split #rx"\r\n\r\n" raw))
       (values (parse-status-code (car parts))
               (if (> (length parts) 1) (string-join (cdr parts) "\r\n\r\n") ""))]
      [else
       (define p (get-impure-port full-url headers))
       (define raw (port->string p))
       (close-input-port p)
       (define parts (regexp-split #rx"\r\n\r\n" raw))
       (values (parse-status-code (car parts))
               (if (> (length parts) 1) (string-join (cdr parts) "\r\n\r\n") ""))]))
  (http-resp status body 1))

(define (http-get-retry base-url path [auth ""] [max-attempts 2])
  (define cap (max 1 max-attempts))
  (let loop ([n 1])
    (define r (http-request base-url "GET" path auth ""))
    (if (and (< n cap) (or (= (http-resp-status r) 503) (= (http-resp-status r) 429)))
        (loop (+ n 1))
        (http-resp (http-resp-status r) (http-resp-body r) n))))
"""

RKT_FS_STORE = r"""#lang racket/base
(require racket/file
         racket/path)

(provide fs-read-text
         fs-write-atomic
         fs-append-line
         fs-remove-if-exists)

(define (ensure-parent p)
  (define dir (path-only p))
  (when dir (make-directory* dir)))

(define (fs-read-text p)
  (file->string p))

(define (fs-write-atomic p content)
  (ensure-parent p)
  (define tmp (string-append p ".tmp"))
  (display-to-file content tmp #:exists 'replace)
  (rename-file-or-directory tmp p #t))

(define (fs-append-line p line)
  (ensure-parent p)
  (display-to-file (string-append line "\n") p #:exists 'append))

(define (fs-remove-if-exists p)
  (when (file-exists? p)
    (delete-file p)))
"""

RKT_POLICY = r"""#lang racket/base
(require racket/string)

(provide runtime-policy
         runtime-policy?
         runtime-policy-api-base
         runtime-policy-app-env
         runtime-policy-api-token
         runtime-policy-max-retries
         runtime-policy-strict-mode
         load-policy)

(struct runtime-policy (api-base app-env api-token max-retries strict-mode) #:transparent)

(define (env-or k def)
  (define v (getenv k))
  (if (and v (non-empty-string? v)) v def))

(define (load-policy)
  (define base (env-or "API_BASE_URL" "http://127.0.0.1:80"))
  (define env (env-or "APP_ENV" "dev"))
  (define tok (env-or "API_TOKEN" ""))
  (define ret (max 1 (or (string->number (env-or "MAX_RETRIES" "2")) 2)))
  (define strict (member (env-or "STRICT_MODE" "0") '("1" "true" "TRUE")))
  (runtime-policy base env tok ret (and strict #t)))
"""

RKT_REPORT = r"""#lang racket/base
(require racket/string)

(provide kv-line render-lines)

(define (kv-line k v)
  (format "~a=~a" k v))

(define (render-lines xs)
  (string-append (string-join xs "\n") "\n"))
"""


def _strip_module_plus_test(src: str) -> str:
    """Strip inline `(module+ test ...)` and `(module* test ...)` submodules that import `rackunit`."""
    out: list[str] = []
    i = 0
    n = len(src)
    while i < n:
        m = re.search(r"\(module[+*]\s+test\b", src[i:])
        if not m:
            out.append(src[i:])
            break
        idx = i + m.start()
        out.append(src[i:idx])
        depth = 0
        j = idx
        in_str = False
        esc = False
        while j < n:
            ch = src[j]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
            else:
                if ch == '"':
                    in_str = True
                elif ch == "(":
                    depth += 1
                elif ch == ")":
                    depth -= 1
                    if depth == 0:
                        j += 1
                        break
            j += 1
        i = j
    return "".join(out)


def _collect_rkt_files(
    repo_dir: Path,
    mapping: dict[str, str],
    *,
    rewrites: list[tuple[str, str]] | None = None,
) -> dict[str, str]:
    out: dict[str, str] = {}
    for dest_rel, src_rel in mapping.items():
        p = repo_dir / src_rel
        if not p.is_file():
            raise FileNotFoundError(f"Missing Racket OSS file: {src_rel} in {repo_dir}")
        txt = _strip_module_plus_test(p.read_text(encoding="utf-8", errors="replace"))
        for pat, rep in (rewrites or []):
            txt = re.sub(pat, rep, txt)
        out[dest_rel] = txt
    return out


def _run_rkt_repo_specs(
    repo: str,
    oss_map: dict[str, str],
    family: str,
    main_rkt: str,
    pairs: list[dict[str, Any]],
    *,
    split: str,
    split_prefix: str,
    rewrites: list[tuple[str, str]] | None = None,
    track: str | None = None,
    benchmark: str | None = None,
    features: list[str] | None = None,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with clone_oss_repo(repo) as (repo_dir, oss_meta):
        oss_texts = _collect_rkt_files(repo_dir, oss_map, rewrites=rewrites)
        files = {
            **oss_texts,
            "src/http-client.rkt": RKT_HTTP_CLIENT,
            "src/fs-store.rkt": RKT_FS_STORE,
            "src/policy.rkt": RKT_POLICY,
            "src/report.rkt": RKT_REPORT,
            "src/main.rkt": main_rkt,
        }
        oss_file_list = sorted(oss_texts.keys())
        for pair in pairs:
            pair_rows: list[dict[str, Any]] = []
            for role, item in (("base", pair["a"]), ("counterfactual", pair["b"])):
                task: dict[str, Any] = {
                    "id": item["id"],
                    "family": family,
                    "language": "racket",
                    "executionKind": "cli",
                    "worldMode": "stateful",
                    "realIo": True,
                    "batchCommutativeReads": True,
                    "files": files,
                    "entryFile": "src/main.rkt",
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
                    split_component=f"{split_prefix}:racket:{family}",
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
# Wave 17A Racket Training Builder (6 real OSS repos -> 24 tasks, 12 pairs)
# ---------------------------------------------------------------------------

def build_wave17a_racket_tasks() -> list[dict[str, Any]]:
    all_rows: list[dict[str, Any]] = []
    errors: list[str] = []

    # 1. takikawa/tr-pfds — #lang typed/racket Binomial Heap priority scheduler!
    pfds_main = r"""#lang typed/racket
(require "../vendor/pfds/heap/binomial.rkt")
(require/typed "http-client.rkt"
  [#:opaque HttpResp http-resp?]
  [http-resp-status (-> HttpResp Integer)]
  [http-resp-body (-> HttpResp String)]
  [http-resp-tries (-> HttpResp Integer)]
  [http-request (-> String String String String String HttpResp)]
  [http-get-retry (-> String String String Integer HttpResp)])
(require/typed "fs-store.rkt"
  [fs-read-text (-> String String)]
  [fs-write-atomic (-> String String Void)]
  [fs-append-line (-> String String Void)]
  [fs-remove-if-exists (-> String Void)])
(require/typed "policy.rkt"
  [#:opaque RuntimePolicy runtime-policy?]
  [runtime-policy-api-base (-> RuntimePolicy String)]
  [runtime-policy-api-token (-> RuntimePolicy String)]
  [runtime-policy-max-retries (-> RuntimePolicy Integer)]
  [load-policy (-> RuntimePolicy)])

(struct Job ([prio : Integer] [name : String]) #:transparent)

(: job<? (-> Job Job Boolean))
(define (job<? a b)
  (or (< (Job-prio a) (Job-prio b))
      (and (= (Job-prio a) (Job-prio b))
           (string<? (Job-name a) (Job-name b)))))

(: parse-jobs (-> String (Listof Job)))
(define (parse-jobs text)
  (for/fold ([acc : (Listof Job) '()]) ([ln (in-list (string-split text "\n"))])
    (define parts (string-split (string-trim ln) ":"))
    (if (= (length parts) 2)
        (let ([p (string->number (first parts))])
          (if (exact-integer? p)
              (cons (Job p (second parts)) acc)
              acc))
        acc)))

(: drain-heap (-> (Heap Job) (Listof Job)))
(define (drain-heap h)
  (if (empty? h)
      '()
      (cons (find-min/max h) (drain-heap (delete-min/max h)))))

(define pol (load-policy))
(define cli-args (vector->list (current-command-line-arguments)))
(define queue-name (if (pair? cli-args) (car cli-args) "default"))
(define local-jobs (parse-jobs (fs-read-text "data/local_jobs.txt")))
(define auth (if (string=? (runtime-policy-api-token pol) "") "" (string-append "Bearer " (runtime-policy-api-token pol))))
(define path (string-append "/v1/jobs?q=" queue-name))
(define r1 (http-get-retry (runtime-policy-api-base pol) path auth (runtime-policy-max-retries pol)))
(define-values (resp tries)
  (if (= (http-resp-status r1) 401)
      (let* ([ref (http-request (runtime-policy-api-base pol) "POST" "/v1/auth/refresh" "" "{\"scope\":\"jobs\"}")]
             [new-auth (string-append "Bearer " (string-trim (http-resp-body ref)))]
             [r2 (http-get-retry (runtime-policy-api-base pol) path new-auth (runtime-policy-max-retries pol))])
        (values r2 (+ (http-resp-tries r1) (http-resp-tries r2))))
      (values r1 (http-resp-tries r1))))
(unless (= (http-resp-status resp) 200) (exit 4))

(define remote-jobs (parse-jobs (http-resp-body resp)))
(define h : (Heap Job)
  (for/fold ([acc : (Heap Job) (heap job<?)]) ([j (in-list (append local-jobs remote-jobs))])
    (insert j acc)))
(define ordered (drain-heap h))
(define out-lines
  (for/list : (Listof String) ([j (in-list ordered)])
    (format "~a:~a" (Job-prio j) (Job-name j))))
(fs-write-atomic "out/schedule.txt" (string-append (string-join out-lines "\n") "\n"))
(fs-remove-if-exists "locks/sched.lock")
(printf "TR_PFDS queue=~a count=~a top=~a tries=~a\n"
        queue-name (length ordered)
        (if (pair? ordered) (Job-name (car ordered)) "none")
        tries)
"""
    try:
        all_rows.extend(_run_rkt_repo_specs(
            "takikawa/tr-pfds",
            {"vendor/pfds/heap/binomial.rkt": "pfds/heap/binomial.rkt"},
            "w17a-rkt-trpfds-scheduler",
            pfds_main,
            [
                {
                    "pair_id": "w17a-rkt-pfds-pair-retry-auth",
                    "features": ["typed-racket", "tr-pfds", "http-retry", "auth-refresh"],
                    "a": {
                        "id": "w17a-rkt-pfds-retry-a",
                        "argv": ["critical"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "ok-1", "MAX_RETRIES": "3"},
                            "fs": {"data/local_jobs.txt": "5:backup\n2:billing\n", "locks/sched.lock": "1"},
                        },
                        "httpFixtures": [
                            {
                                "method": "GET", "path": "/v1/jobs", "query": {"q": "critical"},
                                "headers": {"Authorization": "Bearer ok-1"},
                                "responses": [
                                    {"status": 503, "body": "wait"},
                                    {"status": 200, "responseHeaders": {"Content-Type": "text/plain"}, "body": "1:alert\n4:index\n"},
                                ],
                            }
                        ],
                    },
                    "b": {
                        "id": "w17a-rkt-pfds-auth-b",
                        "argv": ["critical"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local", "API_TOKEN": "old-1", "MAX_RETRIES": "2"},
                            "fs": {"data/local_jobs.txt": "5:backup\n2:billing\n", "locks/sched.lock": "1"},
                        },
                        "httpFixtures": [
                            {"method": "GET", "path": "/v1/jobs", "query": {"q": "critical"}, "headers": {"Authorization": "Bearer old-1"}, "status": 401, "body": "expired"},
                            {"method": "POST", "path": "/v1/auth/refresh", "status": 200, "responseHeaders": {"Content-Type": "text/plain"}, "body": "fresh-2"},
                            {"method": "GET", "path": "/v1/jobs", "query": {"q": "critical"}, "headers": {"Authorization": "Bearer fresh-2"}, "status": 200, "responseHeaders": {"Content-Type": "text/plain"}, "body": "3:sync\n2:audit\n"},
                        ],
                    },
                },
                {
                    "pair_id": "w17a-rkt-pfds-pair-tiebreak",
                    "enable_handover": True,
                    "handover_summary": "Loaded Typed Racket takikawa/tr-pfds binomial heap and merged local + HTTP jobs; drain sorted schedule.",
                    "features": ["typed-racket", "tr-pfds"],
                    "a": {
                        "id": "w17a-rkt-pfds-tie-a-c",
                        "argv": ["batch"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local"},
                            "fs": {"data/local_jobs.txt": "2:zebra\n"},
                        },
                        "httpFixtures": [
                            {"method": "GET", "path": "/v1/jobs", "query": {"q": "batch"}, "status": 200, "responseHeaders": {"Content-Type": "text/plain"}, "body": "2:alpha\n"},
                        ],
                    },
                    "b": {
                        "id": "w17a-rkt-pfds-tie-b-d",
                        "argv": ["batch"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local"},
                            "fs": {"data/local_jobs.txt": "1:zebra\n"},
                        },
                        "httpFixtures": [
                            {"method": "GET", "path": "/v1/jobs", "query": {"q": "batch"}, "status": 200, "responseHeaders": {"Content-Type": "text/plain"}, "body": "2:alpha\n"},
                        ],
                    },
                },
            ],
            split="train",
            split_prefix="wave17a",
            features=["takikawa-tr-pfds", "typed-racket"],
        ))
    except Exception as exc:
        errors.append(f"rkt/tr-pfds: {exc}")

    # 2. racket/math — #lang typed/racket number-theory divisibility & Bezout solver
    math_main = r"""#lang typed/racket
(require "../vendor/math/divisibility.rkt")
(require/typed "http-client.rkt"
  [#:opaque HttpResp http-resp?]
  [http-resp-status (-> HttpResp Integer)]
  [http-resp-body (-> HttpResp String)]
  [http-resp-tries (-> HttpResp Integer)]
  [http-request (-> String String String String String HttpResp)]
  [http-get-retry (-> String String String Integer HttpResp)])
(require/typed "fs-store.rkt"
  [fs-read-text (-> String String)]
  [fs-write-atomic (-> String String Void)]
  [fs-remove-if-exists (-> String Void)])
(require/typed "policy.rkt"
  [#:opaque RuntimePolicy runtime-policy?]
  [runtime-policy-api-base (-> RuntimePolicy String)]
  [runtime-policy-max-retries (-> RuntimePolicy Integer)]
  [load-policy (-> RuntimePolicy)])

(: parse-ints (-> String (Listof Integer)))
(define (parse-ints s)
  (for/fold ([acc : (Listof Integer) '()]) ([tok (in-list (string-split s))])
    (define n (string->number tok))
    (if (exact-integer? n) (append acc (list n)) acc)))

(define pol (load-policy))
(define cli-args (vector->list (current-command-line-arguments)))
(define ring (if (pair? cli-args) (car cli-args) "ring1"))
(define local-ns (parse-ints (fs-read-text "data/moduli.txt")))
(define resp (http-get-retry (runtime-policy-api-base pol) (string-append "/v1/moduli?ring=" ring) "" (runtime-policy-max-retries pol)))
(unless (= (http-resp-status resp) 200) (exit 4))

(define all-ns (append local-ns (parse-ints (http-resp-body resp))))
(define pair-coprime (if (>= (length all-ns) 2) (pairwise-coprime? (first all-ns) (second all-ns)) #f))
(define bez (if (>= (length all-ns) 2) (bezout (first all-ns) (second all-ns)) '(0 0)))
(define div-ok (if (>= (length all-ns) 3) (divides? (first all-ns) (third all-ns)) #f))
(define out (format "ring=~a\ncoprime=~a\nbezout=~a,~a\ndivides=~a\n"
                    ring pair-coprime (first bez) (second bez) div-ok))
(fs-write-atomic "out/number_theory.txt" out)
(fs-remove-if-exists "locks/math.lock")
(define ack (http-request (runtime-policy-api-base pol) "POST" "/v1/moduli/ack" "" out))
(printf "TR_MATH ring=~a coprime=~a bezout=~a,~a div=~a ack=~a\n"
        ring pair-coprime (first bez) (second bez) div-ok (http-resp-status ack))
"""
    try:
        all_rows.extend(_run_rkt_repo_specs(
            "racket/math",
            {
                "vendor/math/divisibility.rkt": "math-lib/math/private/number-theory/divisibility.rkt",
            },
            "w17a-rkt-math-number-theory",
            math_main,
            [
                {
                    "pair_id": "w17a-rkt-math-pair-coprime",
                    "features": ["typed-racket", "racket-math", "http-post"],
                    "a": {
                        "id": "w17a-rkt-math-coprime-a",
                        "argv": ["r1"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local"},
                            "fs": {"data/moduli.txt": "17\n", "locks/math.lock": "1"},
                        },
                        "httpFixtures": [
                            {"method": "GET", "path": "/v1/moduli", "query": {"ring": "r1"}, "status": 200, "responseHeaders": {"Content-Type": "text/plain"}, "body": "23 51"},
                            {"method": "POST", "path": "/v1/moduli/ack", "status": 200, "body": "ok"},
                        ],
                    },
                    "b": {
                        "id": "w17a-rkt-math-shared-b",
                        "argv": ["r1"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local"},
                            "fs": {"data/moduli.txt": "18\n", "locks/math.lock": "1"},
                        },
                        "httpFixtures": [
                            {"method": "GET", "path": "/v1/moduli", "query": {"ring": "r1"}, "status": 200, "responseHeaders": {"Content-Type": "text/plain"}, "body": "24 55"},
                            {"method": "POST", "path": "/v1/moduli/ack", "status": 200, "body": "ok"},
                        ],
                    },
                },
                {
                    "pair_id": "w17a-rkt-math-pair-handover",
                    "enable_handover": True,
                    "handover_summary": "Loaded Typed Racket racket/math divisibility/bezout module and fetched remote moduli; write number_theory.txt and POST ack.",
                    "features": ["typed-racket", "racket-math", "http-retry"],
                    "a": {
                        "id": "w17a-rkt-math-retry-c",
                        "argv": ["r2"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local", "MAX_RETRIES": "3"},
                            "fs": {"data/moduli.txt": "13\n"},
                        },
                        "httpFixtures": [
                            {
                                "method": "GET", "path": "/v1/moduli", "query": {"ring": "r2"},
                                "responses": [{"status": 503, "body": "wait"}, {"status": 200, "responseHeaders": {"Content-Type": "text/plain"}, "body": "31 39"}],
                            },
                            {"method": "POST", "path": "/v1/moduli/ack", "status": 202, "body": "ok"},
                        ],
                    },
                    "b": {
                        "id": "w17a-rkt-math-nondiv-d",
                        "argv": ["r2"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local", "MAX_RETRIES": "3"},
                            "fs": {"data/moduli.txt": "13\n"},
                        },
                        "httpFixtures": [
                            {"method": "GET", "path": "/v1/moduli", "query": {"ring": "r2"}, "status": 200, "responseHeaders": {"Content-Type": "text/plain"}, "body": "26 40"},
                            {"method": "POST", "path": "/v1/moduli/ack", "status": 202, "body": "ok"},
                        ],
                    },
                },
            ],
            split="train",
            split_prefix="wave17a",
            features=["racket-math", "typed-racket"],
        ))
    except Exception as exc:
        errors.append(f"rkt/math: {exc}")

    # 3. racket/data — Real Racket OSS Binary Heap (`data/heap.rkt`) task dispatcher
    data_main = r"""#lang racket/base
(require racket/string
         racket/list
         "../vendor/data/heap.rkt"
         "http-client.rkt"
         "fs-store.rkt"
         "policy.rkt"
         "report.rkt")

(define pol (load-policy))
(define args (vector->list (current-command-line-arguments)))
(define take-n (if (pair? args) (or (string->number (car args)) 2) 2))

(define h (make-heap (lambda (a b)
                       (or (< (car a) (car b))
                           (and (= (car a) (car b)) (string<? (cdr a) (cdr b)))))))

(define (ingest! text)
  (for ([ln (in-list (string-split text "\n"))])
    (define ps (string-split (string-trim ln) ":"))
    (when (= (length ps) 2)
      (define p (string->number (first ps)))
      (when p (heap-add! h (cons p (second ps)))))))

(ingest! (fs-read-text "data/local_tasks.txt"))
(define resp (http-get-retry (runtime-policy-api-base pol) "/v1/remote-tasks" "" (runtime-policy-max-retries pol)))
(when (= (http-resp-status resp) 200)
  (ingest! (http-resp-body resp)))

(define picked
  (let loop ([k take-n] [acc '()])
    (if (or (<= k 0) (= (heap-count h) 0))
        (reverse acc)
        (let ([m (heap-min h)])
          (heap-remove-min! h)
          (loop (- k 1) (cons (format "~a:~a" (car m) (cdr m)) acc))))))

(fs-write-atomic "out/picked.txt" (render-lines picked))
(fs-remove-if-exists "locks/heap.lock")
(printf "RKT_HEAP picked=~a remaining=~a top=~a tries=~a\n"
        (length picked) (heap-count h) (if (pair? picked) (car picked) "none") (http-resp-tries resp))
"""
    try:
        all_rows.extend(_run_rkt_repo_specs(
            "racket/data",
            {"vendor/data/heap.rkt": "data-lib/data/heap.rkt"},
            "w17a-rkt-data-heap",
            data_main,
            [
                {
                    "pair_id": "w17a-rkt-data-pair-take",
                    "features": ["racket-data", "binary-heap", "lock-unlink"],
                    "a": {
                        "id": "w17a-rkt-data-take2-a",
                        "argv": ["2"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local"},
                            "fs": {"data/local_tasks.txt": "5:backup\n3:audit\n", "locks/heap.lock": "1"},
                        },
                        "httpFixtures": [
                            {"method": "GET", "path": "/v1/remote-tasks", "status": 200, "responseHeaders": {"Content-Type": "text/plain"}, "body": "1:alert\n4:sync\n"},
                        ],
                    },
                    "b": {
                        "id": "w17a-rkt-data-take3-b",
                        "argv": ["3"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local"},
                            "fs": {"data/local_tasks.txt": "5:backup\n3:audit\n", "locks/heap.lock": "1"},
                        },
                        "httpFixtures": [
                            {"method": "GET", "path": "/v1/remote-tasks", "status": 200, "responseHeaders": {"Content-Type": "text/plain"}, "body": "1:alert\n4:sync\n"},
                        ],
                    },
                },
                {
                    "pair_id": "w17a-rkt-data-pair-retry",
                    "features": ["racket-data", "http-retry"],
                    "a": {
                        "id": "w17a-rkt-data-retry-c",
                        "argv": ["2"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local", "MAX_RETRIES": "3"},
                            "fs": {"data/local_tasks.txt": "8:cleanup\n"},
                        },
                        "httpFixtures": [
                            {
                                "method": "GET", "path": "/v1/remote-tasks",
                                "responses": [{"status": 503, "body": "wait"}, {"status": 200, "responseHeaders": {"Content-Type": "text/plain"}, "body": "2:deploy\n"}],
                            }
                        ],
                    },
                    "b": {
                        "id": "w17a-rkt-data-offline-d",
                        "argv": ["2"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local", "MAX_RETRIES": "1"},
                            "fs": {"data/local_tasks.txt": "8:cleanup\n"},
                        },
                        "httpFixtures": [
                            {"method": "GET", "path": "/v1/remote-tasks", "status": 503, "body": "wait"},
                        ],
                    },
                },
            ],
            split="train",
            split_prefix="wave17a",
            features=["racket-data"],
        ))
    except Exception as exc:
        errors.append(f"rkt/data: {exc}")

    # 4. racket/net — Real Racket OSS Cookie parser (`net/cookie.rkt`) + RBTree
    net_main = r"""#lang racket/base
(require racket/string
         racket/list
         "../vendor/net/cookie.rkt"
         "http-client.rkt"
         "fs-store.rkt"
         "policy.rkt"
         "report.rkt")

(define pol (load-policy))
(define args (vector->list (current-command-line-arguments)))
(define msg-id (if (pair? args) (car args) "m1"))
(define local-cookie (string-trim (fs-read-text "data/cookie.hdr")))
(define local-role (let ([vs (get-cookie "role" local-cookie)]) (if (pair? vs) (car vs) "guest")))

(define resp (http-get-retry (runtime-policy-api-base pol)
                             (string-append "/v1/cookie-meta?id=" msg-id)
                             ""
                             (runtime-policy-max-retries pol)))
(unless (= (http-resp-status resp) 200) (exit 4))
(define remote-hdr (string-trim (http-resp-body resp)))
(define tag (let ([vs (get-cookie "tag" remote-hdr)]) (if (pair? vs) (car vs) "none")))
(define prio (let ([vs (get-cookie "prio" remote-hdr)]) (if (pair? vs) (car vs) "0")))

(define out (render-lines (list (kv-line "role" local-role)
                                (kv-line "tag" tag)
                                (kv-line "prio" prio))))
(fs-write-atomic "out/envelope.txt" out)
(fs-remove-if-exists "locks/mail.lock")
(printf "RKT_NET id=~a role=~a tag=~a prio=~a\n" msg-id local-role tag prio)
"""
    try:
        all_rows.extend(_run_rkt_repo_specs(
            "racket/net",
            {
                "vendor/net/cookie.rkt": "net-lib/net/cookie.rkt",
                "vendor/net/private/rbtree.rkt": "net-lib/net/private/rbtree.rkt",
            },
            "w17a-rkt-net-envelope",
            net_main,
            [
                {
                    "pair_id": "w17a-rkt-net-pair-decode",
                    "features": ["racket-net", "cookie-parse"],
                    "a": {
                        "id": "w17a-rkt-net-urgent-a",
                        "argv": ["m10"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local"},
                            "fs": {"data/cookie.hdr": "role=admin; env=prod\n", "locks/mail.lock": "1"},
                        },
                        "httpFixtures": [
                            {"method": "GET", "path": "/v1/cookie-meta", "query": {"id": "m10"}, "status": 200, "responseHeaders": {"Content-Type": "text/plain"}, "body": "tag=alert; prio=1"},
                        ],
                    },
                    "b": {
                        "id": "w17a-rkt-net-info-b",
                        "argv": ["m10"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local"},
                            "fs": {"data/cookie.hdr": "role=viewer; env=prod\n", "locks/mail.lock": "1"},
                        },
                        "httpFixtures": [
                            {"method": "GET", "path": "/v1/cookie-meta", "query": {"id": "m10"}, "status": 200, "responseHeaders": {"Content-Type": "text/plain"}, "body": "tag=digest; prio=5"},
                        ],
                    },
                },
                {
                    "pair_id": "w17a-rkt-net-pair-missing",
                    "features": ["racket-net", "http-retry"],
                    "a": {
                        "id": "w17a-rkt-net-retry-c",
                        "argv": ["m20"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local", "MAX_RETRIES": "3"},
                            "fs": {"data/cookie.hdr": "role=ci\n"},
                        },
                        "httpFixtures": [
                            {
                                "method": "GET", "path": "/v1/cookie-meta", "query": {"id": "m20"},
                                "responses": [{"status": 503, "body": "wait"}, {"status": 200, "responseHeaders": {"Content-Type": "text/plain"}, "body": "tag=pass; prio=2"}],
                            }
                        ],
                    },
                    "b": {
                        "id": "w17a-rkt-net-fallback-d",
                        "argv": ["m20"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local", "MAX_RETRIES": "3"},
                            "fs": {"data/cookie.hdr": "env=dev\n"},
                        },
                        "httpFixtures": [
                            {"method": "GET", "path": "/v1/cookie-meta", "query": {"id": "m20"}, "status": 200, "responseHeaders": {"Content-Type": "text/plain"}, "body": "prio=9"},
                        ],
                    },
                },
            ],
            split="train",
            split_prefix="wave17a",
            features=["racket-net"],
        ))
    except Exception as exc:
        errors.append(f"rkt/net: {exc}")

    # 5. greghendershott/rackjure — Pure Racket alist + str utilities (no external threading dep)
    rackjure_main = r"""#lang racket/base
(require racket/string
         racket/list
         "../vendor/rackjure/alist.rkt"
         "../vendor/rackjure/str.rkt"
         "http-client.rkt"
         "fs-store.rkt"
         "policy.rkt")

(define pol (load-policy))
(define args (vector->list (current-command-line-arguments)))
(define mode (if (pair? args) (car args) "norm"))
(define local-raw (fs-read-text "data/names.txt"))

(define resp (http-get-retry (runtime-policy-api-base pol) (string-append "/v1/names?mode=" mode) "" (runtime-policy-max-retries pol)))
(unless (= (http-resp-status resp) 200) (exit 4))

(define combined (str local-raw "\n" (http-resp-body resp)))
(define raw-lines (filter non-empty-string? (map string-trim (string-split combined "\n"))))
(define processed
  (sort (remove-duplicates
         (map (lambda (s) (if (string=? mode "upper") (string-upcase s) (string-downcase s)))
              raw-lines))
        string<?))

(define meta-al (alist 'mode mode 'count (length processed)))
(define out (str (string-join processed "\n") "\n"))
(fs-write-atomic "out/names.txt" out)
(fs-append-line "wal/names.log" (str (cdr (assq 'mode meta-al)) ":" (cdr (assq 'count meta-al))))
(printf "RACKJURE mode=~a count=~a first=~a\n" mode (length processed) (if (pair? processed) (car processed) "none"))
"""
    try:
        all_rows.extend(_run_rkt_repo_specs(
            "greghendershott/rackjure",
            {
                "vendor/rackjure/str.rkt": "rackjure/str.rkt",
                "vendor/rackjure/alist.rkt": "rackjure/alist.rkt",
            },
            "w17a-rkt-rackjure-pipeline",
            rackjure_main,
            [
                {
                    "pair_id": "w17a-rkt-rackjure-pair-case",
                    "features": ["rackjure", "alist", "wal-append"],
                    "a": {
                        "id": "w17a-rkt-rackjure-upper-a",
                        "argv": ["upper"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local"},
                            "fs": {"data/names.txt": "beta\nAlpha\n"},
                        },
                        "httpFixtures": [
                            {"method": "GET", "path": "/v1/names", "query": {"mode": "upper"}, "status": 200, "responseHeaders": {"Content-Type": "text/plain"}, "body": "alpha\ngamma\n"},
                        ],
                    },
                    "b": {
                        "id": "w17a-rkt-rackjure-lower-b",
                        "argv": ["lower"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local"},
                            "fs": {"data/names.txt": "beta\nAlpha\n"},
                        },
                        "httpFixtures": [
                            {"method": "GET", "path": "/v1/names", "query": {"mode": "lower"}, "status": 200, "responseHeaders": {"Content-Type": "text/plain"}, "body": "ALPHA\ndelta\n"},
                        ],
                    },
                },
                {
                    "pair_id": "w17a-rkt-rackjure-pair-dedup",
                    "features": ["rackjure", "http-retry"],
                    "a": {
                        "id": "w17a-rkt-rackjure-dedup-c",
                        "argv": ["lower"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local", "MAX_RETRIES": "3"},
                            "fs": {"data/names.txt": "svc-a\nsvc-b\n"},
                        },
                        "httpFixtures": [
                            {
                                "method": "GET", "path": "/v1/names", "query": {"mode": "lower"},
                                "responses": [{"status": 503, "body": "wait"}, {"status": 200, "responseHeaders": {"Content-Type": "text/plain"}, "body": "SVC-A\nsvc-c\n"}],
                            }
                        ],
                    },
                    "b": {
                        "id": "w17a-rkt-rackjure-unique-d",
                        "argv": ["lower"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local", "MAX_RETRIES": "3"},
                            "fs": {"data/names.txt": "svc-a\nsvc-b\n"},
                        },
                        "httpFixtures": [
                            {"method": "GET", "path": "/v1/names", "query": {"mode": "lower"}, "status": 200, "responseHeaders": {"Content-Type": "text/plain"}, "body": "svc-d\nsvc-e\n"},
                        ],
                    },
                },
            ],
            split="train",
            split_prefix="wave17a",
            features=["rackjure"],
        ))
    except Exception as exc:
        errors.append(f"rkt/rackjure: {exc}")

    # 6. lexi-lambda/threading — Real threading macro library with `~>` / `~>>` / `and~>`
    threading_main = r"""#lang racket/base
(require racket/string
         racket/list
         "../vendor/threading/main.rkt"
         "http-client.rkt"
         "fs-store.rkt"
         "policy.rkt"
         "report.rkt")

(define pol (load-policy))
(define args (vector->list (current-command-line-arguments)))
(define tag (if (pair? args) (car args) "tx"))
(define mult (or (string->number (string-trim (fs-read-text "config/mult.txt"))) 1))

(define resp (http-get-retry (runtime-policy-api-base pol) (string-append "/v1/nums?tag=" tag) "" (runtime-policy-max-retries pol)))
(unless (= (http-resp-status resp) 200) (exit 4))

(define nums
  (~>> (http-resp-body resp)
       (string-split _ ",")
       (map string-trim)
       (filter-map string->number)
       (filter positive?)
       (map (lambda (n) (* n mult)))))

(define total (apply + nums))
(fs-write-atomic "out/total.txt" (render-lines (list (kv-line "tag" tag) (kv-line "count" (length nums)) (kv-line "total" total))))
(fs-remove-if-exists "locks/tx.lock")
(printf "THREADING_LIB tag=~a count=~a total=~a\n" tag (length nums) total)
"""
    try:
        all_rows.extend(_run_rkt_repo_specs(
            "lexi-lambda/threading",
            {
                "vendor/threading/main.rkt": "threading-lib/threading/main.rkt",
                "vendor/threading/private/base.rkt": "threading-lib/threading/private/base.rkt",
                "vendor/threading/private/cond.rkt": "threading-lib/threading/private/cond.rkt",
                "vendor/threading/private/extra.rkt": "threading-lib/threading/private/extra.rkt",
            },
            "w17a-rkt-threading-pipe",
            threading_main,
            [
                {
                    "pair_id": "w17a-rkt-threading-pair-filter",
                    "features": ["lexi-threading", "macros", "lock-unlink"],
                    "a": {
                        "id": "w17a-rkt-threading-pos-a",
                        "argv": ["tx1"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local"},
                            "fs": {"config/mult.txt": "2\n", "locks/tx.lock": "1"},
                        },
                        "httpFixtures": [
                            {"method": "GET", "path": "/v1/nums", "query": {"tag": "tx1"}, "status": 200, "responseHeaders": {"Content-Type": "text/plain"}, "body": "10,-5,20,0,15"},
                        ],
                    },
                    "b": {
                        "id": "w17a-rkt-threading-mult3-b",
                        "argv": ["tx1"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local"},
                            "fs": {"config/mult.txt": "3\n", "locks/tx.lock": "1"},
                        },
                        "httpFixtures": [
                            {"method": "GET", "path": "/v1/nums", "query": {"tag": "tx1"}, "status": 200, "responseHeaders": {"Content-Type": "text/plain"}, "body": "10,-5,20,0,15"},
                        ],
                    },
                },
                {
                    "pair_id": "w17a-rkt-threading-pair-retry",
                    "features": ["lexi-threading", "http-retry"],
                    "a": {
                        "id": "w17a-rkt-threading-retry-c",
                        "argv": ["tx2"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local", "MAX_RETRIES": "3"},
                            "fs": {"config/mult.txt": "4\n"},
                        },
                        "httpFixtures": [
                            {
                                "method": "GET", "path": "/v1/nums", "query": {"tag": "tx2"},
                                "responses": [{"status": 503, "body": "wait"}, {"status": 200, "responseHeaders": {"Content-Type": "text/plain"}, "body": "5,bad,7"}],
                            }
                        ],
                    },
                    "b": {
                        "id": "w17a-rkt-threading-neg-d",
                        "argv": ["tx2"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local", "MAX_RETRIES": "3"},
                            "fs": {"config/mult.txt": "4\n"},
                        },
                        "httpFixtures": [
                            {"method": "GET", "path": "/v1/nums", "query": {"tag": "tx2"}, "status": 200, "responseHeaders": {"Content-Type": "text/plain"}, "body": "-5,-7,1"},
                        ],
                    },
                },
            ],
            split="train",
            split_prefix="wave17a",
            rewrites=[
                (r'\bthreading/private/base\b', '"private/base.rkt"'),
                (r'\bthreading/private/cond\b', '"private/cond.rkt"'),
                (r'\bthreading/private/extra\b', '"private/extra.rkt"'),
            ],
            features=["lexi-lambda-threading"],
        ))
    except Exception as exc:
        errors.append(f"rkt/threading: {exc}")

    if errors:
        print(f"[wave17a-racket] warnings/errors: {errors}", file=sys.stderr)
    return all_rows


# ---------------------------------------------------------------------------
# RealPolyglotBench v2 Part 1 (`racket-fp-hard`, 3 DISJOINT OSS repos -> 10 tasks)
# ---------------------------------------------------------------------------

def build_bench_v2_racket_tasks() -> list[dict[str, Any]]:
    all_rows: list[dict[str, Any]] = []
    errors: list[str] = []

    # 1. bennn/gtp-benchmarks — #lang typed/racket multi-file Morse code & Levenshtein engine (4 tasks, 2 pairs)
    gtp_main = r"""#lang typed/racket
(require "../vendor/gtp/morse-code-strings.rkt"
         "../vendor/gtp/levenshtein.rkt")
(require/typed "http-client.rkt"
  [#:opaque HttpResp http-resp?]
  [http-resp-status (-> HttpResp Integer)]
  [http-resp-body (-> HttpResp String)]
  [http-resp-tries (-> HttpResp Integer)]
  [http-request (-> String String String String String HttpResp)]
  [http-get-retry (-> String String String Integer HttpResp)])
(require/typed "fs-store.rkt"
  [fs-read-text (-> String String)]
  [fs-write-atomic (-> String String Void)]
  [fs-remove-if-exists (-> String Void)])
(require/typed "policy.rkt"
  [#:opaque RuntimePolicy runtime-policy?]
  [runtime-policy-api-base (-> RuntimePolicy String)]
  [runtime-policy-max-retries (-> RuntimePolicy Integer)]
  [load-policy (-> RuntimePolicy)])

(define pol (load-policy))
(define cli-args (vector->list (current-command-line-arguments)))
(define msg-id (if (pair? cli-args) (car cli-args) "s1"))
(define ref-word (string-trim (fs-read-text "config/ref_word.txt")))

(define resp (http-get-retry (runtime-policy-api-base pol) (string-append "/v1/signal?id=" msg-id) "" (runtime-policy-max-retries pol)))
(unless (= (http-resp-status resp) 200) (exit 4))

(define remote-word (string-trim (http-resp-body resp)))
(define ref-morse (string->morse ref-word))
(define rem-morse (string->morse remote-word))
(define dist (string-levenshtein ref-morse rem-morse))

(define out (format "id=~a\nref=~a\nremote=~a\ndist=~a\n" msg-id ref-morse rem-morse dist))
(fs-write-atomic "out/morse.txt" out)
(fs-remove-if-exists "locks/morse.lock")
(define ack (http-request (runtime-policy-api-base pol) "POST" "/v1/signal/ack" "" out))
(printf "GTP_MORSE id=~a dist=~a tries=~a ack=~a\n" msg-id dist (http-resp-tries resp) (http-resp-status ack))
"""
    try:
        all_rows.extend(_run_rkt_repo_specs(
            "bennn/gtp-benchmarks",
            {
                "vendor/gtp/morse-code-table.rkt": "benchmarks/morsecode/typed/morse-code-table.rkt",
                "vendor/gtp/morse-code-strings.rkt": "benchmarks/morsecode/typed/morse-code-strings.rkt",
                "vendor/gtp/levenshtein.rkt": "benchmarks/morsecode/typed/levenshtein.rkt",
            },
            "rpbv2-rkt-gtp-morse",
            gtp_main,
            [
                {
                    "pair_id": "rpbv2-rkt-gtp-pair-distance",
                    "features": ["typed-racket", "gtp-benchmarks", "http-retry", "http-post"],
                    "a": {
                        "id": "rpbv2-rkt-gtp-match-a",
                        "argv": ["sig1"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local", "MAX_RETRIES": "3"},
                            "fs": {"config/ref_word.txt": "SOS\n", "locks/morse.lock": "1"},
                        },
                        "httpFixtures": [
                            {
                                "method": "GET", "path": "/v1/signal", "query": {"id": "sig1"},
                                "responses": [{"status": 503, "body": "wait"}, {"status": 200, "responseHeaders": {"Content-Type": "text/plain"}, "body": "SOS"}],
                            },
                            {"method": "POST", "path": "/v1/signal/ack", "status": 200, "body": "ok"},
                        ],
                    },
                    "b": {
                        "id": "rpbv2-rkt-gtp-diff-b",
                        "argv": ["sig1"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local", "MAX_RETRIES": "3"},
                            "fs": {"config/ref_word.txt": "SOS\n", "locks/morse.lock": "1"},
                        },
                        "httpFixtures": [
                            {"method": "GET", "path": "/v1/signal", "query": {"id": "sig1"}, "status": 200, "responseHeaders": {"Content-Type": "text/plain"}, "body": "ACK"},
                            {"method": "POST", "path": "/v1/signal/ack", "status": 200, "body": "ok"},
                        ],
                    },
                },
                {
                    "pair_id": "rpbv2-rkt-gtp-pair-handover",
                    "enable_handover": True,
                    "handover_summary": "Loaded Typed Racket bennn/gtp-benchmarks morse-code-strings & levenshtein; compute distance and POST ack.",
                    "features": ["typed-racket", "gtp-benchmarks"],
                    "a": {
                        "id": "rpbv2-rkt-gtp-near-c",
                        "argv": ["sig2"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local"},
                            "fs": {"config/ref_word.txt": "HELP\n"},
                        },
                        "httpFixtures": [
                            {"method": "GET", "path": "/v1/signal", "query": {"id": "sig2"}, "status": 200, "responseHeaders": {"Content-Type": "text/plain"}, "body": "HELD"},
                            {"method": "POST", "path": "/v1/signal/ack", "status": 202, "body": "ok"},
                        ],
                    },
                    "b": {
                        "id": "rpbv2-rkt-gtp-far-d",
                        "argv": ["sig2"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local"},
                            "fs": {"config/ref_word.txt": "HELP\n"},
                        },
                        "httpFixtures": [
                            {"method": "GET", "path": "/v1/signal", "query": {"id": "sig2"}, "status": 200, "responseHeaders": {"Content-Type": "text/plain"}, "body": "ZERO"},
                            {"method": "POST", "path": "/v1/signal/ack", "status": 202, "body": "ok"},
                        ],
                    },
                },
            ],
            split="test",
            split_prefix="real-polyglot-bench-v2",
            rewrites=[
                (r'\(require\s+require-typed-check\)', ''),
                (r'\brequire/typed/check\b', 'require/typed'),
            ],
            track="racket-fp-hard",
            benchmark="real-polyglot-bench-v2",
            features=["bennn-gtp-benchmarks", "typed-racket"],
        ))
    except Exception as exc:
        errors.append(f"bench-rkt/gtp: {exc}")

    # 2. racket/html — Real Racket OSS SGML/HTML parser + XML X-expr extractor (4 tasks, 2 pairs)
    html_main = r"""#lang racket/base
(require racket/string
         racket/list
         xml
         "../vendor/html/html.rkt"
         "http-client.rkt"
         "fs-store.rkt"
         "policy.rkt")

(define (count-elements node)
  (cond
    [(element? node) (+ 1 (apply + (map count-elements (element-content node))))]
    [else 0]))

(define (extract-tags node)
  (cond
    [(element? node)
     (cons (symbol->string (element-name node))
           (apply append (map extract-tags (element-content node))))]
    [else '()]))

(define pol (load-policy))
(define args (vector->list (current-command-line-arguments)))
(define page (if (pair? args) (car args) "index"))
(define hdr (string-trim (fs-read-text "data/header.html")))

(define resp (http-get-retry (runtime-policy-api-base pol) (string-append "/v1/html-page?page=" page) "" (runtime-policy-max-retries pol)))
(unless (= (http-resp-status resp) 200) (exit 4))

(define full-html (string-append "<html><body>" hdr (http-resp-body resp) "</body></html>"))
(define nodes (read-html-as-xml (open-input-string full-html)))
(define elem-count (apply + (map count-elements nodes)))
(define tags (apply append (map extract-tags nodes)))
(define tag-csv (string-join tags ","))

(define out (format "page=~a\nelems=~a\ntags=~a\n" page elem-count tag-csv))
(fs-write-atomic "out/dom_summary.txt" out)
(fs-remove-if-exists "locks/html.lock")
(printf "RKT_HTML page=~a elems=~a tags=~a tries=~a\n"
        page elem-count (length tags) (http-resp-tries resp))
"""
    try:
        all_rows.extend(_run_rkt_repo_specs(
            "racket/html",
            {
                "vendor/html/main.rkt": "html-lib/html/main.rkt",
                "vendor/html/html.rkt": "html-lib/html/html.rkt",
                "vendor/html/html-structs.rkt": "html-lib/html/html-structs.rkt",
                "vendor/html/html-spec.rkt": "html-lib/html/html-spec.rkt",
                "vendor/html/sgml-reader.rkt": "html-lib/html/sgml-reader.rkt",
            },
            "rpbv2-rkt-html-parser",
            html_main,
            [
                {
                    "pair_id": "rpbv2-rkt-html-pair-dom",
                    "features": ["racket-html", "sgml-reader", "lock-unlink"],
                    "a": {
                        "id": "rpbv2-rkt-html-list-a",
                        "argv": ["guide"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local"},
                            "fs": {"data/header.html": "<h1>Guide</h1>\n", "locks/html.lock": "1"},
                        },
                        "httpFixtures": [
                            {"method": "GET", "path": "/v1/html-page", "query": {"page": "guide"}, "status": 200, "responseHeaders": {"Content-Type": "text/html"}, "body": "<ul><li>one</li><li>two</li></ul>"},
                        ],
                    },
                    "b": {
                        "id": "rpbv2-rkt-html-nested-b",
                        "argv": ["guide"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local"},
                            "fs": {"data/header.html": "<h1>Guide</h1><p>Intro</p>\n", "locks/html.lock": "1"},
                        },
                        "httpFixtures": [
                            {"method": "GET", "path": "/v1/html-page", "query": {"page": "guide"}, "status": 200, "responseHeaders": {"Content-Type": "text/html"}, "body": "<div><ul><li>a</li><li>b</li><li>c</li></ul><p>end</p></div>"},
                        ],
                    },
                },
                {
                    "pair_id": "rpbv2-rkt-html-pair-retry",
                    "features": ["racket-html", "http-retry"],
                    "a": {
                        "id": "rpbv2-rkt-html-retry-c",
                        "argv": ["faq"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local", "MAX_RETRIES": "3"},
                            "fs": {"data/header.html": "<h2>FAQ</h2>\n"},
                        },
                        "httpFixtures": [
                            {
                                "method": "GET", "path": "/v1/html-page", "query": {"page": "faq"},
                                "responses": [{"status": 503, "body": "wait"}, {"status": 200, "responseHeaders": {"Content-Type": "text/html"}, "body": "<p>q1</p>"}],
                            }
                        ],
                    },
                    "b": {
                        "id": "rpbv2-rkt-html-multi-d",
                        "argv": ["faq"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local", "MAX_RETRIES": "3"},
                            "fs": {"data/header.html": "<h2>FAQ</h2>\n"},
                        },
                        "httpFixtures": [
                            {"method": "GET", "path": "/v1/html-page", "query": {"page": "faq"}, "status": 200, "responseHeaders": {"Content-Type": "text/html"}, "body": "<p>q1</p><p>q2</p><p>q3</p>"},
                        ],
                    },
                },
            ],
            split="test",
            split_prefix="real-polyglot-bench-v2",
            track="racket-fp-hard",
            benchmark="real-polyglot-bench-v2",
            features=["racket-html"],
        ))
    except Exception as exc:
        errors.append(f"bench-rkt/html: {exc}")

    # 3. racket/parser-tools — Real Racket OSS Lexer Generator tokenizing HTTP policy DSL (2 tasks, 1 pair)
    pt_main = r"""#lang racket/base
(require racket/string
         racket/list
         "../vendor/parser-tools/lex.rkt"
         (prefix-in : "../vendor/parser-tools/lex-sre.rkt")
         "http-client.rkt"
         "fs-store.rkt"
         "policy.rkt"
         "report.rkt")

(define rule-lexer
  (lexer
   [(eof) 'eof]
   [(:+ whitespace) (rule-lexer input-port)]
   [(:+ numeric) (cons 'NUM (string->number lexeme))]
   [(:+ alphabetic) (cons 'ID lexeme)]
   ["=" '(OP . "=")]
   [";" '(SEP . ";")]))

(define (tokenize text)
  (define ip (open-input-string text))
  (let loop ([acc '()])
    (define tok (rule-lexer ip))
    (if (eq? tok 'eof) (reverse acc) (loop (cons tok acc)))))

(define pol (load-policy))
(define args (vector->list (current-command-line-arguments)))
(define rule-id (if (pair? args) (car args) "r1"))
(define base-dsl (fs-read-text "config/base.dsl"))

(define resp (http-get-retry (runtime-policy-api-base pol) (string-append "/v1/dsl?id=" rule-id) "" (runtime-policy-max-retries pol)))
(unless (= (http-resp-status resp) 200) (exit 4))

(define toks (tokenize (string-append base-dsl " " (http-resp-body resp))))
(define num-sum (apply + (for/list ([t (in-list toks)] #:when (eq? (car t) 'NUM)) (cdr t))))
(define id-count (for/sum ([t (in-list toks)] #:when (eq? (car t) 'ID)) 1))

(fs-write-atomic "out/tokens.txt" (render-lines (list (kv-line "rule" rule-id)
                                                      (kv-line "tokens" (length toks))
                                                      (kv-line "ids" id-count)
                                                      (kv-line "num_sum" num-sum))))
(fs-append-line "wal/dsl.log" (format "~a:toks=~a:sum=~a" rule-id (length toks) num-sum))
(printf "RKT_PARSER_TOOLS rule=~a tokens=~a ids=~a sum=~a\n" rule-id (length toks) id-count num-sum)
"""
    try:
        with clone_oss_repo("racket/parser-tools") as (repo_dir, _):
            pt_root = repo_dir / "parser-tools-lib" / "parser-tools"
            pt_map = {
                f"vendor/parser-tools/{p.relative_to(pt_root).as_posix()}": f"parser-tools-lib/parser-tools/{p.relative_to(pt_root).as_posix()}"
                for p in sorted(pt_root.rglob("*.rkt"))
                if p.is_file() and ("lex" in p.name or "private-lex" in p.parts)
            }
        all_rows.extend(_run_rkt_repo_specs(
            "racket/parser-tools",
            pt_map,
            "rpbv2-rkt-parsertools-lexer",
            pt_main,
            [
                {
                    "pair_id": "rpbv2-rkt-pt-pair-dsl",
                    "features": ["racket-parser-tools", "lexer", "wal-append"],
                    "a": {
                        "id": "rpbv2-rkt-pt-rule1-a",
                        "argv": ["r10"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local"},
                            "fs": {"config/base.dsl": "limit=100; retry=3;"},
                        },
                        "httpFixtures": [
                            {"method": "GET", "path": "/v1/dsl", "query": {"id": "r10"}, "status": 200, "responseHeaders": {"Content-Type": "text/plain"}, "body": "burst=50;"},
                        ],
                    },
                    "b": {
                        "id": "rpbv2-rkt-pt-rule2-b",
                        "argv": ["r10"],
                        "initialWorld": {
                            "env": {"API_BASE_URL": "http://api.local"},
                            "fs": {"config/base.dsl": "limit=100; retry=3;"},
                        },
                        "httpFixtures": [
                            {"method": "GET", "path": "/v1/dsl", "query": {"id": "r10"}, "status": 200, "responseHeaders": {"Content-Type": "text/plain"}, "body": "burst=200; timeout=45;"},
                        ],
                    },
                },
            ],
            split="test",
            split_prefix="real-polyglot-bench-v2",
            rewrites=[
                (r'\bparser-tools/lex\b', '"lex.rkt"'),
                (r'\bparser-tools/private-lex/([A-Za-z0-9_-]+)\b', r'"private-lex/\1.rkt"'),
            ],
            track="racket-fp-hard",
            benchmark="real-polyglot-bench-v2",
            features=["racket-parser-tools"],
        ))
    except Exception as exc:
        errors.append(f"bench-rkt/parser-tools: {exc}")

    if errors:
        print(f"[bench-v2-racket] warnings/errors: {errors}", file=sys.stderr)
    return all_rows
