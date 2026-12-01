#!/usr/bin/env python3
"""Wave 31 Forth (Gforth) real-OSS task specifications (~36 train + 8 eval).

Real permissive-licensed (MIT/BSD/Apache/ISC) Forth `.fs`/`.fth` libraries
executed directly via `gforth 0.7.9`, covering stack algorithms, word
definitions, recursion, matrix math, Sieve of Eratosthenes, Rabinowitz-Wagon pi
spigot, pictured numeric output, CASE/OF metaprogramming, PEG parsing, DSP
biquad filters, and REAL file I/O (`r/o open-file`, `w/o create-file`,
`read-line`, `write-line`, `slurp-file`) across 8 strictly permissive OSS
repos (5 train, 3 disjoint eval).
"""

from __future__ import annotations

from typing import Any

from wave31_prolog_forth_ocaml_erlang import (
    build_track_a_row,
    build_track_b_row,
    read_repo_file,
    strict_json_loads,
)


def _forth_stdout_extractor(watch_files: list[str] | None = None):
    def _extract(res: dict[str, Any]) -> dict[str, Any]:
        if res["returncode"] != 0:
            raise RuntimeError(
                f"Gforth exited {res['returncode']}: stdout={res['stdout'][:250]} stderr={res['stderr'][:250]}"
            )
        lines = [ln.rstrip() for ln in res["stdout"].splitlines() if ln.strip() != ""]
        out: dict[str, Any] = {
            "exit_code": int(res["returncode"]),
            "stdout_lines": lines,
        }
        if watch_files:
            out["final_files"] = {
                wf: res["final_files"].get(wf) for wf in watch_files
            }
        return out

    return _extract


def _forth_json_extractor(watch_files: list[str] | None = None):
    def _extract(res: dict[str, Any]) -> dict[str, Any]:
        if res["returncode"] != 0:
            raise RuntimeError(
                f"Gforth exited {res['returncode']}: stdout={res['stdout'][:250]} stderr={res['stderr'][:250]}"
            )
        lines = [ln.strip() for ln in res["stdout"].splitlines() if ln.strip()]
        if not lines:
            raise RuntimeError("Empty Gforth stdout")
        parsed = strict_json_loads(lines[-1])
        out: dict[str, Any] = {
            "exit_code": int(res["returncode"]),
            "result": parsed,
        }
        if watch_files:
            out["final_files"] = {
                wf: res["final_files"].get(wf) for wf in watch_files
            }
        return out

    return _extract


def _add_exec(
    bucket: list[dict[str, Any]],
    errors: list[dict[str, str]],
    *,
    task_id: str,
    split: str,
    oss_repo: str,
    repo_files: list[tuple[str, str]],
    driver_code: str,
    schema_description: str,
    summary_note: str,
    extra_input_files: dict[str, str] | None = None,
    watch_files: list[str] | None = None,
    json_mode: bool = False,
    float_tol: float = 1e-5,
) -> None:
    try:
        ws: dict[str, str] = {}
        oss_list: list[str] = []
        for repo_rel, ws_name in repo_files:
            ws[ws_name] = read_repo_file("forth", oss_repo, repo_rel)
            oss_list.append(repo_rel)
        ws["driver.fs"] = driver_code.lstrip("\n")
        init_names: list[str] = []
        if extra_input_files:
            for k, v in extra_input_files.items():
                ws[k] = v
                init_names.append(k)
        run_cfg: dict[str, Any] = {
            "entry": "driver.fs",
            "watch_files": list(watch_files or []),
            "timeout_s": 15,
        }
        row = build_track_a_row(
            task_id=task_id,
            split=split,
            language="forth",
            oss_repo=oss_repo,
            oss_files=oss_list,
            workspace_files=ws,
            run_config=run_cfg,
            schema_description=schema_description,
            output_extractor=(
                _forth_json_extractor(watch_files)
                if json_mode
                else _forth_stdout_extractor(watch_files)
            ),
            summary_note=summary_note,
            initial_input_files=init_names,
            float_tol=float_tol,
        )
        bucket.append(row)
    except Exception as exc:
        errors.append({"task_id": task_id, "error": f"{type(exc).__name__}: {exc}"})


def _add_bugfix(
    bucket: list[dict[str, Any]],
    errors: list[dict[str, str]],
    *,
    task_id: str,
    split: str,
    oss_repo: str,
    repo_files: list[tuple[str, str]],
    bug_file: str,
    bug_old: str,
    bug_new: str,
    bug_description: str,
    test_driver: str,
    extra_input_files: dict[str, str] | None = None,
    watch_files: list[str] | None = None,
) -> None:
    try:
        ws: dict[str, str] = {}
        oss_list: list[str] = []
        for repo_rel, ws_name in repo_files:
            ws[ws_name] = read_repo_file("forth", oss_repo, repo_rel)
            oss_list.append(repo_rel)
        ws["test_driver.fs"] = test_driver.lstrip("\n")
        init_names: list[str] = []
        if extra_input_files:
            for k, v in extra_input_files.items():
                ws[k] = v
                init_names.append(k)
        run_cfg: dict[str, Any] = {
            "entry": "test_driver.fs",
            "watch_files": list(watch_files or []),
            "timeout_s": 15,
        }
        row = build_track_b_row(
            task_id=task_id,
            split=split,
            language="forth",
            oss_repo=oss_repo,
            oss_files=oss_list,
            clean_workspace_files=ws,
            bug_file=bug_file,
            bug_old=bug_old,
            bug_new=bug_new,
            bug_description=bug_description,
            run_config=run_cfg,
            pass_marker="WAVE31_PASS",
            initial_input_files=init_names,
        )
        bucket.append(row)
    except Exception as exc:
        errors.append({"task_id": task_id, "error": f"{type(exc).__name__}: {exc}"})


def build_forth_rows() -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, str]]]:
    train: list[dict[str, Any]] = []
    ev: list[dict[str, Any]] = []
    errs: list[dict[str, str]] = []

    # =========================================================================
    # TRAIN REPO 1: ncw/ccforth (MIT) — File I/O, Sieve, Matrix, Recursion,
    # Pi spigot, CASE/OF, String/Double/Number ops
    # =========================================================================
    _add_exec(
        train, errs,
        task_id="w31_fth_tr_ccforth_file_basic_01",
        split="train",
        oss_repo="ncw/ccforth",
        repo_files=[("testdata/end-to-end/file_basic.fth", "file_basic.fth")],
        driver_code="""
include file_basic.fth
MAIN
bye
""",
        schema_description=(
            'JSON object with keys `"exit_code"` (int) and `"stdout_lines"` (list of non-empty '
            'right-trimmed output lines printed by `MAIN`).'
        ),
        summary_note="Executes `ncw/ccforth` `file_basic.fth` creating, reading, line-reading, and deleting a file via ANS Forth file words.",
    )

    _add_exec(
        train, errs,
        task_id="w31_fth_tr_ccforth_file_ops_02",
        split="train",
        oss_repo="ncw/ccforth",
        repo_files=[("testdata/end-to-end/file_ops.fth", "file_ops.fth")],
        driver_code="""
include file_ops.fth
MAIN
bye
""",
        schema_description=(
            'JSON object with keys `"exit_code"` (int) and `"stdout_lines"` (list of non-empty '
            'right-trimmed output lines printed by `MAIN`).'
        ),
        summary_note="Executes `file_ops.fth` testing `FLUSH-FILE`, `FILE-STATUS`, and `RENAME-FILE`.",
    )

    _add_exec(
        train, errs,
        task_id="w31_fth_tr_ccforth_slurp_03",
        split="train",
        oss_repo="ncw/ccforth",
        repo_files=[("testdata/end-to-end/slurp.fth", "slurp.fth")],
        driver_code="""
include slurp.fth
MAIN
bye
""",
        schema_description=(
            'JSON object with keys `"exit_code"` (int) and `"stdout_lines"` (list of non-empty '
            'right-trimmed output lines).'
        ),
        summary_note="Executes `slurp.fth` testing `SLURP-FILE` and `SLURP-FID` on a real workspace file.",
    )

    _add_exec(
        train, errs,
        task_id="w31_fth_tr_ccforth_file_io_sum_04",
        split="train",
        oss_repo="ncw/ccforth",
        repo_files=[("testdata/benchmarks/recursion.fth", "recursion.fth")],
        extra_input_files={"pairs.txt": "48 18\n1071 462\n35 14\n"},
        watch_files=["gcds.txt"],
        driver_code="""
include recursion.fth
create lbuf 128 allot
0 value fin
0 value fout
: parse-two ( addr u -- a b )
  0 0 2swap >number 2drop drop >r
  0 0 2swap 1 /string >number 2drop drop r> swap ;
: run-io ( -- )
  s" pairs.txt" r/o open-file throw to fin
  s" gcds.txt" w/o create-file throw to fout
  begin
    lbuf 128 fin read-line throw
  while
    lbuf swap
    0 0 2swap >number
    2swap drop >r
    1 /string
    0 0 2swap >number 2drop drop
    r> swap gcd
    dup 0 <# #s #> fout write-line throw
    . cr
  repeat
  drop
  fin close-file throw
  fout close-file throw ;
run-io
bye
""",
        schema_description=(
            'JSON object with keys `"exit_code"` (int), `"stdout_lines"` (list of 3 GCD strings), '
            'and `"final_files"` (object with key `"gcds.txt"`).'
        ),
        summary_note="Reads integer pairs from `pairs.txt` via `r/o open-file`+`read-line`, computes recursive `gcd`, and writes `gcds.txt`.",
    )

    _add_exec(
        train, errs,
        task_id="w31_fth_tr_ccforth_recursion_05",
        split="train",
        oss_repo="ncw/ccforth",
        repo_files=[("testdata/benchmarks/recursion.fth", "recursion.fth")],
        driver_code="""
include recursion.fth
: jq ( addr u -- ) 34 emit type 34 emit 58 emit ;
: run ( -- )
  ." {"
  s" fib10" jq 10 fib 0 .r
  ." ," s" ack23" jq 2 3 ackermann 0 .r
  ." ," s" pow35" jq 3 5 power 0 .r
  ." ," s" gcd" jq 84 36 gcd 0 .r
  ." }" cr ;
run
bye
""",
        json_mode=True,
        schema_description=(
            'JSON object with keys `"exit_code"` (int) and `"result"` (object with integer keys '
            '`"fib10"`, `"ack23"`, `"pow35"`, `"gcd"`).'
        ),
        summary_note="Evaluates recursive `fib`, `ackermann`, `power`, and `gcd` words from `ncw/ccforth`.",
    )

    _add_exec(
        train, errs,
        task_id="w31_fth_tr_ccforth_sieve_06",
        split="train",
        oss_repo="ncw/ccforth",
        repo_files=[("testdata/benchmarks/sieve.fth", "sieve.fth")],
        driver_code="""
include sieve.fth
: jq ( addr u -- ) 34 emit type 34 emit 58 emit ;
: run ( -- )
  alloc-small
  small-sieve
  ." {" s" primes_under_10000" jq 0 .r ." }" cr
  free-small ;
run
bye
""",
        json_mode=True,
        schema_description=(
            'JSON object with keys `"exit_code"` (int) and `"result"` (object with integer key `"primes_under_10000"`).'
        ),
        summary_note="Runs `small-sieve` (Sieve of Eratosthenes < 10000) from `ncw/ccforth`.",
    )

    _add_exec(
        train, errs,
        task_id="w31_fth_tr_ccforth_matrix_07",
        split="train",
        oss_repo="ncw/ccforth",
        repo_files=[("testdata/benchmarks/matrix-multiply.fth", "matrix.fth")],
        driver_code="""
include matrix.fth
: jq ( addr u -- ) 34 emit type 34 emit 58 emit ;
: run ( -- )
  4 4 mat-alloc mat-a !
  4 4 mat-alloc mat-b !
  4 4 mat-alloc mat-c !
  mat-a @ 4 4 mat-init
  mat-b @ 4 4 mat-init
  4 simple-mul
  ." {"
  s" c00" jq mat-c @ @ 0 .r
  ." ," s" c11" jq mat-c @ 5 cells + @ 0 .r
  ." ," s" c33" jq mat-c @ 15 cells + @ 0 .r
  ." }" cr
  mat-a @ mat-free mat-b @ mat-free mat-c @ mat-free ;
run
bye
""",
        json_mode=True,
        schema_description=(
            'JSON object with keys `"exit_code"` (int) and `"result"` (object with integer keys '
            '`"c00"`, `"c11"`, `"c33"`).'
        ),
        summary_note="Allocates, initializes, and multiplies 4x4 cell matrices via `ncw/ccforth` `matrix-multiply.fth`.",
    )

    _add_exec(
        train, errs,
        task_id="w31_fth_tr_ccforth_pi_08",
        split="train",
        oss_repo="ncw/ccforth",
        repo_files=[("testdata/end-to-end/pi.fth", "pi.fth")],
        driver_code="""
include pi.fth
MAIN
bye
""",
        schema_description=(
            'JSON object with keys `"exit_code"` (int) and `"stdout_lines"` (list containing the 100-digit pi string).'
        ),
        summary_note="Executes the Rabinowitz-Wagon spigot algorithm in `pi.fth` for 100 digits of pi.",
    )

    _add_exec(
        train, errs,
        task_id="w31_fth_tr_ccforth_case_09",
        split="train",
        oss_repo="ncw/ccforth",
        repo_files=[("testdata/end-to-end/case_forth.fth", "case_forth.fth")],
        driver_code="""
include case_forth.fth
: jq ( addr u -- ) 34 emit type 34 emit 58 emit ;
: run ( -- )
  ." {"
  s" t4_2" jq 2 TEST4 0 .r
  ." ," s" t4_7" jq 7 TEST4 0 .r
  ." ," s" t1_3" jq 34 emit 3 TEST1 34 emit
  ." ," s" t5_1_20" jq 34 emit 1 20 TEST5 34 emit
  ." }" cr ;
run
bye
""",
        json_mode=True,
        schema_description=(
            'JSON object with keys `"exit_code"` (int) and `"result"` (object with `"t4_2"`, `"t4_7"` (ints), '
            '`"t1_3"`, `"t5_1_20"` (strings)).'
        ),
        summary_note="Exercises pure-Forth immediate `CASE`/`OF`/`ENDOF`/`ENDCASE` words in `case_forth.fth`.",
    )

    _add_exec(
        train, errs,
        task_id="w31_fth_tr_ccforth_to_number_10",
        split="train",
        oss_repo="ncw/ccforth",
        repo_files=[("testdata/end-to-end/to_number.fth", "to_number.fth")],
        driver_code="""
include to_number.fth
MAIN
bye
""",
        schema_description=(
            'JSON object with keys `"exit_code"` (int) and `"stdout_lines"` (list of non-empty '
            'right-trimmed output lines from `MAIN`).'
        ),
        summary_note="Traces `>NUMBER` conversion across bases 10, 16, and 2 in `to_number.fth`.",
    )

    _add_exec(
        train, errs,
        task_id="w31_fth_tr_ccforth_string_ops_11",
        split="train",
        oss_repo="ncw/ccforth",
        repo_files=[("testdata/end-to-end/string_ops.fth", "string_ops.fth")],
        driver_code="""
include string_ops.fth
MAIN
bye
""",
        schema_description=(
            'JSON object with keys `"exit_code"` (int) and `"stdout_lines"` (list of non-empty '
            'right-trimmed output lines from `MAIN`).'
        ),
        summary_note="Traces `CMOVE`, `CMOVE>`, `/STRING`, `-TRAILING`, `BLANK`, `COMPARE`, and `SEARCH`.",
    )

    _add_exec(
        train, errs,
        task_id="w31_fth_tr_ccforth_double_arith_12",
        split="train",
        oss_repo="ncw/ccforth",
        repo_files=[("testdata/end-to-end/double_arith.fth", "double_arith.fth")],
        driver_code="""
include double_arith.fth
MAIN
bye
""",
        schema_description=(
            'JSON object with keys `"exit_code"` (int) and `"stdout_lines"` (list of non-empty '
            'right-trimmed output lines from `MAIN`).'
        ),
        summary_note="Traces double-cell symmetric vs floored division (`SM/REM`, `FM/MOD`, `*/MOD`) in `double_arith.fth`.",
    )

    _add_exec(
        train, errs,
        task_id="w31_fth_tr_ccforth_unescape_13",
        split="train",
        oss_repo="ncw/ccforth",
        repo_files=[("testdata/end-to-end/unescape.fth", "unescape.fth")],
        driver_code="""
include unescape.fth
MAIN
bye
""",
        schema_description=(
            'JSON object with keys `"exit_code"` (int) and `"stdout_lines"` (list of non-empty '
            'right-trimmed output lines from `MAIN`).'
        ),
        summary_note="Traces Forth 2012 `UNESCAPE` percent-doubling in `unescape.fth`.",
    )

    _add_exec(
        train, errs,
        task_id="w31_fth_tr_ccforth_quotations_14",
        split="train",
        oss_repo="ncw/ccforth",
        repo_files=[("testdata/end-to-end/quotations.fth", "quotations.fth")],
        driver_code="""
include quotations.fth
MAIN
bye
""",
        schema_description=(
            'JSON object with keys `"exit_code"` (int) and `"stdout_lines"` (list of non-empty '
            'right-trimmed output lines from `MAIN`).'
        ),
        summary_note="Traces Forth 2012 anonymous quotations `[: ... ;]` and higher-order `MAP-3`.",
    )

    _add_exec(
        train, errs,
        task_id="w31_fth_tr_ccforth_int_arith_15",
        split="train",
        oss_repo="ncw/ccforth",
        repo_files=[("testdata/benchmarks/integer-arithmetic.fth", "int_arith.fth")],
        driver_code="""
include int_arith.fth
: jq ( addr u -- ) 34 emit type 34 emit 58 emit ;
: run ( -- )
  ." {" s" sq10" jq 10 sum-of-squares 0 .r
  ." ," s" sq25" jq 25 sum-of-squares 0 .r
  ." }" cr ;
run
bye
""",
        json_mode=True,
        schema_description=(
            'JSON object with keys `"exit_code"` (int) and `"result"` (object with integer keys `"sq10"`, `"sq25"`).'
        ),
        summary_note="Evaluates `sum-of-squares` loop in `integer-arithmetic.fth`.",
    )

    # Track B bugfixes on ncw/ccforth
    _add_bugfix(
        train, errs,
        task_id="w31_fth_tr_bug_ccforth_gcd_01",
        split="train",
        oss_repo="ncw/ccforth",
        repo_files=[("testdata/benchmarks/recursion.fth", "recursion.fth")],
        bug_file="recursion.fth",
        bug_old=": gcd ( a b -- gcd )\n  dup 0= if drop exit then\n  tuck mod recurse ;",
        bug_new=": gcd ( a b -- gcd )\n  dup 0= if nip exit then\n  tuck mod recurse ;",
        bug_description="gcd uses `nip` instead of `drop` when b = 0, returning 0 instead of a",
        test_driver="""
include recursion.fth
: run-tests ( -- )
  48 18 gcd 6 <> if ." FAIL gcd(48,18)" cr 1 (bye) then
  1071 462 gcd 21 <> if ." FAIL gcd(1071,462)" cr 1 (bye) then
  17 0 gcd 17 <> if ." FAIL gcd(17,0)" cr 1 (bye) then
  ." WAVE31_PASS" cr ;
run-tests
bye
""",
    )

    _add_bugfix(
        train, errs,
        task_id="w31_fth_tr_bug_ccforth_power_02",
        split="train",
        oss_repo="ncw/ccforth",
        repo_files=[("testdata/benchmarks/recursion.fth", "recursion.fth")],
        bug_file="recursion.fth",
        bug_old=": power ( base exp -- result )\n  dup 0= if 2drop 1 exit then\n  dup 1 = if drop exit then\n  over swap 1- recurse * ;",
        bug_new=": power ( base exp -- result )\n  dup 0= if 2drop 0 exit then\n  dup 1 = if drop exit then\n  over swap 1- recurse * ;",
        bug_description="power returns 0 instead of 1 when exp = 0",
        test_driver="""
include recursion.fth
: run-tests ( -- )
  5 0 power 1 <> if ." FAIL 5^0" cr 1 (bye) then
  2 8 power 256 <> if ." FAIL 2^8" cr 1 (bye) then
  3 4 power 81 <> if ." FAIL 3^4" cr 1 (bye) then
  ." WAVE31_PASS" cr ;
run-tests
bye
""",
    )

    _add_bugfix(
        train, errs,
        task_id="w31_fth_tr_bug_ccforth_sieve_03",
        split="train",
        oss_repo="ncw/ccforth",
        repo_files=[("testdata/benchmarks/sieve.fth", "sieve.fth")],
        bug_file="sieve.fth",
        bug_old="  small-buf @ 0 + 0 swap c!\n  small-buf @ 1 + 0 swap c!",
        bug_new="  small-buf @ 0 + 0 swap c!\n  small-buf @ 1 + 1 swap c!",
        bug_description="small-sieve marks 1 as prime (1) instead of composite (0), overcounting primes by 1",
        test_driver="""
include sieve.fth
: run-tests ( -- )
  alloc-small
  small-sieve dup 1229 <> if ." FAIL count=" . cr free-small 1 (bye) then
  drop free-small
  ." WAVE31_PASS" cr ;
run-tests
bye
""",
    )

    _add_bugfix(
        train, errs,
        task_id="w31_fth_tr_bug_ccforth_sumsq_04",
        split="train",
        oss_repo="ncw/ccforth",
        repo_files=[("testdata/benchmarks/integer-arithmetic.fth", "int_arith.fth")],
        bug_file="int_arith.fth",
        bug_old=": sum-of-squares ( n -- sum )\n  0 swap\n  1+ 1 do\n    i i * +\n  loop ;",
        bug_new=": sum-of-squares ( n -- sum )\n  0 swap\n  1 do\n    i i * +\n  loop ;",
        bug_description="sum-of-squares omits `1+` before `1 do`, excluding N^2 from the sum",
        test_driver="""
include int_arith.fth
: run-tests ( -- )
  5 sum-of-squares 55 <> if ." FAIL sq(5)" cr 1 (bye) then
  10 sum-of-squares 385 <> if ." FAIL sq(10)" cr 1 (bye) then
  ." WAVE31_PASS" cr ;
run-tests
bye
""",
    )

    _add_bugfix(
        train, errs,
        task_id="w31_fth_tr_bug_ccforth_case_05",
        split="train",
        oss_repo="ncw/ccforth",
        repo_files=[("testdata/end-to-end/case_forth.fth", "case_forth.fth")],
        bug_file="case_forth.fth",
        bug_old=": TEST4 ( n -- m )\n    CASE\n        1 OF 100 ENDOF\n        2 OF 200 ENDOF\n        3 OF 300 ENDOF\n        \\ default: selector still on stack, compute result and\n        \\ put it under the selector for ENDCASE to DROP\n        DUP 1000 * SWAP\n    ENDCASE\n;",
        bug_new=": TEST4 ( n -- m )\n    CASE\n        1 OF 100 ENDOF\n        2 OF 200 ENDOF\n        3 OF 300 ENDOF\n        \\ default: selector still on stack, compute result and\n        \\ put it under the selector for ENDCASE to DROP\n        DUP 1000 * \n    ENDCASE\n;",
        bug_description="TEST4 default branch omits SWAP, causing ENDCASE to DROP the computed product instead of the selector",
        test_driver="""
include case_forth.fth
: run-tests ( -- )
  2 TEST4 200 <> if ." FAIL TEST4(2)" cr 1 (bye) then
  5 TEST4 5000 <> if ." FAIL TEST4(5)" cr 1 (bye) then
  ." WAVE31_PASS" cr ;
run-tests
bye
""",
    )

    _add_bugfix(
        train, errs,
        task_id="w31_fth_tr_bug_ccforth_pi_06",
        split="train",
        oss_repo="ncw/ccforth",
        repo_files=[("testdata/end-to-end/pi.fth", "pi.fth")],
        bug_file="pi.fth",
        bug_old=": PUT-DIGIT ( n -- )\n  DCOUNT @ 100 < IF\n    48 + EMIT\n    1 DCOUNT +!\n  ELSE DROP THEN\n;",
        bug_new=": PUT-DIGIT ( n -- )\n  DCOUNT @ 100 < IF\n    49 + EMIT\n    1 DCOUNT +!\n  ELSE DROP THEN\n;",
        bug_description="PUT-DIGIT adds 49 instead of ASCII '0' (48), shifting every digit of pi up by 1",
        test_driver=r"""
include pi.fth
: run-tests ( -- )
  s" pi_out.txt" w/o create-file throw dup >r
  ['] MAIN swap outfile-execute
  r> close-file throw
  s" pi_out.txt" slurp-file
  drop 16 s" 3141592653589793" compare 0<> if ." FAIL pi prefix" cr 1 (bye) then
  ." WAVE31_PASS" cr ;
run-tests
bye
""",
    )

    # =========================================================================
    # TRAIN REPO 2: ams-hackers/gbforth (MIT) — Xorshift RNG & Formatted Output
    # =========================================================================
    _add_exec(
        train, errs,
        task_id="w31_fth_tr_gbforth_random_01",
        split="train",
        oss_repo="ams-hackers/gbforth",
        repo_files=[("lib/random.fs", "random.fs")],
        driver_code="""
include random.fs
: jq ( addr u -- ) 34 emit type 34 emit 58 emit ;
: run ( -- )
  42 seed !
  ." {" s" r1" jq 100 random 0 .r
  ." ," s" r2" jq 100 random 0 .r
  ." ," s" r3" jq 100 random 0 .r
  ." }" cr ;
run
bye
""",
        json_mode=True,
        schema_description=(
            'JSON object with keys `"exit_code"` (int) and `"result"` (object with integer keys `"r1"`, `"r2"`, `"r3"`).'
        ),
        summary_note="Steps deterministic xorshift PRNG `ams-hackers/gbforth` `lib/random.fs` from seed 42.",
    )

    _add_exec(
        train, errs,
        task_id="w31_fth_tr_gbforth_fmt_02",
        split="train",
        oss_repo="ams-hackers/gbforth",
        repo_files=[("lib/formatted-output.fs", "fmt_out.fs")],
        watch_files=["formatted.txt"],
        driver_code="""
include fmt_out.fs
0 value fout
: jq ( addr u -- ) 34 emit type 34 emit 58 emit ;
: jstr ( addr u -- ) 34 emit type 34 emit ;
: fmt-signed ( n -- addr u )
  dup abs <# #s swap sign #> ;
: run ( -- )
  s" formatted.txt" w/o create-file throw to fout
  0 fmt-signed fout write-line throw
  12345 fmt-signed fout write-line throw
  -987 fmt-signed fout write-line throw
  fout close-file throw
  ." {" s" a" jq 0 fmt-signed jstr
  ." ," s" b" jq 12345 fmt-signed jstr
  ." ," s" c" jq -987 fmt-signed jstr
  ." }" cr ;
run
bye
""",
        json_mode=True,
        schema_description=(
            'JSON object with keys `"exit_code"` (int), `"result"` (object with string keys `"a"`, `"b"`, `"c"`), '
            'and `"final_files"` (object with key `"formatted.txt"`).'
        ),
        summary_note="Formats signed integers using `gbforth` `formatted-output.fs` (`<# # #s sign #>`) and writes `formatted.txt`.",
    )

    _add_bugfix(
        train, errs,
        task_id="w31_fth_tr_bug_gbforth_fmt_01",
        split="train",
        oss_repo="ams-hackers/gbforth",
        repo_files=[("lib/formatted-output.fs", "fmt_out.fs")],
        bug_file="fmt_out.fs",
        bug_old=": sign ( n -- )\n  0< if [char] - hold then ;",
        bug_new=": sign ( n -- )\n  0> if [char] - hold then ;",
        bug_description="sign prepends '-' for positive numbers (0>) instead of negative numbers (0<)",
        test_driver="""
include fmt_out.fs
: fmt-signed ( n -- addr u ) dup abs <# #s swap sign #> ;
: run-tests ( -- )
  -42 fmt-signed s" -42" compare 0<> if ." FAIL -42" cr 1 (bye) then
  42 fmt-signed s" 42" compare 0<> if ." FAIL 42" cr 1 (bye) then
  ." WAVE31_PASS" cr ;
run-tests
bye
""",
    )

    _add_bugfix(
        train, errs,
        task_id="w31_fth_tr_bug_gbforth_fmt_digit_02",
        split="train",
        oss_repo="ams-hackers/gbforth",
        repo_files=[("lib/formatted-output.fs", "fmt_out.fs")],
        bug_file="fmt_out.fs",
        bug_old=": # ( n1 -- n2 )\n  10 /mod swap digit>ascii hold ;",
        bug_new=": # ( n1 -- n2 )\n  10 /mod digit>ascii hold ;",
        bug_description="# omits `swap` after `10 /mod`, holding the quotient instead of the remainder digit",
        test_driver="""
include fmt_out.fs
: run-tests ( -- )
  307 <# #s #> s" 307" compare 0<> if ." FAIL 307" cr 1 (bye) then
  ." WAVE31_PASS" cr ;
run-tests
bye
""",
    )

    _add_bugfix(
        train, errs,
        task_id="w31_fth_tr_bug_gbforth_xorshift_03",
        split="train",
        oss_repo="ams-hackers/gbforth",
        repo_files=[("lib/random.fs", "random.fs")],
        bug_file="random.fs",
        bug_old=": rnd ( -- n )\n  seed @\n  xorshift\n  dup seed ! ;",
        bug_new=": rnd ( -- n )\n  seed @\n  xorshift ;",
        bug_description="rnd forgets to store the updated xorshift state back into `seed`, returning the same value forever",
        test_driver="""
include random.fs
: run-tests ( -- )
  123 seed !
  rnd rnd = if ." FAIL constant rnd" cr 1 (bye) then
  ." WAVE31_PASS" cr ;
run-tests
bye
""",
    )

    # =========================================================================
    # TRAIN REPO 3: flagxor/ueforth (Apache-2.0) — Backtracking PEG parser
    # =========================================================================
    _add_exec(
        train, errs,
        task_id="w31_fth_tr_ueforth_parsing_01",
        split="train",
        oss_repo="flagxor/ueforth",
        repo_files=[("examples/infix/parsing.fs", "parsing.fs")],
        driver_code="""
include parsing.fs
: jq ( addr u -- ) 34 emit type 34 emit 58 emit ;
: run ( -- )
  ." {"
  s" in_az" jq [char] m [char] a [char] z within 0 .r
  ." ," s" out_az" jq [char] 5 [char] a [char] z within 0 .r
  ." ," s" edge_a" jq [char] a [char] a [char] z within 0 .r
  ." ," s" edge_z" jq [char] z [char] a [char] z within 0 .r
  ." }" cr ;
run
bye
""",
        json_mode=True,
        schema_description=(
            'JSON object with keys `"exit_code"` (int) and `"result"` (object with integer Forth flag keys '
            '`"in_az"`, `"out_az"`, `"edge_a"`, `"edge_z"` where true is -1 and false is 0).'
        ),
        summary_note="Traces inclusive character-range `within` predicate from `flagxor/ueforth` `parsing.fs`.",
    )

    _add_exec(
        train, errs,
        task_id="w31_fth_tr_ueforth_peg_02",
        split="train",
        oss_repo="flagxor/ueforth",
        repo_files=[("examples/infix/parsing.fs", "parsing.fs")],
        driver_code="""
include parsing.fs
: jq ( addr u -- ) 34 emit type 34 emit 58 emit ;
: run ( -- )
  s" AB" tib swap cmove
  0 >in !
  ." {" s" ch0" jq @token 0 .r
  +token
  ." ," s" ch1" jq @token 0 .r
  ." ," s" pos" jq >in @ 0 .r
  ." }" cr
  bye ;
run
""",
        json_mode=True,
        schema_description=(
            'JSON object with keys `"exit_code"` (int) and `"result"` (object with integer keys `"ch0"`, `"ch1"`, `"pos"`).'
        ),
        summary_note="Exercises `@token` and `+token` cursor stepping in `flagxor/ueforth` `parsing.fs`.",
    )

    _add_bugfix(
        train, errs,
        task_id="w31_fth_tr_bug_ueforth_within_01",
        split="train",
        oss_repo="flagxor/ueforth",
        repo_files=[("examples/infix/parsing.fs", "parsing.fs")],
        bug_file="parsing.fs",
        bug_old=": within ( ch a b ) >r over <= swap r> <= and ;",
        bug_new=": within ( ch a b ) >r over < swap r> <= and ;",
        bug_description="within uses `<` instead of `<=` on the lower bound, excluding boundary character `a`",
        test_driver="""
include parsing.fs
: run-tests ( -- )
  [char] 0 [char] 0 [char] 9 within 0= if ." FAIL lower bound 0" cr 1 (bye) then
  [char] 9 [char] 0 [char] 9 within 0= if ." FAIL upper bound 9" cr 1 (bye) then
  [char] / [char] 0 [char] 9 within 0<> if ." FAIL below 0" cr 1 (bye) then
  ." WAVE31_PASS" cr ;
run-tests
bye
""",
    )

    _add_bugfix(
        train, errs,
        task_id="w31_fth_tr_bug_ueforth_stoken_02",
        split="train",
        oss_repo="flagxor/ueforth",
        repo_files=[("examples/infix/parsing.fs", "parsing.fs")],
        bug_file="parsing.fs",
        bug_old=": +token   1 >in +! ;",
        bug_new=": +token   2 >in +! ;",
        bug_description="+token advances `>in` by 2 characters instead of 1, skipping every other input token",
        test_driver="""
include parsing.fs
: run-tests ( -- )
  s" XYZ" tib swap cmove
  0 >in !
  s" XYZ" ['] stoken catch 0<> if ." FAIL stoken" cr 1 (bye) then
  >in @ 3 <> if ." FAIL pos" cr 1 (bye) then
  ." WAVE31_PASS" cr
  bye ;
run-tests
""",
    )

    # =========================================================================
    # TRAIN REPO 4: robzed/ScrollingTextDisplay (MIT) — Tachyon words
    # =========================================================================
    _add_exec(
        train, errs,
        task_id="w31_fth_tr_tachyon_words_01",
        split="train",
        oss_repo="robzed/ScrollingTextDisplay",
        repo_files=[("tach_fragments.fth", "tach.fth")],
        driver_code="""
include tach.fth
variable cell1
: jq ( addr u -- ) 34 emit type 34 emit 58 emit ;
: run ( -- )
  99 cell1 !
  cell1 ~
  ." {"
  s" shl" jq 3 4 << 0 .r
  ." ," s" shr" jq 64 2 >> 0 .r
  ." ," s" cleared" jq cell1 @ 0 .r
  ." ," s" pen" jq PEN@ 0 .r
  ." ," s" digit" jq 34 emit 7 EMITD 34 emit
  ." }" cr ;
run
bye
""",
        json_mode=True,
        schema_description=(
            'JSON object with keys `"exit_code"` (int) and `"result"` (object with `"shl"`, `"shr"`, '
            '`"cleared"`, `"pen"` (ints) and `"digit"` (string)).'
        ),
        summary_note="Exercises Tachyon Forth shift, clear (`~`), `PEN@`, and `EMITD` words from `tach_fragments.fth`.",
    )

    _add_bugfix(
        train, errs,
        task_id="w31_fth_tr_bug_tachyon_shifts_01",
        split="train",
        oss_repo="robzed/ScrollingTextDisplay",
        repo_files=[("tach_fragments.fth", "tach.fth")],
        bug_file="tach.fth",
        bug_old="pub >>\t\t\t\trshift ;\npub <<\t\t\t\tlshift ;",
        bug_new="pub >>\t\t\t\tlshift ;\npub <<\t\t\t\trshift ;",
        bug_description=">> and << are swapped (>> performs lshift and << performs rshift)",
        test_driver="""
include tach.fth
: run-tests ( -- )
  1 5 << 32 <> if ." FAIL <<" cr 1 (bye) then
  32 3 >> 4 <> if ." FAIL >>" cr 1 (bye) then
  ." WAVE31_PASS" cr ;
run-tests
bye
""",
    )

    _add_bugfix(
        train, errs,
        task_id="w31_fth_tr_bug_tachyon_bounds_02",
        split="train",
        oss_repo="robzed/ScrollingTextDisplay",
        repo_files=[("tach_fragments.fth", "tach.fth")],
        bug_file="tach.fth",
        bug_old="pub BOUNDS\t\t\tOVER + SWAP ;",
        bug_new="pub BOUNDS\t\t\tOVER + ;",
        bug_description="BOUNDS omits SWAP, returning ( addr end ) instead of ( end addr )",
        test_driver="""
include tach.fth
: run-tests ( -- )
  100 10 BOUNDS
  100 <> if ." FAIL start" cr 1 (bye) then
  110 <> if ." FAIL limit" cr 1 (bye) then
  ." WAVE31_PASS" cr ;
run-tests
bye
""",
    )

    # =========================================================================
    # TRAIN REPO 5: MitchBradley/cforth (MIT) — Embedded Forth & Font Table
    # =========================================================================
    _add_exec(
        train, errs,
        task_id="w31_fth_tr_cforth_size_01",
        split="train",
        oss_repo="MitchBradley/cforth",
        repo_files=[("src/cforth/java/size.fth", "size.fth")],
        extra_input_files={"notes.txt": "Forth\nStack\nWords\n"},
        watch_files=["counts.txt"],
        driver_code="""
include size.fth
create buf 128 allot
0 value fin
0 value fout
variable lcnt
variable ccnt
: jq ( addr u -- ) 34 emit type 34 emit 58 emit ;
: run-io ( -- )
  0 lcnt ! 0 ccnt !
  s" notes.txt" r/o open-file throw to fin
  begin
    buf 128 fin read-line throw
  while
    ccnt +!
    1 lcnt +!
  repeat
  drop fin close-file throw
  s" counts.txt" w/o create-file throw to fout
  lcnt @ 0 <# #s #> fout write-line throw
  ccnt @ 0 <# #s #> fout write-line throw
  fout close-file throw
  ." {" s" lines" jq lcnt @ 0 .r ." ," s" chars" jq ccnt @ 0 .r ." }" cr ;
run-io
bye
""",
        json_mode=True,
        schema_description=(
            'JSON object with keys `"exit_code"` (int), `"result"` (object with `"lines"` and `"chars"` ints), '
            'and `"final_files"` (object with key `"counts.txt"`).'
        ),
        summary_note="Loads `MitchBradley/cforth` `size.fth`, counts lines & chars in `notes.txt` via `read-line`, and writes `counts.txt`.",
    )

    _add_exec(
        train, errs,
        task_id="w31_fth_tr_ccforth_pictured_16",
        split="train",
        oss_repo="ncw/ccforth",
        repo_files=[("testdata/end-to-end/pictured_output.fth", "pictured.fth")],
        driver_code="""
include pictured.fth
MAIN
bye
""",
        schema_description=(
            'JSON object with keys `"exit_code"` (int) and `"stdout_lines"` (list of non-empty '
            'right-trimmed output lines from `MAIN`).'
        ),
        summary_note="Traces pictured numeric output (`<# #S HOLD SIGN #>`) and hex/decimal base switching.",
    )

    _add_exec(
        train, errs,
        task_id="w31_fth_tr_ccforth_file_filter_17",
        split="train",
        oss_repo="ncw/ccforth",
        repo_files=[("testdata/benchmarks/integer-arithmetic.fth", "int_arith.fth")],
        extra_input_files={"ns.txt": "3\n4\n5\n"},
        watch_files=["squares.txt"],
        driver_code="""
include int_arith.fth
create lbuf 64 allot
0 value fin
0 value fout
variable acc
: jq ( addr u -- ) 34 emit type 34 emit 58 emit ;
: run ( -- )
  0 acc !
  s" ns.txt" r/o open-file throw to fin
  s" squares.txt" w/o create-file throw to fout
  begin
    lbuf 64 fin read-line throw
  while
    0 0 lbuf rot >number 2drop drop
    sum-of-squares
    dup acc +!
    0 <# #s #> fout write-line throw
  repeat
  drop fin close-file throw fout close-file throw
  ." {" s" total_sum_of_squares" jq acc @ 0 .r ." }" cr ;
run
bye
""",
        json_mode=True,
        schema_description=(
            'JSON object with keys `"exit_code"` (int), `"result"` (object with `"total_sum_of_squares"` (int)), '
            'and `"final_files"` (object with key `"squares.txt"`).'
        ),
        summary_note="Reads N values from `ns.txt`, computes `sum-of-squares`, writes `squares.txt`, and sums results.",
    )

    # =========================================================================
    # EVAL REPO 1: akjmicro/fsyn (BSD-2-Clause) — Disjoint from ALL train repos!
    # =========================================================================
    _add_exec(
        ev, errs,
        task_id="w31_fth_ev_fsyn_primes_01",
        split="eval",
        oss_repo="akjmicro/fsyn",
        repo_files=[("primes.fs", "primes.fs")],
        driver_code="""
include primes.fs
: jq ( addr u -- ) 34 emit type 34 emit 58 emit ;
: pbool ( flag -- ) if ." true" else ." false" then ;
: run ( -- )
  ." {"
  s" p1" jq 1 is-prime pbool
  ." ," s" p2" jq 2 is-prime pbool
  ." ," s" p49" jq 49 is-prime pbool
  ." ," s" p97" jq 97 is-prime pbool
  ." ," s" p121" jq 121 is-prime pbool
  ." ," s" p131" jq 131 is-prime pbool
  ." }" cr ;
run
bye
""",
        json_mode=True,
        schema_description=(
            'JSON object with keys `"exit_code"` (int) and `"result"` (object with boolean keys '
            '`"p1"`, `"p2"`, `"p49"`, `"p97"`, `"p121"`, `"p131"`).'
        ),
        summary_note="Traces wheel-factorized primality testing in `akjmicro/fsyn` `primes.fs`.",
    )

    _add_exec(
        ev, errs,
        task_id="w31_fth_ev_fsyn_primes_io_02",
        split="eval",
        oss_repo="akjmicro/fsyn",
        repo_files=[("primes.fs", "primes.fs")],
        extra_input_files={"nums.txt": "11\n15\n23\n25\n29\n"},
        watch_files=["primes_out.txt"],
        driver_code="""
include primes.fs
create lbuf 64 allot
0 value fin
0 value fout
variable pcnt
: jq ( addr u -- ) 34 emit type 34 emit 58 emit ;
: run ( -- )
  0 pcnt !
  s" nums.txt" r/o open-file throw to fin
  s" primes_out.txt" w/o create-file throw to fout
  begin
    lbuf 64 fin read-line throw
  while
    0 0 lbuf rot >number 2drop drop
    dup is-prime if
      1 pcnt +!
      0 <# #s #> fout write-line throw
    else drop then
  repeat
  drop fin close-file throw fout close-file throw
  ." {" s" prime_count" jq pcnt @ 0 .r ." }" cr ;
run
bye
""",
        json_mode=True,
        schema_description=(
            'JSON object with keys `"exit_code"` (int), `"result"` (object with `"prime_count"` (int)), '
            'and `"final_files"` (object with key `"primes_out.txt"`).'
        ),
        summary_note="Reads candidate integers from `nums.txt`, filters primes via `akjmicro/fsyn` `is-prime`, and writes `primes_out.txt`.",
    )

    _add_exec(
        ev, errs,
        task_id="w31_fth_ev_fsyn_constants_03",
        split="eval",
        oss_repo="akjmicro/fsyn",
        repo_files=[("constants.fs", "constants.fs"), ("generators.fs", "generators.fs")],
        driver_code="""
include constants.fs
include generators.fs
: jq ( addr u -- ) 34 emit type 34 emit 58 emit ;
: run ( -- )
  ." {"
  s" samps_half" jq 0.5e seconds2samples 0 .r
  ." ," s" shl" jq 3 3 << 0 .r
  ." ," s" mod" jq 29 6 % 0 .r
  ." ," s" xor" jq 15 6 ^ 0 .r
  ." }" cr ;
run
bye
""",
        json_mode=True,
        schema_description=(
            'JSON object with keys `"exit_code"` (int) and `"result"` (object with integer keys '
            '`"samps_half"`, `"shl"`, `"mod"`, `"xor"`).'
        ),
        summary_note="Evaluates `seconds2samples` and bitwise/mod shortcuts from `akjmicro/fsyn`.",
    )

    _add_bugfix(
        ev, errs,
        task_id="w31_fth_ev_bug_fsyn_primes_01",
        split="eval",
        oss_repo="akjmicro/fsyn",
        repo_files=[("primes.fs", "primes.fs")],
        bug_file="primes.fs",
        bug_old="dup 2 <\nif drop false exit endif",
        bug_new="dup 2 <=\nif drop false exit endif",
        bug_description="is-prime rejects 2 as non-prime because of `dup 2 <=` instead of `dup 2 <`",
        test_driver="""
include primes.fs
: run-tests ( -- )
  2 is-prime 0= if ." FAIL 2" cr 1 (bye) then
  1 is-prime 0<> if ." FAIL 1" cr 1 (bye) then
  17 is-prime 0= if ." FAIL 17" cr 1 (bye) then
  18 is-prime 0<> if ." FAIL 18" cr 1 (bye) then
  ." WAVE31_PASS" cr ;
run-tests
bye
""",
    )

    _add_bugfix(
        ev, errs,
        task_id="w31_fth_ev_bug_fsyn_wheel_02",
        split="eval",
        oss_repo="akjmicro/fsyn",
        repo_files=[("primes.fs", "primes.fs")],
        bug_file="primes.fs",
        bug_old="dup 5 mod 0=\nif drop true exit endif",
        bug_new="dup 5 mod 0=\nif drop false exit endif",
        bug_description="is-div-2-3-5 returns false for multiples of 5, misclassifying 25 and 35 as prime",
        test_driver="""
include primes.fs
: run-tests ( -- )
  25 is-prime 0<> if ." FAIL 25" cr 1 (bye) then
  35 is-prime 0<> if ." FAIL 35" cr 1 (bye) then
  5 is-prime 0= if ." FAIL 5" cr 1 (bye) then
  29 is-prime 0= if ." FAIL 29" cr 1 (bye) then
  ." WAVE31_PASS" cr ;
run-tests
bye
""",
    )

    # =========================================================================
    # EVAL REPO 2: philburk/pforth (ISC) — Disjoint from ALL train repos!
    # =========================================================================
    _add_exec(
        ev, errs,
        task_id="w31_fth_ev_pforth_siev_04",
        split="eval",
        oss_repo="philburk/pforth",
        repo_files=[("fth/siev.fth", "siev.fth")],
        driver_code="""
include siev.fth
: jq ( addr u -- ) 34 emit type 34 emit 58 emit ;
: run ( -- )
  flags 8190 + eflag !
  primes
  ." {" s" odd_primes_in_8190_flags" jq 0 .r ." }" cr ;
run
bye
""",
        json_mode=True,
        schema_description=(
            'JSON object with keys `"exit_code"` (int) and `"result"` (object with integer key `"odd_primes_in_8190_flags"`).'
        ),
        summary_note="Runs Gilbreath's odd-only Sieve of Eratosthenes in `philburk/pforth` `fth/siev.fth`.",
    )

    _add_bugfix(
        ev, errs,
        task_id="w31_fth_ev_bug_pforth_siev_03",
        split="eval",
        oss_repo="philburk/pforth",
        repo_files=[("fth/siev.fth", "siev.fth")],
        bug_file="siev.fth",
        bug_old="           ELSE  DROP  THEN  SWAP 1+ SWAP\n           THEN  2 +",
        bug_new="           ELSE  DROP  THEN  SWAP 2 + SWAP\n           THEN  2 +",
        bug_description="PRIMES increments the prime counter by 2 instead of 1 (SWAP 2 + SWAP)",
        test_driver="""
include siev.fth
: run-tests ( -- )
  flags 8190 + eflag !
  primes dup 1899 <> if ." FAIL primes=" . cr 1 (bye) then
  drop
  ." WAVE31_PASS" cr ;
run-tests
bye
""",
    )

    # =========================================================================
    # EVAL REPO 3: gerryjackson/forth2012-test-suite (MIT/PD) — Disjoint!
    # =========================================================================
    _add_exec(
        ev, errs,
        task_id="w31_fth_ev_f2012_prelim_05",
        split="eval",
        oss_repo="gerryjackson/forth2012-test-suite",
        repo_files=[("src/prelimtest.fth", "prelimtest.fth")],
        driver_code="""
include prelimtest.fth
bye
""",
        schema_description=(
            'JSON object with keys `"exit_code"` (int) and `"stdout_lines"` (list of non-empty '
            'right-trimmed lines printed by `prelimtest.fth`).'
        ),
        summary_note="Executes the official Forth 2012 preliminary self-test suite `prelimtest.fth` on Gforth.",
    )

    return train, ev, errs
