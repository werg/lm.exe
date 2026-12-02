#!/usr/bin/env python3
"""Wave 38 Forth (Gforth) real-OSS task specifications (28 train + 6 eval).

Covers stack manipulation, DO/LOOPs, fixed-point & pictured numeric formatting,
CREATE/DOES> defining words, floating-point numerical methods, and real file I/O
(`open-file`, `create-file`, `read-line`, `write-file`, `write-line`, `close-file`)
across 10 strictly disjoint permissive-licensed OSS repositories (7 train, 3 eval),
verified live with `gforth`.
"""

from __future__ import annotations

from typing import Any

from wave38_prolog_functional_rtl_jq import (
    build_bugfix_row,
    build_exec_row,
    read_repo_file,
    strict_json_loads,
)


def _forth_json_extractor(watch_files: list[str] | None = None):
    def _extract(res: dict[str, Any]) -> dict[str, Any]:
        lines = [ln.strip() for ln in res["stdout"].splitlines() if ln.strip()]
        if not lines:
            raise RuntimeError("Empty Gforth stdout")
        parsed = strict_json_loads(lines[-1])
        if not isinstance(parsed, dict):
            raise RuntimeError(f"Expected JSON object on final line, got {type(parsed).__name__}")
        out = dict(parsed)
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
    subtopic: str,
    extra_input_files: dict[str, str] | None = None,
    watch_files: list[str] | None = None,
    float_tol: float = 1e-6,
    stdin_text: str | None = None,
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
        if stdin_text is not None:
            run_cfg["stdin"] = stdin_text
        row = build_exec_row(
            task_id=task_id,
            split=split,
            language="forth",
            oss_repo=oss_repo,
            oss_files=oss_list,
            workspace_files=ws,
            run_config=run_cfg,
            schema_description=schema_description,
            expected_builder=_forth_json_extractor(watch_files),
            initial_input_files=init_names,
            subtopic=subtopic,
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
    test_driver: str,
    subtopic: str,
    extra_input_files: dict[str, str] | None = None,
    watch_files: list[str] | None = None,
    repair_mode: str = "auto",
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
        row = build_bugfix_row(
            task_id=task_id,
            split=split,
            language="forth",
            oss_repo=oss_repo,
            oss_files=oss_list,
            clean_workspace_files=ws,
            bug_file=bug_file,
            bug_old=bug_old,
            bug_new=bug_new,
            run_config=run_cfg,
            pass_marker="WAVE38_PASS",
            initial_input_files=init_names,
            subtopic=subtopic,
            require_buggy_compile_ok=True,
            repair_mode=repair_mode,
        )
        bucket.append(row)
    except Exception as exc:
        errors.append({"task_id": task_id, "error": f"{type(exc).__name__}: {exc}"})


def build_forth_rows() -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, str]]]:
    train_rows: list[dict[str, Any]] = []
    eval_rows: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []

    # =========================================================================
    # TRAIN REPO 1: Martin-H1/Forth-CS-101 (MIT)
    # =========================================================================
    _add_exec(
        train_rows,
        errors,
        task_id="w38_forth_train_cs101_roman_isqrtr_exec",
        split="train",
        oss_repo="Martin-H1/Forth-CS-101",
        repo_files=[
            ("roman2arabic.fs", "roman2arabic.fs"),
            ("isqrtr.fs", "isqrtr.fs"),
        ],
        subtopic="create_does_parsing_and_bitwise_isqrt",
        driver_code=r"""
include roman2arabic.fs
include isqrtr.fs
: .n ( n -- ) s>d tuck dabs <# #s rot sign #> type ;
: main
  cr
  .\" {\"cdxliv\":" s" CDXLIV" >arabic .n
  .\" ,\"cmxcix\":" s" CMXCIX" >arabic .n
  .\" ,\"mmxxiv\":" s" MMXXIV" >arabic .n
  .\" ,\"dcccxc\":" s" DCCCXC" >arabic .n
  .\" ,\"isqrt\":["
  2 isqrtr .n ." ,"
  3 isqrtr .n ." ,"
  7 isqrtr .n ." ,"
  12 isqrtr .n ." ,"
  56 isqrtr .n ." ,"
  1000 isqrtr .n
  ." ]}" cr ;
main
0 (bye)
""",
        schema_description=(
            'JSON object with integer keys `"cdxliv"`, `"cmxcix"`, `"mmxxiv"`, `"dcccxc"` '
            '(values from `>arabic` in `roman2arabic.fs`), and integer list `"isqrt"` '
            '(results of `isqrtr` on `[2, 3, 7, 12, 56, 1000]`).'
        ),
    )

    _add_exec(
        train_rows,
        errors,
        task_id="w38_forth_train_cs101_heap_fib_exec",
        split="train",
        oss_repo="Martin-H1/Forth-CS-101",
        repo_files=[
            ("heap.fs", "heap.fs"),
            ("fibonacci.fs", "fibonacci.fs"),
        ],
        subtopic="freelist_heap_allocator_and_loops",
        driver_code=r"""
include heap.fs
include fibonacci.fs
: .n ( n -- ) s>d tuck dabs <# #s rot sign #> type ;
: .b ( f -- ) if ." true" else ." false" then ;
variable p1  variable p2  variable p3  variable p4
: main
  mallocClear
  32 malloc p1 !
  64 malloc p2 !
  111 p1 @ !
  222 p2 @ !
  p1 @ free
  32 malloc p3 !
  333 p3 @ !
  96 malloc p4 !
  444 p4 @ !
  .\" {\"p1_eq_p3\":" p1 @ p3 @ = .b
  .\" ,\"p2_val\":" p2 @ @ .n
  .\" ,\"p3_val\":" p3 @ @ .n
  .\" ,\"p4_val\":" p4 @ @ .n
  .\" ,\"p2_size\":" p2 @ headerSize - >size @ .n
  .\" ,\"fibs\":["
  1 fibonacci .n ." ,"
  2 fibonacci .n ." ,"
  7 fibonacci .n ." ,"
  12 fibonacci .n ." ,"
  16 fibonacci .n
  ." ]}" cr ;
main
0 (bye)
""",
        schema_description=(
            'JSON object with boolean `"p1_eq_p3"` (whether freeing `p1` and re-allocating 32 bytes '
            'reuses the same block address), integers `"p2_val"`, `"p3_val"`, `"p4_val"`, `"p2_size"` '
            '(header size of `p2` in bytes), and integer array `"fibs"` for `fibonacci(1,2,7,12,16)`.'
        ),
    )

    _add_bugfix(
        train_rows,
        errors,
        task_id="w38_forth_train_cs101_roman_bugfix",
        split="train",
        oss_repo="Martin-H1/Forth-CS-101",
        repo_files=[("roman2arabic.fs", "roman2arabic.fs")],
        bug_file="roman2arabic.fs",
        bug_old="      -rot 2* negate +",
        bug_new="      -rot negate +",
        subtopic="create_does_subtractive_parsing",
        test_driver=r"""
include roman2arabic.fs
: check ( got exp id -- )
  >r 2dup <> if
    ." FAIL case " r> . ." got=" swap . ." expected=" . cr
    1 (bye)
  then
  2drop r> drop ;
: main
  cr
  s" IV" >arabic 4 1 check
  s" IX" >arabic 9 2 check
  s" XLII" >arabic 42 3 check
  s" CDXLIV" >arabic 444 4 check
  s" MCMXCIX" >arabic 1999 5 check
  s" MMXXIV" >arabic 2024 6 check
  ." WAVE38_PASS" cr ;
main
0 (bye)
""",
    )

    _add_bugfix(
        train_rows,
        errors,
        task_id="w38_forth_train_cs101_isqrtr_bugfix",
        split="train",
        oss_repo="Martin-H1/Forth-CS-101",
        repo_files=[("isqrtr.fs", "isqrtr.fs")],
        bug_file="isqrtr.fs",
        bug_old="         over 2 * +       \\ result += 2 * bit;",
        bug_new="         over +           \\ result += bit;",
        subtopic="bitwise_stack_arithmetic",
        test_driver=r"""
include isqrtr.fs
: check ( got exp id -- )
  >r 2dup <> if
    ." FAIL case " r> . ." got=" swap . ." expected=" . cr
    1 (bye)
  then
  2drop r> drop ;
: main
  1 isqrtr 1 1 check
  2 isqrtr 1 2 check
  3 isqrtr 2 3 check
  6 isqrtr 2 4 check
  7 isqrtr 3 5 check
  9 isqrtr 3 6 check
  50 isqrtr 7 7 check
  99 isqrtr 10 8 check
  1000 isqrtr 32 9 check
  ." WAVE38_PASS" cr ;
main
0 (bye)
""",
    )

    # =========================================================================
    # TRAIN REPO 2: Veltas/aoc20 (MIT)
    # =========================================================================
    _add_exec(
        train_rows,
        errors,
        task_id="w38_forth_train_aoc20_passwords_io_exec",
        split="train",
        oss_repo="Veltas/aoc20",
        repo_files=[("2-1.fs", "2-1.fs")],
        subtopic="file_io_line_parsing",
        extra_input_files={
            "2.dat": (
                "1-3 a: abcde\n"
                "1-3 b: cdefg\n"
                "2-9 c: ccccccccc\n"
                "2-4 x: xxabcxx\n"
                "3-5 m: mmmz\n"
                "1-2 z: zzz\n"
                "4-6 k: kkkabkk\n"
            ),
        },
        watch_files=["report.txt"],
        driver_code=r"""
s" 2.dat" r/o open-file throw constant stdin
include 2-1.fs
stdin close-file throw
s" 2.dat" r/o open-file throw constant stdin2
: line>pad2 pad 80 stdin2 aread-line to #pad 0 to >pad ;
: #valid2 0 begin line>pad2 #pad while valid-entry? if 1+ then repeat ;
: .n ( n -- ) s>d tuck dabs <# #s rot sign #> type ;
: n>str ( n -- c-addr u ) s>d tuck dabs <# #s rot sign #> ;
: main
  #valid2 >r
  stdin2 close-file throw
  s" report.txt" w/o create-file throw >r
  s" valid_count=" r@ write-file throw
  r> r@ swap >r
  n>str r@ write-line throw
  r> close-file throw
  .\" {\"valid_count\":" r> .n ." }" cr ;
main
0 (bye)
""",
        schema_description=(
            'JSON object with integer `"valid_count"` (number of password lines in `2.dat` matching '
            'the min-max character count policy from `2-1.fs`) and `"final_files"` containing `"report.txt"`.'
        ),
    )

    _add_exec(
        train_rows,
        errors,
        task_id="w38_forth_train_aoc20_slopes_struct_exec",
        split="train",
        oss_repo="Veltas/aoc20",
        repo_files=[("3-2.fs", "3-2.fs")],
        subtopic="structures_and_file_io_grid",
        extra_input_files={
            "3.dat": (
                "..##.......\n"
                "#...#...#..\n"
                ".#....#..#.\n"
                "..#.#...#.#\n"
                ".#...##..#.\n"
                "..#.##.....\n"
                ".#.#.#....#\n"
                ".#........#\n"
                "#.##...#...\n"
                "#...##....#\n"
                ".#..#...#.#\n"
            ),
        },
        driver_code=r"""
s" 3.dat" r/o open-file throw constant stdin
include 3-2.fs
stdin close-file throw
: .n ( n -- ) s>d tuck dabs <# #s rot sign #> type ;
: main
  .\" {\"slope_counts\":["
  paths 0 path * + p.count @ .n ." ,"
  paths 1 path * + p.count @ .n ." ,"
  paths 2 path * + p.count @ .n ." ,"
  paths 3 path * + p.count @ .n ." ,"
  paths 4 path * + p.count @ .n
  .\" ],\"product\":" count-product .n ." }" cr ;
main
0 (bye)
""",
        schema_description=(
            'JSON object with 5-element integer list `"slope_counts"` (tree hit counts stored in '
            '`paths` structure entries for slopes (1,1),(3,1),(5,1),(7,1),(1,2) on `3.dat`) and '
            'integer `"product"` (`count-product`).'
        ),
    )

    _add_bugfix(
        train_rows,
        errors,
        task_id="w38_forth_train_aoc20_pw2_bugfix",
        split="train",
        oss_repo="Veltas/aoc20",
        repo_files=[("2-2.fs", "2-2.fs")],
        bug_file="2-2.fs",
        bug_old="read-rule >r remaining-pad@ r@ = swap remaining-pad@ r> = <> ;",
        bug_new="read-rule >r remaining-pad@ r@ = swap remaining-pad@ r> = = ;",
        subtopic="file_io_boolean_logic",
        extra_input_files={
            "2.dat": (
                "1-3 a: abcde\n"
                "1-3 b: cdefg\n"
                "2-9 c: ccccccccc\n"
                "1-4 d: abcd\n"
                "2-5 e: xexex\n"
            ),
        },
        test_driver=r"""
s" 2.dat" r/o open-file throw constant stdin
include 2-2.fs
stdin close-file throw
s" 2.dat" r/o open-file throw constant stdin2
: line>pad2 pad 80 stdin2 aread-line to #pad 0 to >pad ;
: #valid2 0 begin line>pad2 #pad while valid-entry? if 1+ then repeat ;
: main
  #valid2
  stdin2 close-file throw
  dup 3 <> if
    ." FAIL expected 3 valid XOR passwords, got " . cr
    1 (bye)
  then
  drop
  ." WAVE38_PASS" cr ;
main
0 (bye)
""",
    )

    _add_bugfix(
        train_rows,
        errors,
        task_id="w38_forth_train_aoc20_slopes_bugfix",
        split="train",
        oss_repo="Veltas/aoc20",
        repo_files=[("3-2.fs", "3-2.fs")],
        bug_file="3-2.fs",
        bug_old="dup p.right @ rot * over p.down @ / tree? if 1 swap +! else drop then ;",
        bug_new="dup p.right @ rot * over p.down @ * tree? if 1 swap +! else drop then ;",
        subtopic="structures_and_stride_math",
        extra_input_files={
            "3.dat": (
                "..##.......\n"
                "#...#...#..\n"
                ".#....#..#.\n"
                "..#.#...#.#\n"
                ".#...##..#.\n"
                "..#.##.....\n"
                ".#.#.#....#\n"
                ".#........#\n"
                "#.##...#...\n"
                "#...##....#\n"
                ".#..#...#.#\n"
            ),
        },
        test_driver=r"""
s" 3.dat" r/o open-file throw constant stdin
include 3-2.fs
stdin close-file throw
: check ( got exp id -- )
  >r 2dup <> if
    ." FAIL case " r> . ." got=" swap . ." expected=" . cr
    1 (bye)
  then
  2drop r> drop ;
: main
  paths 0 path * + p.count @ 2 1 check
  paths 1 path * + p.count @ 7 2 check
  paths 2 path * + p.count @ 3 3 check
  paths 3 path * + p.count @ 4 4 check
  paths 4 path * + p.count @ 2 5 check
  count-product 336 6 check
  ." WAVE38_PASS" cr ;
main
0 (bye)
""",
    )

    # =========================================================================
    # TRAIN REPO 3: canonicalcrab/AdventOfCode2021 (MIT)
    # =========================================================================
    _add_exec(
        train_rows,
        errors,
        task_id="w38_forth_train_aoc21_sub_aim_exec",
        split="train",
        oss_repo="canonicalcrab/AdventOfCode2021",
        repo_files=[("day2/2.forth", "day2_2.forth")],
        subtopic="file_io_command_interpreter",
        extra_input_files={
            "commands.txt": (
                "forward 5\n"
                "down 5\n"
                "forward 8\n"
                "up 3\n"
                "down 8\n"
                "forward 2\n"
                "up 2\n"
                "forward 4\n"
            ),
        },
        driver_code=r"""
: bye ;
s" commands.txt" r/o open-file throw constant stdin
include day2_2.forth
stdin close-file throw
: .n ( n -- ) s>d tuck dabs <# #s rot sign #> type ;
: main
  cr
  .\" {\"forward_sum\":" depth .n
  .\" ,\"depth_val\":" horizontal .n
  .\" ,\"aim\":" aim .n
  .\" ,\"product\":" position * .n
  ." }" cr ;
main
0 (bye)
""",
        schema_description=(
            'JSON object with integer keys `"forward_sum"` (value of `depth` word in `day2_2.forth`), '
            '`"depth_val"` (value of `horizontal` word), `"aim"` (final `aim`), and `"product"` '
            '(`position *`) after interpreting `commands.txt`.'
        ),
    )

    _add_exec(
        train_rows,
        errors,
        task_id="w38_forth_train_aoc21_diag_bits_exec",
        split="train",
        oss_repo="canonicalcrab/AdventOfCode2021",
        repo_files=[("day3/1.forth", "day3_1.forth")],
        subtopic="bit_counting_and_power_loop",
        extra_input_files={
            "diag.txt": (
                "001001101010\n"
                "111101001110\n"
                "101101101001\n"
                "101110101011\n"
                "101010111010\n"
                "011111001100\n"
                "001111101010\n"
                "111000101011\n"
                "100001101000\n"
            ),
        },
        driver_code=r"""
: bye ;
s" diag.txt" r/o open-file throw constant stdin
include day3_1.forth
stdin close-file throw
: .n ( n -- ) s>d tuck dabs <# #s rot sign #> type ;
: main
  last >decimal
  last flip >decimal
  .\" {\"line_count\":" lines @ .n
  .\" ,\"gamma\":" over .n
  .\" ,\"epsilon\":" dup .n
  .\" ,\"power\":" * .n
  ." }" cr ;
main
0 (bye)
""",
        schema_description=(
            'JSON object with integer keys `"line_count"`, `"gamma"`, `"epsilon"`, and `"power"` '
            '(`gamma * epsilon`) computed by `day3_1.forth` on `diag.txt`.'
        ),
    )

    _add_bugfix(
        train_rows,
        errors,
        task_id="w38_forth_train_aoc21_sub_bugfix",
        split="train",
        oss_repo="canonicalcrab/AdventOfCode2021",
        repo_files=[("day2/2.forth", "day2_2.forth")],
        bug_file="day2_2.forth",
        bug_old=": u aim swap - aim! ;",
        bug_new=": u aim swap + aim! ;",
        subtopic="state_machine_command_dispatch",
        extra_input_files={
            "commands.txt": (
                "forward 5\n"
                "down 5\n"
                "forward 8\n"
                "up 3\n"
                "down 8\n"
                "forward 2\n"
            ),
        },
        test_driver=r"""
: bye ;
s" commands.txt" r/o open-file throw constant stdin
include day2_2.forth
stdin close-file throw
: check ( got exp id -- )
  >r 2dup <> if
    ." FAIL case " r> . ." got=" swap . ." expected=" . cr
    1 (bye)
  then
  2drop r> drop ;
: main
  cr
  depth 15 1 check
  horizontal 60 2 check
  aim 10 3 check
  position * 900 4 check
  ." WAVE38_PASS" cr ;
main
0 (bye)
""",
    )

    _add_bugfix(
        train_rows,
        errors,
        task_id="w38_forth_train_aoc21_diag_bugfix",
        split="train",
        oss_repo="canonicalcrab/AdventOfCode2021",
        repo_files=[("day3/1.forth", "day3_1.forth")],
        bug_file="day3_1.forth",
        bug_old="   2 11 i - exp",
        bug_new="   2 12 i - exp",
        subtopic="binary_exponentiation_loop",
        extra_input_files={
            "diag.txt": (
                "000000000100\n"
                "000000011110\n"
                "000000010110\n"
                "000000010111\n"
                "000000010101\n"
                "000000001111\n"
                "000000000111\n"
                "000000011100\n"
                "000000010000\n"
                "000000011001\n"
                "000000000010\n"
                "000000001010\n"
            ),
        },
        test_driver=r"""
: bye ;
s" diag.txt" r/o open-file throw constant stdin
include day3_1.forth
stdin close-file throw
: check ( got exp id -- )
  >r 2dup <> if
    ." FAIL case " r> . ." got=" swap . ." expected=" . cr
    1 (bye)
  then
  2drop r> drop ;
: main
  last >decimal 22 1 check
  last flip >decimal 4073 2 check
  ." WAVE38_PASS" cr ;
main
0 (bye)
""",
    )

    # =========================================================================
    # TRAIN REPO 4: malykhin-sergei/ForthNum (MIT)
    # =========================================================================
    _add_exec(
        train_rows,
        errors,
        task_id="w38_forth_train_forthnum_ridder_exec",
        split="train",
        oss_repo="malykhin-sergei/ForthNum",
        repo_files=[
            ("src/compat.fs", "compat.fs"),
            ("src/vars.fs", "vars.fs"),
            ("src/ridder.fs", "ridder.fs"),
        ],
        subtopic="floating_point_root_finding",
        float_tol=1e-5,
        driver_code=r"""
include ridder.fs
: .n ( n -- ) s>d tuck dabs <# #s rot sign #> type ;
: .f6 ( r -- )
  1000000.0e f* fround f>d d>s
  dup 0< if ." -" abs then
  1000000 /mod .n ." ."
  s>d <# # # # # # # #> type ;
: f1 ( r -- r ) fdup fdup fdup f* f* fswap 2.0e f* f- 5.0e f- ;
: f2 ( r -- r ) fdup fcos fswap f- ;
: f3 ( r -- r ) fdup f* 7.0e f- ;
: main
  .\" {\"cubic_root\":" 2.0e 3.0e ['] f1 ridder .f6
  .\" ,\"cos_fixed_point\":" 0.0e 1.0e ['] f2 ridder .f6
  .\" ,\"sqrt7\":" 2.0e 3.0e ['] f3 ridder .f6
  ." }" cr ;
main
0 (bye)
""",
        schema_description=(
            'JSON object with floating-point keys `"cubic_root"` (root of `x^3 - 2x - 5` in `[2,3]`), '
            '`"cos_fixed_point"` (root of `cos(x) - x` in `[0,1]`), and `"sqrt7"` (root of `x^2 - 7` '
            'in `[2,3]`) found by `ridder` rounded to 6 decimal places.'
        ),
    )

    _add_exec(
        train_rows,
        errors,
        task_id="w38_forth_train_forthnum_jacobi_exec",
        split="train",
        oss_repo="malykhin-sergei/ForthNum",
        repo_files=[
            ("src/compat.fs", "compat.fs"),
            ("src/struct.fs", "struct.fs"),
            ("src/vars.fs", "vars.fs"),
            ("src/arrays.fs", "arrays.fs"),
            ("src/sort.fs", "sort.fs"),
            ("src/matrices.fs", "matrices.fs"),
            ("src/jacobi.fs", "jacobi.fs"),
        ],
        subtopic="create_does_matrices_and_jacobi_eigenvalues",
        float_tol=1e-4,
        driver_code=r"""
include jacobi.fs
: .n ( n -- ) s>d tuck dabs <# #s rot sign #> type ;
: .b ( f -- ) if ." true" else ." false" then ;
: .f5 ( r -- )
  100000.0e f* fround f>d d>s
  dup 0< if ." -" abs then
  100000 /mod .n ." ."
  s>d <# # # # # # #> type ;

3 3 float-size matrix: A   A  matrix-allocate
3 3 float-size matrix: V   V  matrix-allocate
3   float-size array:  D   D  array-allocate
3   cell-size  array:  IX  IX array-allocate

: main
  \ Symmetric 3x3 matrix [[4, 1, 0], [1, 4, 1], [0, 1, 4]]
  \ Exact eigenvalues: 4+sqrt(2), 4, 4-sqrt(2)
  4.0e 0 0 A fm!  1.0e 1 0 A fm!  0.0e 2 0 A fm!
  1.0e 0 1 A fm!  4.0e 1 1 A fm!  1.0e 2 1 A fm!
  0.0e 0 2 A fm!  1.0e 1 2 A fm!  4.0e 2 2 A fm!

  A V eig!
  A off-diagonal-norm 1.0e-8 f< >r
  IX D V A eigsort!

  .\" {\"eigenvalues\":["
  0 D fa@ .f5 ." ,"
  1 D fa@ .f5 ." ,"
  2 D fa@ .f5
  .\" ],\"trace\":" 0 D fa@ 1 D fa@ f+ 2 D fa@ f+ .f5
  .\" ,\"off_diag_small\":" r> .b
  ." }" cr
  A matrix-free  V matrix-free  D array-free  IX array-free ;
main
0 (bye)
""",
        schema_description=(
            'JSON object with 3-element float list `"eigenvalues"` (entries `0..2` of `D` after '
            '`eig!` and `eigsort!` on symmetric matrix `[[4,1,0],[1,4,1],[0,1,4]]`), float `"trace"`, '
            'and boolean `"off_diag_small"` (`off-diagonal-norm < 1e-8`).'
        ),
    )

    _add_bugfix(
        train_rows,
        errors,
        task_id="w38_forth_train_forthnum_ridder_bugfix",
        split="train",
        oss_repo="malykhin-sergei/ForthNum",
        repo_files=[
            ("src/compat.fs", "compat.fs"),
            ("src/vars.fs", "vars.fs"),
            ("src/ridder.fs", "ridder.fs"),
        ],
        bug_file="ridder.fs",
        bug_old=": fsign ( r1 -- r1 ) f0< dup invert - s>f ;",
        bug_new=": fsign ( r1 -- r1 ) f0> dup invert - s>f ;",
        subtopic="floating_point_sign_and_convergence",
        test_driver=r"""
include ridder.fs
: f1 ( r -- r ) fdup f* 2.0e f- ;
: f2 ( r -- r ) fdup fdup fdup f* f* fswap 2.0e f* f- 5.0e f- ;
: check-near ( r_got r_exp id -- )
  >r f- fabs 1.0e-6 f> if
    ." FAIL case " r> . cr
    1 (bye)
  then
  r> drop ;
: main
  1.0e 2.0e ['] f1 ridder 1.41421356e 1 check-near
  2.0e 3.0e ['] f2 ridder 2.09455148e 2 check-near
  ." WAVE38_PASS" cr ;
main
0 (bye)
""",
    )

    _add_bugfix(
        train_rows,
        errors,
        task_id="w38_forth_train_forthnum_jacobi_bugfix",
        split="train",
        oss_repo="malykhin-sergei/ForthNum",
        repo_files=[
            ("src/compat.fs", "compat.fs"),
            ("src/struct.fs", "struct.fs"),
            ("src/vars.fs", "vars.fs"),
            ("src/arrays.fs", "arrays.fs"),
            ("src/sort.fs", "sort.fs"),
            ("src/matrices.fs", "matrices.fs"),
            ("src/jacobi.fs", "jacobi.fs"),
        ],
        bug_file="jacobi.fs",
        bug_old="     p i M fm@ sin f*\n     q i M fm@ cos f* f+",
        bug_new="     p i M fm@ sin f*\n     q i M fm@ cos f* f-",
        subtopic="jacobi_rotation_matrix_math",
        test_driver=r"""
include jacobi.fs
3 3 float-size matrix: A   A  matrix-allocate
3 3 float-size matrix: V   V  matrix-allocate
3   float-size array:  D   D  array-allocate
3   cell-size  array:  IX  IX array-allocate

: check-near ( r_got r_exp id -- )
  >r f- fabs 1.0e-5 f> if
    ." FAIL case " r> . cr
    1 (bye)
  then
  r> drop ;

: main
  4.0e 0 0 A fm!  1.0e 1 0 A fm!  0.0e 2 0 A fm!
  1.0e 0 1 A fm!  4.0e 1 1 A fm!  1.0e 2 1 A fm!
  0.0e 0 2 A fm!  1.0e 1 2 A fm!  4.0e 2 2 A fm!

  A V eig!
  A off-diagonal-norm 0.0e 1 check-near
  IX D V A eigsort!

  0 D fa@ 1 D fa@ f+ 2 D fa@ f+ 12.0e 2 check-near
  0 D fa@ 2.58578644e 3 check-near
  1 D fa@ 4.00000000e 4 check-near
  2 D fa@ 5.41421356e 5 check-near
  ." WAVE38_PASS" cr ;
main
0 (bye)
""",
    )

    # =========================================================================
    # TRAIN REPO 5: joshwaadee/pidlib.fs (MIT)
    # =========================================================================
    _add_exec(
        train_rows,
        errors,
        task_id="w38_forth_train_pidlib_closed_loop_exec",
        split="train",
        oss_repo="joshwaadee/pidlib.fs",
        repo_files=[("pidlib.fs", "pidlib.fs")],
        subtopic="stateful_control_loop_variables",
        driver_code=r"""
include pidlib.fs
: .n ( n -- ) s>d tuck dabs <# #s rot sign #> type ;
: main
  100 setpoint !
  2 kp !  1 ki !  3 kd !
  0 integral !  0 error !  0 last-error !
  .\" {\"outputs\":["
  60 PID-CALCULATE .n ." ,"
  75 PID-CALCULATE .n ." ,"
  90 PID-CALCULATE .n ." ,"
  105 PID-CALCULATE .n ." ,"
  98 PID-CALCULATE .n
  .\" ],\"final_error\":" error @ .n
  .\" ,\"final_integral\":" integral @ .n
  .\" ,\"final_last_error\":" last-error @ .n
  ." }" cr ;
main
0 (bye)
""",
        schema_description=(
            'JSON object with 5-element integer list `"outputs"` from calling `PID-CALCULATE` on '
            'readings `[60, 75, 90, 105, 98]` with `setpoint=100, kp=2, ki=1, kd=3`, plus integers '
            '`"final_error"`, `"final_integral"`, and `"final_last_error"`.'
        ),
    )

    _add_exec(
        train_rows,
        errors,
        task_id="w38_forth_train_pidlib_file_io_exec",
        split="train",
        oss_repo="joshwaadee/pidlib.fs",
        repo_files=[("pidlib.fs", "pidlib.fs")],
        subtopic="file_io_pid_telemetry",
        extra_input_files={
            "readings.txt": "40\n55\n65\n72\n69\n",
        },
        watch_files=["control_log.txt"],
        driver_code=r"""
include pidlib.fs
: .n ( n -- ) s>d tuck dabs <# #s rot sign #> type ;
: n>str ( n -- c-addr u ) s>d tuck dabs <# #s rot sign #> ;
create lbuf 64 allot
variable f-in  variable f-out  variable step-cnt  variable out-sum
: run-all ( -- )
  begin
    lbuf 64 f-in @ read-line throw
  while
    lbuf swap s>number? drop d>s
    PID-CALCULATE
    dup out-sum +!
    n>str f-out @ write-line throw
    1 step-cnt +!
  repeat drop ;
: main
  70 setpoint !  3 kp !  1 ki !  2 kd !
  0 integral !  0 error !  0 last-error !
  0 step-cnt !  0 out-sum !
  s" readings.txt" r/o open-file throw f-in !
  s" control_log.txt" w/o create-file throw f-out !
  run-all
  f-in @ close-file throw
  f-out @ close-file throw
  .\" {\"steps\":" step-cnt @ .n
  .\" ,\"output_sum\":" out-sum @ .n
  .\" ,\"final_integral\":" integral @ .n
  ." }" cr ;
main
0 (bye)
""",
        schema_description=(
            'JSON object with integers `"steps"`, `"output_sum"`, and `"final_integral"`, plus '
            '`"final_files"` containing `"control_log.txt"` (one PID control output per line for '
            'each reading in `readings.txt`).'
        ),
    )

    _add_bugfix(
        train_rows,
        errors,
        task_id="w38_forth_train_pidlib_integral_bugfix",
        split="train",
        oss_repo="joshwaadee/pidlib.fs",
        repo_files=[("pidlib.fs", "pidlib.fs")],
        bug_file="pidlib.fs",
        bug_old="\tintegral @ error @ + DUP integral ! ki @ *",
        bug_new="\terror @ DUP integral ! ki @ *",
        subtopic="pid_integral_accumulator",
        test_driver=r"""
include pidlib.fs
: check ( got exp id -- )
  >r 2dup <> if
    ." FAIL case " r> . ." got=" swap . ." expected=" . cr
    1 (bye)
  then
  2drop r> drop ;
: main
  10 setpoint !  2 kp !  3 ki !  4 kd !
  0 integral !  0 error !  0 last-error !
  6 PID-CALCULATE 36 1 check
  integral @ 4 2 check
  8 PID-CALCULATE 14 3 check
  integral @ 6 4 check
  9 PID-CALCULATE 19 5 check
  integral @ 7 6 check
  ." WAVE38_PASS" cr ;
main
0 (bye)
""",
    )

    _add_bugfix(
        train_rows,
        errors,
        task_id="w38_forth_train_pidlib_deriv_bugfix",
        split="train",
        oss_repo="joshwaadee/pidlib.fs",
        repo_files=[("pidlib.fs", "pidlib.fs")],
        bug_file="pidlib.fs",
        bug_old="\terror @ last-error @ - kd @ *",
        bug_new="\terror @ last-error @ + kd @ *",
        subtopic="pid_derivative_term",
        test_driver=r"""
include pidlib.fs
: check ( got exp id -- )
  >r 2dup <> if
    ." FAIL case " r> . ." got=" swap . ." expected=" . cr
    1 (bye)
  then
  2drop r> drop ;
: main
  10 setpoint !  2 kp !  3 ki !  4 kd !
  0 integral !  0 error !  0 last-error !
  6 PID-CALCULATE 36 1 check
  8 PID-CALCULATE 14 2 check
  10 PID-CALCULATE 10 3 check
  ." WAVE38_PASS" cr ;
main
0 (bye)
""",
    )

    # =========================================================================
    # TRAIN REPO 6: eblen/Learning-Forth (MIT)
    # =========================================================================
    _add_exec(
        train_rows,
        errors,
        task_id="w38_forth_train_pegboard_moves_exec",
        split="train",
        oss_repo="eblen/Learning-Forth",
        repo_files=[("lo-puzzle-board.fs", "lo-puzzle-board.fs")],
        subtopic="board_state_and_move_lookup",
        driver_code=r"""
include lo-puzzle-board.fs
: .n ( n -- ) s>d tuck dabs <# #s rot sign #> type ;
: .b ( f -- ) if ." true" else ." false" then ;
create brd new-puzzle
3 1 0 get-move constant m1
5 4 3 get-move constant m2
0 2 5 get-move constant m3
variable v1  variable v2  variable v3
variable p3  variable pu
: main
  brd m1 valid-move v1 !
  brd m1 make-move
  brd m2 valid-move v2 !
  brd m2 make-move
  brd m3 valid-move v3 !
  brd m3 make-move
  brd count-pegs p3 !
  brd m3 rev-move
  brd count-pegs pu !
  .\" {\"move_ids\":[" m1 .n ." ," m2 .n ." ," m3 .n
  .\" ],\"valid_flags\":[" v1 @ .b ." ," v2 @ .b ." ," v3 @ .b
  .\" ],\"pegs_after_3\":" p3 @ .n
  .\" ,\"pegs_after_undo\":" pu @ .n
  .\" ,\"peg0_final\":" brd 0 check-peg .b
  .\" ,\"peg5_final\":" brd 5 check-peg .b
  ." }" cr ;
main
0 (bye)
""",
        schema_description=(
            'JSON object with 3-element integer list `"move_ids"` (`get-move` for `(3,1,0)`, `(5,4,3)`, `(0,2,5)`), '
            '3-element boolean list `"valid_flags"`, integers `"pegs_after_3"` and `"pegs_after_undo"`, '
            'and booleans `"peg0_final"` and `"peg5_final"` after undoing `m3`.'
        ),
    )

    _add_exec(
        train_rows,
        errors,
        task_id="w38_forth_train_pegboard_file_replay_exec",
        split="train",
        oss_repo="eblen/Learning-Forth",
        repo_files=[("lo-puzzle-board.fs", "lo-puzzle-board.fs")],
        subtopic="file_io_puzzle_replay",
        extra_input_files={
            "moves.txt": "6\n13\n1\n20\n31\n23\n",
        },
        watch_files=["board_out.txt"],
        driver_code=r"""
include lo-puzzle-board.fs
: .n ( n -- ) s>d tuck dabs <# #s rot sign #> type ;
: .b ( f -- ) if ." true" else ." false" then ;
create brd new-puzzle
create lbuf 32 allot
variable f-in  variable f-out  variable applied
: replay ( -- )
  begin
    lbuf 32 f-in @ read-line throw
  while
    lbuf swap s>number? drop d>s
    dup brd swap valid-move if
      brd swap make-move
      1 applied +!
    else
      drop
    then
  repeat drop ;
: write-board ( -- )
  puzzle-size 0 do
    brd i check-peg if s" 1" else s" 0" then
    f-out @ write-file throw
  loop
  s" " f-out @ write-line throw ;
: main
  0 applied !
  s" moves.txt" r/o open-file throw f-in !
  replay
  f-in @ close-file throw
  s" board_out.txt" w/o create-file throw f-out !
  write-board
  f-out @ close-file throw
  .\" {\"applied\":" applied @ .n
  .\" ,\"pegs_left\":" brd count-pegs .n
  .\" ,\"won\":" brd win .b
  ." }" cr ;
main
0 (bye)
""",
        schema_description=(
            'JSON object with integers `"applied"` (valid moves executed from `moves.txt`) and '
            '`"pegs_left"`, boolean `"won"`, plus `"final_files"` containing `"board_out.txt"` '
            '(15-character bitstring of peg occupancy).'
        ),
    )

    _add_bugfix(
        train_rows,
        errors,
        task_id="w38_forth_train_pegboard_valid_bugfix",
        split="train",
        oss_repo="eblen/Learning-Forth",
        repo_files=[("lo-puzzle-board.fs", "lo-puzzle-board.fs")],
        bug_file="lo-puzzle-board.fs",
        bug_old="            get-move-end   check-peg 0= and ;",
        bug_new="            get-move-end   check-peg and ;",
        subtopic="peg_move_validation_logic",
        test_driver=r"""
include lo-puzzle-board.fs
create brd new-puzzle
: check ( got exp id -- )
  >r 2dup <> if
    ." FAIL case " r> . ." got=" swap . ." expected=" . cr
    1 (bye)
  then
  2drop r> drop ;
: main
  brd 3 1 0 get-move valid-move 0<> -1 1 check
  brd 5 2 0 get-move valid-move 0<> -1 2 check
  brd 0 1 3 get-move valid-move 0= -1 3 check
  brd 6 7 8 get-move valid-move 0= -1 4 check
  brd 3 1 0 get-move make-move
  brd count-pegs 13 5 check
  ." WAVE38_PASS" cr ;
main
0 (bye)
""",
    )

    _add_bugfix(
        train_rows,
        errors,
        task_id="w38_forth_train_pegboard_rev_bugfix",
        split="train",
        oss_repo="eblen/Learning-Forth",
        repo_files=[("lo-puzzle-board.fs", "lo-puzzle-board.fs")],
        bug_file="lo-puzzle-board.fs",
        bug_old="              get-move-end   remove-peg ;",
        bug_new="              get-move-end   place-peg ;",
        subtopic="peg_move_undo_mutation",
        test_driver=r"""
include lo-puzzle-board.fs
create brd new-puzzle
: check ( got exp id -- )
  >r 2dup <> if
    ." FAIL case " r> . ." got=" swap . ." expected=" . cr
    1 (bye)
  then
  2drop r> drop ;
3 1 0 get-move constant m1
: main
  brd m1 make-move
  brd count-pegs 13 1 check
  brd 0 check-peg 0<> -1 2 check
  brd m1 rev-move
  brd count-pegs 14 3 check
  brd 0 check-peg 0= -1 4 check
  brd 1 check-peg 0<> -1 5 check
  brd 3 check-peg 0<> -1 6 check
  ." WAVE38_PASS" cr ;
main
0 (bye)
""",
    )

    # =========================================================================
    # TRAIN REPO 7: amckewan/advent (MIT)
    # =========================================================================
    _add_exec(
        train_rows,
        errors,
        task_id="w38_forth_train_amckewan_safe_dial_exec",
        split="train",
        oss_repo="amckewan/advent",
        repo_files=[
            ("1/day1.fs", "day1.fs"),
            ("1/example.fs", "data.fs"),
        ],
        subtopic="marker_redefinition_and_modular_dial",
        driver_code=r"""
include day1.fs
: .n ( n -- ) s>d tuck dabs <# #s rot sign #> type ;
ZEROS @ constant part2_zeros
DIAL @ constant final_dial
: main
  START R 50 L 100 R 50 TURN
  .\" {\"example_part2_zeros\":" part2_zeros .n
  .\" ,\"example_final_dial\":" final_dial .n
  .\" ,\"custom_zeros\":" ZEROS @ .n
  .\" ,\"custom_dial\":" DIAL @ .n
  ." }" cr ;
main
0 (bye)
""",
        schema_description=(
            'JSON object with integer keys `"example_part2_zeros"` and `"example_final_dial"` after '
            'running `day1.fs` on `data.fs`, plus `"custom_zeros"` and `"custom_dial"` after running '
            '`START R 50 L 100 R 50 TURN`.'
        ),
    )

    _add_exec(
        train_rows,
        errors,
        task_id="w38_forth_train_amckewan_day2_patterns_exec",
        split="train",
        oss_repo="amckewan/advent",
        repo_files=[
            ("ttester.fs", "ttester.fs"),
            ("2/input.fs", "sub/input.fs"),
            ("2/day2.fs", "sub/day2.fs"),
        ],
        subtopic="pattern_table_and_range_parsing",
        watch_files=["ranges_out.txt"],
        extra_input_files={
            "ranges.txt": "11-33,95-125,998-1015\n",
        },
        driver_code=r"""
include sub/day2.fs
: .n ( n -- ) s>d tuck dabs <# #s rot sign #> type ;
: n>str ( n -- c-addr u ) s>d tuck dabs <# #s rot sign #> ;
create rbuf 128 allot
variable f-in  variable f-out  variable rlen
variable sum1  variable sum2
: main
  s" ranges.txt" r/o open-file throw f-in !
  rbuf 128 f-in @ read-line throw drop rlen !
  f-in @ close-file throw
  PATTERNS1 PATTERNS !
  rbuf rlen @ CHECK  INVALID @ sum1 !
  PATTERNS2 PATTERNS !
  rbuf rlen @ CHECK  INVALID @ sum2 !
  s" ranges_out.txt" w/o create-file throw f-out !
  sum1 @ n>str f-out @ write-line throw
  sum2 @ n>str f-out @ write-line throw
  f-out @ close-file throw
  cr
  .\" {\"p1_sum\":" sum1 @ .n
  .\" ,\"p2_sum\":" sum2 @ .n
  .\" ,\"inv_1212\":" PATTERNS1 PATTERNS ! 1212 INVALID? if ." true" else ." false" then
  .\" ,\"inv_111\":" PATTERNS2 PATTERNS ! 111 INVALID? if ." true" else ." false" then
  ." }" cr ;
main
0 (bye)
""",
        schema_description=(
            'JSON object with integers `"p1_sum"` and `"p2_sum"` (invalid ID sums under `PATTERNS1` '
            'and `PATTERNS2` for `ranges.txt`), booleans `"inv_1212"` and `"inv_111"`, and '
            '`"final_files"` containing `"ranges_out.txt"`.'
        ),
    )

    _add_bugfix(
        train_rows,
        errors,
        task_id="w38_forth_train_amckewan_day1_bugfix",
        split="train",
        oss_repo="amckewan/advent",
        repo_files=[
            ("1/day1.fs", "day1.fs"),
            ("1/example.fs", "data.fs"),
        ],
        bug_file="day1.fs",
        bug_old=": ?ZERO ( n -- )  0= NEGATE ZEROS +! ;",
        bug_new=": ?ZERO ( n -- )  0<> NEGATE ZEROS +! ;",
        subtopic="boolean_flag_counter",
        test_driver=r"""
include day1.fs
: check ( got exp id -- )
  >r 2dup <> if
    ." FAIL case " r> . ." got=" swap . ." expected=" . cr
    1 (bye)
  then
  2drop r> drop ;
: main
  ZEROS @ 6 1 check
  DIAL @ 32 2 check
  START R 50 L 100 TURN
  ZEROS @ 2 3 check
  DIAL @ 0 4 check
  ." WAVE38_PASS" cr ;
main
0 (bye)
""",
    )

    _add_bugfix(
        train_rows,
        errors,
        task_id="w38_forth_train_amckewan_day2_bugfix",
        split="train",
        oss_repo="amckewan/advent",
        repo_files=[
            ("ttester.fs", "ttester.fs"),
            ("2/input.fs", "sub/input.fs"),
            ("2/day2.fs", "sub/day2.fs"),
        ],
        bug_file="sub/day2.fs",
        bug_old="    1+ SWAP DO  I INVALID? IF  I INVALID +!  THEN  LOOP ;",
        bug_new="    SWAP DO  I INVALID? IF  I INVALID +!  THEN  LOOP ;",
        subtopic="do_loop_inclusive_bounds",
        test_driver=r"""
include sub/day2.fs
: assert-eq ( got exp id -- )
  >r 2dup <> if
    ." FAIL case " r> . ." got=" swap . ." expected=" . cr
    1 (bye)
  then
  2drop r> drop ;
: main
  PATTERNS1 PATTERNS !
  S" 11-22" CHECK INVALID @ 33 1 assert-eq
  EXAMPLE CHECK INVALID @ 1227775554 2 assert-eq
  PATTERNS2 PATTERNS !
  S" 11-22,95-115" CHECK INVALID @ 243 3 assert-eq
  EXAMPLE CHECK INVALID @ 4174379265 4 assert-eq
  ." WAVE38_PASS" cr ;
main
0 (bye)
""",
    )

    # =========================================================================
    # EVAL REPO 1: appblue/forth-banner (MIT) — json_patch (main.fs = 7096 B)
    # =========================================================================
    _add_exec(
        eval_rows,
        errors,
        task_id="w38_forth_eval_banner_c64_exec",
        split="eval",
        oss_repo="appblue/forth-banner",
        repo_files=[("main.fs", "main.fs")],
        subtopic="bitmap_font_and_buffer_scroll_io",
        watch_files=["banner.txt"],
        driver_code=r"""
: empty ;
: ESC[ ;
: ms drop ;
: key? true ;
: key 0 ;
include main.fs
variable f-out
: write-rows ( -- )
  #lines 0 do
    i lineaddr 16 f-out @ write-line throw
  loop ;
: row-hashes ( row -- n )
  lineaddr 0 swap 16 0 do dup i + c@ [char] # = if swap 1+ swap then loop drop ;
: .n ( n -- ) s>d tuck dabs <# #s rot sign #> type ;
: main
  initbuf
  s" A1" banbuf #10 8 * 0 do scrollbuf i 8 mod to #bit dup i 8 / + c@ updbuf loop drop
  s" banner.txt" w/o create-file throw f-out !
  write-rows
  f-out @ close-file throw
  cr
  .\" {\"pet_A\":" [char] A ascii2pet .n
  .\" ,\"pet_Z\":" [char] Z ascii2pet .n
  .\" ,\"pet_0\":" [char] 0 ascii2pet .n
  .\" ,\"row_hashes\":["
  0 row-hashes .n ." ,"
  1 row-hashes .n ." ,"
  2 row-hashes .n ." ,"
  3 row-hashes .n ." ,"
  4 row-hashes .n ." ,"
  5 row-hashes .n ." ,"
  6 row-hashes .n ." ,"
  7 row-hashes .n
  ." ]}" cr ;
main
0 (bye)
""",
        schema_description=(
            'JSON object with integers `"pet_A"`, `"pet_Z"`, `"pet_0"` (C64 PETSCII indices from `ascii2pet`), '
            '8-element integer list `"row_hashes"` (number of `#` pixels in columns 0..15 of each row for `"A1"`), '
            'and `"final_files"` containing `"banner.txt"` (the 8x16 rendered bitmap).'
        ),
    )

    _add_bugfix(
        eval_rows,
        errors,
        task_id="w38_forth_eval_banner_c64_bugfix",
        split="eval",
        oss_repo="appblue/forth-banner",
        repo_files=[("main.fs", "main.fs")],
        bug_file="main.fs",
        bug_old=": ascii2pet  dup #65 >= over #90 <= and if #64 - exit then  ",
        bug_new=": ascii2pet  dup #65 >= over #90 <= and if #65 - exit then  ",
        subtopic="character_rom_indexing",
        repair_mode="json_patch",
        test_driver=r"""
: empty ;
: ESC[ ;
: ms drop ;
: key? true ;
: key 0 ;
include main.fs
: check ( got exp id -- )
  >r 2dup <> if
    ." FAIL case " r> . ." got=" swap . ." expected=" . cr
    1 (bye)
  then
  2drop r> drop ;
: main
  cr
  [char] A ascii2pet 1 1 check
  [char] B ascii2pet 2 2 check
  [char] Z ascii2pet 26 3 check
  [char] 0 ascii2pet 48 4 check
  [char] a ascii2pet 32 5 check
  [char] A ascii2addr c@ $18 6 check
  [char] B ascii2addr c@ $7C 7 check
  ." WAVE38_PASS" cr ;
main
0 (bye)
""",
    )

    # =========================================================================
    # EVAL REPO 2: fstamour/temper (MIT) — full_file (instructions.fs = 1977 B)
    # =========================================================================
    _add_exec(
        eval_rows,
        errors,
        task_id="w38_forth_eval_temper_avr_asm_exec",
        split="eval",
        oss_repo="fstamour/temper",
        repo_files=[
            ("utils.fs", "utils.fs"),
            ("output.fs", "output.fs"),
            ("instructions.fs", "instructions.fs"),
            ("avr.fs", "avr.fs"),
            ("attiny13.fs", "attiny13.fs"),
        ],
        subtopic="avr_assembler_bitpacking_and_file_io",
        watch_files=["firmware.hex"],
        driver_code=r"""
include avr.fs
include attiny13.fs
create bbuf 64 allot
variable f-bin  variable f-hex  variable nbytes
: .hex2 ( u -- )
  base @ >r hex
  0 <# # # #> f-hex @ write-file throw
  r> base ! ;
: write-hex ( -- )
  nbytes @ 0 do
    bbuf i + c@ .hex2
    i 1 and if s" " f-hex @ write-line throw then
  loop ;
: .n ( n -- ) s>d tuck dabs <# #s rot sign #> type ;
: main
  r16 $2A ldi,
  r17 $05 ldi,
  r16 r17 cpc,
  PORTB r16 out,
  sei,
  sleep,
  ret,
  s" prog.bin" write-assembly
  s" prog.bin" r/o bin open-file throw f-bin !
  bbuf 64 f-bin @ read-file throw nbytes !
  f-bin @ close-file throw
  s" firmware.hex" w/o create-file throw f-hex !
  write-hex
  f-hex @ close-file throw
  .\" {\"word_count\":" #assembly @ .n
  .\" ,\"byte_count\":" nbytes @ .n
  .\" ,\"words\":["
  #assembly @ 0 do
    i 0> if ." ," then
    i assembly@ .n
  loop
  ." ]}" cr ;
main
0 (bye)
""",
        schema_description=(
            'JSON object with integers `"word_count"` and `"byte_count"`, integer list `"words"` '
            '(16-bit assembled AVR opcodes for `r16 $2A ldi,`, `r17 $05 ldi,`, `r16 r17 cpc,`, '
            '`PORTB r16 out,`, `sei,`, `sleep,`, `ret,`), and `"final_files"` containing `"firmware.hex"` '
            '(hex bytes read back from `write-assembly`).'
        ),
    )

    _add_bugfix(
        eval_rows,
        errors,
        task_id="w38_forth_eval_temper_avr_bugfix",
        split="eval",
        oss_repo="fstamour/temper",
        repo_files=[
            ("utils.fs", "utils.fs"),
            ("output.fs", "output.fs"),
            ("instructions.fs", "instructions.fs"),
            ("avr.fs", "avr.fs"),
            ("attiny13.fs", "attiny13.fs"),
        ],
        bug_file="instructions.fs",
        bug_old="  $f0 and 4 lshift or \\ high kkkk",
        bug_new="  $f0 and 3 lshift or \\ high kkkk",
        subtopic="avr_opcode_bitpacking",
        repair_mode="full_file",
        test_driver=r"""
include avr.fs
include attiny13.fs
: check ( got exp id -- )
  >r 2dup <> if
    ." FAIL case " r> . ." got=" swap . ." expected=" . cr
    1 (bye)
  then
  2drop r> drop ;
: main
  r16 $2A ldi,
  r20 $FF ldi,
  r31 $A5 ldi,
  PORTB r16 out,
  0 assembly@ $E20A 1 check
  1 assembly@ $EF4F 2 check
  2 assembly@ $EAF5 3 check
  3 assembly@ $BB08 4 check
  ." WAVE38_PASS" cr ;
main
0 (bye)
""",
    )

    # =========================================================================
    # EVAL REPO 3: jamesbowman/swapforth (BSD-3-Clause) — full_file (double.fs = 1463 B)
    # =========================================================================
    _add_exec(
        eval_rows,
        errors,
        task_id="w38_forth_eval_swapforth_double_struct_exec",
        split="eval",
        oss_repo="jamesbowman/swapforth",
        repo_files=[
            ("common/double.fs", "double.fs"),
            ("common/structures.fs", "structures.fs"),
            ("common/comus.fs", "comus.fs"),
        ],
        subtopic="create_does_structures_fixed_point_mstar_slash",
        driver_code=r"""
include double.fs
include structures.fs
include comus.fs

: .n ( n -- ) s>d tuck dabs <# #s rot sign #> type ;
: .b ( f -- ) if ." true" else ." false" then ;
: .fixed2 ( d -- )
  tuck dabs <# # # [char] . hold #s rot sign #> type ;

begin-structure vec2
  field: v.x
  field: v.y
end-structure

create pt vec2 allot
100000. 2constant scale-base
variable r1  variable r2

: main
  125 pt v.x !
  -40 pt v.y !
  12345 setseed
  random r1 !
  random r2 !
  .\" {\"scaled_pos\":\"" scale-base 355 113 m*/ .fixed2
  .\" \",\"scaled_neg\":\"" -250000. 7 8 m*/ .fixed2
  .\" \",\"dmax_hi\":" 10. 25. dmax d>s .n
  .\" ,\"dmin_lo\":" -15. 9. dmin d>s .n
  .\" ,\"vec2_size\":" vec2 .n
  .\" ,\"vec2_sum\":" pt v.x @ pt v.y @ + .n
  .\" ,\"rng_xor_nonzero\":" r1 @ r2 @ xor 0<> .b
  ." }" cr ;
main
0 (bye)
""",
        schema_description=(
            'JSON object with fixed-point formatted strings `"scaled_pos"` (`100000. * 355 / 113` with 2 '
            'decimals) and `"scaled_neg"` (`-250000. * 7 / 8` with 2 decimals), integers `"dmax_hi"`, '
            '`"dmin_lo"`, `"vec2_size"` (byte size of 2-cell structure), `"vec2_sum"`, and boolean '
            '`"rng_xor_nonzero"`.'
        ),
    )

    _add_bugfix(
        eval_rows,
        errors,
        task_id="w38_forth_eval_swapforth_double_bugfix",
        split="eval",
        oss_repo="jamesbowman/swapforth",
        repo_files=[("common/double.fs", "double.fs")],
        bug_file="double.fs",
        bug_old="    r> 0< if tnegate then ;",
        bug_new="    r> 0> if tnegate then ;",
        subtopic="triple_precision_signed_scaling",
        repair_mode="full_file",
        test_driver=r"""
include double.fs
: check-d ( d_got d_exp id -- )
  >r d<> if
    ." FAIL case " r> . cr
    1 (bye)
  then
  r> drop ;
: main
  100000. 3 4 m*/ 75000. 1 check-d
  -100000. 3 4 m*/ -75000. 2 check-d
  100000. -3 4 m*/ -75000. 3 check-d
  -100000. -3 4 m*/ 75000. 4 check-d
  123456. 10 3 m*/ 411520. 5 check-d
  ." WAVE38_PASS" cr ;
main
0 (bye)
""",
    )

    return train_rows, eval_rows, errors


if __name__ == "__main__":
    tr, ev, errs = build_forth_rows()
    print(f"Forth: train={len(tr)} eval={len(ev)} errors={len(errs)}")
    for e in errs:
        print("  ERROR:", e)
