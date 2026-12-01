#!/usr/bin/env python3
"""Wave 31 SWI-Prolog real-OSS task specifications (~54 train + 10 eval).

Covers unification, backtracking, DCG parsers, graph search (`ugraphs`),
priority heaps (`heaps`), CLP(FD) (`library(clpfd)`), dict sorting, lazy
streams, aggregation, and real file I/O (`open/3`, `read_line_to_string/2`,
`write/2`) across 11 strictly permissive OSS repos (8 train, 3 disjoint eval).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from wave31_prolog_forth_ocaml_erlang import (
    build_track_a_row,
    build_track_b_row,
    read_repo_file,
    strict_json_loads,
)


def _pl_json_extractor(watch_files: list[str] | None = None):
    def _extract(res: dict[str, Any]) -> dict[str, Any]:
        if res["returncode"] != 0:
            raise RuntimeError(
                f"Prolog exited {res['returncode']}: stdout={res['stdout'][:250]} stderr={res['stderr'][:250]}"
            )
        lines = [ln.strip() for ln in res["stdout"].splitlines() if ln.strip()]
        if not lines:
            raise RuntimeError("Empty Prolog stdout")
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


def _pl_stdout_extractor(watch_files: list[str] | None = None):
    def _extract(res: dict[str, Any]) -> dict[str, Any]:
        if res["returncode"] != 0:
            raise RuntimeError(
                f"Prolog exited {res['returncode']}: stdout={res['stdout'][:250]} stderr={res['stderr'][:250]}"
            )
        out: dict[str, Any] = {
            "exit_code": int(res["returncode"]),
            "stdout_lines": [ln for ln in res["stdout"].splitlines()],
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
    stdout_mode: bool = False,
) -> None:
    try:
        ws: dict[str, str] = {}
        oss_list: list[str] = []
        for repo_rel, ws_name in repo_files:
            ws[ws_name] = read_repo_file("prolog", oss_repo, repo_rel)
            oss_list.append(repo_rel)
        ws["driver.pl"] = driver_code.lstrip("\n")
        init_names: list[str] = []
        if extra_input_files:
            for k, v in extra_input_files.items():
                ws[k] = v
                init_names.append(k)
        run_cfg: dict[str, Any] = {
            "entry": "driver.pl",
            "goal": "main",
            "watch_files": list(watch_files or []),
            "timeout_s": 15,
        }
        row = build_track_a_row(
            task_id=task_id,
            split=split,
            language="prolog",
            oss_repo=oss_repo,
            oss_files=oss_list,
            workspace_files=ws,
            run_config=run_cfg,
            schema_description=schema_description,
            output_extractor=(
                _pl_stdout_extractor(watch_files)
                if stdout_mode
                else _pl_json_extractor(watch_files)
            ),
            summary_note=summary_note,
            initial_input_files=init_names,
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
            ws[ws_name] = read_repo_file("prolog", oss_repo, repo_rel)
            oss_list.append(repo_rel)
        ws["test_driver.pl"] = test_driver.lstrip("\n")
        init_names: list[str] = []
        if extra_input_files:
            for k, v in extra_input_files.items():
                ws[k] = v
                init_names.append(k)
        run_cfg: dict[str, Any] = {
            "entry": "test_driver.pl",
            "goal": "main",
            "watch_files": list(watch_files or []),
            "timeout_s": 15,
        }
        row = build_track_b_row(
            task_id=task_id,
            split=split,
            language="prolog",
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


def build_prolog_rows() -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, str]]]:
    train: list[dict[str, Any]] = []
    ev: list[dict[str, Any]] = []
    errs: list[dict[str, str]] = []

    # =========================================================================
    # TRAIN REPO 1: rla/prolog-markdown (MIT) — DCG Markdown parsers + File I/O
    # =========================================================================
    _add_exec(
        train, errs,
        task_id="w31_pl_tr_md_escape_01",
        split="train",
        oss_repo="rla/prolog-markdown",
        repo_files=[("prolog/md/md_escape.pl", "md_escape.pl")],
        driver_code=r"""
:- use_module(md_escape).
:- use_module(library(http/json)).
main :-
    phrase(md_escaped_string(C1), `a\\*b\\_c\\\\d\\#e`),
    string_codes(S1, C1),
    phrase(md_escaped_string(C2), `hello \\x \\+ \\- \\!`),
    string_codes(S2, C2),
    findall(Ch, (md_escaped_code(Code), char_code(Ch, Code)), EscChars),
    length(EscChars, Count),
    json_write_dict(current_output, _{s1: S1, s2: S2, escaped_count: Count}, [width(0)]),
    nl.
""",
        schema_description=(
            'JSON object with keys `"exit_code"` (int) and `"result"` (object with keys '
            '`"s1"` (string), `"s2"` (string), `"escaped_count"` (int)).'
        ),
        summary_note="Executes `md_escape:md_escaped_string//1` on backslash escapes and counts escapable symbols.",
    )

    _add_exec(
        train, errs,
        task_id="w31_pl_tr_md_trim_02",
        split="train",
        oss_repo="rla/prolog-markdown",
        repo_files=[("prolog/md/md_trim.pl", "md_trim.pl")],
        driver_code="""
:- use_module(md_trim).
:- use_module(library(http/json)).
main :-
    trim_left(`   \\talpha  `, L), string_codes(SL, L),
    trim_right(`  beta \\t\\n `, R), string_codes(SR, R),
    trim(` \\t gamma delta \\n `, B), string_codes(SB, B),
    trim(`   \\t  `, E), string_codes(SE, E),
    json_write_dict(current_output, _{left: SL, right: SR, both: SB, empty: SE}, [width(0)]),
    nl.
""",
        schema_description=(
            'JSON object with keys `"exit_code"` (int) and `"result"` (object with keys '
            '`"left"`, `"right"`, `"both"`, `"empty"` — all strings).'
        ),
        summary_note="Traces `md_trim:trim_left/2`, `trim_right/2`, and `trim/2` on whitespace-padded code lists.",
    )

    _add_exec(
        train, errs,
        task_id="w31_pl_tr_md_hr_03",
        split="train",
        oss_repo="rla/prolog-markdown",
        repo_files=[
            ("prolog/md/md_line.pl", "md_line.pl"),
            ("prolog/md/md_hr.pl", "md_hr.pl"),
        ],
        driver_code="""
:- use_module(md_hr).
:- use_module(library(http/json)).
check_hr(Str, Res) :-
    string_codes(Str, Codes),
    ( phrase(md_hr, Codes, Rest) -> string_codes(RS, Rest), Res = _{matched: true, rest: RS}
    ; Res = _{matched: false, rest: ""} ).
main :-
    check_hr("* * *\\nnext", R1),
    check_hr("---\\nbody", R2),
    check_hr("--\\nbody", R3),
    check_hr("****", R4),
    check_hr("* - *", R5),
    json_write_dict(current_output, _{r1: R1, r2: R2, r3: R3, r4: R4, r5: R5}, [width(0)]),
    nl.
""",
        schema_description=(
            'JSON object with keys `"exit_code"` (int) and `"result"` (object with keys '
            '`"r1"`..`"r5"`, each an object with `"matched"` (bool) and `"rest"` (string)).'
        ),
        summary_note="Runs DCG `md_hr//0` against 5 candidate horizontal rule lines.",
    )

    _add_exec(
        train, errs,
        task_id="w31_pl_tr_md_header_io_04",
        split="train",
        oss_repo="rla/prolog-markdown",
        repo_files=[
            ("prolog/md/md_line.pl", "md_line.pl"),
            ("prolog/md/md_trim.pl", "md_trim.pl"),
            ("prolog/md/md_header.pl", "md_header.pl"),
        ],
        extra_input_files={
            "doc.md": "# First Title #\n### Sub \\# Section ###\nBanner Heading\n=====\nSub Banner\n-----\n"
        },
        watch_files=["toc.txt"],
        driver_code="""
:- use_module(md_header).
:- use_module(library(readutil)).
:- use_module(library(http/json)).
parse_all([], []) :- !.
parse_all(Codes, [Tag-Title|Rest]) :-
    phrase(md_header(H), Codes, More), !,
    H =.. [Tag, Title],
    parse_all(More, Rest).
parse_all([_|T], Rest) :- parse_all(T, Rest).
main :-
    read_file_to_codes('doc.md', Codes, []),
    parse_all(Codes, Headers),
    open('toc.txt', write, Out),
    forall(member(Tag-Title, Headers), format(Out, '~w: ~s~n', [Tag, Title])),
    close(Out),
    maplist([T-S, _{tag: T, title: S}]>>true, Headers, JsonList),
    json_write_dict(current_output, _{count: 4, headers: JsonList}, [width(0)]),
    nl.
""",
        schema_description=(
            'JSON object with keys `"exit_code"` (int), `"result"` (object with `"count"` (int) '
            'and `"headers"` (list of objects with `"tag"` and `"title"` strings)), and '
            '`"final_files"` (object with key `"toc.txt"` mapping to its exact string content).'
        ),
        summary_note="Reads `doc.md` from disk, parses ATX and Setext headers via `md_header//1`, and writes `toc.txt`.",
    )

    _add_exec(
        train, errs,
        task_id="w31_pl_tr_md_span_05",
        split="train",
        oss_repo="rla/prolog-markdown",
        repo_files=[
            ("prolog/md/md_trim.pl", "md_trim.pl"),
            ("prolog/md/md_span_decorate.pl", "md_span_decorate.pl"),
        ],
        driver_code="""
:- use_module(md_span_decorate).
:- use_module(library(http/json)).
parse_span(Str, Allow, Dict) :-
    string_codes(Str, Codes),
    phrase(md_span_decorate(Term, Allow), Codes, Rest),
    Term =.. [F, Inner],
    string_codes(IS, Inner),
    string_codes(RS, Rest),
    Dict = _{kind: F, inner: IS, rest: RS}.
main :-
    Allow = [strong, em, code, del],
    parse_span("**bold** tail", Allow, D1),
    parse_span("*ital*!", Allow, D2),
    parse_span("`x + 1` ok", Allow, D3),
    parse_span("~~old~~ new", Allow, D4),
    json_write_dict(current_output, _{d1: D1, d2: D2, d3: D3, d4: D4}, [width(0)]),
    nl.
""",
        schema_description=(
            'JSON object with keys `"exit_code"` (int) and `"result"` (object with keys `"d1"`..`"d4"`, '
            'each containing `"kind"` (string), `"inner"` (string), `"rest"` (string)).'
        ),
        summary_note="Traces `md_span_decorate//2` across strong, emphasis, inline code, and strikethrough spans.",
    )

    _add_exec(
        train, errs,
        task_id="w31_pl_tr_md_line_06",
        split="train",
        oss_repo="rla/prolog-markdown",
        repo_files=[("prolog/md/md_line.pl", "md_line.pl")],
        driver_code="""
:- use_module(md_line).
:- use_module(library(http/json)).
main :-
    merge_lines([`one`, `two`, `three`], Merged),
    string_codes(MS, Merged),
    phrase(non_empty_line(L1), `alpha\\nbeta`, R1),
    string_codes(SL1, L1), string_codes(SR1, R1),
    phrase(string_limit(Lim, 4), `abcdef`, R2),
    string_codes(SLim, Lim), string_codes(SR2, R2),
    json_write_dict(current_output, _{merged: MS, line1: SL1, rest1: SR1, lim: SLim, rest2: SR2}, [width(0)]),
    nl.
""",
        schema_description=(
            'JSON object with keys `"exit_code"` (int) and `"result"` (object with keys '
            '`"merged"`, `"line1"`, `"rest1"`, `"lim"`, `"rest2"` — all strings).'
        ),
        summary_note="Traces `md_line:merge_lines/2`, `non_empty_line//1`, and `string_limit//2`.",
    )

    # Track B bugfixes on rla/prolog-markdown
    _add_bugfix(
        train, errs,
        task_id="w31_pl_tr_bug_md_escape_01",
        split="train",
        oss_repo="rla/prolog-markdown",
        repo_files=[("prolog/md/md_escape.pl", "md_escape.pl")],
        bug_file="md_escape.pl",
        bug_old='md_escaped_string([Code|Codes]) -->\n    "\\\\", md_escaped_code(Code), !,\n    md_escaped_string(Codes).',
        bug_new='md_escaped_string([0\'\\\\,Code|Codes]) -->\n    "\\\\", md_escaped_code(Code), !,\n    md_escaped_string(Codes).',
        bug_description="md_escaped_string//1 keeps the literal backslash prefix instead of stripping it when unescaping",
        test_driver=r"""
:- use_module(md_escape).
main :-
    phrase(md_escaped_string(C1), `a\\*b\\_c`),
    string_codes(S1, C1),
    ( S1 == "a*b_c" -> true ; format('FAIL s1=~q~n', [S1]), halt(1) ),
    phrase(md_escaped_string(C2), `\\#title\\\\end`),
    string_codes(S2, C2),
    ( S2 == "#title\\end" -> true ; format('FAIL s2=~q~n', [S2]), halt(1) ),
    writeln('WAVE31_PASS').
""",
    )

    _add_bugfix(
        train, errs,
        task_id="w31_pl_tr_bug_md_trim_02",
        split="train",
        oss_repo="rla/prolog-markdown",
        repo_files=[("prolog/md/md_trim.pl", "md_trim.pl")],
        bug_file="md_trim.pl",
        bug_old="trim_right(Codes, Result):-\n    reverse(Codes, CodesR),\n    trim_left(CodesR, ResultR),\n    reverse(ResultR, Result).",
        bug_new="trim_right(Codes, Result):-\n    reverse(Codes, CodesR),\n    trim_left(CodesR, Result).",
        bug_description="trim_right/2 forgets the final reverse/2 call, leaving the trimmed string backwards",
        test_driver="""
:- use_module(md_trim).
main :-
    trim_right(`  hello   `, R1),
    string_codes(S1, R1),
    ( S1 == "  hello" -> true ; format('FAIL r1=~q~n', [S1]), halt(1) ),
    trim(`  abc  `, R2),
    string_codes(S2, R2),
    ( S2 == "abc" -> true ; format('FAIL r2=~q~n', [S2]), halt(1) ),
    writeln('WAVE31_PASS').
""",
    )

    _add_bugfix(
        train, errs,
        task_id="w31_pl_tr_bug_md_hr_03",
        split="train",
        oss_repo="rla/prolog-markdown",
        repo_files=[
            ("prolog/md/md_line.pl", "md_line.pl"),
            ("prolog/md/md_hr.pl", "md_hr.pl"),
        ],
        bug_file="md_hr.pl",
        bug_old="md_hr -->\n    code_hr(0'*, 3, _), !.\n\nmd_hr -->\n    code_hr(0'-, 3, _).",
        bug_new="md_hr -->\n    code_hr(0'*, 4, _), !.\n\nmd_hr -->\n    code_hr(0'-, 4, _).",
        bug_description="md_hr//0 requires 4 markers instead of the Markdown minimum of 3",
        test_driver="""
:- use_module(md_hr).
main :-
    ( phrase(md_hr, `***`) -> true ; writeln('FAIL ***'), halt(1) ),
    ( phrase(md_hr, `- - -`) -> true ; writeln('FAIL - - -'), halt(1) ),
    ( \\+ phrase(md_hr, `--`) -> true ; writeln('FAIL -- matched'), halt(1) ),
    writeln('WAVE31_PASS').
""",
    )

    _add_bugfix(
        train, errs,
        task_id="w31_pl_tr_bug_md_header_04",
        split="train",
        oss_repo="rla/prolog-markdown",
        repo_files=[
            ("prolog/md/md_line.pl", "md_line.pl"),
            ("prolog/md/md_trim.pl", "md_trim.pl"),
            ("prolog/md/md_header.pl", "md_header.pl"),
        ],
        bug_file="md_header.pl",
        bug_old="    (   equals_line,\n        { Name = h1 }\n    ;   dashes_line,\n        { Name = h2 }),",
        bug_new="    (   equals_line,\n        { Name = h2 }\n    ;   dashes_line,\n        { Name = h1 }),",
        bug_description="setext_header//1 swaps h1 and h2 tags for equals_line versus dashes_line",
        test_driver="""
:- use_module(md_header).
main :-
    phrase(md_header(H1), `Main\\n====\\n`),
    ( H1 == h1("Main") -> true ; format('FAIL H1=~q~n', [H1]), halt(1) ),
    phrase(md_header(H2), `Sub\\n----\\n`),
    ( H2 == h2("Sub") -> true ; format('FAIL H2=~q~n', [H2]), halt(1) ),
    phrase(md_header(H3), `### Three`),
    ( H3 == h3("Three") -> true ; format('FAIL H3=~q~n', [H3]), halt(1) ),
    writeln('WAVE31_PASS').
""",
    )

    _add_bugfix(
        train, errs,
        task_id="w31_pl_tr_bug_md_line_05",
        split="train",
        oss_repo="rla/prolog-markdown",
        repo_files=[("prolog/md/md_line.pl", "md_line.pl")],
        bug_file="md_line.pl",
        bug_old="merge_lines([Line|Lines], Codes):-\n    merge_lines(Lines, Merged),\n    append(Line, [0'\\n|Merged], Codes).",
        bug_new="merge_lines([Line|Lines], Codes):-\n    merge_lines(Lines, Merged),\n    append(Merged, [0'\\n|Line], Codes).",
        bug_description="merge_lines/2 reverses line order by appending Merged before Line",
        test_driver="""
:- use_module(md_line).
main :-
    merge_lines([`first`, `second`, `third`], C),
    string_codes(S, C),
    ( S == "first\\nsecond\\nthird" -> true ; format('FAIL merged=~q~n', [S]), halt(1) ),
    writeln('WAVE31_PASS').
""",
    )

    _add_bugfix(
        train, errs,
        task_id="w31_pl_tr_bug_md_span_06",
        split="train",
        oss_repo="rla/prolog-markdown",
        repo_files=[
            ("prolog/md/md_trim.pl", "md_trim.pl"),
            ("prolog/md/md_span_decorate.pl", "md_span_decorate.pl"),
        ],
        bug_file="md_span_decorate.pl",
        bug_old='strikethrough(del(Codes)) -->\n    "~~", string(Codes), "~~".',
        bug_new='strikethrough(em(Codes)) -->\n    "~~", string(Codes), "~~".',
        bug_description="strikethrough//1 wraps matched codes in em/1 instead of del/1",
        test_driver="""
:- use_module(md_span_decorate).
main :-
    phrase(md_span_decorate(S1, [del, em]), `~~gone~~`),
    ( S1 == del(`gone`) -> true ; format('FAIL S1=~q~n', [S1]), halt(1) ),
    phrase(md_span_decorate(S2, [strong, em]), `**ok**`),
    ( S2 == strong(`ok`) -> true ; format('FAIL S2=~q~n', [S2]), halt(1) ),
    writeln('WAVE31_PASS').
""",
    )

    # =========================================================================
    # TRAIN REPO 2: SWI-Prolog/swipl-devel (BSD-2-Clause) — Graphs, Heaps,
    # Ordsets, Pairs, Base32, CLP(FD), DCG high_order, File I/O
    # =========================================================================
    _add_exec(
        train, errs,
        task_id="w31_pl_tr_swipl_ugraphs_01",
        split="train",
        oss_repo="SWI-Prolog/swipl-devel",
        repo_files=[("library/ugraphs.pl", "ugraphs_oss.pl")],
        driver_code="""
:- use_module(ugraphs_oss).
:- use_module(library(http/json)).
main :-
    vertices_edges_to_ugraph([a,b,c,d,e], [a-b, a-c, b-d, c-d, d-e], G),
    top_sort(G, Topo),
    reachable(b, G, ReachB),
    transpose_ugraph(G, GT),
    reachable(d, GT, AncD),
    json_write_dict(current_output, _{topo: Topo, reach_b: ReachB, ancestors_d: AncD}, [width(0)]),
    nl.
""",
        schema_description=(
            'JSON object with keys `"exit_code"` (int) and `"result"` (object with keys '
            '`"topo"` (list of strings), `"reach_b"` (list of strings), `"ancestors_d"` (list of strings)).'
        ),
        summary_note="Computes topological sort, forward reachability, and transposed ancestor reachability via SWI-Prolog `ugraphs`.",
    )

    _add_exec(
        train, errs,
        task_id="w31_pl_tr_swipl_ugraphs_clpfd_02",
        split="train",
        oss_repo="SWI-Prolog/swipl-devel",
        repo_files=[("library/ugraphs.pl", "ugraphs_oss.pl")],
        driver_code="""
:- use_module(ugraphs_oss).
:- use_module(library(clpfd)).
:- use_module(library(http/json)).
main :-
    Edges = [1-2, 1-3, 2-3, 2-4, 3-4, 4-5, 3-5],
    vertices_edges_to_ugraph([1,2,3,4,5], Edges, G),
    Colors = [C1, C2, C3, C4, C5],
    Colors ins 1..3,
    C1 #= 1, C2 #= 2,
    forall(member(U-V, Edges), (nth1(U, Colors, CU), nth1(V, Colors, CV), CU #\\= CV)),
    findall(Colors, label(Colors), Sols),
    length(Sols, NumSols),
    Sols = [First|_],
    reachable(1, G, R1),
    json_write_dict(current_output, _{num_solutions: NumSols, first_coloring: First, reachable_from_1: R1}, [width(0)]),
    nl.
""",
        schema_description=(
            'JSON object with keys `"exit_code"` (int) and `"result"` (object with keys '
            '`"num_solutions"` (int), `"first_coloring"` (list of 5 ints), `"reachable_from_1"` (list of ints)).'
        ),
        summary_note="Combines SWI-Prolog `ugraphs` with `library(clpfd)` to solve 3-coloring with symmetry breaking.",
    )

    _add_exec(
        train, errs,
        task_id="w31_pl_tr_swipl_heaps_03",
        split="train",
        oss_repo="SWI-Prolog/swipl-devel",
        repo_files=[("library/heaps.pl", "heaps_oss.pl")],
        driver_code="""
:- use_module(heaps_oss).
:- use_module(library(http/json)).
pop_all(H, []) :- empty_heap(H), !.
pop_all(H0, [_{k: K, v: V}|Rest]) :-
    get_from_heap(H0, K, V, H1),
    pop_all(H1, Rest).
main :-
    list_to_heap([5-e, 2-b, 9-i, 1-a], H1),
    list_to_heap([4-d, 3-c], H2),
    merge_heaps(H1, H2, HM),
    heap_size(HM, Sz),
    min_of_heap(HM, MinK, MinV),
    pop_all(HM, Sorted),
    json_write_dict(current_output, _{size: Sz, min_k: MinK, min_v: MinV, popped: Sorted}, [width(0)]),
    nl.
""",
        schema_description=(
            'JSON object with keys `"exit_code"` (int) and `"result"` (object with `"size"` (int), '
            '`"min_k"` (int), `"min_v"` (string), and `"popped"` (list of objects with `"k"` (int) and `"v"` (string))).'
        ),
        summary_note="Merges two min-heaps with `heaps` and extracts all elements in priority order.",
    )

    _add_exec(
        train, errs,
        task_id="w31_pl_tr_swipl_ordsets_04",
        split="train",
        oss_repo="SWI-Prolog/swipl-devel",
        repo_files=[("library/ordsets.pl", "ordsets_oss.pl")],
        driver_code="""
:- use_module(ordsets_oss).
:- use_module(library(http/json)).
main :-
    list_to_ord_set([5,1,3,3,9,2], A),
    list_to_ord_set([2,4,5,8,9], B),
    ord_union(A, B, U),
    ord_intersection(A, B, I),
    ord_subtract(A, B, D),
    ord_symdiff(A, B, S),
    json_write_dict(current_output, _{union: U, inter: I, diff: D, symdiff: S}, [width(0)]),
    nl.
""",
        schema_description=(
            'JSON object with keys `"exit_code"` (int) and `"result"` (object with keys '
            '`"union"`, `"inter"`, `"diff"`, `"symdiff"` — each a sorted list of ints).'
        ),
        summary_note="Computes ordered set union, intersection, difference, and symmetric difference.",
    )

    _add_exec(
        train, errs,
        task_id="w31_pl_tr_swipl_base32_05",
        split="train",
        oss_repo="SWI-Prolog/swipl-devel",
        repo_files=[("library/base32.pl", "base32_oss.pl")],
        driver_code="""
:- use_module(base32_oss).
:- use_module(library(http/json)).
main :-
    base32('foobar', Enc1),
    base32('SWI', Enc2),
    base32('prolog', Enc3),
    base32(Dec1, Enc1),
    base32(Dec3, Enc3),
    json_write_dict(current_output, _{enc1: Enc1, enc2: Enc2, dec1: Dec1, dec3: Dec3}, [width(0)]),
    nl.
""",
        schema_description=(
            'JSON object with keys `"exit_code"` (int) and `"result"` (object with keys '
            '`"enc1"`, `"enc2"`, `"dec1"`, `"dec3"` — all strings).'
        ),
        summary_note="Runs RFC 4648 Base32 bidirectional encoding/decoding via SWI-Prolog `base32.pl`.",
    )

    _add_exec(
        train, errs,
        task_id="w31_pl_tr_swipl_pairs_clpfd_06",
        split="train",
        oss_repo="SWI-Prolog/swipl-devel",
        repo_files=[("library/pairs.pl", "pairs_oss.pl")],
        driver_code="""
:- use_module(pairs_oss).
:- use_module(library(clpfd)).
:- use_module(library(http/json)).
main :-
    Vs = [A, B, C, D],
    Vs ins 1..6,
    all_different(Vs),
    A + B #= 7,
    C + D #= 7,
    A #< B, C #< D, A #< C,
    B * C #= 12,
    label(Vs),
    map_list_to_pairs([X, Rem]>>(Rem is X mod 2), Vs, Tagged),
    keysort(Tagged, Sorted),
    group_pairs_by_key(Sorted, [0-Evens, 1-Odds]),
    json_write_dict(current_output, _{solution: Vs, evens: Evens, odds: Odds}, [width(0)]),
    nl.
""",
        schema_description=(
            'JSON object with keys `"exit_code"` (int) and `"result"` (object with keys '
            '`"solution"`, `"evens"`, `"odds"` — lists of ints).'
        ),
        summary_note="Solves a CLP(FD) system and groups solution values by parity using `pairs.pl`.",
    )

    _add_exec(
        train, errs,
        task_id="w31_pl_tr_swipl_dcg_ho_07",
        split="train",
        oss_repo="SWI-Prolog/swipl-devel",
        repo_files=[("library/dcg/high_order.pl", "ho_oss.pl")],
        driver_code="""
:- use_module(ho_oss).
:- use_module(library(dcg/basics)).
:- use_module(library(http/json)).
main :-
    phrase(sequence("[", integer, ",", "]", Nums), `[10,25,7,42,3]`),
    sum_list(Nums, Total),
    phrase(sequence(integer, ";", Semi), `4;8;15;16`),
    json_write_dict(current_output, _{nums: Nums, total: Total, semi: Semi}, [width(0)]),
    nl.
""",
        schema_description=(
            'JSON object with keys `"exit_code"` (int) and `"result"` (object with keys '
            '`"nums"` (list of ints), `"total"` (int), `"semi"` (list of ints)).'
        ),
        summary_note="Parses bracketed and semicolon-delimited integer sequences with `dcg/high_order.pl`.",
    )

    _add_exec(
        train, errs,
        task_id="w31_pl_tr_swipl_file_io_ugraphs_08",
        split="train",
        oss_repo="SWI-Prolog/swipl-devel",
        repo_files=[("library/ugraphs.pl", "ugraphs_oss.pl")],
        extra_input_files={
            "deps.txt": "build core\ntest build\nlint core\npack test\npack lint\n"
        },
        watch_files=["order.txt"],
        driver_code="""
:- use_module(ugraphs_oss).
:- use_module(library(readutil)).
:- use_module(library(http/json)).
read_edges(S, []) :- at_end_of_stream(S), !.
read_edges(S, Edges) :-
    read_line_to_string(S, Line),
    ( Line == end_of_file -> Edges = []
    ; Line == "" -> read_edges(S, Edges)
    ; split_string(Line, " ", "", [ToS, FromS]),
      atom_string(To, ToS), atom_string(From, FromS),
      Edges = [From-To|Rest],
      read_edges(S, Rest)
    ).
main :-
    open('deps.txt', read, In),
    read_edges(In, Edges),
    close(In),
    vertices_edges_to_ugraph([], Edges, G),
    top_sort(G, Order),
    open('order.txt', write, Out),
    forall(member(N, Order), format(Out, '~w~n', [N])),
    close(Out),
    json_write_dict(current_output, _{edge_count: 5, order: Order}, [width(0)]),
    nl.
""",
        schema_description=(
            'JSON object with keys `"exit_code"` (int), `"result"` (object with `"edge_count"` (int) '
            'and `"order"` (list of strings)), and `"final_files"` (object with key `"order.txt"`).'
        ),
        summary_note="Reads dependency edges from `deps.txt` via `open/3`+`read_line_to_string/2`, computes `top_sort/2`, and writes `order.txt`.",
    )

    _add_exec(
        train, errs,
        task_id="w31_pl_tr_swipl_varnumbers_09",
        split="train",
        oss_repo="SWI-Prolog/swipl-devel",
        repo_files=[("library/varnumbers.pl", "varnumbers_oss.pl")],
        driver_code="""
:- use_module(varnumbers_oss).
:- use_module(library(http/json)).
main :-
    T = f(A, B, g(A, C), h(B)),
    numbervars(T, 10, End),
    max_var_number(T, 0, MaxV),
    varnumbers(T, 10, Fresh),
    ( Fresh =@= f(_X, _Y, g(_X, _Z), h(_Y)) -> VariantOk = true ; VariantOk = false ),
    json_write_dict(current_output, _{end_var: End, max_var: MaxV, variant_ok: VariantOk}, [width(0)]),
    nl.
""",
        schema_description=(
            'JSON object with keys `"exit_code"` (int) and `"result"` (object with keys '
            '`"end_var"` (int), `"max_var"` (int), `"variant_ok"` (bool)).'
        ),
        summary_note="Uses SWI-Prolog `varnumbers.pl` to ground, inspect `max_var_number/3`, and refresh numbered variables.",
    )

    _add_exec(
        train, errs,
        task_id="w31_pl_tr_swipl_clpfd_sched_10",
        split="train",
        oss_repo="SWI-Prolog/swipl-devel",
        repo_files=[("library/heaps.pl", "heaps_oss.pl")],
        driver_code="""
:- use_module(heaps_oss).
:- use_module(library(clpfd)).
:- use_module(library(http/json)).
main :-
    Starts = [S1, S2, S3],
    Durs   = [3,  2,  4],
    Starts ins 0..6,
    S2 #>= S1 + 3,
    S3 #>= S1 + 3,
    S3 #>= S2 + 2,
    Makespan #= S3 + 4,
    once(labeling([min(Makespan)], [Makespan|Starts])),
    list_to_heap([S1-t1, S2-t2, S3-t3], H),
    get_from_heap(H, FirstS, FirstT, _),
    json_write_dict(current_output, _{starts: Starts, makespan: Makespan, first_start: FirstS, first_task: FirstT}, [width(0)]),
    nl.
""",
        schema_description=(
            'JSON object with keys `"exit_code"` (int) and `"result"` (object with keys '
            '`"starts"` (list of 3 ints), `"makespan"` (int), `"first_start"` (int), `"first_task"` (string)).'
        ),
        summary_note="Minimizes schedule makespan with `library(clpfd)` and inspects earliest task via `heaps.pl`.",
    )

    _add_bugfix(
        train, errs,
        task_id="w31_pl_tr_bug_swipl_between_01",
        split="train",
        oss_repo="SWI-Prolog/swipl-devel",
        repo_files=[("library/dialect/sicstus4/between.pl", "s4_between.pl")],
        bug_file="s4_between.pl",
        bug_old="gen_nat(N) :- between(0, inf, N).",
        bug_new="gen_nat(N) :- between(1, inf, N).",
        bug_description="gen_nat/1 starts at 1 instead of 0, omitting zero from natural numbers",
        test_driver="""
:- use_module(s4_between).
main :-
    findall(N, (gen_nat(N), (N < 4 -> true ; !, fail)), Ns),
    ( Ns == [0, 1, 2, 3] -> true ; format('FAIL Ns=~q~n', [Ns]), halt(1) ),
    numlist(3, 6, L),
    ( L == [3, 4, 5, 6] -> true ; format('FAIL L=~q~n', [L]), halt(1) ),
    writeln('WAVE31_PASS').
""",
    )

    _add_bugfix(
        train, errs,
        task_id="w31_pl_tr_bug_swipl_clp_events_02",
        split="train",
        oss_repo="SWI-Prolog/swipl-devel",
        repo_files=[("library/clp/clp_events.pl", "clp_events_oss.pl")],
        bug_file="clp_events_oss.pl",
        bug_old="subscribe(V,NMod,SMod,Goal) :-\n\t( get_attr(V,clp_events,List) ->\n\t\tput_attr(V,clp_events,[entry(NMod,SMod,Goal)|List])",
        bug_new="subscribe(V,NMod,SMod,Goal) :-\n\t( get_attr(V,clp_events,_List) ->\n\t\tput_attr(V,clp_events,[entry(NMod,SMod,Goal)])",
        bug_description="subscribe/4 overwrites existing clp_events entries instead of prepending to List",
        test_driver="""
:- use_module(clp_events_oss).
:- dynamic hit/1.
main :-
    retractall(hit(_)),
    subscribe(X, mod_a, sub1, user:assertz(hit(1))),
    subscribe(X, mod_a, sub2, user:assertz(hit(2))),
    notify(X, mod_a),
    findall(H, hit(H), Hs),
    msort(Hs, Sorted),
    ( Sorted == [1, 2] -> true ; format('FAIL Hs=~q~n', [Sorted]), halt(1) ),
    writeln('WAVE31_PASS').
""",
    )

    # =========================================================================
    # TRAIN REPO 3: mndrix/list_util (Unlicense) — Lazy line I/O & list utils
    # =========================================================================
    _add_exec(
        train, errs,
        task_id="w31_pl_tr_listutil_lines_io_01",
        split="train",
        oss_repo="mndrix/list_util",
        repo_files=[
            ("prolog/nblist.pl", "nblist.pl"),
            ("prolog/lines.pl", "lines.pl"),
        ],
        extra_input_files={
            "metrics.txt": "alpha:10\nbeta:25\ngamma:15\ndelta:30\n"
        },
        watch_files=["filtered.txt"],
        driver_code="""
:- consult('nblist.pl').
:- consult('lines.pl').
:- use_module(library(http/json)).
parse_val(Line, K-V) :-
    split_string(Line, ":", "", [KS, VS]),
    number_string(V, VS),
    atom_string(K, KS).
main :-
    lines(file('metrics.txt'), Lines),
    maplist(parse_val, Lines, Pairs),
    include([_-V]>>(V >= 15), Pairs, Kept),
    open('filtered.txt', write, Out),
    forall(member(K-V, Kept), format(Out, '~w=~d~n', [K, V])),
    close(Out),
    findall(V, member(_-V, Kept), Vs),
    sum_list(Vs, Sum),
    length(Lines, TotalLines),
    json_write_dict(current_output, _{total_lines: TotalLines, kept_count: 3, kept_sum: Sum}, [width(0)]),
    nl.
""",
        schema_description=(
            'JSON object with keys `"exit_code"` (int), `"result"` (object with `"total_lines"` (int), '
            '`"kept_count"` (int), `"kept_sum"` (int)), and `"final_files"` (object with `"filtered.txt"`).'
        ),
        summary_note="Streams `metrics.txt` lazily using `mndrix/list_util` `lines/2` + `nblist`, filters values >= 15, and writes `filtered.txt`.",
    )

    _add_exec(
        train, errs,
        task_id="w31_pl_tr_listutil_lazy_findall_02",
        split="train",
        oss_repo="mndrix/list_util",
        repo_files=[("prolog/lazy_findall.pl", "lazy_findall.pl")],
        driver_code="""
:- use_module(lazy_findall).
:- use_module(library(http/json)).
nat_sq(X) :- between(1, 20, N), X is N * N.
take_n(0, _, []) :- !.
take_n(N, [H|T], [H|R]) :- N > 0, N1 is N - 1, take_n(N1, T, R).
main :-
    lazy_findall(X, nat_sq(X), Lazy),
    take_n(6, Lazy, First6),
    sum_list(First6, S),
    json_write_dict(current_output, _{first6: First6, sum: S}, [width(0)]),
    nl.
""",
        schema_description=(
            'JSON object with keys `"exit_code"` (int) and `"result"` (object with '
            '`"first6"` (list of 6 ints) and `"sum"` (int)).'
        ),
        summary_note="Generates squares lazily via `lazy_findall/3` and takes the first 6 elements.",
    )

    _add_exec(
        train, errs,
        task_id="w31_pl_tr_listutil_core_03",
        split="train",
        oss_repo="mndrix/list_util",
        repo_files=[
            ("prolog/nblist.pl", "nblist.pl"),
            ("prolog/lines.pl", "lines.pl"),
            ("prolog/lazy_findall.pl", "lazy_findall.pl"),
            ("prolog/list_util.pl", "list_util.pl"),
        ],
        driver_code="""
:- use_module(list_util).
:- use_module(library(http/json)).
main :-
    take(3, [10,20,30,40,50], Taken),
    drop(2, [10,20,30,40,50], Dropped),
    split_at(2, [a,b,c,d,e], Left, Right),
    replicate(4, x, Reps),
    minimum([7, 2, 9, 4, 2, 6], MinVal),
    maximum([7, 2, 9, 4, 2, 6], MaxVal),
    json_write_dict(current_output, _{taken: Taken, dropped: Dropped, left: Left, right: Right, reps: Reps, min: MinVal, max: MaxVal}, [width(0)]),
    nl.
""",
        schema_description=(
            'JSON object with keys `"exit_code"` (int) and `"result"` (object with keys '
            '`"taken"` (list of ints), `"dropped"` (list of ints), `"left"` (list of strings), '
            '`"right"` (list of strings), `"reps"` (list of strings), `"min"` (int), `"max"` (int)).'
        ),
        summary_note="Exercises `take/3`, `drop/3`, `split_at/4`, `replicate/3`, `minimum/2`, and `maximum/2` from `list_util`.",
    )

    _add_exec(
        train, errs,
        task_id="w31_pl_tr_listutil_group_04",
        split="train",
        oss_repo="mndrix/list_util",
        repo_files=[
            ("prolog/nblist.pl", "nblist.pl"),
            ("prolog/lines.pl", "lines.pl"),
            ("prolog/lazy_findall.pl", "lazy_findall.pl"),
            ("prolog/list_util.pl", "list_util.pl"),
        ],
        driver_code="""
:- use_module(list_util).
:- use_module(library(http/json)).
parity_key(N, P) :- ( 0 is N mod 2 -> P = even ; P = odd ).
main :-
    group_with(parity_key, [2, 4, 1, 3, 5, 6, 7], Groups),
    span([X]>>(X < 5), [1, 3, 4, 7, 2], Pre, Suf),
    split([1, 0, 2, 3, 0, 4], 0, Chunks),
    json_write_dict(current_output, _{groups: Groups, prefix: Pre, suffix: Suf, chunks: Chunks}, [width(0)]),
    nl.
""",
        schema_description=(
            'JSON object with keys `"exit_code"` (int) and `"result"` (object with keys '
            '`"groups"` (list of lists of ints), `"prefix"` (list of ints), `"suffix"` (list of ints), '
            '`"chunks"` (list of lists of ints)).'
        ),
        summary_note="Traces `group_with/3`, `span/4`, and `split/3` from `mndrix/list_util`.",
    )

    _add_bugfix(
        train, errs,
        task_id="w31_pl_tr_bug_listutil_lines_01",
        split="train",
        oss_repo="mndrix/list_util",
        repo_files=[
            ("prolog/nblist.pl", "nblist.pl"),
            ("prolog/lines.pl", "lines.pl"),
        ],
        bug_file="lines.pl",
        bug_old="next(line_flow(Stream),Line) :-\n    read_line_to_string(Stream,Line).",
        bug_new="next(line_flow(Stream),Line) :-\n    read_line_to_codes(Stream,Line).",
        bug_description="next/2 reads lines as code lists instead of strings via read_line_to_codes/2",
        extra_input_files={"sample.txt": "alpha\nbeta\n"},
        test_driver="""
:- consult('nblist.pl').
:- consult('lines.pl').
main :-
    lines(file('sample.txt'), Lines),
    ( Lines = [L1, L2], string(L1), L1 == "alpha", L2 == "beta" -> true ; format('FAIL Lines=~q~n', [Lines]), halt(1) ),
    writeln('WAVE31_PASS').
""",
    )

    _add_bugfix(
        train, errs,
        task_id="w31_pl_tr_bug_listutil_nblist_02",
        split="train",
        oss_repo="mndrix/list_util",
        repo_files=[
            ("prolog/nblist.pl", "nblist.pl"),
            ("prolog/lines.pl", "lines.pl"),
        ],
        bug_file="nblist.pl",
        bug_old="flow_to_llist_([H|T], NbList0) :-\n    nblist_head_tail(NbList0, Head, NbList),\n    H = Head,\n    ( nblist_empty(NbList) -> % terminate list as soon as possible\n        T = []",
        bug_new="flow_to_llist_([H|T], NbList0) :-\n    nblist_head_tail(NbList0, Head, NbList),\n    H = Head,\n    ( \\+ nblist_empty(NbList) -> % terminate list as soon as possible\n        T = []",
        bug_description="flow_to_llist_/2 negates nblist_empty/1, prematurely terminating after the first line",
        extra_input_files={"sample.txt": "one\ntwo\nthree\n"},
        test_driver="""
:- consult('nblist.pl').
:- consult('lines.pl').
main :-
    lines(file('sample.txt'), Lines),
    ( Lines = ["one", "two", "three"] -> true ; format('FAIL Lines=~q~n', [Lines]), halt(1) ),
    writeln('WAVE31_PASS').
""",
    )

    # =========================================================================
    # TRAIN REPO 4: mndrix/delay (Unlicense) — Coroutining & delayed goals
    # =========================================================================
    _add_exec(
        train, errs,
        task_id="w31_pl_tr_delay_01",
        split="train",
        oss_repo="mndrix/delay",
        repo_files=[("prolog/delay.pl", "delay_oss.pl")],
        driver_code="""
:- use_module(delay_oss).
:- use_module(library(http/json)).
main :-
    delay(plus(X, Y, Z)),
    ( var(Z) -> Before = true ; Before = false ),
    X = 14,
    ( var(Z) -> Mid = true ; Mid = false ),
    Y = 28,
    ( nonvar(Z) -> After = true ; After = false ),
    json_write_dict(current_output, _{before: Before, mid: Mid, after: After, z: Z}, [width(0)]),
    nl.
""",
        schema_description=(
            'JSON object with keys `"exit_code"` (int) and `"result"` (object with keys '
            '`"before"` (bool), `"mid"` (bool), `"after"` (bool), `"z"` (int)).'
        ),
        summary_note="Traces `mndrix/delay` coroutining suspension on `delay(plus(X, Y, Z))` until inputs bind.",
    )

    _add_exec(
        train, errs,
        task_id="w31_pl_tr_delay_02",
        split="train",
        oss_repo="mndrix/delay",
        repo_files=[("prolog/delay.pl", "delay_oss.pl")],
        driver_code="""
:- use_module(delay_oss).
:- use_module(library(http/json)).
main :-
    delay(lists:reverse(Xs, Ys)),
    delay(plus(A, B, Sum)),
    Xs = [1, 2, 3, 4],
    Sum = 19,
    A = 7,
    json_write_dict(current_output, _{ys: Ys, b: B}, [width(0)]),
    nl.
""",
        schema_description=(
            'JSON object with keys `"exit_code"` (int) and `"result"` (object with keys '
            '`"ys"` (list of 4 ints) and `"b"` (int)).'
        ),
        summary_note="Suspends `reverse/2` and `plus/3` via `mndrix/delay` and wakes them when `Xs`, `Sum`, `A` instantiate.",
    )

    # =========================================================================
    # TRAIN REPO 5: mndrix/regex (Unlicense) — Regex automaton state
    # =========================================================================
    _add_exec(
        train, errs,
        task_id="w31_pl_tr_regex_state_01",
        split="train",
        oss_repo="mndrix/regex",
        repo_files=[("prolog/regex/state.pl", "regex_state.pl")],
        driver_code="""
:- use_module(regex_state).
:- use_module(library(http/json)).
main :-
    new_state(is, [], S0),
    push_capture(alpha, S0, S1),
    push_capture(beta, S1, S2),
    numbered_captures(S2, Nums),
    adjust_case(S2, 0'A, LowA),
    char_code(ChA, LowA),
    ( singleline_mode(S2) -> IsS = true ; IsS = false ),
    json_write_dict(current_output, _{captures: Nums, low_a: ChA, singleline: IsS}, [width(0)]),
    nl.
""",
        schema_description=(
            'JSON object with keys `"exit_code"` (int) and `"result"` (object with keys '
            '`"captures"` (list of strings), `"low_a"` (string), `"singleline"` (bool)).'
        ),
        summary_note="Exercises `mndrix/regex` state creation, `push_capture/3`, case-folding, and `/s` flag.",
    )

    _add_exec(
        train, errs,
        task_id="w31_pl_tr_regex_state_02",
        split="train",
        oss_repo="mndrix/regex",
        repo_files=[("prolog/regex/state.pl", "regex_state.pl")],
        driver_code="""
:- use_module(regex_state).
:- use_module(library(http/json)).
main :-
    new_state([], [], S0),
    push_capture(first, S0, S1),
    push_capture(second, S1, S2),
    push_capture(third, S2, S3),
    numbered_captures(S3, Caps),
    adjust_case(S3, 0'Z, KeptZ),
    char_code(ChZ, KeptZ),
    ( singleline_mode(S3) -> IsS = true ; IsS = false ),
    json_write_dict(current_output, _{captures: Caps, kept_z: ChZ, singleline: IsS}, [width(0)]),
    nl.
""",
        schema_description=(
            'JSON object with keys `"exit_code"` (int) and `"result"` (object with keys '
            '`"captures"` (list of 3 strings), `"kept_z"` (string), `"singleline"` (bool)).'
        ),
        summary_note="Tests case-sensitive regex state (`[]` options) preserving uppercase `Z` and 3 captures.",
    )

    # =========================================================================
    # TRAIN REPO 6: dtonhofer/prolog_notes (Unlicense) — Non-unifying lists,
    # lenient length, numbered pairs, safe formatting
    # =========================================================================
    _add_exec(
        train, errs,
        task_id="w31_pl_tr_pnotes_inprefix_01",
        split="train",
        oss_repo="dtonhofer/prolog_notes",
        repo_files=[("code/heavycarbon/utils/in_prefix.pl", "in_prefix.pl")],
        driver_code="""
:- use_module(in_prefix).
:- use_module(library(http/json)).
bcheck(Goal, Res) :- ( call(Goal) -> Res = true ; Res = false ).
main :-
    Open = [a, b, X | _Tail],
    bcheck(in_prefix(b, Open), R1),
    bcheck(in_prefix(c, Open), R2),
    bcheck(in_prefix(X, Open), R3),
    bcheck(in_prefix(_Other, Open), R4),
    bcheck(in_prefix_with_stoplist(b, [a], [a, b, c]), R5),
    bcheck(in_prefix_with_stoplist(b, [c], [a, b, c]), R6),
    ( var(X) -> StillVar = true ; StillVar = false ),
    json_write_dict(current_output, _{r1: R1, r2: R2, r3: R3, r4: R4, r5: R5, r6: R6, x_still_var: StillVar}, [width(0)]),
    nl.
""",
        schema_description=(
            'JSON object with keys `"exit_code"` (int) and `"result"` (object with boolean keys '
            '`"r1"`..`"r6"` and `"x_still_var"`).'
        ),
        summary_note="Traces `in_prefix/2` and `in_prefix_with_stoplist/3` using identity `==` without unifying open-list variables.",
    )

    _add_exec(
        train, errs,
        task_id="w31_pl_tr_pnotes_numpairs_02",
        split="train",
        oss_repo="dtonhofer/prolog_notes",
        repo_files=[("code/heavycarbon/utils/list_of_numbered_pairs.pl", "list_of_numbered_pairs.pl")],
        driver_code="""
:- use_module(list_of_numbered_pairs).
:- use_module(library(http/json)).
main :-
    list_of_numbered_pairs(P4, 4),
    P4 = [I0-a, I1-b, I2-c, I3-d],
    list_of_numbered_pairs(P0, 0),
    length(P0, L0),
    json_write_dict(current_output, _{indices: [I0, I1, I2, I3], empty_len: L0}, [width(0)]),
    nl.
""",
        schema_description=(
            'JSON object with keys `"exit_code"` (int) and `"result"` (object with '
            '`"indices"` (list of 4 ints) and `"empty_len"` (int)).'
        ),
        summary_note="Constructs 0-indexed key-var pairs via `list_of_numbered_pairs/2`.",
    )

    _add_exec(
        train, errs,
        task_id="w31_pl_tr_pnotes_lenient_03",
        split="train",
        oss_repo="dtonhofer/prolog_notes",
        repo_files=[("code/heavycarbon/utils/lenient_length.pl", "lenient_length.pl")],
        driver_code="""
:- use_module(lenient_length).
:- use_module(library(http/json)).
main :-
    lenient_length:length([10,20,30], L1, [lenient]),
    ( length_lenient([10,20], -1) -> NegOk = true ; NegOk = false ),
    ( length_lenient(not_a_list, _) -> AtomOk = true ; AtomOk = false ),
    catch((length_strict([1,2], -1), StrictRes = ok), error(domain_error(not_less_than_zero, -1), _), StrictRes = domain_error),
    json_write_dict(current_output, _{l1: L1, neg_lenient: NegOk, atom_lenient: AtomOk, strict_neg: StrictRes}, [width(0)]),
    nl.
""",
        schema_description=(
            'JSON object with keys `"exit_code"` (int) and `"result"` (object with `"l1"` (int), '
            '`"neg_lenient"` (bool), `"atom_lenient"` (bool), `"strict_neg"` (string)).'
        ),
        summary_note="Tests lenient vs strict ISO length semantics in `lenient_length.pl`.",
    )

    _add_exec(
        train, errs,
        task_id="w31_pl_tr_pnotes_safe_format_io_04",
        split="train",
        oss_repo="dtonhofer/prolog_notes",
        repo_files=[("code/heavycarbon/support/safe_format.pl", "safe_format.pl")],
        watch_files=["formatted.txt"],
        driver_code="""
:- use_module(safe_format).
:- use_module(library(http/json)).
main :-
    safe_format("val=~d name=~w", [42, prolog], S1),
    safe_format("bad=~d", [not_an_int], S2),
    open('formatted.txt', write, Out),
    writeln(Out, S1),
    close(Out),
    ( sub_string(S2, _, _, _, "type_error") -> CaughtErr = true ; CaughtErr = false ),
    json_write_dict(current_output, _{s1: S1, caught_type_error: CaughtErr}, [width(0)]),
    nl.
""",
        schema_description=(
            'JSON object with keys `"exit_code"` (int), `"result"` (object with `"s1"` (string) '
            'and `"caught_type_error"` (bool)), and `"final_files"` (object with `"formatted.txt"`).'
        ),
        summary_note="Exercises `safe_format/3` on valid and type-mismatched format args and writes `formatted.txt`.",
    )

    _add_bugfix(
        train, errs,
        task_id="w31_pl_tr_bug_pnotes_inprefix_01",
        split="train",
        oss_repo="dtonhofer/prolog_notes",
        repo_files=[("code/heavycarbon/utils/in_prefix.pl", "in_prefix.pl")],
        bug_file="in_prefix.pl",
        bug_old="in_prefix(X,[Y|_]) :-\n   X==Y,!,true.",
        bug_new="in_prefix(X,[Y|_]) :-\n   X=Y,!,true.",
        bug_description="in_prefix/2 uses unification (=) instead of strict identity (==), erroneously binding unbound variables",
        test_driver="""
:- use_module(in_prefix).
main :-
    ( \\+ in_prefix(foo, [1, 2, X, _Y]) -> true ; writeln('FAIL matched var'), halt(1) ),
    ( var(X) -> true ; format('FAIL bound X=~q~n', [X]), halt(1) ),
    ( in_prefix(2, [1, 2, X]) -> true ; writeln('FAIL missed 2'), halt(1) ),
    writeln('WAVE31_PASS').
""",
    )

    _add_bugfix(
        train, errs,
        task_id="w31_pl_tr_bug_pnotes_numpairs_02",
        split="train",
        oss_repo="dtonhofer/prolog_notes",
        repo_files=[("code/heavycarbon/utils/list_of_numbered_pairs.pl", "list_of_numbered_pairs.pl")],
        bug_file="list_of_numbered_pairs.pl",
        bug_old="    -> (succ(Max,Length),\n        findall(N-_,between(0,Max,N),Pairs))",
        bug_new="    -> (succ(Max,Length),\n        findall(N-_,between(1,Max,N),Pairs))",
        bug_description="list_of_numbered_pairs/2 numbers from 1..Max instead of 0..Max, losing one element and failing length check",
        test_driver="""
:- use_module(list_of_numbered_pairs).
main :-
    list_of_numbered_pairs(P, 3),
    P = [0-a, 1-b, 2-c],
    list_of_numbered_pairs(E, 0),
    ( E == [] -> true ; halt(1) ),
    writeln('WAVE31_PASS').
""",
    )

    _add_bugfix(
        train, errs,
        task_id="w31_pl_tr_bug_pnotes_stoplist_03",
        split="train",
        oss_repo="dtonhofer/prolog_notes",
        repo_files=[("code/heavycarbon/utils/in_prefix.pl", "in_prefix.pl")],
        bug_file="in_prefix.pl",
        bug_old="in_prefix_with_stoplist(X,SL,[Y|_]) :-\n   X\\==Y,\n   in_prefix(Y,SL),\n   !,\n   false.",
        bug_new="in_prefix_with_stoplist(X,SL,[Y|_]) :-\n   X\\==Y,\n   in_prefix(Y,SL),\n   !,\n   true.",
        bug_description="in_prefix_with_stoplist/3 returns true instead of false when hitting a stoplist barrier before finding X",
        test_driver="""
:- use_module(in_prefix).
main :-
    ( \\+ in_prefix_with_stoplist(c, [stop], [a, stop, c]) -> true ; writeln('FAIL crossed stop'), halt(1) ),
    ( in_prefix_with_stoplist(a, [stop], [a, stop, c]) -> true ; writeln('FAIL missed before stop'), halt(1) ),
    writeln('WAVE31_PASS').
""",
    )

    # =========================================================================
    # TRAIN REPO 7: trealla-prolog/trealla (MIT) — Aggregate, Arithmetic,
    # Ugraphs, Heaps, CSV/File I/O
    # =========================================================================
    _add_exec(
        train, errs,
        task_id="w31_pl_tr_trealla_agg_01",
        split="train",
        oss_repo="trealla-prolog/trealla",
        repo_files=[("library/aggregate.pl", "trealla_agg.pl")],
        driver_code="""
:- use_module(trealla_agg, [aggregate_all/3]).
:- use_module(library(http/json)).
item(a, 10).
item(b, 25).
item(a, 15).
item(c, 5).
item(b, 10).
main :-
    aggregate_all((count, sum(V), min(V), max(V)), item(_, V), (Cnt, Sum, Mn, Mx)),
    aggregate_all(set(K), item(K, _), Keys),
    aggregate_all(mul(V), item(a, V), ProdA),
    json_write_dict(current_output, _{count: Cnt, sum: Sum, min: Mn, max: Mx, keys: Keys, prod_a: ProdA}, [width(0)]),
    nl.
""",
        schema_description=(
            'JSON object with keys `"exit_code"` (int) and `"result"` (object with keys '
            '`"count"`, `"sum"`, `"min"`, `"max"`, `"prod_a"` (ints) and `"keys"` (sorted list of strings)).'
        ),
        summary_note="Computes tuple aggregation `(count, sum, min, max)`, `set`, and `mul` via Trealla `aggregate.pl`.",
    )

    _add_exec(
        train, errs,
        task_id="w31_pl_tr_trealla_agg_io_02",
        split="train",
        oss_repo="trealla-prolog/trealla",
        repo_files=[("library/aggregate.pl", "trealla_agg.pl")],
        extra_input_files={
            "sales.csv": "east,120\nwest,85\neast,45\nnorth,200\nwest,65\n"
        },
        watch_files=["summary.txt"],
        driver_code="""
:- use_module(trealla_agg, [aggregate_all/3, aggregate/3]).
:- use_module(library(readutil)).
:- use_module(library(http/json)).
:- dynamic sale/2.
load_sales(S) :-
    read_line_to_string(S, Line),
    ( Line == end_of_file -> true
    ; Line == "" -> load_sales(S)
    ; split_string(Line, ",", "", [RS, AS]),
      atom_string(R, RS), number_string(A, AS),
      assertz(sale(R, A)),
      load_sales(S)
    ).
main :-
    open('sales.csv', read, In),
    load_sales(In),
    close(In),
    findall(R-Tot, aggregate(sum(A), sale(R, A), Tot), Raw),
    keysort(Raw, Sorted),
    open('summary.txt', write, Out),
    forall(member(R-Tot, Sorted), format(Out, '~w:~d~n', [R, Tot])),
    close(Out),
    aggregate_all(sum(A), sale(_, A), Grand),
    maplist([R-T, _{region: R, total: T}]>>true, Sorted, ByReg),
    json_write_dict(current_output, _{grand_total: Grand, by_region: ByReg}, [width(0)]),
    nl.
""",
        schema_description=(
            'JSON object with keys `"exit_code"` (int), `"result"` (object with `"grand_total"` (int) '
            'and `"by_region"` (list of objects with `"region"` (string) and `"total"` (int) sorted by region)), '
            'and `"final_files"` (object with key `"summary.txt"`).'
        ),
        summary_note="Reads `sales.csv`, groups regional sums with `aggregate/3` witness grouping, and writes `summary.txt`.",
    )

    _add_exec(
        train, errs,
        task_id="w31_pl_tr_trealla_arith_03",
        split="train",
        oss_repo="trealla-prolog/trealla",
        repo_files=[("library/arithmetic.pl", "trealla_arith.pl")],
        driver_code="""
:- use_module(trealla_arith, [rational_numerator_denominator/3]).
:- use_module(library(http/json)).
main :-
    R1 is 18 rdiv 24,
    R2 is (2 rdiv 3) + (5 rdiv 6),
    rational_numerator_denominator(R1, N1, D1),
    rational_numerator_denominator(R2, N2, D2),
    L is lsb(40),
    M is msb(40),
    P is popcount(40),
    json_write_dict(current_output, _{n1: N1, d1: D1, n2: N2, d2: D2, lsb40: L, msb40: M, pop40: P}, [width(0)]),
    nl.
""",
        schema_description=(
            'JSON object with keys `"exit_code"` (int) and `"result"` (object with integer keys '
            '`"n1"`, `"d1"`, `"n2"`, `"d2"`, `"lsb40"`, `"msb40"`, `"pop40"`).'
        ),
        summary_note="Evaluates reduced rationals and bit operations using Trealla `arithmetic.pl`.",
    )

    _add_exec(
        train, errs,
        task_id="w31_pl_tr_trealla_ugraphs_04",
        split="train",
        oss_repo="trealla-prolog/trealla",
        repo_files=[("library/ugraphs.pl", "trealla_ugraphs.pl")],
        driver_code="""
:- use_module(trealla_ugraphs).
:- use_module(library(http/json)).
main :-
    vertices_edges_to_ugraph([1,2,3,4], [1-2, 2-3, 1-4], G),
    add_edges(G, [4-3], G2),
    neighbours(1, G2, N1),
    edges(G2, Es),
    length(Es, EC),
    top_sort(G2, TS),
    json_write_dict(current_output, _{n1: N1, edge_count: EC, top_sort: TS}, [width(0)]),
    nl.
""",
        schema_description=(
            'JSON object with keys `"exit_code"` (int) and `"result"` (object with keys '
            '`"n1"` (list of ints), `"edge_count"` (int), `"top_sort"` (list of ints)).'
        ),
        summary_note="Builds, updates, and topologically sorts a directed graph with Trealla `ugraphs.pl`.",
    )

    _add_bugfix(
        train, errs,
        task_id="w31_pl_tr_bug_trealla_agg_sum_01",
        split="train",
        oss_repo="trealla-prolog/trealla",
        repo_files=[("library/aggregate.pl", "trealla_agg.pl")],
        bug_file="trealla_agg.pl",
        bug_old="sys_aggr_init(mul(X), X, 1) :- !.",
        bug_new="sys_aggr_init(mul(X), X, 0) :- !.",
        bug_description="sys_aggr_init/3 initializes mul(X) accumulator to 0 instead of 1, zeroing every product",
        test_driver="""
:- use_module(trealla_agg, [aggregate_all/3]).
v(2). v(3). v(5).
main :-
    aggregate_all(mul(X), v(X), P),
    ( P == 30 -> true ; format('FAIL P=~q~n', [P]), halt(1) ),
    aggregate_all(sum(X), v(X), S),
    ( S == 10 -> true ; format('FAIL S=~q~n', [S]), halt(1) ),
    writeln('WAVE31_PASS').
""",
    )

    _add_bugfix(
        train, errs,
        task_id="w31_pl_tr_bug_trealla_agg_bag_02",
        split="train",
        oss_repo="trealla-prolog/trealla",
        repo_files=[("library/aggregate.pl", "trealla_agg.pl")],
        bug_file="trealla_agg.pl",
        bug_old="sys_aggr_fini(bag(_), A, B) :- reverse(A, B).",
        bug_new="sys_aggr_fini(bag(_), A, A).",
        bug_description="sys_aggr_fini/3 omits reverse/2 for bag(_), returning solutions in reverse order",
        test_driver="""
:- use_module(trealla_agg, [aggregate_all/3]).
p(first). p(second). p(third).
main :-
    aggregate_all(bag(X), p(X), Bag),
    ( Bag == [first, second, third] -> true ; format('FAIL Bag=~q~n', [Bag]), halt(1) ),
    writeln('WAVE31_PASS').
""",
    )

    _add_bugfix(
        train, errs,
        task_id="w31_pl_tr_bug_trealla_agg_min_03",
        split="train",
        oss_repo="trealla-prolog/trealla",
        repo_files=[("library/aggregate.pl", "trealla_agg.pl")],
        bug_file="trealla_agg.pl",
        bug_old="sys_min(X, Y, R) :- R is min(X, Y).",
        bug_new="sys_min(X, Y, R) :- R is max(X, Y).",
        bug_description="sys_min/3 computes max(X, Y) instead of min(X, Y)",
        test_driver="""
:- use_module(trealla_agg, [aggregate_all/3]).
n(9). n(3). n(7). n(5).
main :-
    aggregate_all((min(X), max(X)), n(X), (Mn, Mx)),
    ( Mn == 3, Mx == 9 -> true ; format('FAIL Mn=~q Mx=~q~n', [Mn, Mx]), halt(1) ),
    writeln('WAVE31_PASS').
""",
    )

    _add_bugfix(
        train, errs,
        task_id="w31_pl_tr_bug_trealla_arith_04",
        split="train",
        oss_repo="trealla-prolog/trealla",
        repo_files=[("library/arithmetic.pl", "trealla_arith.pl")],
        bug_file="trealla_arith.pl",
        bug_old="rational_numerator_denominator(R, N, D) :-\n\tN is numerator(R),\n\tD is denominator(R).",
        bug_new="rational_numerator_denominator(R, N, D) :-\n\tN is denominator(R),\n\tD is numerator(R).",
        bug_description="rational_numerator_denominator/3 swaps numerator and denominator outputs",
        test_driver="""
:- use_module(trealla_arith, [rational_numerator_denominator/3]).
main :-
    R is 3 rdiv 7,
    rational_numerator_denominator(R, N, D),
    ( N == 3, D == 7 -> true ; format('FAIL N=~q D=~q~n', [N, D]), halt(1) ),
    writeln('WAVE31_PASS').
""",
    )

    # =========================================================================
    # TRAIN REPO 8: fnogatz/tap (MIT) — TAP test protocol
    # =========================================================================
    _add_exec(
        train, errs,
        task_id="w31_pl_tr_tap_01",
        split="train",
        oss_repo="fnogatz/tap",
        repo_files=[("prolog/tap/raw.pl", "tap_raw.pl")],
        watch_files=["tap_out.txt"],
        driver_code="""
:- use_module(tap_raw).
:- use_module(library(http/json)).
main :-
    with_output_to(string(Hdr), tap_header(3)),
    with_output_to(string(Ftr), tap_footer(3, state(0, 0, 1.0), state(3, 2, 1.25))),
    open('tap_out.txt', write, Out),
    write(Out, Hdr),
    write(Out, Ftr),
    close(Out),
    json_write_dict(current_output, _{header: Hdr, footer: Ftr}, [width(0)]),
    nl.
""",
        schema_description=(
            'JSON object with keys `"exit_code"` (int), `"result"` (object with string keys '
            '`"header"` and `"footer"`), and `"final_files"` (object with key `"tap_out.txt"`).'
        ),
        summary_note="Renders TAP v13 header and footer diagnostics via `fnogatz/tap` and writes `tap_out.txt`.",
    )

    # More rich SWI-Prolog train tasks (backtracking, CLP(FD), DCGs, file I/O, bugfixes)
    _add_exec(
        train, errs,
        task_id="w31_pl_tr_swipl_clpfd_queens_11",
        split="train",
        oss_repo="SWI-Prolog/swipl-devel",
        repo_files=[("library/ordsets.pl", "ordsets_oss.pl")],
        driver_code="""
:- use_module(ordsets_oss).
:- use_module(library(clpfd)).
:- use_module(library(http/json)).
safe_queens([]).
safe_queens([Q|Qs]) :- safe_queens(Qs, Q, 1), safe_queens(Qs).
safe_queens([], _, _).
safe_queens([Q|Qs], Q0, D0) :-
    Q0 #\\= Q,
    abs(Q0 - Q) #\\= D0,
    D1 #= D0 + 1,
    safe_queens(Qs, Q0, D1).
main :-
    length(Qs, 4),
    Qs ins 1..4,
    safe_queens(Qs),
    findall(Qs, label(Qs), Sols),
    Sols = [First, Second],
    list_to_ord_set(First, OrdFirst),
    json_write_dict(current_output, _{count: 2, first: First, second: Second, ord_first: OrdFirst}, [width(0)]),
    nl.
""",
        schema_description=(
            'JSON object with keys `"exit_code"` (int) and `"result"` (object with `"count"` (int), '
            '`"first"` (list of 4 ints), `"second"` (list of 4 ints), `"ord_first"` (list of 4 ints)).'
        ),
        summary_note="Solves 4-Queens via `library(clpfd)` and checks permutation set with `ordsets.pl`.",
    )

    _add_exec(
        train, errs,
        task_id="w31_pl_tr_swipl_clpfd_knapsack_12",
        split="train",
        oss_repo="SWI-Prolog/swipl-devel",
        repo_files=[("library/pairs.pl", "pairs_oss.pl")],
        driver_code="""
:- use_module(pairs_oss).
:- use_module(library(clpfd)).
:- use_module(library(http/json)).
main :-
    Take = [X1, X2, X3, X4],
    Take ins 0..1,
    2*X1 + 3*X2 + 4*X3 + 5*X4 #=< 7,
    Val #= 3*X1 + 4*X2 + 5*X3 + 8*X4,
    once(labeling([max(Val)], [Val|Take])),
    pairs_keys_values(Ps, [a, b, c, d], Take),
    include([_-1]>>true, Ps, ChosenPairs),
    pairs_keys(ChosenPairs, Chosen),
    json_write_dict(current_output, _{max_val: Val, take: Take, chosen: Chosen}, [width(0)]),
    nl.
""",
        schema_description=(
            'JSON object with keys `"exit_code"` (int) and `"result"` (object with `"max_val"` (int), '
            '`"take"` (list of 4 ints), `"chosen"` (list of strings)).'
        ),
        summary_note="Solves 0/1 knapsack with `library(clpfd)` maximization and extracts chosen items via `pairs.pl`.",
    )

    _add_exec(
        train, errs,
        task_id="w31_pl_tr_swipl_dijkstra_heaps_13",
        split="train",
        oss_repo="SWI-Prolog/swipl-devel",
        repo_files=[("library/heaps.pl", "heaps_oss.pl")],
        driver_code="""
:- use_module(heaps_oss).
:- use_module(library(http/json)).
edge(a, b, 4). edge(a, c, 2). edge(c, b, 1). edge(b, d, 5). edge(c, d, 8). edge(b, e, 2). edge(e, d, 1).
dijkstra(H, Vis, Vis) :- empty_heap(H), !.
dijkstra(H0, Vis, Out) :-
    get_from_heap(H0, D, U, H1),
    ( memberchk(U-_, Vis) -> dijkstra(H1, Vis, Out)
    ; findall(D2-V, (edge(U, V, W), D2 is D + W), Nexts),
      foldl([K-V, A, B]>>add_to_heap(A, K, V, B), Nexts, H1, H2),
      dijkstra(H2, [U-D|Vis], Out)
    ).
main :-
    singleton_heap(H0, 0, a),
    dijkstra(H0, [], Raw),
    keysort(Raw, Sorted),
    maplist([N-D, _{node: N, dist: D}]>>true, Sorted, Dists),
    json_write_dict(current_output, _{distances: Dists}, [width(0)]),
    nl.
""",
        schema_description=(
            'JSON object with keys `"exit_code"` (int) and `"result"` (object with key `"distances"`: '
            'list of objects with `"node"` (string) and `"dist"` (int) sorted by node name).'
        ),
        summary_note="Runs Dijkstra's shortest paths using SWI-Prolog `heaps.pl` priority queue.",
    )

    _add_exec(
        train, errs,
        task_id="w31_pl_tr_swipl_file_io_readutil_14",
        split="train",
        oss_repo="SWI-Prolog/swipl-devel",
        repo_files=[("library/ordsets.pl", "ordsets_oss.pl")],
        extra_input_files={
            "tags_a.txt": "rust\nprolog\nocaml\nprolog\n",
            "tags_b.txt": "erlang\nocaml\nforth\nprolog\n",
        },
        watch_files=["common.txt"],
        driver_code="""
:- use_module(ordsets_oss).
:- use_module(library(readutil)).
:- use_module(library(http/json)).
read_atoms(File, Set) :-
    read_file_to_string(File, Str, []),
    split_string(Str, "\\n", " \\r\\n", Parts),
    exclude(=(""), Parts, NonEmpty),
    maplist(atom_string, Atoms, NonEmpty),
    list_to_ord_set(Atoms, Set).
main :-
    read_atoms('tags_a.txt', SA),
    read_atoms('tags_b.txt', SB),
    ord_intersection(SA, SB, Common),
    ord_union(SA, SB, All),
    open('common.txt', write, Out),
    forall(member(T, Common), writeln(Out, T)),
    close(Out),
    json_write_dict(current_output, _{common: Common, all: All}, [width(0)]),
    nl.
""",
        schema_description=(
            'JSON object with keys `"exit_code"` (int), `"result"` (object with `"common"` and `"all"` '
            'sorted lists of strings), and `"final_files"` (object with key `"common.txt"`).'
        ),
        summary_note="Reads two tag files, computes ordered intersection/union via `ordsets.pl`, and writes `common.txt`.",
    )

    _add_exec(
        train, errs,
        task_id="w31_pl_tr_md_links_07",
        split="train",
        oss_repo="rla/prolog-markdown",
        repo_files=[
            ("prolog/md/md_escape.pl", "md_escape.pl"),
            ("prolog/md/md_line.pl", "md_line.pl"),
            ("prolog/md/md_trim.pl", "md_trim.pl"),
            ("prolog/md/md_links.pl", "md_links.pl"),
        ],
        driver_code=r"""
:- use_module(md_links).
:- use_module(library(http/json)).
main :-
    md_links(`Intro\n[swi]: https://swi-prolog.org "SWI"\n[docs]: https://example.org\nBody`, OutCodes, Links),
    string_codes(OutStr, OutCodes),
    maplist([link(Id, Url, Title), _{id: Id, url: Url, title: Title}]>>true, Links, LinkJson),
    json_write_dict(current_output, _{body: OutStr, links: LinkJson}, [width(0)]),
    nl.
""",
        schema_description=(
            'JSON object with keys `"exit_code"` (int) and `"result"` (object with `"body"` (string) '
            'and `"links"` (list of objects with `"id"`, `"url"`, `"title"` strings)).'
        ),
        summary_note="Extracts reference link definitions from Markdown via `rla/prolog-markdown` `md_links/3`.",
    )

    _add_exec(
        train, errs,
        task_id="w31_pl_tr_pnotes_between_x_05",
        split="train",
        oss_repo="dtonhofer/prolog_notes",
        repo_files=[("code/heavycarbon/utils/between_x.pl", "between_x.pl")],
        driver_code="""
:- use_module(between_x).
:- use_module(library(http/json)).
main :-
    findall(X, between_x(2, 6, X), Up),
    findall(L-H, limit(4, between_x(L, H, 5)), Ints),
    maplist([A-B, [A, B]]>>true, Ints, Pairs),
    json_write_dict(current_output, _{up: Up, first4_intervals_for_5: Pairs}, [width(0)]),
    nl.
""",
        schema_description=(
            'JSON object with keys `"exit_code"` (int) and `"result"` (object with `"up"` (list of ints) '
            'and `"first4_intervals_for_5"` (list of 4 two-element int lists)).'
        ),
        summary_note="Traces bidirectional interval enumeration in `dtonhofer/prolog_notes` `between_x/3`.",
    )

    _add_exec(
        train, errs,
        task_id="w31_pl_tr_md_escape_io_08",
        split="train",
        oss_repo="rla/prolog-markdown",
        repo_files=[
            ("prolog/md/md_escape.pl", "md_escape.pl"),
            ("prolog/md/md_trim.pl", "md_trim.pl"),
        ],
        extra_input_files={
            "raw.txt": "  \\*bold\\*  \n  \\[link\\]  \n  a\\+b\\=c  \n"
        },
        watch_files=["clean.txt"],
        driver_code="""
:- use_module(md_escape).
:- use_module(md_trim).
:- use_module(library(readutil)).
:- use_module(library(http/json)).
clean_line(Str, OutStr) :-
    string_codes(Str, C0),
    trim(C0, C1),
    phrase(md_escaped_string(C2), C1),
    string_codes(OutStr, C2).
main :-
    read_file_to_string('raw.txt', Content, []),
    split_string(Content, "\\n", "\\r", RawLines),
    exclude(=(""), RawLines, Lines),
    maplist(clean_line, Lines, Cleaned),
    open('clean.txt', write, Out),
    forall(member(L, Cleaned), writeln(Out, L)),
    close(Out),
    json_write_dict(current_output, _{lines: Cleaned}, [width(0)]),
    nl.
""",
        schema_description=(
            'JSON object with keys `"exit_code"` (int), `"result"` (object with `"lines"` list of strings), '
            'and `"final_files"` (object with key `"clean.txt"`).'
        ),
        summary_note="Reads `raw.txt`, trims and unescapes each line using `md_trim` + `md_escape`, and writes `clean.txt`.",
    )

    _add_exec(
        train, errs,
        task_id="w31_pl_tr_swipl_clpfd_magic_15",
        split="train",
        oss_repo="SWI-Prolog/swipl-devel",
        repo_files=[("library/lists.pl", "lists_oss.pl")],
        driver_code="""
:- use_module(library(clpfd)).
:- use_module(library(http/json)).
main :-
    Vars = [A, B, C, D, E, F],
    Vars ins 1..6,
    all_different(Vars),
    A + B + C #= 10,
    C + D + E #= 10,
    E + F + A #= 10,
    A #< C, C #< E,
    once(label(Vars)),
    sum_list(Vars, Total),
    json_write_dict(current_output, _{triangle: Vars, side_sum: 10, total: Total}, [width(0)]),
    nl.
""",
        schema_description=(
            'JSON object with keys `"exit_code"` (int) and `"result"` (object with `"triangle"` '
            '(list of 6 ints), `"side_sum"` (int), `"total"` (int)).'
        ),
        summary_note="Solves a perimeter-10 magic triangle (1..6) using `library(clpfd)` with vertex ordering.",
    )

    _add_exec(
        train, errs,
        task_id="w31_pl_tr_listutil_xfy_05",
        split="train",
        oss_repo="mndrix/list_util",
        repo_files=[
            ("prolog/nblist.pl", "nblist.pl"),
            ("prolog/lines.pl", "lines.pl"),
            ("prolog/lazy_findall.pl", "lazy_findall.pl"),
            ("prolog/list_util.pl", "list_util.pl"),
        ],
        driver_code="""
:- use_module(list_util).
:- use_module(library(http/json)).
main :-
    xfy_list(',', (a, b, c, d), L1),
    xfy_list('+', Expr, [1, 2, 3]),
    Val is Expr,
    take_while([X]>>(X > 0), [4, 2, 0, 5], Pos),
    json_write_dict(current_output, _{from_conj: L1, sum_expr: Val, pos_prefix: Pos}, [width(0)]),
    nl.
""",
        schema_description=(
            'JSON object with keys `"exit_code"` (int) and `"result"` (object with `"from_conj"` '
            '(list of strings), `"sum_expr"` (int), `"pos_prefix"` (list of ints)).'
        ),
        summary_note="Traces bidirectional `xfy_list/3` term-to-list conversion and `take_while/3` in `mndrix/list_util`.",
    )

    _add_bugfix(
        train, errs,
        task_id="w31_pl_tr_bug_pnotes_lenient_04",
        split="train",
        oss_repo="dtonhofer/prolog_notes",
        repo_files=[("code/heavycarbon/utils/lenient_length.pl", "lenient_length.pl")],
        bug_file="lenient_length.pl",
        bug_old="length_selector(strict,List,Length)  :- length_strict(List,Length).\nlength_selector(lenient,List,Length) :- length_lenient(List,Length).",
        bug_new="length_selector(strict,List,Length)  :- length_lenient(List,Length).\nlength_selector(lenient,List,Length) :- length_strict(List,Length).",
        bug_description="length_selector/3 dispatches strict to length_lenient and lenient to length_strict",
        test_driver="""
:- use_module(lenient_length).
main :-
    ( \\+ lenient_length:length([1,2], -1, [lenient]) -> true ; writeln('FAIL lenient succeeded'), halt(1) ),
    catch((lenient_length:length([1,2], -1, [strict]), writeln('FAIL strict no throw'), halt(1)), error(domain_error(_, _), _), true),
    writeln('WAVE31_PASS').
""",
    )

    _add_bugfix(
        train, errs,
        task_id="w31_pl_tr_bug_trealla_agg_set_05",
        split="train",
        oss_repo="trealla-prolog/trealla",
        repo_files=[("library/aggregate.pl", "trealla_agg.pl")],
        bug_file="trealla_agg.pl",
        bug_old="sys_aggr_fini(set(_), A, B) :- reverse(A, H), sort(H, B).",
        bug_new="sys_aggr_fini(set(_), A, B) :- reverse(A, B).",
        bug_description="sys_aggr_fini/3 for set(_) fails to sort and deduplicate collected elements",
        test_driver="""
:- use_module(trealla_agg, [aggregate_all/3]).
tag(b). tag(a). tag(b). tag(c). tag(a).
main :-
    aggregate_all(set(X), tag(X), S),
    ( S == [a, b, c] -> true ; format('FAIL S=~q~n', [S]), halt(1) ),
    writeln('WAVE31_PASS').
""",
    )

    _add_bugfix(
        train, errs,
        task_id="w31_pl_tr_bug_pnotes_safe_format_05",
        split="train",
        oss_repo="dtonhofer/prolog_notes",
        repo_files=[("code/heavycarbon/support/safe_format.pl", "safe_format.pl")],
        bug_file="safe_format.pl",
        bug_old='      format(string(Result),Msg,ListyArgs), % this "should" work',
        bug_new='      format(atom(Result),Msg,ListyArgs), % this "should" work',
        bug_description="safe_format/3 formats into an atom instead of a SWI-Prolog string",
        test_driver="""
:- use_module(safe_format).
main :-
    safe_format("n=~d", [7], R),
    ( string(R), R == "n=7" -> true ; format('FAIL R=~q~n', [R]), halt(1) ),
    writeln('WAVE31_PASS').
""",
    )

    _add_bugfix(
        train, errs,
        task_id="w31_pl_tr_bug_swipl_genint_03",
        split="train",
        oss_repo="SWI-Prolog/swipl-devel",
        repo_files=[("library/dialect/sicstus4/between.pl", "s4_between.pl")],
        bug_file="s4_between.pl",
        bug_old="gen_int(I) :-\n\tbetween(1, inf, N),\n\t(I = N ; I is -N).",
        bug_new="gen_int(I) :-\n\tbetween(1, inf, N),\n\tI = N.",
        bug_description="gen_int/1 omits negative integers by dropping the `I is -N` branch",
        test_driver="""
:- use_module(s4_between).
main :-
    findall(I, (gen_int(I), (abs(I) =< 2 -> true ; !, fail)), Is),
    ( Is == [0, 1, -1, 2, -2] -> true ; format('FAIL Is=~q~n', [Is]), halt(1) ),
    writeln('WAVE31_PASS').
""",
    )

    _add_bugfix(
        train, errs,
        task_id="w31_pl_tr_bug_md_trim_left_08",
        split="train",
        oss_repo="rla/prolog-markdown",
        repo_files=[("prolog/md/md_trim.pl", "md_trim.pl")],
        bug_file="md_trim.pl",
        bug_old="trim_left([Code|Codes], Result):-\n    code_type(Code, space), !,\n    trim_left(Codes, Result).",
        bug_new="trim_left([Code|Codes], Codes):-\n    code_type(Code, space), !.",
        bug_description="trim_left/2 only strips a single leading whitespace code instead of recursing",
        test_driver="""
:- use_module(md_trim).
main :-
    trim_left(`   abc`, R),
    string_codes(S, R),
    ( S == "abc" -> true ; format('FAIL S=~q~n', [S]), halt(1) ),
    writeln('WAVE31_PASS').
""",
    )

    _add_bugfix(
        train, errs,
        task_id="w31_pl_tr_bug_md_header_atx_09",
        split="train",
        oss_repo="rla/prolog-markdown",
        repo_files=[
            ("prolog/md/md_line.pl", "md_line.pl"),
            ("prolog/md/md_trim.pl", "md_trim.pl"),
            ("prolog/md/md_header.pl", "md_header.pl"),
        ],
        bug_file="md_header.pl",
        bug_old='atx_level(2) --> "## ".\natx_level(3) --> "### ".',
        bug_new='atx_level(3) --> "## ".\natx_level(2) --> "### ".',
        bug_description="atx_level//1 assigns level 3 to `##` and level 2 to `###`",
        test_driver="""
:- use_module(md_header).
main :-
    phrase(md_header(H2), `## Two`),
    ( H2 == h2("Two") -> true ; format('FAIL H2=~q~n', [H2]), halt(1) ),
    phrase(md_header(H3), `### Three`),
    ( H3 == h3("Three") -> true ; format('FAIL H3=~q~n', [H3]), halt(1) ),
    writeln('WAVE31_PASS').
""",
    )

    _add_bugfix(
        train, errs,
        task_id="w31_pl_tr_bug_trealla_agg_count_06",
        split="train",
        oss_repo="trealla-prolog/trealla",
        repo_files=[("library/aggregate.pl", "trealla_agg.pl")],
        bug_file="trealla_agg.pl",
        bug_old="sys_aggr_next(count, A, '', C) :- C is A+1.",
        bug_new="sys_aggr_next(count, A, '', C) :- C is A+2.",
        bug_description="sys_aggr_next/4 increments count by 2 per solution instead of 1",
        test_driver="""
:- use_module(trealla_agg, [aggregate_all/3]).
el(a). el(b). el(c).
main :-
    aggregate_all(count, el(_), C),
    ( C == 3 -> true ; format('FAIL C=~q~n', [C]), halt(1) ),
    writeln('WAVE31_PASS').
""",
    )

    _add_bugfix(
        train, errs,
        task_id="w31_pl_tr_bug_md_line_indent_10",
        split="train",
        oss_repo="rla/prolog-markdown",
        repo_files=[("prolog/md/md_line.pl", "md_line.pl")],
        bug_file="md_line.pl",
        bug_old='indent --> "\\t".\nindent --> "    ".',
        bug_new='indent --> "\\t".\nindent --> "  ".',
        bug_description="indent//0 accepts 2 spaces instead of the standard 4-space Markdown indent",
        test_driver="""
:- use_module(md_line).
main :-
    ( phrase(indent, `    `) -> true ; writeln('FAIL 4 spaces'), halt(1) ),
    ( \\+ phrase(indent, `  `) -> true ; writeln('FAIL 2 spaces accepted'), halt(1) ),
    writeln('WAVE31_PASS').
""",
    )

    _add_bugfix(
        train, errs,
        task_id="w31_pl_tr_bug_md_escape_code_11",
        split="train",
        oss_repo="rla/prolog-markdown",
        repo_files=[("prolog/md/md_escape.pl", "md_escape.pl")],
        bug_file="md_escape.pl",
        bug_old="md_escaped_code(0'*).\nmd_escaped_code(0'_).",
        bug_new="md_escaped_code(0'*).",
        bug_description="md_escaped_code/1 drops underscore `_`, failing to unescape `\\_` sequences",
        test_driver=r"""
:- use_module(md_escape).
main :-
    phrase(md_escaped_string(C), `foo\\_bar\\*baz`),
    string_codes(S, C),
    ( S == "foo_bar*baz" -> true ; format('FAIL S=~q~n', [S]), halt(1) ),
    writeln('WAVE31_PASS').
""",
    )

    _add_exec(
        train, errs,
        task_id="w31_pl_tr_trealla_file_io_07",
        split="train",
        oss_repo="trealla-prolog/trealla",
        repo_files=[("library/aggregate.pl", "trealla_agg.pl")],
        extra_input_files={
            "temps.txt": "12\n-4\n19\n7\n23\n-1\n"
        },
        watch_files=["stats.txt"],
        driver_code="""
:- use_module(trealla_agg, [aggregate_all/3]).
:- use_module(library(readutil)).
:- use_module(library(http/json)).
:- dynamic temp/1.
read_nums(S) :-
    read_line_to_string(S, L),
    ( L == end_of_file -> true
    ; L == "" -> read_nums(S)
    ; number_string(N, L), assertz(temp(N)), read_nums(S)
    ).
main :-
    open('temps.txt', read, In), read_nums(In), close(In),
    aggregate_all((count, sum(T), min(T), max(T)), temp(T), (Cnt, Sum, Mn, Mx)),
    aggregate_all(count, (temp(T), T < 0), NegCnt),
    open('stats.txt', write, Out),
    format(Out, 'min=~d max=~d sum=~d~n', [Mn, Mx, Sum]),
    close(Out),
    json_write_dict(current_output, _{count: Cnt, sum: Sum, min: Mn, max: Mx, neg_count: NegCnt}, [width(0)]),
    nl.
""",
        schema_description=(
            'JSON object with keys `"exit_code"` (int), `"result"` (object with integer keys '
            '`"count"`, `"sum"`, `"min"`, `"max"`, `"neg_count"`), and `"final_files"` (object with `"stats.txt"`).'
        ),
        summary_note="Reads temperatures from `temps.txt`, computes min/max/sum/count via Trealla `aggregate_all/3`, and writes `stats.txt`.",
    )

    _add_exec(
        train, errs,
        task_id="w31_pl_tr_swipl_clpfd_state_16",
        split="train",
        oss_repo="SWI-Prolog/swipl-devel",
        repo_files=[("library/ugraphs.pl", "ugraphs_oss.pl")],
        driver_code="""
:- use_module(ugraphs_oss).
:- use_module(library(http/json)).
% Water-jug / state-space BFS over ugraph transitions
move(s(A,B), s(3,B)) :- A < 3.
move(s(A,B), s(A,5)) :- B < 5.
move(s(A,B), s(0,B)) :- A > 0.
move(s(A,B), s(A,0)) :- B > 0.
move(s(A,B), s(A2,B2)) :- A > 0, B < 5, T is min(A, 5-B), A2 is A-T, B2 is B+T.
move(s(A,B), s(A2,B2)) :- B > 0, A < 3, T is min(B, 3-A), B2 is B-T, A2 is A+T.
bfs([[s(A,4)|Path]|_], _, Steps) :- !, length(Path, Steps), integer(A).
bfs([[Cur|Path]|Q], Vis, Steps) :-
    findall([N,Cur|Path], (move(Cur, N), \\+ memberchk(N, Vis)), Nexts),
    maplist([[H|_], H]>>true, Nexts, NewNodes),
    append(Vis, NewNodes, Vis2),
    append(Q, Nexts, Q2),
    bfs(Q2, Vis2, Steps).
main :-
    bfs([[s(0,0)]], [s(0,0)], MinSteps),
    vertices_edges_to_ugraph([s0,s1,s2], [s0-s1, s1-s2], G),
    reachable(s0, G, R),
    length(R, RL),
    json_write_dict(current_output, _{jug_min_steps: MinSteps, graph_reach_len: RL}, [width(0)]),
    nl.
""",
        schema_description=(
            'JSON object with keys `"exit_code"` (int) and `"result"` (object with integer keys '
            '`"jug_min_steps"` and `"graph_reach_len"`).'
        ),
        summary_note="Runs BFS state-space planning for the 3L/5L -> 4L water-jug problem alongside `ugraphs`.",
    )

    _add_exec(
        train, errs,
        task_id="w31_pl_tr_listutil_iterate_06",
        split="train",
        oss_repo="mndrix/list_util",
        repo_files=[
            ("prolog/nblist.pl", "nblist.pl"),
            ("prolog/lines.pl", "lines.pl"),
            ("prolog/lazy_findall.pl", "lazy_findall.pl"),
            ("prolog/list_util.pl", "list_util.pl"),
        ],
        driver_code="""
:- use_module(list_util).
:- use_module(library(http/json)).
step(X, X, Y) :- Y is X * 2 + 1.
main :-
    iterate(step, 1, Seq),
    take(5, Seq, First5),
    cycle([a, b, c], Cyc),
    take(7, Cyc, Cyc7),
    json_write_dict(current_output, _{first5: First5, cyc7: Cyc7}, [width(0)]),
    nl.
""",
        schema_description=(
            'JSON object with keys `"exit_code"` (int) and `"result"` (object with `"first5"` '
            '(list of 5 ints) and `"cyc7"` (list of 7 strings)).'
        ),
        summary_note="Traces lazy infinite `iterate/3` and `cycle/2` combined with `take/3` in `mndrix/list_util`.",
    )

    _add_exec(
        train, errs,
        task_id="w31_pl_tr_pnotes_count_holes_06",
        split="train",
        oss_repo="dtonhofer/prolog_notes",
        repo_files=[("code/heavycarbon/utils/in_prefix.pl", "in_prefix.pl")],
        driver_code="""
:- use_module(in_prefix).
:- use_module(library(http/json)).
main :-
    Opts = [color(red), size(10), fallback, color(blue)],
    ( in_prefix_with_stoplist(color(red), [fallback], Opts) -> Before = true ; Before = false ),
    ( in_prefix_with_stoplist(color(blue), [fallback], Opts) -> After = true ; After = false ),
    ( in_prefix(color(blue), Opts) -> Anywhere = true ; Anywhere = false ),
    json_write_dict(current_output, _{before: Before, after: After, anywhere: Anywhere}, [width(0)]),
    nl.
""",
        schema_description=(
            'JSON object with keys `"exit_code"` (int) and `"result"` (object with boolean keys '
            '`"before"`, `"after"`, `"anywhere"`).'
        ),
        summary_note="Demonstrates option-list barrier semantics of `in_prefix_with_stoplist/3`.",
    )

    # =========================================================================
    # EVAL REPO 1: rla/simple-template (MIT) — Disjoint from ALL train repos!
    # =========================================================================
    _add_exec(
        ev, errs,
        task_id="w31_pl_ev_st_escape_io_01",
        split="eval",
        oss_repo="rla/simple-template",
        repo_files=[("prolog/st/st_escape.pl", "st_escape.pl")],
        watch_files=["out.html"],
        driver_code=r"""
:- use_module(st_escape).
:- use_module(library(http/json)).
main :-
    open('out.html', write, S),
    write(S, '<p>'),
    st_write_escape(S, "<script>alert('x' & \"y\")</script>"),
    write(S, '</p>'),
    close(S),
    with_output_to(string(S2), st_write_escape(current_output, 404)),
    json_write_dict(current_output, _{num_escaped: S2}, [width(0)]),
    nl.
""",
        schema_description=(
            'JSON object with keys `"exit_code"` (int), `"result"` (object with `"num_escaped"` (string)), '
            'and `"final_files"` (object with key `"out.html"` mapping to exact HTML string).'
        ),
        summary_note="Escapes HTML special chars directly to `out.html` via `rla/simple-template` `st_write_escape/2`.",
    )

    _add_exec(
        ev, errs,
        task_id="w31_pl_ev_st_white_02",
        split="eval",
        oss_repo="rla/simple-template",
        repo_files=[("prolog/st/st_white.pl", "st_white.pl")],
        driver_code="""
:- use_module(st_white).
:- use_module(library(http/json)).
main :-
    st_strip_indent(`line1  \\n   \\n   line2\\r\\n\\t line3`, Out),
    string_codes(S, Out),
    json_write_dict(current_output, _{stripped: S}, [width(0)]),
    nl.
""",
        schema_description=(
            'JSON object with keys `"exit_code"` (int) and `"result"` (object with key `"stripped"` (string)).'
        ),
        summary_note="Traces DCG indent stripping and newline collapsing in `rla/simple-template` `st_white.pl`.",
    )

    _add_bugfix(
        ev, errs,
        task_id="w31_pl_ev_bug_st_escape_01",
        split="eval",
        oss_repo="rla/simple-template",
        repo_files=[("prolog/st/st_escape.pl", "st_escape.pl")],
        bug_file="st_escape.pl",
        bug_old="st_write_codes([0'&|Codes], Stream):- !,\n    write(Stream, '&amp;'),\n    st_write_codes(Codes, Stream).",
        bug_new="st_write_codes([0'&|Codes], Stream):- !,\n    write(Stream, '&'),\n    st_write_codes(Codes, Stream).",
        bug_description="st_write_codes/2 writes raw `&` instead of `&amp;`",
        test_driver="""
:- use_module(st_escape).
main :-
    with_output_to(string(S), st_write_escape(current_output, "a & b < c")),
    ( S == "a &amp; b &lt; c" -> true ; format('FAIL S=~q~n', [S]), halt(1) ),
    writeln('WAVE31_PASS').
""",
    )

    _add_bugfix(
        ev, errs,
        task_id="w31_pl_ev_bug_st_white_02",
        split="eval",
        oss_repo="rla/simple-template",
        repo_files=[("prolog/st/st_white.pl", "st_white.pl")],
        bug_file="st_white.pl",
        bug_old='collapse([0\'\\n|Codes]) -->\n    line_ends, !, collapse(Codes).',
        bug_new='collapse([0\'\\n,0\'\\n|Codes]) -->\n    line_ends, !, collapse(Codes).',
        bug_description="collapse//1 emits double newlines instead of collapsing consecutive line ends to a single newline",
        test_driver="""
:- use_module(st_white).
main :-
    st_strip_indent(`a\\n\\n  b`, Out),
    string_codes(S, Out),
    ( S == "a\\nb" -> true ; format('FAIL S=~q~n', [S]), halt(1) ),
    writeln('WAVE31_PASS').
""",
    )

    # =========================================================================
    # EVAL REPO 2: rla/sort-dict (MIT) — Disjoint from ALL train repos!
    # =========================================================================
    _add_exec(
        ev, errs,
        task_id="w31_pl_ev_sort_dict_03",
        split="eval",
        oss_repo="rla/sort-dict",
        repo_files=[("prolog/sort_dict.pl", "sort_dict.pl")],
        driver_code="""
:- use_module(sort_dict).
:- use_module(library(http/json)).
main :-
    Rows = [row{id: 3, score: 80}, row{id: 1, score: 95}, row{id: 2, score: 70}],
    sort_dict(id, asc, Rows, ById),
    sort_dict(score, desc, Rows, ByScore),
    maplist([D, I]>>get_dict(id, D, I), ById, IdsAsc),
    maplist([D, I]>>get_dict(id, D, I), ByScore, IdsByScore),
    json_write_dict(current_output, _{ids_asc: IdsAsc, ids_by_score_desc: IdsByScore}, [width(0)]),
    nl.
""",
        schema_description=(
            'JSON object with keys `"exit_code"` (int) and `"result"` (object with keys '
            '`"ids_asc"` (list of 3 ints) and `"ids_by_score_desc"` (list of 3 ints)).'
        ),
        summary_note="Sorts SWI-Prolog dicts ascending by `id` and descending by `score` using `rla/sort-dict`.",
    )

    _add_bugfix(
        ev, errs,
        task_id="w31_pl_ev_bug_sort_dict_03",
        split="eval",
        oss_repo="rla/sort-dict",
        repo_files=[("prolog/sort_dict.pl", "sort_dict.pl")],
        bug_file="sort_dict.pl",
        bug_old="desc(Key, Result, Dict1, Dict2):-\n    Value1 = Dict1.Key,\n    Value2 = Dict2.Key,\n    (   Value2 < Value1\n    ->  Result = (<)\n    ;   Result = (>)).",
        bug_new="desc(Key, Result, Dict1, Dict2):-\n    Value1 = Dict1.Key,\n    Value2 = Dict2.Key,\n    (   Value1 < Value2\n    ->  Result = (<)\n    ;   Result = (>)).",
        bug_description="desc/4 compares `Value1 < Value2` instead of `Value2 < Value1`, sorting ascending instead of descending",
        test_driver="""
:- use_module(sort_dict).
main :-
    Rows = [rec{k: 2}, rec{k: 5}, rec{k: 1}],
    sort_dict(k, desc, Rows, Sorted),
    maplist([D, V]>>get_dict(k, D, V), Sorted, Ks),
    ( Ks == [5, 2, 1] -> true ; format('FAIL Ks=~q~n', [Ks]), halt(1) ),
    writeln('WAVE31_PASS').
""",
    )

    # =========================================================================
    # EVAL REPO 3: mthom/scryer-prolog (BSD-3-Clause) — Disjoint from train!
    # =========================================================================
    _add_exec(
        ev, errs,
        task_id="w31_pl_ev_scryer_queues_04",
        split="eval",
        oss_repo="mthom/scryer-prolog",
        repo_files=[("src/lib/queues.pl", "scryer_queues.pl")],
        driver_code="""
:- use_module(scryer_queues).
:- use_module(library(http/json)).
main :-
    queue(Q0),
    queue_last_list([a, b, c], Q0, Q1),
    queue_head(z, Q1, Q2),
    queue_head(Popped, Q3, Q2),
    queue_last(d, Q3, Q4),
    list_queue(FinalList, Q4),
    queue_length(Q4, Len),
    json_write_dict(current_output, _{popped: Popped, final_list: FinalList, length: Len}, [width(0)]),
    nl.
""",
        schema_description=(
            'JSON object with keys `"exit_code"` (int) and `"result"` (object with `"popped"` (string), '
            '`"final_list"` (list of 4 strings), `"length"` (int)).'
        ),
        summary_note="Exercises O(1) difference-list queue enqueue/dequeue/length in Scryer Prolog `queues.pl`.",
    )

    _add_exec(
        ev, errs,
        task_id="w31_pl_ev_scryer_pairs_05",
        split="eval",
        oss_repo="mthom/scryer-prolog",
        repo_files=[("src/lib/pairs.pl", "scryer_pairs.pl")],
        driver_code="""
:- use_module(scryer_pairs).
:- use_module(library(http/json)).
bucket(X, B) :- B is X // 10.
main :-
    Vs = [12, 18, 21, 27, 29],
    map_list_to_pairs(bucket, Vs, Ps),
    group_pairs_by_key(Ps, Grouped),
    pairs_keys(Ps, Ks),
    maplist([K-L, _{bucket: K, vals: L}]>>true, Grouped, GJson),
    json_write_dict(current_output, _{keys: Ks, grouped: GJson}, [width(0)]),
    nl.
""",
        schema_description=(
            'JSON object with keys `"exit_code"` (int) and `"result"` (object with `"keys"` (list of 5 ints) '
            'and `"grouped"` (list of objects with `"bucket"` (int) and `"vals"` (list of ints))).'
        ),
        summary_note="Maps integers to tens buckets and groups consecutive runs via Scryer `pairs.pl`.",
    )

    _add_bugfix(
        ev, errs,
        task_id="w31_pl_ev_bug_scryer_queues_04",
        split="eval",
        oss_repo="mthom/scryer-prolog",
        repo_files=[("src/lib/queues.pl", "scryer_queues.pl")],
        bug_file="scryer_queues.pl",
        bug_old="queue_length(s(N), [_|Front], Back, L0, Length) :-\n    L1 is L0 + 1,\n    queue_length(N, Front, Back, L1, Length).",
        bug_new="queue_length(s(N), [_|Front], Back, L0, Length) :-\n    L1 is L0 + 2,\n    queue_length(N, Front, Back, L1, Length).",
        bug_description="queue_length/5 increments the length accumulator by 2 instead of 1 per Peano step",
        test_driver="""
:- use_module(scryer_queues).
main :-
    list_queue([a, b, c, d], Q),
    queue_length(Q, Len),
    ( Len == 4 -> true ; format('FAIL Len=~q~n', [Len]), halt(1) ),
    writeln('WAVE31_PASS').
""",
    )

    _add_bugfix(
        ev, errs,
        task_id="w31_pl_ev_bug_scryer_pairs_05",
        split="eval",
        oss_repo="mthom/scryer-prolog",
        repo_files=[("src/lib/pairs.pl", "scryer_pairs.pl")],
        bug_file="scryer_pairs.pl",
        bug_old="same_key(K0, [K1-V|KVs0], [V|Vs], KVs) :-\n        K0 == K1, !,\n        same_key(K0, KVs0, Vs, KVs).",
        bug_new="same_key(K0, [K1-V|KVs0], [V|Vs], KVs) :-\n        K0 \\== K1, !,\n        same_key(K0, KVs0, Vs, KVs).",
        bug_description="same_key/4 checks K0 \\== K1 instead of K0 == K1, grouping mismatched keys together",
        test_driver="""
:- use_module(scryer_pairs).
main :-
    group_pairs_by_key([a-1, a-2, b-3, b-4, c-5], G),
    ( G == [a-[1,2], b-[3,4], c-[5]] -> true ; format('FAIL G=~q~n', [G]), halt(1) ),
    writeln('WAVE31_PASS').
""",
    )

    return train, ev, errs
