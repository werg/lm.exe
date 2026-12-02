#!/usr/bin/env python3
"""Wave 38 SWI-Prolog real-OSS task specifications (44 train + 10 eval).

Covers DCGs, CLP(FD) constraint solving (`library(clpfd)`, `automaton/3`, `automaton/8`),
unification & meta-interpreters (microKanren, Metagol ILP, EDCG term-expansion, `rdet`),
graph/search/planning (paths, cycles, spanning trees, Huffman/Gray codes, robot & FWGC
planning), property shrinking, and real CSV/JSON/YAML/SMT-LIB/text file I/O (`open/3`,
`read_string/3`, `write/2`, `watch_files`, `initial_input_files`) across 16 strictly
disjoint permissive-licensed OSS repositories (11 train, 5 eval), verified live with `swipl`.
"""

from __future__ import annotations

from typing import Any

from wave38_prolog_functional_rtl_jq import (
    build_bugfix_row,
    build_exec_row,
    read_repo_file,
    strict_json_loads,
)


def _pl_json_extractor(watch_files: list[str] | None = None):
    def _extract(res: dict[str, Any]) -> dict[str, Any]:
        lines = [ln.strip() for ln in res["stdout"].splitlines() if ln.strip()]
        if not lines:
            raise RuntimeError("Empty SWI-Prolog stdout")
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
    swipl_flags: list[str] | None = None,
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
            "timeout_s": 20,
        }
        if swipl_flags:
            run_cfg["swipl_flags"] = list(swipl_flags)
            fstr = " ".join(swipl_flags)
            run_cfg["display_cmd"] = (
                f'swipl -q -f none {fstr} -s driver.pl -g "(main -> halt(0) ; halt(1))" -t "halt(1)"'
            )
        row = build_exec_row(
            task_id=task_id,
            split=split,
            language="prolog",
            oss_repo=oss_repo,
            oss_files=oss_list,
            workspace_files=ws,
            run_config=run_cfg,
            schema_description=schema_description,
            expected_builder=_pl_json_extractor(watch_files),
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
    swipl_flags: list[str] | None = None,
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
            "timeout_s": 20,
        }
        if swipl_flags:
            run_cfg["swipl_flags"] = list(swipl_flags)
            fstr = " ".join(swipl_flags)
            run_cfg["display_cmd"] = (
                f'swipl -q -f none {fstr} -s test_driver.pl -g "(main -> halt(0) ; halt(1))" -t "halt(1)"'
            )
        row = build_bugfix_row(
            task_id=task_id,
            split=split,
            language="prolog",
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


def build_prolog_rows() -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, str]]]:
    train_rows: list[dict[str, Any]] = []
    eval_rows: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []

    # =========================================================================
    # TRAIN REPO 1: rla/prolog-yamltiny (MIT)
    # =========================================================================
    _add_exec(
        train_rows,
        errors,
        task_id="w38_prolog_train_yamltiny_file_read_exec",
        split="train",
        oss_repo="rla/prolog-yamltiny",
        repo_files=[("src/yamltiny.pl", "yamltiny.pl")],
        subtopic="dcg_yaml_file_io",
        swipl_flags=["--traditional"],
        extra_input_files={
            "config.yaml": (
                "# service metadata\n"
                "service: indexer\n"
                "ports:\n"
                "- 8080\n"
                "- 9090\n"
                "env:\n"
                "  mode: prod # active\n"
                "  region: eu\n"
                "---\n"
                "- alpha\n"
                "- beta\n"
            ),
        },
        watch_files=["parsed_summary.txt"],
        driver_code=r"""
:- use_module(yamltiny).
:- use_module(library(http/json)).

main :-
    yamltiny_read('config.yaml', Docs),
    length(Docs, DocCount),
    Docs = [hash(H1), array(Doc2Items)],
    memberchk(service-Service, H1),
    memberchk(ports-array(Ports), H1),
    memberchk(env-hash(EnvH), H1),
    memberchk(mode-Mode, EnvH),
    memberchk(region-Region, EnvH),
    open('parsed_summary.txt', write, S),
    format(S, 'service=~w mode=~w region=~w~n', [Service, Mode, Region]),
    close(S),
    json_write_dict(current_output, _{
        doc_count: DocCount,
        service: Service,
        ports: Ports,
        mode: Mode,
        region: Region,
        doc2_items: Doc2Items
    }, [width(0)]),
    nl.
""",
        schema_description=(
            'JSON object with integer `"doc_count"`, strings `"service"`, `"mode"`, `"region"`, '
            'string lists `"ports"` and `"doc2_items"`, plus `"final_files"` containing `"parsed_summary.txt"`.'
        ),
    )

    _add_exec(
        train_rows,
        errors,
        task_id="w38_prolog_train_yamltiny_lex_exec",
        split="train",
        oss_repo="rla/prolog-yamltiny",
        repo_files=[("src/yamltiny.pl", "yamltiny.pl")],
        subtopic="dcg_indentation_lexer",
        swipl_flags=["--traditional"],
        driver_code=r"""
:- use_module(yamltiny).
:- use_module(library(http/json)).

tok_dict(line(Indent, Codes, LineNo), _{indent: Indent, text: Txt, line: LineNo}) :-
    string_codes(Txt, Codes).

main :-
    yamltiny_lex("root:\n  child: 1 # note\n\n    leaf: ok  \n# full comment\ntail: done", Tokens),
    maplist(tok_dict, Tokens, Dicts),
    length(Dicts, N),
    json_write_dict(current_output, _{token_count: N, tokens: Dicts}, [width(0)]),
    nl.
""",
        schema_description=(
            'JSON object with integer `"token_count"` and list `"tokens"` of objects '
            '`{"indent": int, "text": str, "line": int}` produced by `yamltiny_lex/2`.'
        ),
    )

    _add_bugfix(
        train_rows,
        errors,
        task_id="w38_prolog_train_yamltiny_comment_bugfix",
        split="train",
        oss_repo="rla/prolog-yamltiny",
        repo_files=[("src/yamltiny.pl", "yamltiny.pl")],
        bug_file="yamltiny.pl",
        bug_old="    nth0(Pos, Text, 35),",
        bug_new="    nth0(Pos, Text, 59),",
        subtopic="dcg_comment_stripping",
        swipl_flags=["--traditional"],
        test_driver=r"""
:- use_module(yamltiny).

check(Goal, Msg) :-
    (   call(Goal)
    ->  true
    ;   format('FAIL: ~w~n', [Msg]),
        halt(1)
    ).

main :-
    yamltiny_lex("key: val # comment\n# only comment\nnext: ok", Tokens),
    check(Tokens = [line(0, "key: val", 1), line(0, "next: ok", 3)], lex_comments),
    yamltiny_parse("a: 1 # trailing\nb: 2\n", [hash(H)]),
    check(H == [a-'1', b-'2'], parsed_hash),
    writeln('WAVE38_PASS').
""",
    )

    _add_bugfix(
        train_rows,
        errors,
        task_id="w38_prolog_train_yamltiny_indent_bugfix",
        split="train",
        oss_repo="rla/prolog-yamltiny",
        repo_files=[("src/yamltiny.pl", "yamltiny.pl")],
        bug_file="yamltiny.pl",
        bug_old="    { Indent is OldIndent + 1 }.",
        bug_new="    { Indent is OldIndent + 2 }.",
        subtopic="dcg_indentation_counting",
        swipl_flags=["--traditional"],
        test_driver=r"""
:- use_module(yamltiny).

check(Goal, Msg) :-
    (   call(Goal)
    ->  true
    ;   format('FAIL: ~w~n', [Msg]),
        halt(1)
    ).

main :-
    yamltiny_lex("a:\n  b: 1\n    c: 2", Tokens),
    check(Tokens = [line(0, "a:", 1), line(2, "b: 1", 2), line(4, "c: 2", 3)], indent_counts),
    yamltiny_parse("root:\n  x: 10\n  y: 20\n", [hash([root-hash(Inner)])]),
    check(Inner == [x-'10', y-'20'], inner_hash),
    writeln('WAVE38_PASS').
""",
    )

    # =========================================================================
    # TRAIN REPO 2: rla/alternative-router (MIT)
    # =========================================================================
    _add_exec(
        train_rows,
        errors,
        task_id="w38_prolog_train_arouter_dispatch_exec",
        split="train",
        oss_repo="rla/alternative-router",
        repo_files=[("prolog/arouter.pl", "arouter.pl")],
        subtopic="http_route_unification_and_hooks",
        driver_code=r"""
:- use_module(arouter).
:- use_module(library(http/json)).

:- dynamic log_event/1.

auth_before(Goal) :-
    assertz(log_event('before:auth')),
    call(Goal).

handle_root :- assertz(log_event('root')).
handle_user(Id) :- format(atom(E), 'user:~w', [Id]), assertz(log_event(E)).
handle_item(Cat, Id) :- format(atom(E), 'item:~w:~w', [Cat, Id]), assertz(log_event(E)).
handle_post(Name) :- format(atom(E), 'post:~w', [Name]), assertz(log_event(E)).

:- route_get(/, handle_root).
:- route_get(users/Id, auth_before, handle_user(Id)).
:- route_get(shop/Cat/items/Id, handle_item(Cat, Id)).
:- route_post(items/Name, handle_post(Name)).

main :-
    route([method(get), path('/')]),
    route([method(get), path('/users/42')]),
    route([method(get), path('/shop/books/items/99')]),
    route([method(post), path('/items/widget')]),
    ( route([method(delete), path('/users/42')]) -> DelMatched = true ; DelMatched = false ),
    path_to_route('/api/v1/status', RouteTerm),
    term_string(RouteTerm, RouteStr),
    findall(E, log_event(E), Events),
    json_write_dict(current_output, _{
        events: Events,
        delete_matched: DelMatched,
        parsed_route: RouteStr
    }, [width(0)]),
    nl.
""",
        schema_description=(
            'JSON object with string list `"events"` (ordered handler and before-hook events), '
            'boolean `"delete_matched"`, and string `"parsed_route"` (`term_string` of `path_to_route`).'
        ),
    )

    _add_exec(
        train_rows,
        errors,
        task_id="w38_prolog_train_arouter_file_requests_exec",
        split="train",
        oss_repo="rla/alternative-router",
        repo_files=[("prolog/arouter.pl", "arouter.pl")],
        subtopic="file_io_http_request_replay",
        extra_input_files={
            "requests.csv": (
                "get,/health\n"
                "get,/docs/prolog\n"
                "put,/docs/prolog\n"
                "delete,/docs/old\n"
                "get,/unknown/path\n"
            ),
        },
        watch_files=["access.log"],
        driver_code=r"""
:- use_module(arouter).
:- use_module(library(readutil)).
:- use_module(library(http/json)).

:- dynamic out_line/1.

on_health :- assertz(out_line('200:health')).
on_get_doc(Slug) :- format(atom(L), '200:get:~w', [Slug]), assertz(out_line(L)).
on_put_doc(Slug) :- format(atom(L), '201:put:~w', [Slug]), assertz(out_line(L)).
on_del_doc(Slug) :- format(atom(L), '204:del:~w', [Slug]), assertz(out_line(L)).

:- route_get(health, on_health).
:- route_get(docs/Slug, on_get_doc(Slug)).
:- route_put(docs/Slug, on_put_doc(Slug)).
:- route_del(docs/Slug, on_del_doc(Slug)).

dispatch_line("", Acc, Acc) :- !.
dispatch_line(Line, Acc0, Acc) :-
    split_string(Line, ",", "", [MStr, PStr]),
    atom_string(Method, MStr),
    atom_string(Path, PStr),
    (   route([method(Method), path(Path)])
    ->  Acc is Acc0 + 1
    ;   format(atom(L), '404:~w:~w', [Method, Path]),
        assertz(out_line(L)),
        Acc = Acc0
    ).

main :-
    read_file_to_string('requests.csv', Raw, []),
    split_string(Raw, "\n", "\r", Lines),
    foldl(dispatch_line, Lines, 0, Matched),
    findall(L, out_line(L), Logs),
    open('access.log', write, S),
    forall(member(L, Logs), (write(S, L), nl(S))),
    close(S),
    length(Logs, Total),
    json_write_dict(current_output, _{matched: Matched, total: Total, logs: Logs}, [width(0)]),
    nl.
""",
        schema_description=(
            'JSON object with integers `"matched"` and `"total"`, string list `"logs"`, and '
            '`"final_files"` containing `"access.log"`.'
        ),
    )

    _add_bugfix(
        train_rows,
        errors,
        task_id="w38_prolog_train_arouter_match_bugfix",
        split="train",
        oss_repo="rla/alternative-router",
        repo_files=[("prolog/arouter.pl", "arouter.pl")],
        bug_file="arouter.pl",
        bug_old="    route_path_match(LeftRoute, LeftPath),\n    route_path_match(RightRoute, RightPath).",
        bug_new="    route_path_match(LeftRoute, RightPath),\n    route_path_match(RightRoute, LeftPath).",
        subtopic="path_term_unification",
        test_driver=r"""
:- use_module(arouter).
:- dynamic hit/1.

h_item(Cat, Id) :- assertz(hit(Cat-Id)).
:- route_get(shop/Cat/Id, h_item(Cat, Id)).

main :-
    (   route([method(get), path('/shop/tools/77')]),
        hit(tools-'77')
    ->  writeln('WAVE38_PASS')
    ;   findall(X, hit(X), Hits),
        format('FAIL: hits=~w~n', [Hits]),
        halt(1)
    ).
""",
    )

    _add_bugfix(
        train_rows,
        errors,
        task_id="w38_prolog_train_arouter_replace_bugfix",
        split="train",
        oss_repo="rla/alternative-router",
        repo_files=[("prolog/arouter.pl", "arouter.pl")],
        bug_file="arouter.pl",
        bug_old="route_route_match(Var1, Var2):-\n    var(Var1),\n    var(Var2), !.",
        bug_new="route_route_match(Var1, Var2):-\n    var(Var1),\n    nonvar(Var2), !.",
        subtopic="route_deduplication_meta_predicates",
        test_driver=r"""
:- use_module(arouter).
:- dynamic seen/1.

h1(X) :- assertz(seen(old-X)).
h2(X) :- assertz(seen(new-X)).

main :-
    route_get(users/Id, h1(Id)),
    route_get(users/OtherId, h2(OtherId)),
    findall(R, route(get, R, _, _), Routes),
    length(Routes, N),
    route([method(get), path('/users/abc')]),
    findall(S, seen(S), Seen),
    (   N =:= 1, Seen == [new-abc]
    ->  writeln('WAVE38_PASS')
    ;   format('FAIL: count=~w seen=~w~n', [N, Seen]),
        halt(1)
    ).
""",
    )

    # =========================================================================
    # TRAIN REPO 3: rla/dict-schema (MIT)
    # =========================================================================
    _add_exec(
        train_rows,
        errors,
        task_id="w38_prolog_train_dictschema_nested_exec",
        split="train",
        oss_repo="rla/dict-schema",
        repo_files=[("prolog/dict_schema.pl", "dict_schema.pl")],
        subtopic="dict_schema_validation_coercion",
        driver_code=r"""
:- use_module(dict_schema).
:- use_module(library(http/json)).

main :-
    register_schema(tag_list, _{
        type: list,
        min_length: 1,
        max_length: 3,
        items: _{ type: atom }
    }),
    Schema = _{
        type: dict,
        keys: _{
            name: _{ type: string, min_length: 2 },
            age: _{ type: integer, min: 0, max: 120 },
            tags: tag_list
        },
        optional: [nickname]
    },
    convert(_{ name: alice, age: 31, tags: ["prolog", "logic"] }, Schema, OutOk, ErrsOk),
    convert(_{ name: "a", age: 150, tags: [] }, Schema, _OutBad, ErrsBad),
    length(ErrsOk, OkErrLen),
    length(ErrsBad, BadErrLen),
    json_write_dict(current_output, _{
        ok_errors: OkErrLen,
        out_name: OutOk.name,
        out_age: OutOk.age,
        out_tags: OutOk.tags,
        bad_error_count: BadErrLen
    }, [width(0)]),
    nl.
""",
        schema_description=(
            'JSON object with integer `"ok_errors"`, string `"out_name"`, integer `"out_age"`, '
            'string list `"out_tags"`, and integer `"bad_error_count"`.'
        ),
    )

    _add_exec(
        train_rows,
        errors,
        task_id="w38_prolog_train_dictschema_json_file_io_exec",
        split="train",
        oss_repo="rla/dict-schema",
        repo_files=[("prolog/dict_schema.pl", "dict_schema.pl")],
        subtopic="json_file_io_batch_validation",
        extra_input_files={
            "records.json": (
                '[{"id": 1, "role": "admin", "scores": [10, 20]},'
                '{"id": 2, "role": "user", "scores": [5]},'
                '{"id": -3, "role": "guest", "scores": [1, 2, 3, 4]}]'
            ),
        },
        watch_files=["validation_report.json"],
        driver_code=r"""
:- use_module(dict_schema).
:- use_module(library(http/json)).

check_rec(Schema, Rec, _{id: Rec.id, valid: Valid, err_count: N}) :-
    convert(Rec, Schema, _Out, Errs),
    length(Errs, N),
    ( N =:= 0 -> Valid = true ; Valid = false ).

is_valid_rec(D) :- D.valid == true.

main :-
    open('records.json', read, In),
    json_read_dict(In, Records),
    close(In),
    Schema = _{
        type: dict,
        keys: _{
            id: _{ type: integer, min: 1 },
            role: _{ type: enum, values: [admin, user] },
            scores: _{ type: list, min_length: 1, max_length: 3, items: _{ type: integer } }
        }
    },
    maplist(check_rec(Schema), Records, Results),
    include(is_valid_rec, Results, ValidRecs),
    length(ValidRecs, ValidCount),
    Report = _{valid_count: ValidCount, results: Results},
    open('validation_report.json', write, Out),
    json_write_dict(Out, Report, [width(0)]),
    nl(Out),
    close(Out),
    json_write_dict(current_output, Report, [width(0)]),
    nl.
""",
        schema_description=(
            'JSON object with integer `"valid_count"`, list `"results"` of `{"id", "valid", "err_count"}` '
            'objects, and `"final_files"` containing `"validation_report.json"`.'
        ),
    )

    _add_bugfix(
        train_rows,
        errors,
        task_id="w38_prolog_train_dictschema_minlen_bugfix",
        split="train",
        oss_repo="rla/dict-schema",
        repo_files=[("prolog/dict_schema.pl", "dict_schema.pl")],
        bug_file="dict_schema.pl",
        bug_old="            Length < MinLength\n        ->  EOut = [min_length(Path, List, MinLength)|EIn]",
        bug_new="            Length =< MinLength\n        ->  EOut = [min_length(Path, List, MinLength)|EIn]",
        subtopic="boundary_condition_validation",
        test_driver=r"""
:- use_module(dict_schema).

check(Goal, Msg) :-
    ( call(Goal) -> true ; format('FAIL: ~w~n', [Msg]), halt(1) ).

main :-
    S = _{ type: list, min_length: 2, items: _{ type: integer } },
    convert([1, 2], S, Out1, Err1),
    check((Out1 == [1, 2], Err1 == []), exact_min_length_ok),
    convert([1, 2, 3], S, Out2, Err2),
    check((Out2 == [1, 2, 3], Err2 == []), above_min_length_ok),
    convert([1], S, _, Err3),
    check(Err3 \== [], below_min_length_err),
    writeln('WAVE38_PASS').
""",
    )

    _add_bugfix(
        train_rows,
        errors,
        task_id="w38_prolog_train_dictschema_maxlen_bugfix",
        split="train",
        oss_repo="rla/dict-schema",
        repo_files=[("prolog/dict_schema.pl", "dict_schema.pl")],
        bug_file="dict_schema.pl",
        bug_old="            Length > MaxLength\n        ->  EOut = [max_length(Path, List, MaxLength)|EIn]",
        bug_new="            Length >= MaxLength\n        ->  EOut = [max_length(Path, List, MaxLength)|EIn]",
        subtopic="boundary_condition_validation",
        test_driver=r"""
:- use_module(dict_schema).

check(Goal, Msg) :-
    ( call(Goal) -> true ; format('FAIL: ~w~n', [Msg]), halt(1) ).

main :-
    S = _{ type: list, max_length: 3, items: _{ type: atom } },
    convert([a, b, c], S, Out1, Err1),
    check((Out1 == [a, b, c], Err1 == []), exact_max_length_ok),
    convert([a, b], S, Out2, Err2),
    check((Out2 == [a, b], Err2 == []), below_max_length_ok),
    convert([a, b, c, d], S, _, Err3),
    check(Err3 \== [], above_max_length_err),
    writeln('WAVE38_PASS').
""",
    )

    # =========================================================================
    # TRAIN REPO 4: mndrix/microkanren-prolog (Unlicense)
    # =========================================================================
    _add_exec(
        train_rows,
        errors,
        task_id="w38_prolog_train_microkanren_unify_exec",
        split="train",
        oss_repo="mndrix/microkanren-prolog",
        repo_files=[("microkanren.pl", "microkanren.pl")],
        subtopic="microkanren_substitution_and_conj_disj",
        driver_code=r"""
:- consult(microkanren).
:- use_module(library(http/json)).

reify_var(V, state(Sub, _), Out) :-
    walk(V, Sub, W),
    (   W = A-B
    ->  reify_var(A, state(Sub, 0), RA),
        reify_var(B, state(Sub, 0), RB),
        Out = [RA, RB]
    ;   Out = W
    ).

main :-
    empty_state(S0),
    call_fresh(X,
        call_fresh(Y,
            conj(
                disj(unify(X, 1), unify(X, 2)),
                conj(
                    disj(unify(Y, 10), unify(Y, 20)),
                    unify(X-Y, A-B)
                )
            )
        ), S0, Stream),
    % Wait: construct a clean goal with bound fresh vars X, Y, Z
    call_fresh(P,
        call_fresh(Q,
            conj(
                disj(unify(P, 3), unify(P, 4)),
                disj(unify(Q, 30), unify(Q, 40))
            )
        ), S0, Str2),
    maplist([St, [RP, RQ]]>>(reify_var(P, St, RP), reify_var(Q, St, RQ)), Str2, Pairs),
    % Pair unification test: (U-V) with (7-U) => V walks to 7
    call_fresh(U,
        call_fresh(V,
            unify(U-V, 7-U)
        ), S0, [StPair]),
    reify_var(U, StPair, RU),
    reify_var(V, StPair, RV),
    length(Stream, S1Len),
    json_write_dict(current_output, _{
        stream1_len: S1Len,
        cartesian_pairs: Pairs,
        pair_u: RU,
        pair_v: RV
    }, [width(0)]),
    nl.
""",
        schema_description=(
            'JSON object with integer `"stream1_len"`, list of 2-element integer lists `"cartesian_pairs"` '
            '(ordered solutions of `conj(disj(P=3, P=4), disj(Q=30, Q=40))`), and integers `"pair_u"`, `"pair_v"`.'
        ),
    )

    _add_exec(
        train_rows,
        errors,
        task_id="w38_prolog_train_microkanren_streams_exec",
        split="train",
        oss_repo="mndrix/microkanren-prolog",
        repo_files=[
            ("microkanren.pl", "microkanren.pl"),
            ("examples.pl", "examples.pl"),
        ],
        subtopic="microkanren_lazy_streams",
        driver_code=r"""
:- consult(microkanren).
:- consult(examples).
:- use_module(library(http/json)).

walk_state(Var, state(Sub, _), Val) :- walk(Var, Sub, Val).

main :-
    empty_state(S0),
    call_fresh(X, fives(X), S0, [F1, F2, F3 | _]),
    maplist(walk_state(X), [F1, F2, F3], FiveVals),
    call_fresh(Y, sixes(Y), S0, [X1, X2 | _]),
    maplist(walk_state(Y), [X1, X2], SixVals),
    call_fresh(Z, five_or_six(Z), S0, FinStr),
    maplist(walk_state(Z), FinStr, FinVals),
    json_write_dict(current_output, _{
        fives_first3: FiveVals,
        sixes_first2: SixVals,
        five_or_six: FinVals
    }, [width(0)]),
    nl.
""",
        schema_description=(
            'JSON object with integer lists `"fives_first3"` (first 3 forced values of `fives/3`), '
            '`"sixes_first2"` (first 2 forced values of `sixes/3`), and `"five_or_six"` (`five_or_six/3`).'
        ),
    )

    _add_bugfix(
        train_rows,
        errors,
        task_id="w38_prolog_train_microkanren_walk_bugfix",
        split="train",
        oss_repo="mndrix/microkanren-prolog",
        repo_files=[("microkanren.pl", "microkanren.pl")],
        bug_file="microkanren.pl",
        bug_old="( U=var(_), memberchk(U-V0,Sub) -> walk(V0,Sub,V); V=U ).",
        bug_new="( U=var(_), memberchk(U-V0,Sub) -> V=V0; V=U ).",
        subtopic="transitive_substitution_walk",
        test_driver=r"""
:- consult(microkanren).

main :-
    Sub = [var(1)-var(2), var(2)-var(3), var(3)-42],
    walk(var(1), Sub, V1),
    empty_state(S0),
    call_fresh(X,
        call_fresh(Y,
            call_fresh(Z,
                conj(unify(X, Y), conj(unify(Y, Z), unify(Z, 99)))
            )
        ), S0, [state(Sub2, _)]),
    walk(X, Sub2, VX),
    (   V1 == 42, VX == 99
    ->  writeln('WAVE38_PASS')
    ;   format('FAIL: V1=~w VX=~w~n', [V1, VX]),
        halt(1)
    ).
""",
    )

    _add_bugfix(
        train_rows,
        errors,
        task_id="w38_prolog_train_microkanren_pair_bugfix",
        split="train",
        oss_repo="mndrix/microkanren-prolog",
        repo_files=[("microkanren.pl", "microkanren.pl")],
        bug_file="microkanren.pl",
        bug_old="unification_(Ua-Ub,Va-Vb,Sub0,Sub) :-\n    unification(Ua,Va,Sub0,Sub1),\n    unification(Ub,Vb,Sub1,Sub).",
        bug_new="unification_(Ua-Ub,Va-Vb,Sub0,Sub) :-\n    unification(Ua,Va,Sub0,_),\n    unification(Ub,Vb,Sub0,Sub).",
        subtopic="pair_unification_substitution_threading",
        test_driver=r"""
:- consult(microkanren).

main :-
    empty_state(S0),
    call_fresh(X,
        call_fresh(Y,
            unify(X-Y, 11-22)
        ), S0, [state(Sub1, _)]),
    walk(X, Sub1, VX),
    walk(Y, Sub1, VY),
    % Conflict check: X-X unified with 1-2 must fail (empty stream)
    call_fresh(Z, unify(Z-Z, 1-2), S0, StrConflict),
    (   VX == 11, VY == 22, StrConflict == []
    ->  writeln('WAVE38_PASS')
    ;   format('FAIL: VX=~w VY=~w conflict=~w~n', [VX, VY, StrConflict]),
        halt(1)
    ).
""",
    )

    # =========================================================================
    # TRAIN REPO 5: mndrix/dcg_util (Unlicense)
    # =========================================================================
    _add_exec(
        train_rows,
        errors,
        task_id="w38_prolog_train_dcgutil_combinators_exec",
        split="train",
        oss_repo="mndrix/dcg_util",
        repo_files=[("prolog/dcg_util.pl", "dcg_util.pl")],
        subtopic="clpfd_dcg_combinators",
        driver_code=r"""
:- use_module(dcg_util).
:- use_module(library(http/json)).

digit(D) --> [C], { C >= 0'0, C =< 0'9, D is C - 0'0 }.
letter(A) --> [C], { C >= 0'a, C =< 0'z, char_code(A, C) }.
comma --> ",".

main :-
    phrase(exactly(4, digit, D4), `2026`),
    phrase(at_least(2, letter, L5), `hello`),
    phrase(list(letter, comma, CsvLetters), `a,b,c,d`),
    findall(G, phrase((greedy(letter, G), greedy(digit, _)), `abc12`), GreedySolns),
    findall(G, phrase((generous(letter, G), greedy(letter, _)), `ab`), GenSolns),
    json_write_dict(current_output, _{
        exactly4: D4,
        at_least2: L5,
        csv_letters: CsvLetters,
        greedy_first: GreedySolns,
        generous_all: GenSolns
    }, [width(0)]),
    nl.
""",
        schema_description=(
            'JSON object with integer list `"exactly4"`, string lists `"at_least2"` and `"csv_letters"`, '
            'list of string lists `"greedy_first"` and `"generous_all"`.'
        ),
    )

    _add_exec(
        train_rows,
        errors,
        task_id="w38_prolog_train_dcgutil_csv_file_io_exec",
        split="train",
        oss_repo="mndrix/dcg_util",
        repo_files=[("prolog/dcg_util.pl", "dcg_util.pl")],
        subtopic="dcg_csv_file_io",
        extra_input_files={
            "rows.csv": "10,20,30\n5,15,25,35\n7,8\n",
        },
        watch_files=["row_sums.txt"],
        driver_code=r"""
:- use_module(dcg_util).
:- use_module(library(readutil)).
:- use_module(library(http/json)).

digit_c(C) --> [C], { C >= 0'0, C =< 0'9 }.
uint(N) --> at_least(1, digit_c, Cs), { number_codes(N, Cs) }.
comma --> ",".
csv_line(Nums) --> list(uint, comma, Nums).

parse_row(LineStr, Sum) :-
    string_codes(LineStr, Codes),
    once(phrase(csv_line(Nums), Codes)),
    sum_list(Nums, Sum).

main :-
    read_file_to_string('rows.csv', Raw, []),
    split_string(Raw, "\n", "\r", Lines0),
    exclude(=(""), Lines0, Lines),
    maplist(parse_row, Lines, Sums),
    sum_list(Sums, Total),
    open('row_sums.txt', write, S),
    forall(member(X, Sums), (write(S, X), nl(S))),
    close(S),
    json_write_dict(current_output, _{row_sums: Sums, total: Total}, [width(0)]),
    nl.
""",
        schema_description=(
            'JSON object with integer list `"row_sums"` and integer `"total"`, plus `"final_files"` '
            'containing `"row_sums.txt"`.'
        ),
    )

    _add_bugfix(
        train_rows,
        errors,
        task_id="w38_prolog_train_dcgutil_exactly_bugfix",
        split="train",
        oss_repo="mndrix/dcg_util",
        repo_files=[("prolog/dcg_util.pl", "dcg_util.pl")],
        bug_file="dcg_util.pl",
        bug_old="    { N #= N0 - 1 },\n    call(Goal,X),\n    exactly(N,Goal,Xs).",
        bug_new="    { N #= N0 - 2 },\n    call(Goal,X),\n    exactly(N,Goal,Xs).",
        subtopic="clpfd_dcg_counter_decrement",
        test_driver=r"""
:- use_module(dcg_util).

a_code(a) --> "a".

main :-
    (   phrase(exactly(3, a_code, [a,a,a]), `aaa`),
        phrase(exactly(4, a_code, [a,a,a,a]), `aaaa`),
        \+ phrase(exactly(3, a_code, _), `aa`),
        \+ phrase(exactly(3, a_code, _), `aaaa`)
    ->  writeln('WAVE38_PASS')
    ;   writeln('FAIL: exactly//3 semantics broken'),
        halt(1)
    ).
""",
    )

    _add_bugfix(
        train_rows,
        errors,
        task_id="w38_prolog_train_dcgutil_atleast_bugfix",
        split="train",
        oss_repo="mndrix/dcg_util",
        repo_files=[("prolog/dcg_util.pl", "dcg_util.pl")],
        bug_file="dcg_util.pl",
        bug_old="at_least(0,Goal,Xs) -->\n    greedy(Goal,Xs).",
        bug_new="at_least(0,_Goal,[]) -->\n    [].",
        subtopic="dcg_greedy_continuation",
        test_driver=r"""
:- use_module(dcg_util).

a_code(a) --> "a".

main :-
    (   once(phrase(at_least(2, a_code, Xs), `aaaaa`)),
        Xs == [a,a,a,a,a],
        \+ phrase(at_least(3, a_code, _), `aa`)
    ->  writeln('WAVE38_PASS')
    ;   writeln('FAIL: at_least//3 did not consume greedy tail'),
        halt(1)
    ).
""",
    )

    # =========================================================================
    # TRAIN REPO 6: fifth-postulate/automaton (MIT) — PURE CLP(FD) automaton!
    # =========================================================================
    _add_exec(
        train_rows,
        errors,
        task_id="w38_prolog_train_automaton_fwgc_clpfd_exec",
        split="train",
        oss_repo="fifth-postulate/automaton",
        repo_files=[
            ("prolog/fwgc.pl", "fwgc.pl"),
            ("prolog/anbncn.pl", "anbncn.pl"),
        ],
        subtopic="clpfd_automaton_river_and_context_sensitive",
        driver_code=r"""
:- consult(fwgc).
:- consult(anbncn).
:- use_module(library(http/json)).

check_valid(Moves, Bool) :- ( valid(Moves) -> Bool = true ; Bool = false ).

main :-
    Sol1 = [lr(g), rl(f), lr(w), rl(g), lr(c), rl(f), lr(g)],
    Sol2 = [lr(g), rl(f), lr(c), rl(g), lr(w), rl(f), lr(g)],
    Bad1 = [lr(w), rl(f), lr(g), rl(f), lr(c), rl(f), lr(g)],
    check_valid(Sol1, V1),
    check_valid(Sol2, V2),
    check_valid(Bad1, VB),
    findall(W, (length(W, 6), W ins 0..2, in_language(W), label(W)), Words6),
    findall(W, (length(W, 9), W ins 0..2, in_language(W), label(W)), Words9),
    ( (W4 = [0,0,1,2], in_language(W4)) -> BadWord = true ; BadWord = false ),
    json_write_dict(current_output, _{
        fwgc_sol1_valid: V1,
        fwgc_sol2_valid: V2,
        fwgc_bad_valid: VB,
        anbncn_len6: Words6,
        anbncn_len9: Words9,
        anbncn_0012_valid: BadWord
    }, [width(0)]),
    nl.
""",
        schema_description=(
            'JSON object with booleans `"fwgc_sol1_valid"`, `"fwgc_sol2_valid"`, `"fwgc_bad_valid"`, '
            '`"anbncn_0012_valid"`, and integer-list arrays `"anbncn_len6"` and `"anbncn_len9"` generated '
            'by CLP(FD) `automaton/8`.'
        ),
    )

    _add_exec(
        train_rows,
        errors,
        task_id="w38_prolog_train_automaton_robot_clpfd_exec",
        split="train",
        oss_repo="fifth-postulate/automaton",
        repo_files=[("prolog/robot.pl", "robot.pl")],
        subtopic="clpfd_automaton_counter_planning_io",
        watch_files=["robot_plan.txt"],
        driver_code=r"""
:- consult(robot).
:- use_module(library(http/json)).

main :-
    initial_condition(Prog0, Head0, Start0, Finish0),
    valid_program(Prog0, Head0, Start0, Finish0, Rem0),
    % Plan a 4-step trajectory from (0,0) fuel=10 facing north to (1,2) with unit fuel cost
    Prog1 = [instruction(A1, 1), instruction(A2, 1), instruction(A3, 1), instruction(A4, 1)],
    findall([A1,A2,A3,A4,Rem1],
        valid_program(Prog1, north, [0, 0, 10], [1, 2], Rem1),
        Plans),
    sort(Plans, SortedPlans),
    length(SortedPlans, PlanCount),
    open('robot_plan.txt', write, S),
    format(S, 'init_rem_fuel=~w plan_count=~w~n', [Rem0, PlanCount]),
    close(S),
    json_write_dict(current_output, _{
        init_remaining_fuel: Rem0,
        plan_count: PlanCount,
        plans: SortedPlans
    }, [width(0)]),
    nl.
""",
        schema_description=(
            'JSON object with integer `"init_remaining_fuel"`, integer `"plan_count"`, sorted list `"plans"` '
            '(each `[A1,A2,A3,A4,RemFuel]`), plus `"final_files"` containing `"robot_plan.txt"`.'
        ),
    )

    _add_bugfix(
        train_rows,
        errors,
        task_id="w38_prolog_train_automaton_fwgc_bugfix",
        split="train",
        oss_repo="fifth-postulate/automaton",
        repo_files=[("prolog/fwgc.pl", "fwgc.pl")],
        bug_file="fwgc.pl",
        bug_old="    MoveNumber is -1 * ParticipantNumber.",
        bug_new="    MoveNumber is ParticipantNumber.",
        subtopic="clpfd_automaton_arc_sign",
        test_driver=r"""
:- consult(fwgc).

main :-
    (   valid([lr(g), rl(f), lr(w), rl(g), lr(c), rl(f), lr(g)]),
        valid([lr(g), rl(f), lr(c), rl(g), lr(w), rl(f), lr(g)]),
        \+ valid([lr(w), rl(f), lr(g), rl(f), lr(c), rl(f), lr(g)]),
        move_number(rl(g), -2),
        move_number(rl(f), -4)
    ->  writeln('WAVE38_PASS')
    ;   writeln('FAIL: FWGC reverse river crossing move_number broken'),
        halt(1)
    ).
""",
    )

    _add_bugfix(
        train_rows,
        errors,
        task_id="w38_prolog_train_automaton_robot_bugfix",
        split="train",
        oss_repo="fifth-postulate/automaton",
        repo_files=[("prolog/robot.pl", "robot.pl")],
        bug_file="robot.pl",
        bug_old="         arc(east, 0, east, [X+1, Y, Fuel-FuelCost]),",
        bug_new="         arc(east, 0, east, [X-1, Y, Fuel-FuelCost]),",
        subtopic="clpfd_automaton_counter_update",
        test_driver=r"""
:- consult(robot).

main :-
    initial_condition(Prog0, Head0, Start0, Finish0),
    (   valid_program(Prog0, Head0, Start0, Finish0, Rem0),
        Rem0 =:= 1,
        valid_program([instruction(forward, 1), instruction(forward, 2)], east, [1, 5, 5], [3, 5], Rem1),
        Rem1 =:= 2
    ->  writeln('WAVE38_PASS')
    ;   writeln('FAIL: robot east transition broken'),
        halt(1)
    ).
""",
    )

    # =========================================================================
    # TRAIN REPO 7: eazar001/number_to_word (MIT)
    # =========================================================================
    _add_exec(
        train_rows,
        errors,
        task_id="w38_prolog_train_num2word_bidir_exec",
        split="train",
        oss_repo="eazar001/number_to_word",
        repo_files=[("prolog/number_to_word.pl", "number_to_word.pl")],
        subtopic="bidirectional_dcg_number_words",
        driver_code=r"""
:- use_module(number_to_word).
:- use_module(library(http/json)).

flatten_words([], []).
flatten_words([H|T], Out) :-
    is_list(H), !,
    flatten_words(H, FH),
    flatten_words(T, FT),
    append(FH, FT, Out).
flatten_words([H|T], [H|FT]) :-
    flatten_words(T, FT).

main :-
    once(number_word([0,0,0,0,4,2], W42)),
    once(number_word([0,0,1,3,7,2], W1372)),
    once(number_word([5,5,2,0,1,2,0,0,6], WBig)),
    flatten_words(W42, F42),
    flatten_words(W1372, F1372),
    flatten_words(WBig, FBig),
    once(number_word(RevDigits, [[two], thousand, four, hundred, nineteen])),
    json_write_dict(current_output, _{
        w42: F42,
        w1372: F1372,
        wbig: FBig,
        rev_2419: RevDigits
    }, [width(0)]),
    nl.
""",
        schema_description=(
            'JSON object with string lists `"w42"`, `"w1372"`, `"wbig"` (flattened English words from '
            '`number_word/2`) and integer list `"rev_2419"` (digit list parsed backwards from words).'
        ),
    )

    _add_exec(
        train_rows,
        errors,
        task_id="w38_prolog_train_num2word_file_io_exec",
        split="train",
        oss_repo="eazar001/number_to_word",
        repo_files=[("prolog/number_to_word.pl", "number_to_word.pl")],
        subtopic="dcg_batch_file_io",
        extra_input_files={
            "numbers.txt": "007\n019\n105\n001234\n",
        },
        watch_files=["words_out.txt"],
        driver_code=r"""
:- use_module(number_to_word).
:- use_module(library(readutil)).
:- use_module(library(http/json)).

flatten_words([], []).
flatten_words([H|T], Out) :-
    is_list(H), !,
    flatten_words(H, FH),
    flatten_words(T, FT),
    append(FH, FT, Out).
flatten_words([H|T], [H|FT]) :-
    flatten_words(T, FT).

conv_line(Line, OutStr) :-
    string_codes(Line, Cs),
    maplist([C, D]>>(D is C - 0'0), Cs, Digits),
    once(number_word(Digits, W)),
    flatten_words(W, Flat),
    atomic_list_concat(Flat, ' ', Atom),
    atom_string(Atom, OutStr).

main :-
    read_file_to_string('numbers.txt', Raw, []),
    split_string(Raw, "\n", "\r", Lines0),
    exclude(=(""), Lines0, Lines),
    maplist(conv_line, Lines, Phrases),
    open('words_out.txt', write, S),
    forall(member(P, Phrases), (write(S, P), nl(S))),
    close(S),
    json_write_dict(current_output, _{phrases: Phrases}, [width(0)]),
    nl.
""",
        schema_description=(
            'JSON object with string list `"phrases"` (space-joined English words for each number in '
            '`numbers.txt`) and `"final_files"` containing `"words_out.txt"`.'
        ),
    )

    _add_bugfix(
        train_rows,
        errors,
        task_id="w38_prolog_train_num2word_teen_bugfix",
        split="train",
        oss_repo="eazar001/number_to_word",
        repo_files=[("prolog/number_to_word.pl", "number_to_word.pl")],
        bug_file="number_to_word.pl",
        bug_old="special(fourteen) --> [1,4].",
        bug_new="special(fourteen) --> [1,5].",
        subtopic="dcg_terminal_rule",
        test_driver=r"""
:- use_module(number_to_word).

main :-
    (   once(number_word([0,1,4], [fourteen])),
        once(number_word([0,1,5], [fifteen])),
        once(number_word([0,0,1,0,1,4], [[one], thousand, fourteen]))
    ->  writeln('WAVE38_PASS')
    ;   writeln('FAIL: teen mapping incorrect'),
        halt(1)
    ).
""",
    )

    _add_bugfix(
        train_rows,
        errors,
        task_id="w38_prolog_train_num2word_hundred_bugfix",
        split="train",
        oss_repo="eazar001/number_to_word",
        repo_files=[("prolog/number_to_word.pl", "number_to_word.pl")],
        bug_file="number_to_word.pl",
        bug_old="       -> Word = [W1,hundred]\n       ;  Word = [W1,hundred,W2]",
        bug_new="       -> Word = [W1]\n       ;  Word = [W1,hundred,W2]",
        subtopic="dcg_hundreds_branch",
        test_driver=r"""
:- use_module(number_to_word).

main :-
    (   once(number_word([3,0,0], [three, hundred])),
        once(number_word([5,0,0], [five, hundred])),
        once(number_word([3,0,5], [three, hundred, five]))
    ->  writeln('WAVE38_PASS')
    ;   writeln('FAIL: exact hundreds broken'),
        halt(1)
    ).
""",
    )

    # =========================================================================
    # TRAIN REPO 8: jamesconstable/99-prolog-problems (MIT)
    # =========================================================================
    _add_exec(
        train_rows,
        errors,
        task_id="w38_prolog_train_p99_graphs_exec",
        split="train",
        oss_repo="jamesconstable/99-prolog-problems",
        repo_files=[("p6_graphs.pl", "p6_graphs.pl")],
        subtopic="graph_paths_cycles_spanning_trees",
        driver_code=r"""
:- consult(p6_graphs).
:- use_module(library(http/json)).

main :-
    AL = [n(a, [b, c]), n(b, [a, c, d]), n(c, [a, b, d]), n(d, [b, c])],
    findall(P, path(AL, a, d, P), Paths0),
    sort(Paths0, Paths),
    findall(C, cycle(AL, a, C), Cycles0),
    sort(Cycles0, Cycles),
    length(Cycles, CycleCount),
    GT = graph([a, b, c, d], [e(a, b), e(a, c), e(b, c), e(b, d), e(c, d)]),
    findall(T, s_tree(GT, T), Trees0),
    sort(Trees0, Trees),
    length(Trees, TreeCount),
    degree(AL, b, DegB),
    ( is_connected(GT) -> Conn = true ; Conn = false ),
    ( is_tree(GT) -> IsT = true ; IsT = false ),
    json_write_dict(current_output, _{
        paths_a_to_d: Paths,
        cycle_count_from_a: CycleCount,
        spanning_tree_count: TreeCount,
        deg_b: DegB,
        connected: Conn,
        is_tree: IsT
    }, [width(0)]),
    nl.
""",
        schema_description=(
            'JSON object with sorted list of node-name lists `"paths_a_to_d"`, integers '
            '`"cycle_count_from_a"`, `"spanning_tree_count"`, `"deg_b"`, and booleans '
            '`"connected"`, `"is_tree"`.'
        ),
    )

    _add_exec(
        train_rows,
        errors,
        task_id="w38_prolog_train_p99_gray_huffman_exec",
        split="train",
        oss_repo="jamesconstable/99-prolog-problems",
        repo_files=[("p3_logic_and_codes.pl", "p3_logic_and_codes.pl")],
        subtopic="gray_code_and_huffman_coding",
        driver_code=r"""
:- consult(p3_logic_and_codes).
:- use_module(library(http/json)).

hc_len(hc(S, Code), S-Len) :- atom_length(Code, Len).

main :-
    gray(3, G3),
    once(huffman([fr(a, 45), fr(b, 13), fr(c, 12), fr(d, 16), fr(e, 9), fr(f, 5)], Hs)),
    maplist(hc_len, Hs, Pairs0),
    keysort(Pairs0, Pairs),
    dict_pairs(CodeLens, json, Pairs),
    json_write_dict(current_output, _{
        gray3: G3,
        huffman_lengths: CodeLens
    }, [width(0)]),
    nl.
""",
        schema_description=(
            'JSON object with 8-element string list `"gray3"` (3-bit Gray code) and object '
            '`"huffman_lengths"` mapping each symbol `a..f` to its Huffman codeword bit length.'
        ),
    )

    _add_bugfix(
        train_rows,
        errors,
        task_id="w38_prolog_train_p99_graphs_bugfix",
        split="train",
        oss_repo="jamesconstable/99-prolog-problems",
        repo_files=[("p6_graphs.pl", "p6_graphs.pl")],
        bug_file="p6_graphs.pl",
        bug_old="  ( ord_memberchk(P, Seen), \\+ ord_memberchk(Q, Seen)\n  ; ord_memberchk(Q, Seen), \\+ ord_memberchk(P, Seen)).",
        bug_new="  ( ord_memberchk(P, Seen), ord_memberchk(Q, Seen)\n  ; ord_memberchk(Q, Seen), \\+ ord_memberchk(P, Seen)).",
        subtopic="spanning_tree_cut_condition",
        test_driver=r"""
:- consult(p6_graphs).

main :-
    GT = graph([a, b, c, d], [e(a, b), e(a, c), e(b, c), e(b, d), e(c, d)]),
    findall(T, s_tree(GT, T), Trees0),
    sort(Trees0, Trees),
    length(Trees, N),
    TreeOnly = graph([a, b, c], [e(a, b), e(b, c)]),
    (   N =:= 8,
        is_tree(TreeOnly),
        \+ is_tree(GT)
    ->  writeln('WAVE38_PASS')
    ;   format('FAIL: spanning tree count=~w (expected 8)~n', [N]),
        halt(1)
    ).
""",
    )

    _add_bugfix(
        train_rows,
        errors,
        task_id="w38_prolog_train_p99_huffman_bugfix",
        split="train",
        oss_repo="jamesconstable/99-prolog-problems",
        repo_files=[("p3_logic_and_codes.pl", "p3_logic_and_codes.pl")],
        bug_file="p3_logic_and_codes.pl",
        bug_old="min_weight([fr(_, F)|SFs], F) :- min_weight(SFs, M), F < M, !.",
        bug_new="min_weight([fr(_, F)|SFs], F) :- min_weight(SFs, M), F > M, !.",
        subtopic="huffman_greedy_min_selection",
        test_driver=r"""
:- consult(p3_logic_and_codes).

main :-
    once(huffman([fr(a, 45), fr(b, 13), fr(c, 12), fr(d, 16), fr(e, 9), fr(f, 5)], Hs)),
    memberchk(hc(a, Ca), Hs),
    memberchk(hc(f, Cf), Hs),
    atom_length(Ca, La),
    atom_length(Cf, Lf),
    (   La =:= 1, Lf =:= 4
    ->  writeln('WAVE38_PASS')
    ;   format('FAIL: expected len(a)=1, len(f)=4, got len(a)=~w len(f)=~w~n', [La, Lf]),
        halt(1)
    ).
""",
    )

    # =========================================================================
    # TRAIN REPO 9: rla/rdet (MIT, from approved fallback pool)
    # =========================================================================
    _add_exec(
        train_rows,
        errors,
        task_id="w38_prolog_train_rdet_wrapper_exec",
        split="train",
        oss_repo="rla/rdet",
        repo_files=[("prolog/rdet.pl", "rdet.pl")],
        subtopic="meta_predicate_determinism_wrapping",
        driver_code=r"""
:- use_module(rdet).
:- use_module(library(http/json)).

double_pos(X, Y) :- X > 0, Y is X * 2.
:- rdet(double_pos/2).

starts_a --> "a", !.
:- rdet(starts_a//0).

run_safe(Goal, Status) :-
    catch((call(Goal), Status = ok), error(goal_failed(_), _), Status = goal_failed).

main :-
    run_safe(double_pos(7, Y), S1),
    run_safe(double_pos(-3, _), S2),
    run_safe(phrase(starts_a, `abc`, Rest), S3),
    string_codes(RestStr, Rest),
    run_safe(phrase(starts_a, `xyz`, _), S4),
    json_write_dict(current_output, _{
        pos_status: S1,
        pos_val: Y,
        neg_status: S2,
        dcg_ok: S3,
        dcg_rest: RestStr,
        dcg_fail: S4
    }, [width(0)]),
    nl.
""",
        schema_description=(
            'JSON object with string statuses `"pos_status"`, `"neg_status"`, `"dcg_ok"`, `"dcg_fail"`, '
            'integer `"pos_val"`, and string `"dcg_rest"`.'
        ),
    )

    _add_exec(
        train_rows,
        errors,
        task_id="w38_prolog_train_rdet_batch_io_exec",
        split="train",
        oss_repo="rla/rdet",
        repo_files=[("prolog/rdet.pl", "rdet.pl")],
        subtopic="determinism_enforcement_file_io",
        extra_input_files={
            "inputs.txt": "4\n-1\n9\n0\n12\n",
        },
        watch_files=["rdet_log.txt"],
        driver_code=r"""
:- use_module(rdet).
:- use_module(library(readutil)).
:- use_module(library(http/json)).

sq_pos(X, Y) :- X > 0, Y is X * X.
:- rdet(sq_pos/2).

eval_num(Str, Entry) :-
    number_string(N, Str),
    catch(
        (sq_pos(N, Y), format(string(Entry), '~w->~w', [N, Y])),
        error(goal_failed(_), _),
        format(string(Entry), '~w->ERR', [N])
    ).

main :-
    read_file_to_string('inputs.txt', Raw, []),
    split_string(Raw, "\n", "\r", Lines0),
    exclude(=(""), Lines0, Lines),
    maplist(eval_num, Lines, Entries),
    include([E]>>(sub_string(E, _, _, _, "ERR")), Entries, ErrEntries),
    length(ErrEntries, ErrCount),
    open('rdet_log.txt', write, S),
    forall(member(E, Entries), (write(S, E), nl(S))),
    close(S),
    json_write_dict(current_output, _{entries: Entries, error_count: ErrCount}, [width(0)]),
    nl.
""",
        schema_description=(
            'JSON object with string list `"entries"` and integer `"error_count"`, plus `"final_files"` '
            'containing `"rdet_log.txt"`.'
        ),
    )

    _add_bugfix(
        train_rows,
        errors,
        task_id="w38_prolog_train_rdet_wrapper_bugfix",
        split="train",
        oss_repo="rla/rdet",
        repo_files=[("prolog/rdet.pl", "rdet.pl")],
        bug_file="rdet.pl",
        bug_old="(Closure -> true ; throw(error(goal_failed(PredicateIndicator), _)))",
        bug_new="(Closure -> throw(error(goal_failed(PredicateIndicator), _)) ; true)",
        subtopic="predicate_wrapper_control_flow",
        test_driver=r"""
:- use_module(rdet).

must_pos(X) :- X > 0.
:- rdet(must_pos/1).

main :-
    (   must_pos(5),
        catch((must_pos(-2), fail), error(goal_failed(_), _), true)
    ->  writeln('WAVE38_PASS')
    ;   writeln('FAIL: rdet wrapper inverted'),
        halt(1)
    ).
""",
    )

    _add_bugfix(
        train_rows,
        errors,
        task_id="w38_prolog_train_rdet_dcg_pi_bugfix",
        split="train",
        oss_repo="rla/rdet",
        repo_files=[("prolog/rdet.pl", "rdet.pl")],
        bug_file="rdet.pl",
        bug_old="    (   (   PredicateIndicator = Module:Name/Arity\n        ;   PredicateIndicator = Module:Name//Arity)",
        bug_new="    (   (   PredicateIndicator = Module:Name/Arity\n        ;   PredicateIndicator = Module:Name/Arity)",
        subtopic="dcg_predicate_indicator_handling",
        test_driver=r"""
:- use_module(rdet).

tok_x --> "x".

main :-
    rdet(tok_x//0),
    (   phrase(tok_x, `x`),
        catch((phrase(tok_x, `y`), fail), error(goal_failed(_), _), true)
    ->  writeln('WAVE38_PASS')
    ;   writeln('FAIL: rdet DCG predicate indicator failed'),
        halt(1)
    ).
""",
    )

    # =========================================================================
    # TRAIN REPO 10: mndrix/edcg (MIT, from approved fallback pool)
    # =========================================================================
    _add_exec(
        train_rows,
        errors,
        task_id="w38_prolog_train_edcg_accumulators_exec",
        split="train",
        oss_repo="mndrix/edcg",
        repo_files=[
            ("prolog/edcg.pl", "edcg.pl"),
            ("prolog/acc-pass.pl", "acc-pass.pl"),
            ("prolog/generic-util.pl", "generic-util.pl"),
            ("prolog/messages.pl", "messages.pl"),
            ("prolog/special-util.pl", "special-util.pl"),
        ],
        subtopic="edcg_multi_accumulator_expansion",
        driver_code=r"""
:- use_module(edcg).
:- use_module(library(http/json)).

edcg:acc_info(fwd, T, In, Out, Out = [T|In]).
edcg:acc_info(rev, T, Out, In, Out = [T|In]).
edcg:acc_info(adder, I, In, Out, plus(I, In, Out)).

edcg:pred_info(flist, 1, [fwd]).
edcg:pred_info(rlist, 1, [rev]).
edcg:pred_info(sum_and_collect, 0, [adder, rev, dcg]).

flist(0) -->> !, [].
flist(N) -->> N > 0, [N]:fwd, N1 is N - 1, flist(N1).

rlist(0) -->> !, [].
rlist(N) -->> N > 0, [N]:rev, N1 is N - 1, rlist(N1).

sum_and_collect -->>
    [X], !,
    [X]:adder,
    { Y is X * 2 },
    [Y]:rev,
    sum_and_collect.
sum_and_collect -->> [].

main :-
    flist(5, [], Fwd),
    rlist(5, Rev, []),
    sum_and_collect(0, Sum, Doubled, [], [3, 5, 7, 11], []),
    json_write_dict(current_output, _{
        flist5: Fwd,
        rlist5: Rev,
        sum: Sum,
        doubled: Doubled
    }, [width(0)]),
    nl.
""",
        schema_description=(
            'JSON object with integer lists `"flist5"`, `"rlist5"`, `"doubled"`, and integer `"sum"` '
            'computed via EDCG multi-accumulator term expansion.'
        ),
    )

    _add_exec(
        train_rows,
        errors,
        task_id="w38_prolog_train_edcg_file_stats_exec",
        split="train",
        oss_repo="mndrix/edcg",
        repo_files=[
            ("prolog/edcg.pl", "edcg.pl"),
            ("prolog/acc-pass.pl", "acc-pass.pl"),
            ("prolog/generic-util.pl", "generic-util.pl"),
            ("prolog/messages.pl", "messages.pl"),
            ("prolog/special-util.pl", "special-util.pl"),
        ],
        subtopic="edcg_pass_and_file_io",
        extra_input_files={
            "values.txt": "4\n15\n9\n22\n11\n3\n18\n",
        },
        watch_files=["filtered.txt"],
        driver_code=r"""
:- use_module(edcg).
:- use_module(library(readutil)).
:- use_module(library(http/json)).

edcg:acc_info(kept, T, Out, In, Out = [T|In]).
edcg:acc_info(total, I, In, Out, plus(I, In, Out)).
edcg:pass_info(thresh).
edcg:pred_info(filter_sum, 0, [kept, total, thresh, dcg]).

filter_sum -->>
    [X], !,
    T/thresh,
    ( { X >= T } -> [X]:kept, [X]:total ; [] ),
    filter_sum.
filter_sum -->> [].

main :-
    read_file_to_string('values.txt', Raw, []),
    split_string(Raw, "\n", "\r", Ls0),
    exclude(=(""), Ls0, Ls),
    maplist(number_string, Nums, Ls),
    filter_sum(Kept, [], 0, Sum, 10, Nums, []),
    open('filtered.txt', write, S),
    forall(member(K, Kept), (write(S, K), nl(S))),
    close(S),
    json_write_dict(current_output, _{kept: Kept, sum: Sum}, [width(0)]),
    nl.
""",
        schema_description=(
            'JSON object with integer list `"kept"` (elements `>= 10` from `values.txt`) and integer '
            '`"sum"`, plus `"final_files"` containing `"filtered.txt"`.'
        ),
    )

    _add_bugfix(
        train_rows,
        errors,
        task_id="w38_prolog_train_edcg_conj_bugfix",
        split="train",
        oss_repo="mndrix/edcg",
        repo_files=[
            ("prolog/edcg.pl", "edcg.pl"),
            ("prolog/acc-pass.pl", "acc-pass.pl"),
            ("prolog/generic-util.pl", "generic-util.pl"),
            ("prolog/messages.pl", "messages.pl"),
            ("prolog/special-util.pl", "special-util.pl"),
        ],
        bug_file="edcg.pl",
        bug_old="'_expand_goal'((G1,G2), (TG1,TG2), NaAr, HList, Acc, NewAcc, Pass) :-\n    '_expand_goal'(G1, TG1, NaAr, HList, Acc, MidAcc, Pass),\n    '_expand_goal'(G2, TG2, NaAr, HList, MidAcc, NewAcc, Pass).",
        bug_new="'_expand_goal'((G1,G2), (TG1,TG2), NaAr, HList, Acc, NewAcc, Pass) :-\n    '_expand_goal'(G1, TG1, NaAr, HList, Acc, _, Pass),\n    '_expand_goal'(G2, TG2, NaAr, HList, Acc, NewAcc, Pass).",
        subtopic="term_expansion_state_threading",
        test_driver=r"""
:- use_module(edcg).

edcg:acc_info(adder, I, In, Out, plus(I, In, Out)).
edcg:pred_info(sum_n, 1, [adder]).

sum_n(0) -->> !, [].
sum_n(N) -->> N > 0, [N]:adder, N1 is N - 1, sum_n(N1).

main :-
    (   sum_n(5, 0, S5), S5 =:= 15,
        sum_n(10, 0, S10), S10 =:= 55
    ->  writeln('WAVE38_PASS')
    ;   writeln('FAIL: EDCG conjunction accumulator threading broken'),
        halt(1)
    ).
""",
    )

    _add_bugfix(
        train_rows,
        errors,
        task_id="w38_prolog_train_edcg_pass_bugfix",
        split="train",
        oss_repo="mndrix/edcg",
        repo_files=[
            ("prolog/edcg.pl", "edcg.pl"),
            ("prolog/acc-pass.pl", "acc-pass.pl"),
            ("prolog/generic-util.pl", "generic-util.pl"),
            ("prolog/messages.pl", "messages.pl"),
            ("prolog/special-util.pl", "special-util.pl"),
        ],
        bug_file="acc-pass.pl",
        bug_old="'_create_acc_pass'([A|AList], Index, TGoal, [acc(A,LeftA,RightA)|Acc], Pass) :-\n    '_is_acc'(A), !,\n    Index1 is Index+1,\n    arg(Index1, TGoal, LeftA),\n    Index2 is Index+2,\n    arg(Index2, TGoal, RightA),",
        bug_new="'_create_acc_pass'([A|AList], Index, TGoal, [acc(A,LeftA,RightA)|Acc], Pass) :-\n    '_is_acc'(A), !,\n    Index1 is Index+1,\n    arg(Index1, TGoal, RightA),\n    Index2 is Index+2,\n    arg(Index2, TGoal, LeftA),",
        subtopic="edcg_hidden_arg_order",
        test_driver=r"""
:- use_module(edcg).

edcg:acc_info(fwd, T, In, Out, Out = [T|In]).
edcg:pred_info(flist, 1, [fwd]).

flist(0) -->> !, [].
flist(N) -->> N > 0, [N]:fwd, N1 is N - 1, flist(N1).

main :-
    (   flist(4, [], L), L == [1, 2, 3, 4]
    ->  writeln('WAVE38_PASS')
    ;   writeln('FAIL: EDCG LeftA/RightA order swapped'),
        halt(1)
    ).
""",
    )

    # =========================================================================
    # TRAIN REPO 11: nicoabie/quickcheck (Unlicense, from approved fallback pool)
    # =========================================================================
    _add_exec(
        train_rows,
        errors,
        task_id="w38_prolog_train_quickcheck_shrink_exec",
        split="train",
        oss_repo="nicoabie/quickcheck",
        repo_files=[
            ("prolog/quickcheck.pl", "quickcheck.pl"),
            ("prolog/arbitrary.pl", "arbitrary.pl"),
            ("prolog/shrink.pl", "shrink.pl"),
            ("prolog/composite.pl", "composite.pl"),
        ],
        subtopic="property_testing_counterexample_shrinking",
        driver_code=r"""
:- use_module(quickcheck).
:- use_module(library(http/json)).

main :-
    findall(Y, shrink(integer, 10, Y), IntPos),
    findall(Y, shrink(integer, -7, Y), IntNeg),
    findall(S, shrink(string, "ab", S), StrShr),
    findall(L, shrink(list(integer), [1, 2], L), ListShr),
    length(ListShr, ListShrLen),
    json_write_dict(current_output, _{
        int_pos_10: IntPos,
        int_neg_7: IntNeg,
        str_ab: StrShr,
        list_shrink_count: ListShrLen
    }, [width(0)]),
    nl.
""",
        schema_description=(
            'JSON object with integer lists `"int_pos_10"` and `"int_neg_7"`, string list `"str_ab"`, '
            'and integer `"list_shrink_count"` from `shrink/3`.'
        ),
    )

    _add_exec(
        train_rows,
        errors,
        task_id="w38_prolog_train_quickcheck_prop_io_exec",
        split="train",
        oss_repo="nicoabie/quickcheck",
        repo_files=[
            ("prolog/quickcheck.pl", "quickcheck.pl"),
            ("prolog/arbitrary.pl", "arbitrary.pl"),
            ("prolog/shrink.pl", "shrink.pl"),
            ("prolog/composite.pl", "composite.pl"),
        ],
        subtopic="property_testing_and_file_report",
        watch_files=["qc_report.txt"],
        driver_code=r"""
:- use_module(quickcheck).
:- use_module(library(http/json)).

prop_rev_twice(L) :-
    reverse(L, R),
    reverse(R, L).

prop_always_lt_zero(X) :-
    X < 0.

main :-
    set_random(seed(42)),
    ( quickcheck(prop_rev_twice(+list(integer))) -> RevOk = true ; RevOk = false ),
    % Check deterministic shrinking of a failing predicate via shrink/3
    findall(C, (shrink(integer, 15, C), \+ prop_always_lt_zero(C)), FailingCands),
    FailingCands = [Minimal|_],
    open('qc_report.txt', write, S),
    format(S, 'rev_ok=~w minimal_counterexample=~w~n', [RevOk, Minimal]),
    close(S),
    json_write_dict(current_output, _{
        rev_prop_passed: RevOk,
        minimal_counterexample: Minimal,
        failing_candidates: FailingCands
    }, [width(0)]),
    nl.
""",
        schema_description=(
            'JSON object with boolean `"rev_prop_passed"`, integer `"minimal_counterexample"`, '
            'integer list `"failing_candidates"`, and `"final_files"` containing `"qc_report.txt"`.'
        ),
    )

    _add_bugfix(
        train_rows,
        errors,
        task_id="w38_prolog_train_quickcheck_neg_shrink_bugfix",
        split="train",
        oss_repo="nicoabie/quickcheck",
        repo_files=[
            ("prolog/quickcheck.pl", "quickcheck.pl"),
            ("prolog/arbitrary.pl", "arbitrary.pl"),
            ("prolog/shrink.pl", "shrink.pl"),
            ("prolog/composite.pl", "composite.pl"),
        ],
        bug_file="shrink.pl",
        bug_old="shrink(integer, X, Y) :-\n    % try a positive version of a negative integer\n    X < 0,\n    Y is -X.",
        bug_new="shrink(integer, X, Y) :-\n    % try a positive version of a negative integer\n    X < 0,\n    Y is X.",
        subtopic="integer_shrink_negation",
        test_driver=r"""
:- use_module(quickcheck).

main :-
    findall(Y, shrink(integer, -9, Y), Out1),
    findall(Y, shrink(integer, -4, Y), Out2),
    (   Out1 == [0, 9], Out2 == [0, 4]
    ->  writeln('WAVE38_PASS')
    ;   format('FAIL: Out1=~w Out2=~w~n', [Out1, Out2]),
        halt(1)
    ).
""",
    )

    _add_bugfix(
        train_rows,
        errors,
        task_id="w38_prolog_train_quickcheck_list_shrink_bugfix",
        split="train",
        oss_repo="nicoabie/quickcheck",
        repo_files=[
            ("prolog/quickcheck.pl", "quickcheck.pl"),
            ("prolog/arbitrary.pl", "arbitrary.pl"),
            ("prolog/shrink.pl", "shrink.pl"),
            ("prolog/composite.pl", "composite.pl"),
        ],
        bug_file="shrink.pl",
        bug_old="shrink_list_one(Type, [H|T0], [H|T]) :-\n    shrink_list_one(Type, T0, T).",
        bug_new="shrink_list_one(_Type, [H|_T0], [H]).",
        subtopic="recursive_list_element_shrinking",
        test_driver=r"""
:- use_module(quickcheck).

main :-
    findall(L, shrink(list(integer), [5, 10], L), Shr),
    (   memberchk([5, 0], Shr),
        memberchk([0, 10], Shr),
        memberchk([], Shr)
    ->  writeln('WAVE38_PASS')
    ;   format('FAIL: missing expected shrunk lists in ~w~n', [Shr]),
        halt(1)
    ).
""",
    )

    # =========================================================================
    # EVAL REPO 1: rla/docstore (MIT) — json_patch (docstore.pl = 23050 B)
    # =========================================================================
    _add_exec(
        eval_rows,
        errors,
        task_id="w38_prolog_eval_docstore_persist_exec",
        split="eval",
        oss_repo="rla/docstore",
        repo_files=[("prolog/docstore.pl", "docstore.pl")],
        subtopic="persistent_docstore_disk_io",
        watch_files=["catalog_export.json"],
        driver_code=r"""
:- use_module(docstore).
:- use_module(library(http/json)).

strip_book(D, _{title: D.title, year: D.year}).

main :-
    ds_open('store.db'),
    ds_insert(book{title: 'Art of Prolog', year: 1986, rating: 5}, B1),
    ds_insert(book{title: 'Craft of Prolog', year: 1990, rating: 4}, B2),
    ds_insert(book{title: 'Clause and Effect', year: 1997, rating: 5}, _B3),
    ds_update(B2, _{rating: 5}),
    ds_move(book, B1, classic),
    ds_close,
    ds_open('store.db'),
    ds_find(book, (year >= 1990, rating = 5), [title, year], RecentBooks),
    ds_all(classic, [title, year], Classics),
    ds_close,
    maplist(strip_book, RecentBooks, RecentClean0),
    sort(year, @=<, RecentClean0, RecentClean),
    maplist(strip_book, Classics, ClassicsClean),
    Out = _{recent_books: RecentClean, classics: ClassicsClean},
    open('catalog_export.json', write, S),
    json_write_dict(S, Out, [width(0)]),
    nl(S),
    close(S),
    json_write_dict(current_output, Out, [width(0)]),
    nl.
""",
        schema_description=(
            'JSON object with sorted list `"recent_books"` (`year >= 1990, rating = 5`) and list '
            '`"classics"` after persisting to `store.db` and reopening, plus `"final_files"` containing '
            '`"catalog_export.json"`.'
        ),
    )

    _add_bugfix(
        eval_rows,
        errors,
        task_id="w38_prolog_eval_docstore_query_bugfix",
        split="eval",
        oss_repo="rla/docstore",
        repo_files=[("prolog/docstore.pl", "docstore.pl")],
        bug_file="docstore.pl",
        bug_old="cond(Name > Comp, Id):- !,\n    eav(Id, Name, Value),\n    Value > Comp.",
        bug_new="cond(Name > Comp, Id):- !,\n    eav(Id, Name, Value),\n    Value < Comp.",
        subtopic="docstore_query_predicate",
        repair_mode="json_patch",
        test_driver=r"""
:- use_module(docstore).

get_price(D, P) :- P = D.price.

main :-
    ds_open('test_q.db'),
    ds_insert(item{price: 10}),
    ds_insert(item{price: 25}),
    ds_insert(item{price: 40}),
    ds_find(item, price > 20, [price], High),
    ds_find(item, price > 50, [price], None),
    ds_close,
    maplist(get_price, High, Prices0),
    sort(Prices0, Prices),
    (   Prices == [25, 40], None == []
    ->  writeln('WAVE38_PASS')
    ;   format('FAIL: expected [25,40] and [], got ~w and ~w~n', [Prices, None]),
        halt(1)
    ).
""",
    )

    # =========================================================================
    # EVAL REPO 2: cbaziotis/prolog-cfg-parser (MIT) — json_patch (parser.pl = 22535 B)
    # =========================================================================
    _add_exec(
        eval_rows,
        errors,
        task_id="w38_prolog_eval_cfgparser_kb_qa_exec",
        split="eval",
        oss_repo="cbaziotis/prolog-cfg-parser",
        repo_files=[("parser.pl", "parser.pl")],
        subtopic="dcg_cfg_semantics_and_file_io",
        extra_input_files={
            "story.txt": (
                "vaggelis runs fast\n"
                "nicky thinks that the man in the street is drunk"
            ),
        },
        watch_files=["qa_answers.txt"],
        driver_code=r"""
:- consult(parser).
:- use_module(library(http/json)).

ask_wh(QueryAtom, Ans) :-
    name(QueryAtom, L),
    tokenize(L, Out),
    once(q(_, Ans, wh, Out, [])).

ask_tf(QueryAtom, Bool) :-
    name(QueryAtom, L),
    tokenize(L, Out),
    once(q(_, Sem, tf, Out, [])),
    ( call(Sem) -> Bool = true ; Bool = false ).

main :-
    readfile('story.txt'),
    ask_wh('who runs fast?', WhoRuns),
    ask_wh('how does vaggelis run?', HowRuns),
    ask_wh('who thinks that the man is drunk?', WhoThinks),
    ask_tf('does vaggelis run fast?', DoesRunFast),
    open('qa_answers.txt', write, S),
    format(S, 'who_runs=~w~nhow_runs=~w~nwho_thinks=~w~n', [WhoRuns, HowRuns, WhoThinks]),
    close(S),
    json_write_dict(current_output, _{
        who_runs: WhoRuns,
        how_runs: HowRuns,
        who_thinks: WhoThinks,
        does_run_fast: DoesRunFast
    }, [width(0)]),
    nl.
""",
        schema_description=(
            'JSON object with string answers `"who_runs"`, `"how_runs"`, `"who_thinks"`, boolean '
            '`"does_run_fast"`, and `"final_files"` containing `"qa_answers.txt"`.'
        ),
    )

    _add_bugfix(
        eval_rows,
        errors,
        task_id="w38_prolog_eval_cfgparser_sem_bugfix",
        split="eval",
        oss_repo="cbaziotis/prolog-cfg-parser",
        repo_files=[("parser.pl", "parser.pl")],
        bug_file="parser.pl",
        bug_old="s(s(NP,VP),Sem) --> np(NP,X), vp(VP,Y,Z,_,_T), \t\t{Sem=..[Y,X,Z]}.",
        bug_new="s(s(NP,VP),Sem) --> np(NP,X), vp(VP,Y,Z,_,_T), \t\t{Sem=..[Y,Z,X]}.",
        subtopic="dcg_semantic_argument_order",
        repair_mode="json_patch",
        test_driver=r"""
:- consult(parser).

main :-
    name('vaggelis runs fast', L1),
    tokenize(L1, T1),
    once(s(_, Sem1, T1, [])),
    asserta(Sem1),
    name('who runs fast?', Q1),
    tokenize(Q1, TQ1),
    name('how does vaggelis run?', Q2),
    tokenize(Q2, TQ2),
    (   Sem1 == runs(vaggelis, fast),
        once(q(_, vaggelis, wh, TQ1, [])),
        once(q(_, fast, wh, TQ2, []))
    ->  writeln('WAVE38_PASS')
    ;   format('FAIL: Sem1=~w~n', [Sem1]),
        halt(1)
    ).
""",
    )

    # =========================================================================
    # EVAL REPO 3: jariazavalverde/prolog-smtlib (BSD-3-Clause) — json_patch (24151 B)
    # =========================================================================
    _add_exec(
        eval_rows,
        errors,
        task_id="w38_prolog_eval_smtlib_file_roundtrip_exec",
        split="eval",
        oss_repo="jariazavalverde/prolog-smtlib",
        repo_files=[("prolog/smtlib.pl", "smtlib.pl")],
        subtopic="smtlib_dcg_file_roundtrip",
        extra_input_files={
            "problem.smt2": (
                "(set-logic QF_LIA)\n"
                "(declare-const x Int)\n"
                "(declare-const y Int)\n"
                "(assert (= (+ x y) 10))\n"
                "(check-sat)\n"
            ),
        },
        watch_files=["emitted.smt2"],
        driver_code=r"""
:- use_module(smtlib).
:- use_module(library(http/json)).

cmd_head([reserved(K)|_], K) :- !.
cmd_head(_, other).

main :-
    smtlib_read_script('problem.smt2', list(Cmds)),
    length(Cmds, CmdCount),
    maplist(cmd_head, Cmds, Heads),
    smtlib_write_to_file('emitted.smt2', list(Cmds)),
    smtlib_read_script('emitted.smt2', list(Cmds2)),
    ( Cmds == Cmds2 -> RoundtripEq = true ; RoundtripEq = false ),
    json_write_dict(current_output, _{
        command_count: CmdCount,
        command_heads: Heads,
        roundtrip_equal: RoundtripEq
    }, [width(0)]),
    nl.
""",
        schema_description=(
            'JSON object with integer `"command_count"`, string list `"command_heads"`, boolean '
            '`"roundtrip_equal"`, and `"final_files"` containing `"emitted.smt2"`.'
        ),
    )

    _add_bugfix(
        eval_rows,
        errors,
        task_id="w38_prolog_eval_smtlib_writer_bugfix",
        split="eval",
        oss_repo="jariazavalverde/prolog-smtlib",
        repo_files=[("prolog/smtlib.pl", "smtlib.pl")],
        bug_file="smtlib.pl",
        bug_old="smtlib_write_to_stream(Stream, keyword(K)) :- !, write(Stream, ':'), write(Stream, K), write(Stream, ' ').",
        bug_new="smtlib_write_to_stream(Stream, keyword(K)) :- !, write(Stream, K), write(Stream, ' ').",
        subtopic="smtlib_serializer_syntax",
        repair_mode="json_patch",
        test_driver=r"""
:- use_module(smtlib).

main :-
    atom_chars('(set-option :produce-models true)\n(set-logic QF_LIA)\n(check-sat)\n', Chars),
    smtlib_parse_script(Chars, AST),
    smtlib_write_to_file('round.smt2', AST),
    (   smtlib_read_script('round.smt2', AST2),
        AST == AST2
    ->  writeln('WAVE38_PASS')
    ;   writeln('FAIL: SMT-LIB keyword roundtrip failed'),
        halt(1)
    ).
""",
    )

    # =========================================================================
    # EVAL REPO 4: metagol/metagol (BSD-3-Clause) — full_file (robots.pl = 2280 B)
    # =========================================================================
    _add_exec(
        eval_rows,
        errors,
        task_id="w38_prolog_eval_metagol_ilp_robot_exec",
        split="eval",
        oss_repo="metagol/metagol",
        repo_files=[
            ("metagol.pl", "metagol.pl"),
            ("examples/robots.pl", "examples/robots.pl"),
        ],
        subtopic="inductive_logic_programming_meta_interpreter",
        driver_code=r"""
:- consult('examples/robots.pl').
:- use_module(library(http/json)).

sub_dict(sub(Rule, Pred, Arity, Syms), _{rule: Rule, pred: Pred, arity: Arity, syms: Syms}).

main :-
    Pos = [f(world((1/1),(1/1),false), world((2/2),(2/2),false))],
    learn(Pos, [], Prog),
    length(Prog, ClauseCount),
    maplist(sub_dict, Prog, Clauses),
    json_write_dict(current_output, _{
        clause_count: ClauseCount,
        clauses: Clauses
    }, [width(0)]),
    nl.
""",
        schema_description=(
            'JSON object with integer `"clause_count"` and list `"clauses"` of objects '
            '`{"rule", "pred", "arity", "syms"}` synthesized by Metagol `learn/3` for moving the '
            'ball from `(1/1)` to `(2/2)`.'
        ),
    )

    _add_bugfix(
        eval_rows,
        errors,
        task_id="w38_prolog_eval_metagol_robot_bugfix",
        split="eval",
        oss_repo="metagol/metagol",
        repo_files=[
            ("metagol.pl", "metagol.pl"),
            ("examples/robots.pl", "examples/robots.pl"),
        ],
        bug_file="examples/robots.pl",
        bug_old="move_right(world(X1/Y1,_,true),world(X2/Y1,X2/Y1,true)):-",
        bug_new="move_right(world(X1/Y1,_,true),world(X2/Y1,X1/Y1,true)):-",
        subtopic="ilp_background_knowledge_planning",
        repair_mode="full_file",
        test_driver=r"""
:- consult('examples/robots.pl').

main :-
    Pos = [f(world((1/1),(1/1),false), world((2/2),(2/2),false))],
    (   move_right(world((1/1),(1/1),true), world((2/1),(2/1),true)),
        learn(Pos, [], Prog),
        length(Prog, 3),
        memberchk(sub(chain, _, 2, [_, move_right, _]), Prog)
    ->  writeln('WAVE38_PASS')
    ;   writeln('FAIL: robot ball transport background knowledge broken'),
        halt(1)
    ).
""",
    )

    # =========================================================================
    # EVAL REPO 5: foxx3r/definite_clause_grammars (MIT) — json_patch (8200 B)
    # =========================================================================
    _add_exec(
        eval_rows,
        errors,
        task_id="w38_prolog_eval_dcg_phrases_file_io_exec",
        split="eval",
        oss_repo="foxx3r/definite_clause_grammars",
        repo_files=[("definite_clause_grammars.pro", "dcg_grammar.pro")],
        subtopic="dcg_phrase_classification_file_io",
        extra_input_files={
            "sentences.txt": (
                "he is so smart\n"
                "she is better than him\n"
                "they are the strongest\n"
                "i want to play\n"
                "this is my car\n"
                "this is not valid xyz\n"
            ),
        },
        watch_files=["classifications.txt"],
        driver_code=r"""
:- consult('dcg_grammar.pro').
:- use_module(library(readutil)).
:- use_module(library(http/json)).

classify_tokens(Toks, adjective_phrase) :- phrase(adjective_phrase, Toks), !.
classify_tokens(Toks, comparative_phrase) :- phrase(comparative_phrase, Toks), !.
classify_tokens(Toks, superlative_phrase) :- phrase(superlative_phrase, Toks), !.
classify_tokens(Toks, reason_phrase) :- phrase(reason_phrase, Toks), !.
classify_tokens(Toks, possessive_phrase) :- phrase(possessive_phrase, Toks), !.
classify_tokens(_, unknown).

classify_line(Line, Cat) :-
    split_string(Line, " ", " ", Parts),
    maplist(atom_string, Toks, Parts),
    classify_tokens(Toks, Cat).

main :-
    read_file_to_string('sentences.txt', Raw, []),
    split_string(Raw, "\n", "\r", Lines0),
    exclude(=(""), Lines0, Lines),
    maplist(classify_line, Lines, Cats),
    include(\==(unknown), Cats, Known),
    length(Known, MatchedCount),
    open('classifications.txt', write, S),
    forall(member(C, Cats), (write(S, C), nl(S))),
    close(S),
    json_write_dict(current_output, _{
        matched_count: MatchedCount,
        categories: Cats
    }, [width(0)]),
    nl.
""",
        schema_description=(
            'JSON object with integer `"matched_count"` and string list `"categories"` classifying '
            'each line in `sentences.txt`, plus `"final_files"` containing `"classifications.txt"`.'
        ),
    )

    _add_bugfix(
        eval_rows,
        errors,
        task_id="w38_prolog_eval_dcg_phrases_bugfix",
        split="eval",
        oss_repo="foxx3r/definite_clause_grammars",
        repo_files=[("definite_clause_grammars.pro", "dcg_grammar.pro")],
        bug_file="dcg_grammar.pro",
        bug_old="superlative_phrase --> verb_to_be, determiner, superlative_adjective, adjective.",
        bug_new="superlative_phrase --> verb_to_be, superlative_adjective, determiner, adjective.",
        subtopic="dcg_constituent_ordering",
        repair_mode="json_patch",
        test_driver=r"""
:- consult('dcg_grammar.pro').

main :-
    (   phrase(superlative_phrase, [she, is, the, most, beautiful]),
        phrase(superlative_phrase, [he, is, the, most, hardworking]),
        phrase(superlative_phrase, [they, are, the, strongest]),
        \+ phrase(superlative_phrase, [she, is, most, the, beautiful])
    ->  writeln('WAVE38_PASS')
    ;   writeln('FAIL: superlative_phrase DCG constituent order broken'),
        halt(1)
    ).
""",
    )

    return train_rows, eval_rows, errors


if __name__ == "__main__":
    tr, ev, errs = build_prolog_rows()
    print(f"Prolog: train={len(tr)} eval={len(ev)} errors={len(errs)}")
    for e in errs:
        print("  ERROR:", e)
