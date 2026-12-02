#!/usr/bin/env python3
"""Wave 38 Erlang/OTP real-OSS task specifications (20 train + 4 eval).

Strictly disjoint permissive-licensed Erlang repositories compiled with `erlc`
and executed natively via `escript` (OTP 28), balanced 50/50 between flat JSON
execution (`exec_json`: 10 train + 2 eval) and realistic localized semantic
bugfixes (`native_bugfix`: 10 train + 2 eval, covering both `full_file` and
`json_patch` modes):

Train repos (5, 20 rows = 10 exec_json + 10 native_bugfix):
  1. sile/jsone (MIT) — bit-syntax binary JSON parser & IPv4/IPv6 codec + file I/O + actors
  2. okeuday/pqueue (MIT) — skew-heap & layered-tuple priority queues + OTP gen_server + file I/O
  3. seancribbs/neotoma (MIT) — packrat PEG parser with ETS memoization + file I/O
  4. devinus/poolboy (ISC) — OTP gen_server + supervisor + ETS monitor worker pool
  5. xslogic/phoebus (Apache-2.0) — binary graph serde, Pregel shortest-path, ETS node map + file I/O

Eval repos (2, 4 rows = 2 exec_json + 2 native_bugfix):
  6. cabol/shards (MIT) — sharded ETS metadata, options parser, parallel pmap, tabfile I/O
  7. fogfish/cache (Apache-2.0) — segmented ETS + gen_server LRU/TTL cache heap
"""

from __future__ import annotations

from typing import Any

from wave38_prolog_functional_rtl_jq import (
    build_bugfix_row,
    build_exec_row,
    read_repo_file,
    strict_json_loads,
)


def _erl_json_extractor(watch_files: list[str] | None = None):
    def _extract(res: dict[str, Any]) -> dict[str, Any]:
        if res["returncode"] != 0:
            raise RuntimeError(
                f"Erlang exited {res['returncode']}: stdout={res['stdout'][:250]} stderr={res['stderr'][:250]}"
            )
        lines = [ln.strip() for ln in res["stdout"].splitlines() if ln.strip()]
        if not lines:
            raise RuntimeError("Empty Erlang stdout")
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
    escript_code: str,
    schema_description: str,
    subtopic: str,
    extra_input_files: dict[str, str] | None = None,
    watch_files: list[str] | None = None,
) -> None:
    try:
        ws: dict[str, str] = {}
        oss_list: list[str] = []
        compile_erls: list[str] = []
        for repo_rel, ws_name in repo_files:
            ws[ws_name] = read_repo_file("erlang", oss_repo, repo_rel)
            oss_list.append(repo_rel)
            if ws_name.endswith(".erl"):
                compile_erls.append(ws_name)
        ws["driver.escript"] = escript_code.lstrip("\n")
        init_names: list[str] = []
        if extra_input_files:
            for k, v in extra_input_files.items():
                ws[k] = v
                init_names.append(k)
        run_cfg: dict[str, Any] = {
            "compile_erls": compile_erls,
            "include_dirs": ["."],
            "entry": "driver.escript",
            "watch_files": list(watch_files or []),
            "timeout_s": 20,
        }
        row = build_exec_row(
            task_id=task_id,
            split=split,
            language="erlang",
            oss_repo=oss_repo,
            oss_files=oss_list,
            workspace_files=ws,
            run_config=run_cfg,
            schema_description=schema_description,
            expected_builder=_erl_json_extractor(watch_files),
            initial_input_files=init_names,
            subtopic=subtopic,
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
    test_escript: str,
    subtopic: str,
    extra_input_files: dict[str, str] | None = None,
    watch_files: list[str] | None = None,
    repair_mode: str = "auto",
) -> None:
    try:
        ws: dict[str, str] = {}
        oss_list: list[str] = []
        compile_erls: list[str] = []
        for repo_rel, ws_name in repo_files:
            ws[ws_name] = read_repo_file("erlang", oss_repo, repo_rel)
            oss_list.append(repo_rel)
            if ws_name.endswith(".erl"):
                compile_erls.append(ws_name)
        ws["test_driver.escript"] = test_escript.lstrip("\n")
        init_names: list[str] = []
        if extra_input_files:
            for k, v in extra_input_files.items():
                ws[k] = v
                init_names.append(k)
        run_cfg: dict[str, Any] = {
            "compile_erls": compile_erls,
            "include_dirs": ["."],
            "entry": "test_driver.escript",
            "watch_files": list(watch_files or []),
            "timeout_s": 20,
        }
        row = build_bugfix_row(
            task_id=task_id,
            split=split,
            language="erlang",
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


def build_erlang_rows() -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, str]]]:
    train: list[dict[str, Any]] = []
    ev: list[dict[str, Any]] = []
    errs: list[dict[str, str]] = []

    # =========================================================================
    # TRAIN REPO 1: sile/jsone (MIT) — 2 exec + 2 bugfix
    # =========================================================================
    _add_exec(
        train, errs,
        task_id="w38_erl_tr_jsone_decode_io_01",
        split="train",
        oss_repo="sile/jsone",
        repo_files=[("src/jsone_decode.erl", "jsone_decode.erl")],
        extra_input_files={
            "payload.json": '{"k":1,"k":9,"nums":[10,20,30],"flag":true,"nil":null,"txt":"hi\\u0021"} TRAILING',
        },
        watch_files=["decoded_summary.txt"],
        escript_code="""
#!/usr/bin/env escript
%%! -pa .
main(_) ->
    {ok, Bin} = file:read_file("payload.json"),
    {ok, MapLast, Rest} = jsone_decode:decode(Bin, [{duplicate_map_keys, last}]),
    {ok, MapFirst, _} = jsone_decode:decode(Bin, [{duplicate_map_keys, first}]),
    {ok, PropList, _} = jsone_decode:decode(Bin, [{object_format, proplist}, undefined_as_null]),
    NilIsUndef = proplists:get_value(<<"nil">>, PropList) =:= undefined,
    RestTrim = string:trim(Rest),
    Summary = io_lib:format("first=~p last=~p nums=~p txt=~s rest=~s~n",
                            [maps:get(<<"k">>, MapFirst),
                             maps:get(<<"k">>, MapLast),
                             maps:get(<<"nums">>, MapLast),
                             maps:get(<<"txt">>, MapLast),
                             RestTrim]),
    ok = file:write_file("decoded_summary.txt", iolist_to_binary(Summary)),
    Out = #{
        k_first => maps:get(<<"k">>, MapFirst),
        k_last => maps:get(<<"k">>, MapLast),
        nums => maps:get(<<"nums">>, MapLast),
        flag => maps:get(<<"flag">>, MapLast),
        txt => maps:get(<<"txt">>, MapLast),
        nil_is_undef => NilIsUndef,
        rest => RestTrim
    },
    io:format("~s~n", [json:encode(Out)]).
""",
        schema_description=(
            'JSON object with keys `"exit_code"` (int), `"result"` (object with `"k_first"`, `"k_last"` (ints), '
            '`"nums"` (list of ints), `"flag"`, `"nil_is_undef"` (bools), `"txt"`, `"rest"` (strings)), and '
            '`"final_files"` (object mapping `"decoded_summary.txt"` to its exact written contents).'
        ),
        subtopic="bit_syntax_json_decoder_file_io",
    )

    _add_exec(
        train, errs,
        task_id="w38_erl_tr_jsone_inet_02",
        split="train",
        oss_repo="sile/jsone",
        repo_files=[("src/jsone_inet.erl", "jsone_inet.erl")],
        escript_code="""
#!/usr/bin/env escript
%%! -pa .
main(_) ->
    Self = self(),
    Inputs = [
        {1, {192, 168, 1, 42}},
        {2, {0, 0, 0, 0, 0, 16#ffff, 16#0a00, 16#0001}},
        {3, {16#2001, 16#db8, 0, 0, 0, 0, 0, 1}},
        {4, {16#fe80, 0, 0, 16#1234, 0, 0, 0, 16#abcd}},
        {5, {999, 0, 0, 1}}
    ],
    lists:foreach(fun({Id, Addr}) ->
        spawn(fun() ->
            Res = case jsone_inet:ip_address_to_json_string(Addr) of
                {ok, Bin} -> Bin;
                error -> <<"error">>
            end,
            Self ! {res, Id, Res}
        end)
    end, Inputs),
    Collected = lists:sort([receive {res, I, V} -> {I, V} end || _ <- Inputs]),
    Out = #{
        ipv4 => element(2, lists:nth(1, Collected)),
        mapped => element(2, lists:nth(2, Collected)),
        v6_zero => element(2, lists:nth(3, Collected)),
        v6_longest => element(2, lists:nth(4, Collected)),
        invalid => element(2, lists:nth(5, Collected))
    },
    io:format("~s~n", [json:encode(Out)]).
""",
        schema_description=(
            'JSON object with keys `"exit_code"` (int) and `"result"` (object with string keys '
            '`"ipv4"`, `"mapped"`, `"v6_zero"`, `"v6_longest"`, `"invalid"`).'
        ),
        subtopic="bit_syntax_ip_codec_actors",
    )

    _add_bugfix(
        train, errs,
        task_id="w38_erl_tr_jsone_bugfix_inet_03",
        split="train",
        oss_repo="sile/jsone",
        repo_files=[("src/jsone_inet.erl", "jsone_inet.erl")],
        bug_file="jsone_inet.erl",
        bug_old="Shorten = Zeros1 > MaxZeros andalso Zeros1 > 1,",
        bug_new="Shorten = Zeros1 > MaxZeros andalso Zeros1 > 2,",
        subtopic="ipv6_zero_compression_threshold",
        test_escript="""
#!/usr/bin/env escript
%%! -pa .
main(_) ->
    {ok, <<"2001:db8::1:2:3:4">>} =
        jsone_inet:ip_address_to_json_string({16#2001, 16#db8, 0, 0, 1, 2, 3, 4}),
    {ok, <<"2001:db8:0:1::1">>} =
        jsone_inet:ip_address_to_json_string({16#2001, 16#db8, 0, 1, 0, 0, 0, 1}),
    {ok, <<"10.0.0.5">>} =
        jsone_inet:ip_address_to_json_string({10, 0, 0, 5}),
    error = jsone_inet:ip_address_to_json_string({256, 0, 0, 1}),
    io:format("WAVE38_PASS~n").
""",
    )

    _add_bugfix(
        train, errs,
        task_id="w38_erl_tr_jsone_bugfix_dec_04",
        split="train",
        oss_repo="sile/jsone",
        repo_files=[("src/jsone_decode.erl", "jsone_decode.erl")],
        bug_file="jsone_decode.erl",
        bug_old="array_next(<<$], Bin/binary>>, Values, Nexts, Buf, Opt) ->\n    next(Bin, lists:reverse(Values), Nexts, Buf, Opt);",
        bug_new="array_next(<<$], Bin/binary>>, Values, Nexts, Buf, Opt) ->\n    next(Bin, Values, Nexts, Buf, Opt);",
        subtopic="json_array_element_ordering",
        test_escript="""
#!/usr/bin/env escript
%%! -pa .
main(_) ->
    {ok, [1, 2, 3, 4], <<>>} = jsone_decode:decode(<<"[1,2,3,4]">>),
    {ok, #{<<"a">> := [<<"x">>, <<"y">>, <<"z">>]}, <<>>} =
        jsone_decode:decode(<<"{\\"a\\":[\\"x\\",\\"y\\",\\"z\\"]}">>),
    {ok, [[1, 2], [3, 4]], <<>>} = jsone_decode:decode(<<"[[1,2],[3,4]]">>),
    io:format("WAVE38_PASS~n").
""",
    )

    # =========================================================================
    # TRAIN REPO 2: okeuday/pqueue (MIT) — 2 exec + 2 bugfix
    # =========================================================================
    _add_exec(
        train, errs,
        task_id="w38_erl_tr_pqueue_srv_01",
        split="train",
        oss_repo="okeuday/pqueue",
        repo_files=[
            ("src/pqueue2.erl", "pqueue2.erl"),
            ("test/queue_srv.erl", "queue_srv.erl"),
        ],
        escript_code="""
#!/usr/bin/env escript
%%! -pa .
main(_) ->
    {ok, _Pid} = queue_srv:start_link(pqueue2),
    ok = queue_srv:in(<<"low">>, 5),
    ok = queue_srv:in(<<"high1">>, -2),
    ok = queue_srv:in(<<"mid">>),
    ok = queue_srv:in(<<"high2">>, -2),
    Len0 = queue_srv:len(),
    All0 = queue_srv:to_list(),
    {value, V1, P1} = queue_srv:pout(),
    {value, V2} = queue_srv:out(0),
    {value, V3, P3} = queue_srv:pout(),
    {value, V4} = queue_srv:out(),
    EmptyAfter = queue_srv:is_empty(),
    ok = queue_srv:stop(),
    Out = #{
        len0 => Len0,
        all0 => All0,
        first_val => V1,
        first_prio => P1,
        prio0_val => V2,
        third_val => V3,
        third_prio => P3,
        last_val => V4,
        empty_after => EmptyAfter
    },
    io:format("~s~n", [json:encode(Out)]).
""",
        schema_description=(
            'JSON object with keys `"exit_code"` (int) and `"result"` (object with `"len0"`, '
            '`"first_prio"`, `"third_prio"` (ints), `"all0"` (list of strings), `"first_val"`, '
            '`"prio0_val"`, `"third_val"`, `"last_val"` (strings), `"empty_after"` (bool)).'
        ),
        subtopic="gen_server_skew_heap_priority_queue",
    )

    _add_exec(
        train, errs,
        task_id="w38_erl_tr_pqueue3_io_02",
        split="train",
        oss_repo="okeuday/pqueue",
        repo_files=[("src/pqueue3.erl", "pqueue3.erl")],
        extra_input_files={
            "jobs.txt": "3:backup\n-2:alert\n0:sync\n-2:pager\n3:archive\n",
        },
        watch_files=["schedule.txt"],
        escript_code="""
#!/usr/bin/env escript
%%! -pa .
drain(Q, Acc) ->
    case pqueue3:pout(Q) of
        {empty, _} -> lists:reverse(Acc);
        {{value, V, P}, Q1} -> drain(Q1, [{P, V} | Acc])
    end.

main(_) ->
    {ok, Bin} = file:read_file("jobs.txt"),
    Lines = [L || L <- binary:split(Bin, <<"\\n">>, [global]), L =/= <<>>],
    Q0 = lists:foldl(fun(Line, QAcc) ->
        [PStr, Name] = binary:split(Line, <<":">>),
        P = binary_to_integer(PStr),
        pqueue3:in(Name, P, QAcc)
    end, pqueue3:new([{priorities, 16}]), Lines),
    Len = pqueue3:len(Q0),
    Drained = drain(Q0, []),
    SchedBin = iolist_to_binary(
        [io_lib:format("~B:~s~n", [P, N]) || {P, N} <- Drained]
    ),
    ok = file:write_file("schedule.txt", SchedBin),
    Out = #{
        count => Len,
        order => [N || {_, N} <- Drained],
        priorities => [P || {P, _} <- Drained]
    },
    io:format("~s~n", [json:encode(Out)]).
""",
        schema_description=(
            'JSON object with keys `"exit_code"` (int), `"result"` (object with `"count"` (int), '
            '`"order"` (list of strings), `"priorities"` (list of ints)), and `"final_files"` '
            '(object mapping `"schedule.txt"` to its exact written contents).'
        ),
        subtopic="layered_tuple_pqueue_file_io",
    )

    _add_bugfix(
        train, errs,
        task_id="w38_erl_tr_pqueue_bugfix_pq3_03",
        split="train",
        oss_repo="okeuday/pqueue",
        repo_files=[("src/pqueue3.erl", "pqueue3.erl")],
        bug_file="pqueue3.erl",
        bug_old="when (P + Offset) < I ->",
        bug_new="when (P + Offset) > I ->",
        subtopic="priority_queue_min_index_tracking",
        test_escript="""
#!/usr/bin/env escript
%%! -pa .
main(_) ->
    Q0 = pqueue3:new([{priorities, 16}]),
    Q1 = pqueue3:in(low, 5, Q0),
    Q2 = pqueue3:in(high, -3, Q1),
    Q3 = pqueue3:in(mid, 0, Q2),
    {{value, high, -3}, Q4} = pqueue3:pout(Q3),
    {{value, mid, 0}, Q5} = pqueue3:pout(Q4),
    {{value, low, 5}, Q6} = pqueue3:pout(Q5),
    true = pqueue3:is_empty(Q6),
    io:format("WAVE38_PASS~n").
""",
    )

    _add_bugfix(
        train, errs,
        task_id="w38_erl_tr_pqueue_bugfix_srv_04",
        split="train",
        oss_repo="okeuday/pqueue",
        repo_files=[
            ("src/pqueue2.erl", "pqueue2.erl"),
            ("test/queue_srv.erl", "queue_srv.erl"),
        ],
        bug_file="queue_srv.erl",
        bug_old="handle_call({in, Item, Prio}, _F, #state { q = Q, mod = M } = S) ->\n    NQ = M:in(Item, Prio, Q),",
        bug_new="handle_call({in, Item, Prio}, _F, #state { q = Q, mod = M } = S) ->\n    NQ = M:in(Item, Q),",
        subtopic="gen_server_priority_forwarding",
        test_escript="""
#!/usr/bin/env escript
%%! -pa .
main(_) ->
    {ok, _} = queue_srv:start_link(pqueue2),
    ok = queue_srv:in(slow, 10),
    ok = queue_srv:in(urgent, -5),
    ok = queue_srv:in(normal, 0),
    {value, urgent, -5} = queue_srv:pout(),
    {value, normal, 0} = queue_srv:pout(),
    {value, slow, 10} = queue_srv:pout(),
    ok = queue_srv:stop(),
    io:format("WAVE38_PASS~n").
""",
    )

    # =========================================================================
    # TRAIN REPO 3: seancribbs/neotoma (MIT) — 2 exec + 2 bugfix
    # =========================================================================
    _add_exec(
        train, errs,
        task_id="w38_erl_tr_neotoma_arith_io_01",
        split="train",
        oss_repo="seancribbs/neotoma",
        repo_files=[("extra/arithmetic.erl", "arithmetic.erl")],
        extra_input_files={
            "expr.txt": "(2+3)*(4+5)+6*7",
        },
        watch_files=["eval_log.txt"],
        escript_code="""
#!/usr/bin/env escript
%%! -pa .
main(_) ->
    FileVal = arithmetic:file("expr.txt"),
    Self = self(),
    Exprs = [{1, "1+2*3"}, {2, "(1+2)*3"}, {3, "2*(3+(4*5))"}],
    lists:foreach(fun({Id, E}) ->
        spawn(fun() -> Self ! {done, Id, arithmetic:parse(E)} end)
    end, Exprs),
    Vals = [V || {_, V} <- lists:sort([receive {done, I, V} -> {I, V} end || _ <- Exprs])],
    Log = io_lib:format("file=~B~nworkers=~p~n", [FileVal, Vals]),
    ok = file:write_file("eval_log.txt", iolist_to_binary(Log)),
    Out = #{
        file_val => FileVal,
        worker_vals => Vals,
        total => FileVal + lists:sum(Vals)
    },
    io:format("~s~n", [json:encode(Out)]).
""",
        schema_description=(
            'JSON object with keys `"exit_code"` (int), `"result"` (object with `"file_val"` (int), '
            '`"worker_vals"` (list of 3 ints), `"total"` (int)), and `"final_files"` (object mapping '
            '`"eval_log.txt"` to its exact written contents).'
        ),
        subtopic="packrat_peg_ets_memo_file_io",
    )

    _add_exec(
        train, errs,
        task_id="w38_erl_tr_neotoma_parse_02",
        split="train",
        oss_repo="seancribbs/neotoma",
        repo_files=[("src/neotoma_parse.erl", "neotoma_parse.erl")],
        escript_code="""
#!/usr/bin/env escript
%%! -pa .
main(_) ->
    Grammar = "expr <- term '+' expr / term;\\nterm <- [0-9]+;\\n",
    Parsed = neotoma_parse:parse(Grammar),
    RulesBin = proplists:get_value(rules, Parsed),
    {RootBin, {{line, RootLine}, {column, RootCol}}} = proplists:get_value(root, Parsed),
    [{gen_transform, HasTx}] = proplists:get_value(transform, Parsed),
    Combs = proplists:get_value(combinators, Parsed),
    CombNames = lists:sort([atom_to_binary(C, utf8) || C <- Combs]),
    HasExprSpec = binary:match(RulesBin, <<"-spec 'expr'">>) =/= nomatch,
    HasTermSpec = binary:match(RulesBin, <<"-spec 'term'">>) =/= nomatch,
    Out = #{
        root => RootBin,
        root_line => RootLine,
        root_col => RootCol,
        has_transform => HasTx,
        has_expr_spec => HasExprSpec,
        has_term_spec => HasTermSpec,
        combinators => CombNames
    },
    io:format("~s~n", [json:encode(Out)]).
""",
        schema_description=(
            'JSON object with keys `"exit_code"` (int) and `"result"` (object with `"root"` (string), '
            '`"root_line"`, `"root_col"` (ints), `"has_transform"`, `"has_expr_spec"`, `"has_term_spec"` '
            '(bools), and `"combinators"` (sorted list of combinator names)).'
        ),
        subtopic="peg_grammar_parser_ets_tables",
    )

    _add_bugfix(
        train, errs,
        task_id="w38_erl_tr_neotoma_bugfix_arith_03",
        split="train",
        oss_repo="seancribbs/neotoma",
        repo_files=[("extra/arithmetic.erl", "arithmetic.erl")],
        bug_file="arithmetic.erl",
        bug_old="  List when is_list(List) -> lists:nth(2,List)",
        bug_new="  List when is_list(List) -> lists:nth(1,List)",
        subtopic="peg_parenthesized_ast_extraction",
        test_escript="""
#!/usr/bin/env escript
%%! -pa .
main(_) ->
    7 = arithmetic:parse("1+2*3"),
    9 = arithmetic:parse("(1+2)*3"),
    26 = arithmetic:parse("(2+3)*(4+1)+1"),
    42 = arithmetic:parse("((6))*((7))"),
    io:format("WAVE38_PASS~n").
""",
    )

    _add_bugfix(
        train, errs,
        task_id="w38_erl_tr_neotoma_bugfix_seq_04",
        split="train",
        oss_repo="seancribbs/neotoma",
        repo_files=[("extra/arithmetic.erl", "arithmetic.erl")],
        bug_file="arithmetic.erl",
        bug_old="p_scan(_, [], Index, Accum) -> {lists:reverse( Accum ), [], Index};",
        bug_new="p_scan(_, [], Index, Accum) -> {Accum, [], Index};",
        subtopic="peg_scan_digit_accumulator_order",
        test_escript="""
#!/usr/bin/env escript
%%! -pa .
main(_) ->
    12 = arithmetic:parse("12"),
    46 = arithmetic:parse("12+34"),
    250 = arithmetic:parse("10*25"),
    137 = arithmetic:parse("(12+15)*5+2"),
    io:format("WAVE38_PASS~n").
""",
    )

    # =========================================================================
    # TRAIN REPO 4: devinus/poolboy (ISC) — 2 exec + 2 bugfix
    # =========================================================================
    _add_exec(
        train, errs,
        task_id="w38_erl_tr_poolboy_lifo_fifo_01",
        split="train",
        oss_repo="devinus/poolboy",
        repo_files=[
            ("src/poolboy_worker.erl", "poolboy_worker.erl"),
            ("src/poolboy_sup.erl", "poolboy_sup.erl"),
            ("src/poolboy.erl", "poolboy.erl"),
            ("test/poolboy_test_worker.erl", "poolboy_test_worker.erl"),
        ],
        escript_code="""
#!/usr/bin/env escript
%%! -pa .
fmt_status({State, Avail, Over, Mon}) ->
    #{state => atom_to_binary(State, utf8), avail => Avail, overflow => Over, monitors => Mon}.

main(_) ->
    %% LIFO pool: size=2, max_overflow=1
    {ok, PL} = poolboy:start_link([{worker_module, poolboy_test_worker}, {size, 2}, {max_overflow, 1}, {strategy, lifo}], []),
    S0 = fmt_status(poolboy:status(PL)),
    W1 = poolboy:checkout(PL),
    W2 = poolboy:checkout(PL),
    S_empty = fmt_status(poolboy:status(PL)),
    W3 = poolboy:checkout(PL),
    S_full = fmt_status(poolboy:status(PL)),
    FullResp = poolboy:checkout(PL, false),
    ok = poolboy:checkin(PL, W3),
    ok = poolboy:checkin(PL, W1),
    ok = poolboy:checkin(PL, W2),
    %% LIFO pops the most recently checked-in worker (W2)
    W_lifo = poolboy:checkout(PL),
    LifoReusedLast = (W_lifo =:= W2),
    ok = poolboy:checkin(PL, W_lifo),
    TxRes = poolboy:transaction(PL, fun(W) -> gen_server:call(W, ping) end),
    S_end = fmt_status(poolboy:status(PL)),
    ok = poolboy:stop(PL),

    %% FIFO pool: size=2, max_overflow=0
    {ok, PF} = poolboy:start_link([{worker_module, poolboy_test_worker}, {size, 2}, {max_overflow, 0}, {strategy, fifo}], []),
    F1 = poolboy:checkout(PF),
    F2 = poolboy:checkout(PF),
    ok = poolboy:checkin(PF, F1),
    ok = poolboy:checkin(PF, F2),
    %% FIFO pops the earliest checked-in worker (F1)
    F_next = poolboy:checkout(PF),
    FifoReusedFirst = (F_next =:= F1),
    ok = poolboy:checkin(PF, F_next),
    ok = poolboy:stop(PF),

    Out = #{
        s0 => S0,
        s_empty => S_empty,
        s_full => S_full,
        full_resp => atom_to_binary(FullResp, utf8),
        lifo_reused_last => LifoReusedLast,
        fifo_reused_first => FifoReusedFirst,
        tx_res => atom_to_binary(TxRes, utf8),
        s_end => S_end
    },
    io:format("~s~n", [json:encode(Out)]).
""",
        schema_description=(
            'JSON object with keys `"exit_code"` (int) and `"result"` (object with `"s0"`, `"s_empty"`, '
            '`"s_full"`, `"s_end"` (status objects with `"state"` (string), `"avail"`, `"overflow"`, '
            '`"monitors"` (ints)), `"full_resp"`, `"tx_res"` (strings), `"lifo_reused_last"`, '
            '`"fifo_reused_first"` (bools)).'
        ),
        subtopic="otp_poolboy_lifo_fifo_overflow",
    )

    _add_exec(
        train, errs,
        task_id="w38_erl_tr_poolboy_monitors_02",
        split="train",
        oss_repo="devinus/poolboy",
        repo_files=[
            ("src/poolboy_worker.erl", "poolboy_worker.erl"),
            ("src/poolboy_sup.erl", "poolboy_sup.erl"),
            ("src/poolboy.erl", "poolboy.erl"),
            ("test/poolboy_test_worker.erl", "poolboy_test_worker.erl"),
        ],
        escript_code="""
#!/usr/bin/env escript
%%! -pa .
wait_ready(Pool, 0) -> poolboy:status(Pool);
wait_ready(Pool, N) ->
    case poolboy:status(Pool) of
        {ready, 2, 0, 0} = S -> S;
        _ -> timer:sleep(10), wait_ready(Pool, N - 1)
    end.

main(_) ->
    {ok, Pool} = poolboy:start_link([{worker_module, poolboy_test_worker}, {size, 2}, {max_overflow, 0}], []),
    Self = self(),
    %% Spawn a client that checks out a worker and terminates without checkin
    {ClientPid, MRef} = spawn_monitor(fun() ->
        _W = poolboy:checkout(Pool),
        Self ! checked_out,
        receive stop -> ok end
    end),
    receive checked_out -> ok end,
    {ready, AvailDuring, 0, MonDuring} = poolboy:status(Pool),
    ClientPid ! stop,
    receive {'DOWN', MRef, process, ClientPid, normal} -> ok end,
    {StateAfterDown, AvailAfterDown, 0, MonAfterDown} = wait_ready(Pool, 50),

    %% Checkout a worker and kill it via `die`; poolboy must replace it
    W = poolboy:checkout(Pool),
    dead = gen_server:call(W, die),
    {StateAfterCrash, AvailAfterCrash, 0, MonAfterCrash} = wait_ready(Pool, 50),
    WNew = poolboy:checkout(Pool),
    Replaced = (WNew =/= W),
    ok = poolboy:checkin(Pool, WNew),
    ok = poolboy:stop(Pool),

    Out = #{
        avail_during => AvailDuring,
        mon_during => MonDuring,
        after_down_state => atom_to_binary(StateAfterDown, utf8),
        after_down_avail => AvailAfterDown,
        after_down_mon => MonAfterDown,
        after_crash_state => atom_to_binary(StateAfterCrash, utf8),
        after_crash_avail => AvailAfterCrash,
        after_crash_mon => MonAfterCrash,
        worker_replaced => Replaced
    },
    io:format("~s~n", [json:encode(Out)]).
""",
        schema_description=(
            'JSON object with keys `"exit_code"` (int) and `"result"` (object with `"avail_during"`, '
            '`"mon_during"`, `"after_down_avail"`, `"after_down_mon"`, `"after_crash_avail"`, '
            '`"after_crash_mon"` (ints), `"after_down_state"`, `"after_crash_state"` (strings), '
            '`"worker_replaced"` (bool)).'
        ),
        subtopic="otp_poolboy_monitors_crash_recovery",
    )

    _add_bugfix(
        train, errs,
        task_id="w38_erl_tr_poolboy_bugfix_strat_03",
        split="train",
        oss_repo="devinus/poolboy",
        repo_files=[
            ("src/poolboy_worker.erl", "poolboy_worker.erl"),
            ("src/poolboy_sup.erl", "poolboy_sup.erl"),
            ("src/poolboy.erl", "poolboy.erl"),
            ("test/poolboy_test_worker.erl", "poolboy_test_worker.erl"),
        ],
        bug_file="poolboy.erl",
        bug_old="get_worker_with_strategy(Workers, lifo) ->\n    queue:out_r(Workers).",
        bug_new="get_worker_with_strategy(Workers, lifo) ->\n    queue:out(Workers).",
        subtopic="poolboy_lifo_worker_strategy",
        test_escript="""
#!/usr/bin/env escript
%%! -pa .
main(_) ->
    {ok, Pool} = poolboy:start_link([{worker_module, poolboy_test_worker}, {size, 2}, {max_overflow, 0}, {strategy, lifo}], []),
    W1 = poolboy:checkout(Pool),
    W2 = poolboy:checkout(Pool),
    ok = poolboy:checkin(Pool, W1),
    ok = poolboy:checkin(Pool, W2),
    %% Sync via status call to ensure casts are processed
    {ready, 2, 0, 0} = poolboy:status(Pool),
    W3 = poolboy:checkout(Pool),
    case W3 =:= W2 of
        true ->
            ok = poolboy:checkin(Pool, W3),
            ok = poolboy:stop(Pool),
            io:format("WAVE38_PASS~n");
        false ->
            ok = poolboy:stop(Pool),
            io:format("FAIL: expected LIFO worker W2, got different worker~n"),
            halt(1)
    end.
""",
    )

    _add_bugfix(
        train, errs,
        task_id="w38_erl_tr_poolboy_bugfix_over_04",
        split="train",
        oss_repo="devinus/poolboy",
        repo_files=[
            ("src/poolboy_worker.erl", "poolboy_worker.erl"),
            ("src/poolboy_sup.erl", "poolboy_sup.erl"),
            ("src/poolboy.erl", "poolboy.erl"),
            ("test/poolboy_test_worker.erl", "poolboy_test_worker.erl"),
        ],
        bug_file="poolboy.erl",
        bug_old="{empty, _Left} when MaxOverflow > 0, Overflow < MaxOverflow ->",
        bug_new="{empty, _Left} when MaxOverflow > 0, Overflow =< MaxOverflow ->",
        subtopic="poolboy_max_overflow_bound",
        test_escript="""
#!/usr/bin/env escript
%%! -pa .
main(_) ->
    {ok, Pool} = poolboy:start_link([{worker_module, poolboy_test_worker}, {size, 1}, {max_overflow, 1}], []),
    W1 = poolboy:checkout(Pool, false),
    true = is_pid(W1),
    W2 = poolboy:checkout(Pool, false),
    true = is_pid(W2),
    case poolboy:checkout(Pool, false) of
        full ->
            {full, 0, 1, 2} = poolboy:status(Pool),
            ok = poolboy:checkin(Pool, W1),
            ok = poolboy:checkin(Pool, W2),
            ok = poolboy:stop(Pool),
            io:format("WAVE38_PASS~n");
        ExtraPid ->
            ok = poolboy:stop(Pool),
            io:format("FAIL: exceeded max_overflow=1, got ~p~n", [ExtraPid]),
            halt(1)
    end.
""",
    )

    # =========================================================================
    # TRAIN REPO 5: xslogic/phoebus (Apache-2.0) — 2 exec + 2 bugfix
    # =========================================================================
    _add_exec(
        train, errs,
        task_id="w38_erl_tr_phoebus_serde_io_01",
        split="train",
        oss_repo="xslogic/phoebus",
        repo_files=[
            ("include/phoebus.hrl", "phoebus.hrl"),
            ("src/serde.erl", "serde.erl"),
        ],
        watch_files=["graph.tsv"],
        escript_code="""
#!/usr/bin/env escript
%%! -pa .
main(_) ->
    V1 = {"1", "0", [{"1", "2"}, {"1", "3"}]},
    V2 = {"2", "inf", [{"1", "4"}]},
    Bin1 = list_to_binary(serde:serialize_rec(vertex, V1)),
    Bin2 = list_to_binary(serde:serialize_rec(vertex, V2)),
    Full = <<Bin1/binary, Bin2/binary>>,
    ok = file:write_file("graph.tsv", Full),
    {ok, Loaded} = file:read_file("graph.tsv"),
    %% Split mid-stream to exercise chunked binary deserialization & buffer carryover
    <<Part1:10/binary, Part2/binary>> = Loaded,
    {Recs1, Rem1} = serde:deserialize_stream(vertex, <<>>, Part1),
    {Recs2, Rem2} = serde:deserialize_stream(vertex, Rem1, Part2),
    AllRecs = lists:reverse(Recs1) ++ lists:reverse(Recs2),
    MsgBin = list_to_binary(serde:serialize_rec(msg, {"4", ["2:1", "3:1"]})),
    {MsgV, MsgList} = serde:deserialize_rec(msg, MsgBin),
    Out = #{
        part1_recs => length(Recs1),
        part1_rem_bytes => byte_size(Rem1),
        part2_rem_bytes => byte_size(Rem2),
        vertex_names => [list_to_binary(N) || {N, _, _} <- AllRecs],
        vertex_vals => [list_to_binary(V) || {_, V, _} <- AllRecs],
        msg_target => list_to_binary(MsgV),
        msg_list => [list_to_binary(M) || M <- lists:sort(MsgList)]
    },
    io:format("~s~n", [json:encode(Out)]).
""",
        schema_description=(
            'JSON object with keys `"exit_code"` (int), `"result"` (object with `"part1_recs"`, '
            '`"part1_rem_bytes"`, `"part2_rem_bytes"` (ints), `"vertex_names"`, `"vertex_vals"`, '
            '`"msg_list"` (lists of strings), `"msg_target"` (string)), and `"final_files"` '
            '(object mapping `"graph.tsv"` to its exact written contents).'
        ),
        subtopic="binary_graph_stream_serde_file_io",
    )

    _add_exec(
        train, errs,
        task_id="w38_erl_tr_phoebus_algos_ets_02",
        split="train",
        oss_repo="xslogic/phoebus",
        repo_files=[
            ("include/phoebus.hrl", "phoebus.hrl"),
            ("src/algos.erl", "algos.erl"),
            ("src/phoebus_utils.erl", "phoebus_utils.erl"),
        ],
        escript_code="""
#!/usr/bin/env escript
%%! -pa .
main(_) ->
    ets:new(all_nodes, [named_table, set, public]),
    ets:insert(all_nodes, {job1, [node_a, node_b, node_c]}),
    NodeMap = [atom_to_binary(phoebus_utils:map_to_node(job1, W), utf8) || W <- [1, 2, 3, 4]],
    {OwnerNode, OwnerW} = phoebus_utils:vertex_owner(job1, "v_alpha", 3),
    true = lists:member(OwnerNode, [node_a, node_b, node_c]),
    true = (OwnerW >= 1 andalso OwnerW =< 3),
    %% Run Pregel shortest_path supersteps
    {{_, V1Val, _}, Out1, Agg1, hold} = algos:shortest_path({"1", "1", [{"1", "2"}, {"1", "3"}]}, "0", []),
    {{_, V2Val, _}, Out2, Agg2, hold} = algos:shortest_path({"2", "2", [{"1", "4"}]}, Agg1, ["1"]),
    {{_, V4Val, _}, _Out4, Agg4, hold} = algos:shortest_path({"4", "4", []}, Agg2, ["3:2:1", "2:1"]),
    ets:delete(all_nodes),
    Out = #{
        node_map => NodeMap,
        v1_val => list_to_binary(V1Val),
        v1_out_count => length(Out1),
        v2_val => list_to_binary(V2Val),
        v2_out_msgs => [list_to_binary(M) || {_, M} <- Out2],
        v4_shortest => list_to_binary(V4Val),
        final_agg => list_to_binary(Agg4)
    },
    io:format("~s~n", [json:encode(Out)]).
""",
        schema_description=(
            'JSON object with keys `"exit_code"` (int) and `"result"` (object with `"node_map"`, '
            '`"v2_out_msgs"` (lists of strings), `"v1_val"`, `"v2_val"`, `"v4_shortest"`, `"final_agg"` '
            '(strings), and `"v1_out_count"` (int)).'
        ),
        subtopic="pregel_shortest_path_ets_routing",
    )

    _add_bugfix(
        train, errs,
        task_id="w38_erl_tr_phoebus_bugfix_utils_03",
        split="train",
        oss_repo="xslogic/phoebus",
        repo_files=[
            ("include/phoebus.hrl", "phoebus.hrl"),
            ("src/phoebus_utils.erl", "phoebus_utils.erl"),
        ],
        bug_file="phoebus_utils.erl",
        bug_old="map_to_node(_JobId, WorkerId, AllNodes) -> \n  NodeIdx = ((WorkerId - 1) rem length(AllNodes)) + 1,",
        bug_new="map_to_node(_JobId, WorkerId, AllNodes) -> \n  NodeIdx = (WorkerId rem length(AllNodes)) + 1,",
        subtopic="worker_to_node_index_mapping",
        test_escript="""
#!/usr/bin/env escript
%%! -pa .
main(_) ->
    Nodes = [n1, n2, n3],
    n1 = phoebus_utils:map_to_node(j, 1, Nodes),
    n2 = phoebus_utils:map_to_node(j, 2, Nodes),
    n3 = phoebus_utils:map_to_node(j, 3, Nodes),
    n1 = phoebus_utils:map_to_node(j, 4, Nodes),
    io:format("WAVE38_PASS~n").
""",
    )

    _add_bugfix(
        train, errs,
        task_id="w38_erl_tr_phoebus_bugfix_algos_04",
        split="train",
        oss_repo="xslogic/phoebus",
        repo_files=[("src/algos.erl", "algos.erl")],
        bug_file="algos.erl",
        bug_old="(length(Split) < length(CurrSh)) of",
        bug_new="(length(Split) > length(CurrSh)) of",
        subtopic="pregel_shortest_path_comparison",
        test_escript="""
#!/usr/bin/env escript
%%! -pa .
main(_) ->
    {{"4", Shortest1, _}, _, _, hold} =
        algos:shortest_path({"4", "4", []}, "0", ["3:2:1", "2:1", "5:4:3:2:1"]),
    "2:1" = Shortest1,
    {{"4", Shortest2, _}, _, _, hold} =
        algos:shortest_path({"4", "3:2:1", []}, "0", ["2:1", "6:5:4:3:2:1"]),
    "2:1" = Shortest2,
    io:format("WAVE38_PASS~n").
""",
    )

    # =========================================================================
    # EVAL REPO 1: cabol/shards (MIT) — 1 exec + 1 bugfix
    # =========================================================================
    _add_exec(
        ev, errs,
        task_id="w38_erl_ev_shards_meta_io_01",
        split="eval",
        oss_repo="cabol/shards",
        repo_files=[
            ("src/shards_meta.erl", "shards_meta.erl"),
            ("src/shards_opts.erl", "shards_opts.erl"),
            ("src/shards_enum.erl", "shards_enum.erl"),
            ("src/shards_lib.erl", "shards_lib.erl"),
        ],
        watch_files=["meta_summary.txt"],
        escript_code="""
#!/usr/bin/env escript
%%! -pa .
main(_) ->
    ParsedSet = shards_opts:parse([set, public, {keypos, 2}, {partitions, 4}, {parallel, true}]),
    ParsedOrd = shards_opts:parse([ordered_set, {partitions, 8}]),
    Meta = shards_meta:from_map(ParsedSet),
    Tab = shards_meta:init(w38_meta_tab, [named_table]),
    ok = shards_meta:put(Tab, '$tab_info', Meta),
    PartCount = shards_meta:partitions(Tab),
    KeyPos = shards_meta:keypos(Tab),
    ObjKey = shards_lib:object_key({rec, <<"k42">>, 99}, Meta),
    %% Parallel pmap spawns worker processes & collects results (note reverse accumulation order)
    PmapRes = lists:sort(shards_enum:pmap(fun(X) -> X * X end, [2, 3, 4, 5])),
    %% Early-halting reduce_while
    SumUntil = shards_enum:reduce_while(
        fun(X, Acc) when Acc + X > 10 -> {halt, Acc};
           (X, Acc) -> {cont, Acc + X}
        end, 0, [3, 4, 5, 6]
    ),
    %% Tabfile binary persistence round-trip
    ok = shards_lib:write_tabfile("state.tab", #{parts => PartCount, keypos => KeyPos, sum => SumUntil}),
    Reloaded = shards_lib:read_tabfile("state.tab"),
    ets:delete(Tab),
    SummaryBin = iolist_to_binary(
        io_lib:format("set_parts=~B ord_parts=~B keypos=~B sum=~B~n",
                      [PartCount, maps:get(partitions, ParsedOrd), KeyPos, maps:get(sum, Reloaded)])
    ),
    ok = file:write_file("meta_summary.txt", SummaryBin),
    Out = #{
        set_partitions => PartCount,
        ordered_partitions => maps:get(partitions, ParsedOrd),
        keypos => KeyPos,
        obj_key => ObjKey,
        pmap_squares => PmapRes,
        reduce_while_sum => SumUntil,
        reloaded_sum => maps:get(sum, Reloaded)
    },
    io:format("~s~n", [json:encode(Out)]).
""",
        schema_description=(
            'JSON object with keys `"exit_code"` (int), `"result"` (object with `"set_partitions"`, '
            '`"ordered_partitions"`, `"keypos"`, `"reduce_while_sum"`, `"reloaded_sum"` (ints), '
            '`"obj_key"` (string), `"pmap_squares"` (sorted list of ints)), and `"final_files"` '
            '(object mapping `"meta_summary.txt"` to its exact written contents).'
        ),
        subtopic="shards_ets_meta_pmap_file_io",
    )

    _add_bugfix(
        ev, errs,
        task_id="w38_erl_ev_shards_bugfix_opts_02",
        split="eval",
        oss_repo="cabol/shards",
        repo_files=[
            ("src/shards_meta.erl", "shards_meta.erl"),
            ("src/shards_opts.erl", "shards_opts.erl"),
        ],
        bug_file="shards_opts.erl",
        bug_old="    {ordered_set, ParsedOpts1} ->\n      ParsedOpts1#{partitions := 1};",
        bug_new="    {ordered_set, ParsedOpts1} ->\n      ParsedOpts1;",
        subtopic="shards_ordered_set_partition_constraint",
        test_escript="""
#!/usr/bin/env escript
%%! -pa .
main(_) ->
    M1 = shards_opts:parse([ordered_set, {partitions, 8}, public]),
    1 = maps:get(partitions, M1),
    M2 = shards_opts:parse([set, {partitions, 6}, {keypos, 2}]),
    6 = maps:get(partitions, M2),
    2 = maps:get(keypos, M2),
    io:format("WAVE38_PASS~n").
""",
    )

    # =========================================================================
    # EVAL REPO 2: fogfish/cache (Apache-2.0) — 1 exec + 1 bugfix
    # =========================================================================
    _add_exec(
        ev, errs,
        task_id="w38_erl_ev_cache_bucket_01",
        split="eval",
        oss_repo="fogfish/cache",
        repo_files=[
            ("src/cache.hrl", "cache.hrl"),
            ("src/cache_util.erl", "cache_util.erl"),
            ("src/cache_heap.erl", "cache_heap.erl"),
            ("src/cache_bucket.erl", "cache_bucket.erl"),
        ],
        escript_code="""
#!/usr/bin/env escript
%%! -pa .
main(_) ->
    %% Test cache_bucket gen_server backed by segmented ETS heap
    {ok, Pid} = cache_bucket:start_link([{n, 3}, {ttl, 600}, {size, 9}, {policy, lru}]),
    ok = gen_server:call(Pid, {put, <<"a">>, 101, undefined}),
    ok = gen_server:call(Pid, {put, <<"b">>, 202, undefined}),
    HasA = gen_server:call(Pid, {has, <<"a">>}),
    HasMissing = gen_server:call(Pid, {has, <<"zzz">>}),
    ValA = gen_server:call(Pid, {get, <<"a">>}),
    ValB = gen_server:call(Pid, {lookup, <<"b">>}),
    ok = gen_server:call(Pid, {remove, <<"a">>}),
    AfterRem = gen_server:call(Pid, {get, <<"a">>}),
    ok = gen_server:stop(Pid),

    %% Test cache_heap cardinality eviction (`ooc`) deterministically
    H0 = cache_heap:new(set, 2, 600, 4, undefined),
    SegCount0 = length(cache_heap:refs(H0)),
    {{_, WriteRef}, _} = cache_heap:split(H0),
    ets:insert(WriteRef, {k1, 1}),
    {SlipOk, H1} = cache_heap:slip(undefined, H0),
    ets:insert(WriteRef, {k2, 2}),
    {SlipOoc, H2} = cache_heap:slip(undefined, H1),
    SegCount2 = length(cache_heap:refs(H2)),
    _H3 = cache_heap:purge(undefined, H2),

    Out = #{
        has_a => HasA,
        has_missing => HasMissing,
        val_a => ValA,
        val_b => ValB,
        after_rem_undef => (AfterRem =:= undefined),
        seg_count0 => SegCount0,
        slip_ok => atom_to_binary(SlipOk, utf8),
        slip_ooc => atom_to_binary(SlipOoc, utf8),
        seg_count2 => SegCount2
    },
    io:format("~s~n", [json:encode(Out)]).
""",
        schema_description=(
            'JSON object with keys `"exit_code"` (int) and `"result"` (object with `"has_a"`, '
            '`"has_missing"`, `"after_rem_undef"` (bools), `"val_a"`, `"val_b"`, `"seg_count0"`, '
            '`"seg_count2"` (ints), `"slip_ok"`, `"slip_ooc"` (strings)).'
        ),
        subtopic="gen_server_segmented_ets_cache",
    )

    _add_bugfix(
        ev, errs,
        task_id="w38_erl_ev_cache_bugfix_util_02",
        split="eval",
        oss_repo="fogfish/cache",
        repo_files=[
            ("src/cache.hrl", "cache.hrl"),
            ("src/cache_util.erl", "cache_util.erl"),
            ("src/cache_heap.erl", "cache_heap.erl"),
        ],
        bug_file="cache_util.erl",
        bug_old="mdiv(X, Y) ->\n   X div Y.",
        bug_new="mdiv(X, Y) ->\n   X rem Y.",
        subtopic="cache_segment_quota_division",
        test_escript="""
#!/usr/bin/env escript
%%! -pa .
main(_) ->
    undefined = cache_util:mdiv(undefined, 4),
    undefined = cache_util:mdiv(100, undefined),
    25 = cache_util:mdiv(100, 4),
    5 = cache_util:mdiv(10, 2),
    %% With cardinality=6 and n=2, per-segment quota is 6 div 2 = 3 (not 6 rem 2 = 0!)
    H0 = cache_heap:new(set, 2, 600, 6, undefined),
    {{_, Ref}, _} = cache_heap:split(H0),
    ets:insert(Ref, {k1, 1}),
    {ok, H1} = cache_heap:slip(undefined, H0),
    ets:insert(Ref, {k2, 2}),
    {ok, H2} = cache_heap:slip(undefined, H1),
    ets:insert(Ref, {k3, 3}),
    {ooc, H3} = cache_heap:slip(undefined, H2),
    _ = cache_heap:purge(undefined, H3),
    io:format("WAVE38_PASS~n").
""",
    )

    return train, ev, errs
