#!/usr/bin/env python3
"""Wave 31 Erlang real-OSS task specifications (~40 train + 10 eval).

Standalone & multi-module real OSS `.erl` libraries compiled with `erlc` and
executed via `escript` (`OTP 28`), covering pattern matching, binary bit-syntax
parsers, PATRICIA tries, actor message-passing pipelines, ETS tables, zlib
streams, backoff state machines, and real file I/O (`file:read_file`,
`file:write_file`, `jsx_consult`) across 11 strictly permissive OSS repos
(7 train, 4 disjoint eval).
"""

from __future__ import annotations

from typing import Any

from wave31_prolog_forth_ocaml_erlang import (
    build_track_a_row,
    build_track_b_row,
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
    summary_note: str,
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
            "timeout_s": 15,
        }
        row = build_track_a_row(
            task_id=task_id,
            split=split,
            language="erlang",
            oss_repo=oss_repo,
            oss_files=oss_list,
            workspace_files=ws,
            run_config=run_cfg,
            schema_description=schema_description,
            output_extractor=_erl_json_extractor(watch_files),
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
    test_escript: str,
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
            "timeout_s": 15,
        }
        row = build_track_b_row(
            task_id=task_id,
            split=split,
            language="erlang",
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


def build_erlang_rows() -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, str]]]:
    train: list[dict[str, Any]] = []
    ev: list[dict[str, Any]] = []
    errs: list[dict[str, str]] = []

    # =========================================================================
    # TRAIN REPO 1: mochi/mochiweb (MIT)
    # =========================================================================
    _add_exec(
        train, errs,
        task_id="w31_erl_tr_mochihex_01",
        split="train",
        oss_repo="mochi/mochiweb",
        repo_files=[("src/mochihex.erl", "mochihex.erl")],
        escript_code="""
#!/usr/bin/env escript
%%! -pa .
main(_) ->
    H1 = list_to_binary(mochihex:to_hex(<<16#DE, 16#AD, 16#BE, 16#EF>>)),
    H2 = list_to_binary(mochihex:to_hex(255)),
    B = mochihex:to_bin("4f5450"),
    N = mochihex:to_int("1aF"),
    io:format("~s~n", [json:encode(#{h1 => H1, h2 => H2, bin_utf8 => B, n => N})]).
""",
        schema_description=(
            'JSON object with keys `"exit_code"` (int) and `"result"` (object with `"h1"`, `"h2"`, '
            '`"bin_utf8"` (strings) and `"n"` (int)).'
        ),
        summary_note="Traces `mochihex` binary/int hex encoding, hex-to-binary decoding, and hex integer parsing.",
    )

    _add_exec(
        train, errs,
        task_id="w31_erl_tr_mochihex_actors_02",
        split="train",
        oss_repo="mochi/mochiweb",
        repo_files=[("src/mochihex.erl", "mochihex.erl")],
        escript_code="""
#!/usr/bin/env escript
%%! -pa .
main(_) ->
    Self = self(),
    Inputs = [{1, <<"hi">>}, {2, <<"erl">>}, {3, <<1, 2, 255>>}],
    lists:foreach(fun({Id, Bin}) ->
        spawn(fun() ->
            Self ! {done, Id, list_to_binary(mochihex:to_hex(Bin))}
        end)
    end, Inputs),
    Collected = lists:sort([receive {done, I, H} -> {I, H} end || _ <- Inputs]),
    Out = [H || {_, H} <- Collected],
    io:format("~s~n", [json:encode(#{hex_list => Out, workers => length(Out)})]).
""",
        schema_description=(
            'JSON object with keys `"exit_code"` (int) and `"result"` (object with `"hex_list"` '
            '(list of 3 hex strings ordered by worker ID 1..3) and `"workers"` (int)).'
        ),
        summary_note="Spawns 3 Erlang actor processes encoding binaries with `mochihex:to_hex/1` and collects sorted results.",
    )

    _add_exec(
        train, errs,
        task_id="w31_erl_tr_mochiutf8_03",
        split="train",
        oss_repo="mochi/mochiweb",
        repo_files=[("src/mochiutf8.erl", "mochiutf8.erl")],
        escript_code="""
#!/usr/bin/env escript
%%! -pa .
main(_) ->
    Valid = <<"hello-utf8">>,
    Bad = <<16#61, 16#ff, 16#62>>,
    V1 = mochiutf8:valid_utf8_bytes(Valid),
    V2 = mochiutf8:valid_utf8_bytes(Bad),
    Len = mochiutf8:len(<<"abc", 195, 169>>),
    Cps = mochiutf8:codepoints_to_bytes([65, 66, 67]),
    io:format("~s~n", [json:encode(#{valid1 => V1, valid2 => V2, char_len => Len, cps => Cps})]).
""",
        schema_description=(
            'JSON object with keys `"exit_code"` (int) and `"result"` (object with `"valid1"`, `"valid2"` '
            '(bools), `"char_len"` (int), `"cps"` (string)).'
        ),
        summary_note="Validates UTF-8 byte sequences, counts codepoints, and encodes codepoints via `mochiutf8`.",
    )

    _add_exec(
        train, errs,
        task_id="w31_erl_tr_mochiweb_headers_04",
        split="train",
        oss_repo="mochi/mochiweb",
        repo_files=[("src/mochiweb_headers.erl", "mochiweb_headers.erl")],
        escript_code="""
#!/usr/bin/env escript
%%! -pa .
main(_) ->
    H0 = mochiweb_headers:make([{"Content-Type", "application/json"}, {"X-Tag", "v1"}]),
    H1 = mochiweb_headers:enter("x-tag", "v2", H0),
    H2 = mochiweb_headers:insert("Accept", "text/plain", H1),
    H3 = mochiweb_headers:insert("accept", "text/html", H2),
    CT = list_to_binary(mochiweb_headers:get_value("content-type", H3)),
    Tag = list_to_binary(mochiweb_headers:get_value("X-TAG", H3)),
    Acc = list_to_binary(mochiweb_headers:get_value("Accept", H3)),
    io:format("~s~n", [json:encode(#{ct => CT, tag => Tag, accept => Acc})]).
""",
        schema_description=(
            'JSON object with keys `"exit_code"` (int) and `"result"` (object with string keys '
            '`"ct"`, `"tag"`, `"accept"`).'
        ),
        summary_note="Traces case-insensitive HTTP header enter (replace) vs insert (comma-join) in `mochiweb_headers`.",
    )

    _add_exec(
        train, errs,
        task_id="w31_erl_tr_mochiweb_headers_io_05",
        split="train",
        oss_repo="mochi/mochiweb",
        repo_files=[("src/mochiweb_headers.erl", "mochiweb_headers.erl")],
        extra_input_files={"hdrs.txt": "Host: api.test\nX-Mode: fast\nhost: override.test\n"},
        watch_files=["resolved_hdrs.txt"],
        escript_code="""
#!/usr/bin/env escript
%%! -pa .
main(_) ->
    {ok, Bin} = file:read_file("hdrs.txt"),
    Lines = binary:split(Bin, <<"\\n">>, [global, trim_all]),
    H = lists:foldl(fun(L, Acc) ->
        [K, V] = binary:split(L, <<": ">>),
        mochiweb_headers:enter(binary_to_list(K), binary_to_list(V), Acc)
    end, mochiweb_headers:empty(), Lines),
    Host = list_to_binary(mochiweb_headers:get_value("host", H)),
    Mode = list_to_binary(mochiweb_headers:get_value("x-mode", H)),
    ok = file:write_file("resolved_hdrs.txt", <<Host/binary, "|", Mode/binary, "\\n">>),
    io:format("~s~n", [json:encode(#{host => Host, mode => Mode, count => length(mochiweb_headers:to_list(H))})]).
""",
        schema_description=(
            'JSON object with keys `"exit_code"` (int), `"result"` (object with `"host"`, `"mode"` (strings) '
            'and `"count"` (int)), and `"final_files"` (object with key `"resolved_hdrs.txt"`).'
        ),
        summary_note="Reads HTTP header lines from `hdrs.txt`, merges via `mochiweb_headers:enter/3`, and writes `resolved_hdrs.txt`.",
    )

    _add_exec(
        train, errs,
        task_id="w31_erl_tr_mochinum_06",
        split="train",
        oss_repo="mochi/mochiweb",
        repo_files=[("src/mochinum.erl", "mochinum.erl")],
        escript_code="""
#!/usr/bin/env escript
%%! -pa .
main(_) ->
    D1 = list_to_binary(mochinum:digits(0.1)),
    D2 = list_to_binary(mochinum:digits(1234.5)),
    {M, E} = mochinum:frexp(8.0),
    I = mochinum:int_pow(3, 5),
    io:format("~s~n", [json:encode(#{d1 => D1, d2 => D2, mantissa => M, exp => E, pow35 => I})]).
""",
        schema_description=(
            'JSON object with keys `"exit_code"` (int) and `"result"` (object with `"d1"`, `"d2"` (strings), '
            '`"mantissa"` (float), `"exp"` (int), `"pow35"` (int)).'
        ),
        summary_note="Traces shortest decimal float formatting (`digits/1`), `frexp/1`, and `int_pow/2` in `mochinum`.",
    )

    _add_exec(
        train, errs,
        task_id="w31_erl_tr_mochihex_io_07",
        split="train",
        oss_repo="mochi/mochiweb",
        repo_files=[("src/mochihex.erl", "mochihex.erl")],
        extra_input_files={"hex_in.txt": "45726c616e67\n4f5450\n"},
        watch_files=["decoded.txt"],
        escript_code="""
#!/usr/bin/env escript
%%! -pa .
main(_) ->
    {ok, Bin} = file:read_file("hex_in.txt"),
    Lines = [L || L <- binary:split(Bin, <<"\\n">>, [global, trim_all])],
    Decoded = [mochihex:to_bin(binary_to_list(L)) || L <- Lines],
    OutBin = iolist_to_binary([[D, <<"\\n">>] || D <- Decoded]),
    ok = file:write_file("decoded.txt", OutBin),
    io:format("~s~n", [json:encode(#{words => Decoded, count => length(Decoded)})]).
""",
        schema_description=(
            'JSON object with keys `"exit_code"` (int), `"result"` (object with `"words"` (list of 2 strings) '
            'and `"count"` (int)), and `"final_files"` (object with key `"decoded.txt"`).'
        ),
        summary_note="Reads hex lines from `hex_in.txt`, decodes with `mochihex:to_bin/1`, and writes `decoded.txt`.",
    )

    # Track B bugfixes on mochi/mochiweb
    _add_bugfix(
        train, errs,
        task_id="w31_erl_tr_bug_mochihex_nibbles_01",
        split="train",
        oss_repo="mochi/mochiweb",
        repo_files=[("src/mochihex.erl", "mochihex.erl")],
        bug_file="mochihex.erl",
        bug_old="to_hex(<<C1:4, C2:4, Rest/binary>>, Acc) ->\n    to_hex(Rest, [hexdigit(C2), hexdigit(C1) | Acc]).",
        bug_new="to_hex(<<C1:4, C2:4, Rest/binary>>, Acc) ->\n    to_hex(Rest, [hexdigit(C1), hexdigit(C2) | Acc]).",
        bug_description="to_hex/2 pushes C1 before C2 onto Acc, swapping every pair of hex nibbles after lists:reverse",
        test_escript="""
#!/usr/bin/env escript
%%! -pa .
main(_) ->
    Got = mochihex:to_hex(<<16#12, 16#ab, 16#ef>>),
    case Got of
        "12abef" -> io:format("WAVE31_PASS~n");
        Other -> io:format("FAIL got=~p~n", [Other]), halt(1)
    end.
""",
    )

    _add_bugfix(
        train, errs,
        task_id="w31_erl_tr_bug_mochihex_dehex_02",
        split="train",
        oss_repo="mochi/mochiweb",
        repo_files=[("src/mochihex.erl", "mochihex.erl")],
        bug_file="mochihex.erl",
        bug_old="dehex(C) when C >= $a, C =< $f ->\n    C - $a + 10;",
        bug_new="dehex(C) when C >= $a, C =< $f ->\n    C - $a + 11;",
        bug_description="dehex/1 adds 11 instead of 10 for lowercase hex digits a..f",
        test_escript="""
#!/usr/bin/env escript
%%! -pa .
main(_) ->
    case {mochihex:dehex($a), mochihex:to_bin("cafe")} of
        {10, <<16#ca, 16#fe>>} -> io:format("WAVE31_PASS~n");
        Other -> io:format("FAIL ~p~n", [Other]), halt(1)
    end.
""",
    )

    _add_bugfix(
        train, errs,
        task_id="w31_erl_tr_bug_mochihex_int_03",
        split="train",
        oss_repo="mochi/mochiweb",
        repo_files=[("src/mochihex.erl", "mochihex.erl")],
        bug_file="mochihex.erl",
        bug_old="to_hex_int(I, Acc) ->\n    to_hex_int(I bsr 4, [hexdigit(I band 15) | Acc]).",
        bug_new="to_hex_int(I, Acc) ->\n    to_hex_int(I bsr 4, [hexdigit(I band 7) | Acc]).",
        bug_description="to_hex_int/2 masks with `I band 7` (3 bits) instead of `I band 15` (4 bits)",
        test_escript="""
#!/usr/bin/env escript
%%! -pa .
main(_) ->
    case {mochihex:to_hex(255), mochihex:to_hex(16#1a9)} of
        {"ff", "1a9"} -> io:format("WAVE31_PASS~n");
        Other -> io:format("FAIL ~p~n", [Other]), halt(1)
    end.
""",
    )

    # =========================================================================
    # TRAIN REPO 2: basho/cuttlefish (Apache-2.0)
    # =========================================================================
    _add_exec(
        train, errs,
        task_id="w31_erl_tr_cuttlefish_bytesize_01",
        split="train",
        oss_repo="basho/cuttlefish",
        repo_files=[
            ("src/cuttlefish_util.erl", "cuttlefish_util.erl"),
            ("src/cuttlefish_bytesize.erl", "cuttlefish_bytesize.erl"),
        ],
        escript_code="""
#!/usr/bin/env escript
%%! -pa .
main(_) ->
    P1 = cuttlefish_bytesize:parse("4KB"),
    P2 = cuttlefish_bytesize:parse("2mb"),
    P3 = cuttlefish_bytesize:parse("1GB"),
    S1 = list_to_binary(cuttlefish_bytesize:to_string(2048)),
    S2 = list_to_binary(cuttlefish_bytesize:to_string(1048576 * 5)),
    S3 = list_to_binary(cuttlefish_bytesize:to_string(1025)),
    io:format("~s~n", [json:encode(#{p1 => P1, p2 => P2, p3 => P3, s1 => S1, s2 => S2, s3 => S3})]).
""",
        schema_description=(
            'JSON object with keys `"exit_code"` (int) and `"result"` (object with `"p1"`, `"p2"`, `"p3"` '
            '(ints) and `"s1"`, `"s2"`, `"s3"` (strings)).'
        ),
        summary_note="Parses and formats KB/MB/GB byte sizes using `basho/cuttlefish` `cuttlefish_bytesize`.",
    )

    _add_exec(
        train, errs,
        task_id="w31_erl_tr_cuttlefish_duration_02",
        split="train",
        oss_repo="basho/cuttlefish",
        repo_files=[
            ("src/cuttlefish_duration.hrl", "cuttlefish_duration.hrl"),
            ("src/cuttlefish_util.erl", "cuttlefish_util.erl"),
            ("src/cuttlefish_duration_parse.erl", "cuttlefish_duration_parse.erl"),
            ("src/cuttlefish_duration.erl", "cuttlefish_duration.erl"),
        ],
        escript_code="""
#!/usr/bin/env escript
%%! -pa .
main(_) ->
    Ms1 = cuttlefish_duration:parse("2m30s", ms),
    S1 = cuttlefish_duration:parse("1h15m", s),
    Str = list_to_binary(cuttlefish_duration:to_string(90000, ms)),
    io:format("~s~n", [json:encode(#{ms1 => Ms1, s1 => S1, str90s => Str})]).
""",
        schema_description=(
            'JSON object with keys `"exit_code"` (int) and `"result"` (object with `"ms1"` (int), '
            '`"s1"` (int), `"str90s"` (string)).'
        ),
        summary_note="Parses compound durations (`2m30s`, `1h15m`) and formats milliseconds via `cuttlefish_duration`.",
    )

    _add_exec(
        train, errs,
        task_id="w31_erl_tr_cuttlefish_bytesize_actors_03",
        split="train",
        oss_repo="basho/cuttlefish",
        repo_files=[
            ("src/cuttlefish_util.erl", "cuttlefish_util.erl"),
            ("src/cuttlefish_bytesize.erl", "cuttlefish_bytesize.erl"),
        ],
        escript_code="""
#!/usr/bin/env escript
%%! -pa .
main(_) ->
    Self = self(),
    Specs = [{1, "512"}, {2, "8KB"}, {3, "3MB"}],
    lists:foreach(fun({I, S}) ->
        spawn(fun() -> Self ! {sz, I, cuttlefish_bytesize:parse(S)} end)
    end, Specs),
    Res = lists:sort([receive {sz, I, V} -> {I, V} end || _ <- Specs]),
    Vals = [V || {_, V} <- Res],
    io:format("~s~n", [json:encode(#{vals => Vals, sum => lists:sum(Vals)})]).
""",
        schema_description=(
            'JSON object with keys `"exit_code"` (int) and `"result"` (object with `"vals"` (list of 3 ints) '
            'and `"sum"` (int)).'
        ),
        summary_note="Parses byte sizes in parallel across 3 Erlang actors using `cuttlefish_bytesize`.",
    )

    _add_exec(
        train, errs,
        task_id="w31_erl_tr_cuttlefish_io_04",
        split="train",
        oss_repo="basho/cuttlefish",
        repo_files=[
            ("src/cuttlefish_util.erl", "cuttlefish_util.erl"),
            ("src/cuttlefish_bytesize.erl", "cuttlefish_bytesize.erl"),
        ],
        extra_input_files={"limits.conf": "cache=4MB\nbuffer=16KB\nring=512\n"},
        watch_files=["bytes.txt"],
        escript_code="""
#!/usr/bin/env escript
%%! -pa .
main(_) ->
    {ok, Bin} = file:read_file("limits.conf"),
    Lines = binary:split(Bin, <<"\\n">>, [global, trim_all]),
    Pairs = lists:map(fun(L) ->
        [K, V] = binary:split(L, <<"=">>),
        {K, cuttlefish_bytesize:parse(binary_to_list(V))}
    end, Lines),
    Total = lists:sum([B || {_, B} <- Pairs]),
    Out = iolist_to_binary([[K, <<":">>, integer_to_binary(B), <<"\\n">>] || {K, B} <- Pairs]),
    ok = file:write_file("bytes.txt", Out),
    io:format("~s~n", [json:encode(#{total_bytes => Total, count => length(Pairs)})]).
""",
        schema_description=(
            'JSON object with keys `"exit_code"` (int), `"result"` (object with `"total_bytes"` (int) '
            'and `"count"` (int)), and `"final_files"` (object with key `"bytes.txt"`).'
        ),
        summary_note="Reads `limits.conf`, resolves byte-size units via `cuttlefish_bytesize`, and writes `bytes.txt`.",
    )

    _add_bugfix(
        train, errs,
        task_id="w31_erl_tr_bug_cuttlefish_bytesize_01",
        split="train",
        oss_repo="basho/cuttlefish",
        repo_files=[
            ("src/cuttlefish_util.erl", "cuttlefish_util.erl"),
            ("src/cuttlefish_bytesize.erl", "cuttlefish_bytesize.erl"),
        ],
        bug_file="cuttlefish_bytesize.erl",
        bug_old="        {_, 0, _} ->\n            integer_to_list(Bytez div ?MEGABYTE) ++ \"MB\";",
        bug_new="        {_, 0, _} ->\n            integer_to_list(Bytez div ?KILOBYTE) ++ \"MB\";",
        bug_description="to_string/1 divides by ?KILOBYTE instead of ?MEGABYTE when formatting MB values",
        test_escript="""
#!/usr/bin/env escript
%%! -pa .
main(_) ->
    case {cuttlefish_bytesize:to_string(2097152), cuttlefish_bytesize:to_string(1024)} of
        {"2MB", "1KB"} -> io:format("WAVE31_PASS~n");
        Other -> io:format("FAIL ~p~n", [Other]), halt(1)
    end.
""",
    )

    _add_bugfix(
        train, errs,
        task_id="w31_erl_tr_bug_cuttlefish_parse_02",
        split="train",
        oss_repo="basho/cuttlefish",
        repo_files=[
            ("src/cuttlefish_util.erl", "cuttlefish_util.erl"),
            ("src/cuttlefish_bytesize.erl", "cuttlefish_bytesize.erl"),
        ],
        bug_file="cuttlefish_bytesize.erl",
        bug_old="bmult(Quantity, Multiplier) ->\n    Quantity * Multiplier.",
        bug_new="bmult(Quantity, Multiplier) ->\n    Quantity + Multiplier.",
        bug_description="bmult/2 adds Multiplier instead of multiplying Quantity * Multiplier",
        test_escript="""
#!/usr/bin/env escript
%%! -pa .
main(_) ->
    case {cuttlefish_bytesize:parse("3KB"), cuttlefish_bytesize:parse("2MB")} of
        {3072, 2097152} -> io:format("WAVE31_PASS~n");
        Other -> io:format("FAIL ~p~n", [Other]), halt(1)
    end.
""",
    )

    _add_bugfix(
        train, errs,
        task_id="w31_erl_tr_bug_cuttlefish_rem_03",
        split="train",
        oss_repo="basho/cuttlefish",
        repo_files=[
            ("src/cuttlefish_util.erl", "cuttlefish_util.erl"),
            ("src/cuttlefish_bytesize.erl", "cuttlefish_bytesize.erl"),
        ],
        bug_file="cuttlefish_bytesize.erl",
        bug_old='        {0, _, _} ->\n            integer_to_list(Bytez div ?GIGABYTE) ++ "GB";',
        bug_new='        {0, _, _} ->\n            integer_to_list(Bytez div ?MEGABYTE) ++ "GB";',
        bug_description="to_string/1 divides by ?MEGABYTE instead of ?GIGABYTE when formatting GB multiples",
        test_escript="""
#!/usr/bin/env escript
%%! -pa .
main(_) ->
    case {cuttlefish_bytesize:to_string(1073741824), cuttlefish_bytesize:to_string(2147483648)} of
        {"1GB", "2GB"} -> io:format("WAVE31_PASS~n");
        Other -> io:format("FAIL ~p~n", [Other]), halt(1)
    end.
""",
    )

    # =========================================================================
    # TRAIN REPO 3: benoitc/hackney (Apache-2.0) — CIDR, binary strings, deflate
    # =========================================================================
    _add_exec(
        train, errs,
        task_id="w31_erl_tr_hackney_cidr_01",
        split="train",
        oss_repo="benoitc/hackney",
        repo_files=[("src/hackney_cidr.erl", "hackney_cidr.erl")],
        escript_code="""
#!/usr/bin/env escript
%%! -pa .
main(_) ->
    Net = hackney_cidr:parse(<<"192.168.1.0/24">>),
    M1 = hackney_cidr:contains({192, 168, 1, 42}, Net),
    M2 = hackney_cidr:contains({192, 168, 2, 1}, Net),
    M3 = hackney_cidr:contains({10, 0, 5, 9}, hackney_cidr:parse(<<"10.0.0.0/16">>)),
    V4 = hackney_cidr:is_ipv4({192, 168, 1, 42}),
    io:format("~s~n", [json:encode(#{m1 => M1, m2 => M2, m3 => M3, is_v4 => V4})]).
""",
        schema_description=(
            'JSON object with keys `"exit_code"` (int) and `"result"` (object with boolean keys '
            '`"m1"`, `"m2"`, `"m3"`, `"is_v4"`).'
        ),
        summary_note="Evaluates IPv4 CIDR containment and IPv4 check using `benoitc/hackney` `hackney_cidr`.",
    )

    _add_exec(
        train, errs,
        task_id="w31_erl_tr_hackney_bstr_02",
        split="train",
        oss_repo="benoitc/hackney",
        repo_files=[("src/hackney_bstr.erl", "hackney_bstr.erl")],
        escript_code="""
#!/usr/bin/env escript
%%! -pa .
main(_) ->
    Low = hackney_bstr:to_lower(<<"Content-Type">>),
    Trim = hackney_bstr:trim(<<"  hello world \\t ">>),
    Joined = hackney_bstr:join([<<"a">>, <<"b">>, <<"c">>], <<"-">>),
    Hex = hackney_bstr:to_hex(<<"OK">>),
    io:format("~s~n", [json:encode(#{low => Low, trim => Trim, joined => Joined, hex => Hex})]).
""",
        schema_description=(
            'JSON object with keys `"exit_code"` (int) and `"result"` (object with string keys '
            '`"low"`, `"trim"`, `"joined"`, `"hex"`).'
        ),
        summary_note="Traces binary string lowercasing, trimming, joining, and hex helpers in `hackney_bstr`.",
    )

    _add_exec(
        train, errs,
        task_id="w31_erl_tr_hackney_deflate_03",
        split="train",
        oss_repo="benoitc/hackney",
        repo_files=[("src/hackney_deflate.erl", "hackney_deflate.erl")],
        escript_code="""
#!/usr/bin/env escript
%%! -pa .
main(_) ->
    Payload = <<"erlang-zlib-stream-payload-12345">>,
    Comp = zlib:compress(Payload),
    Z1 = zlib:open(), ok = zlib:inflateInit(Z1),
    {ok, Dec} = hackney_deflate:inflate(Z1, Comp, 100),
    zlib:close(Z1),
    Z2 = zlib:open(), ok = zlib:inflateInit(Z2),
    TooBig = hackney_deflate:inflate(Z2, Comp, 10),
    zlib:close(Z2),
    ErrAtom = case TooBig of {error, E} -> atom_to_binary(E); _ -> <<"ok">> end,
    io:format("~s~n", [json:encode(#{decoded => Dec, small_limit_err => ErrAtom})]).
""",
        schema_description=(
            'JSON object with keys `"exit_code"` (int) and `"result"` (object with `"decoded"` (string) '
            'and `"small_limit_err"` (string)).'
        ),
        summary_note="Inflates a zlib stream within and exceeding size limit using `hackney_deflate:inflate/3`.",
    )

    _add_bugfix(
        train, errs,
        task_id="w31_erl_tr_bug_hackney_deflate_01",
        split="train",
        oss_repo="benoitc/hackney",
        repo_files=[("src/hackney_deflate.erl", "hackney_deflate.erl")],
        bug_file="hackney_deflate.erl",
        bug_old="do_inflate(_, Size, Limit, _, _) when Size > Limit ->\n\t{error, size_error};",
        bug_new="do_inflate(_, Size, Limit, _, _) when Size < Limit ->\n\t{error, size_error};",
        bug_description="do_inflate/5 rejects payloads when Size < Limit instead of Size > Limit",
        test_escript="""
#!/usr/bin/env escript
%%! -pa .
main(_) ->
    Comp = zlib:compress(<<"hello-hackney">>),
    Z1 = zlib:open(), ok = zlib:inflateInit(Z1),
    R1 = hackney_deflate:inflate(Z1, Comp, 100),
    zlib:close(Z1),
    Z2 = zlib:open(), ok = zlib:inflateInit(Z2),
    R2 = hackney_deflate:inflate(Z2, Comp, 5),
    zlib:close(Z2),
    case {R1, R2} of
        {{ok, <<"hello-hackney">>}, {error, size_error}} -> io:format("WAVE31_PASS~n");
        Other -> io:format("FAIL ~p~n", [Other]), halt(1)
    end.
""",
    )

    _add_bugfix(
        train, errs,
        task_id="w31_erl_tr_bug_hackney_deflate_rev_02",
        split="train",
        oss_repo="benoitc/hackney",
        repo_files=[("src/hackney_deflate.erl", "hackney_deflate.erl")],
        bug_file="hackney_deflate.erl",
        bug_old="do_inflate(_, _, _, finished, Acc) ->\n\t{ok, iolist_to_binary(lists:reverse(Acc))}.",
        bug_new="do_inflate(_, _, _, finished, Acc) ->\n\t{ok, iolist_to_binary(Acc)}.",
        bug_description="do_inflate/5 omits lists:reverse(Acc), reversing multi-chunk inflated output",
        test_escript="""
#!/usr/bin/env escript
%%! -pa .
main(_) ->
    Payload = iolist_to_binary([<<"START-">>, binary:copy(<<"abcdefghij">>, 2500), <<"-END">>]),
    Comp = zlib:compress(Payload),
    Z = zlib:open(), ok = zlib:inflateInit(Z),
    R = hackney_deflate:inflate(Z, Comp, 100000),
    zlib:close(Z),
    case R of
        {ok, Payload} -> io:format("WAVE31_PASS~n");
        _ -> io:format("FAIL mismatch~n"), halt(1)
    end.
""",
    )

    # =========================================================================
    # TRAIN REPO 4: talentdeficit/jsx (MIT) — JSON config & event stream
    # =========================================================================
    _add_exec(
        train, errs,
        task_id="w31_erl_tr_jsx_config_01",
        split="train",
        oss_repo="talentdeficit/jsx",
        repo_files=[
            ("src/jsx_config.hrl", "jsx_config.hrl"),
            ("src/jsx_config.erl", "jsx_config.erl"),
        ],
        escript_code="""
#!/usr/bin/env escript
%%! -pa .
main(_) ->
    Cfg = jsx_config:parse_config([{indent, 4}, space, strict_utf8]),
    List = jsx_config:config_to_list(Cfg),
    HasSpace = lists:member({space, 1}, List),
    HasIndent = lists:member({indent, 4}, List),
    HasStrict = lists:member(strict_utf8, List),
    io:format("~s~n", [json:encode(#{has_space => HasSpace, has_indent => HasIndent, has_strict_utf8 => HasStrict, opt_count => length(List)})]).
""",
        schema_description=(
            'JSON object with keys `"exit_code"` (int) and `"result"` (object with bool keys '
            '`"has_space"`, `"has_indent"`, `"has_strict_utf8"` and int key `"opt_count"`).'
        ),
        summary_note="Parses and roundtrips `talentdeficit/jsx` option records via `jsx_config`.",
    )

    _add_exec(
        train, errs,
        task_id="w31_erl_tr_jsx_to_json_02",
        split="train",
        oss_repo="talentdeficit/jsx",
        repo_files=[
            ("src/jsx_config.hrl", "jsx_config.hrl"),
            ("src/jsx_config.erl", "jsx_config.erl"),
            ("src/jsx_to_json.erl", "jsx_to_json.erl"),
        ],
        watch_files=["out.json"],
        escript_code="""
#!/usr/bin/env escript
%%! -pa .
main(_) ->
    Events = [start_object, {key, <<"lang">>}, {string, <<"erlang">>},
              {key, <<"ver">>}, {integer, 28}, end_object, end_json],
    St0 = jsx_to_json:init([]),
    Bin = lists:foldl(fun(Ev, St) -> jsx_to_json:handle_event(Ev, St) end, St0, Events),
    ok = file:write_file("out.json", Bin),
    io:format("~s~n", [json:encode(#{encoded => Bin, size => byte_size(Bin)})]).
""",
        schema_description=(
            'JSON object with keys `"exit_code"` (int), `"result"` (object with `"encoded"` (string) '
            'and `"size"` (int)), and `"final_files"` (object with key `"out.json"`).'
        ),
        summary_note="Folds SAX JSON events through `jsx_to_json:handle_event/2` and writes `out.json`.",
    )

    # =========================================================================
    # TRAIN REPO 5: okeuday/quickrand (MIT) — Deterministic Wichmann-Hill PRNG
    # =========================================================================
    _add_exec(
        train, errs,
        task_id="w31_erl_tr_quickrand_wh06_01",
        split="train",
        oss_repo="okeuday/quickrand",
        repo_files=[("src/random_wh06_int.erl", "random_wh06_int.erl")],
        escript_code="""
#!/usr/bin/env escript
%%! -pa .
main(_) ->
    S0 = {123, 456, 789, 1011},
    {A, S1} = random_wh06_int:uniform_s(100, S0),
    {B, S2} = random_wh06_int:uniform_s(100, S1),
    {C, _S3} = random_wh06_int:uniform_s(100, S2),
    io:format("~s~n", [json:encode(#{seq => [A, B, C], sum => A + B + C})]).
""",
        schema_description=(
            'JSON object with keys `"exit_code"` (int) and `"result"` (object with `"seq"` (list of 3 ints) '
            'and `"sum"` (int)).'
        ),
        summary_note="Steps deterministic Wichmann-Hill 2006 integer PRNG (`random_wh06_int`) from fixed seed.",
    )

    # =========================================================================
    # TRAIN REPO 6: ferd/recon (BSD-3-Clause) — Map/ETS/term introspection
    # =========================================================================
    _add_exec(
        train, errs,
        task_id="w31_erl_tr_recon_map_01",
        split="train",
        oss_repo="ferd/recon",
        repo_files=[("src/recon_map.erl", "recon_map.erl")],
        escript_code="""
#!/usr/bin/env escript
%%! -pa .
main(_) ->
    ok = recon_map:limit(user_rec, #{type => user}, [name, role]),
    M = #{type => user, name => <<"ada">>, role => admin, secret => <<"xyz">>},
    {Tag, Filtered} = recon_map:process_map(M),
    HasSecret = maps:is_key(secret, Filtered),
    HasName = maps:is_key(name, Filtered),
    Keys = lists:sort([atom_to_binary(K) || K <- maps:keys(Filtered)]),
    io:format("~s~n", [json:encode(#{tag => atom_to_binary(Tag), has_secret => HasSecret, has_name => HasName, keys => Keys})]).
""",
        schema_description=(
            'JSON object with keys `"exit_code"` (int) and `"result"` (object with `"tag"` (string), '
            '`"has_secret"` (bool), `"has_name"` (bool), `"keys"` (sorted list of strings)).'
        ),
        summary_note="Registers an ETS-backed map display filter in `ferd/recon` `recon_map` and filters sensitive fields.",
    )

    _add_exec(
        train, errs,
        task_id="w31_erl_tr_recon_lib_02",
        split="train",
        oss_repo="ferd/recon",
        repo_files=[("src/recon_lib.erl", "recon_lib.erl")],
        escript_code="""
#!/usr/bin/env escript
%%! -pa .
main(_) ->
    Sub = recon_lib:sublist_top_n_attrs([{a, 5, x}, {b, 20, y}, {c, 12, z}, {d, 30, w}], 2),
    Names = [atom_to_binary(K) || {K, _, _} <- Sub],
    Vals = [V || {_, V, _} <- Sub],
    Counts = recon_lib:count([red, blue, red, green, red, blue]),
    TopColor = atom_to_binary(element(1, hd(Counts))),
    TopFreq = element(2, hd(Counts)),
    io:format("~s~n", [json:encode(#{top_names => Names, top_vals => Vals, top_color => TopColor, top_freq => TopFreq})]).
""",
        schema_description=(
            'JSON object with keys `"exit_code"` (int) and `"result"` (object with `"top_names"` (list of 2 strings), '
            '`"top_vals"` (list of 2 ints), `"top_color"` (string), `"top_freq"` (int)).'
        ),
        summary_note="Selects top-N attributed tuples and frequency counts via `ferd/recon` `recon_lib`.",
    )

    # =========================================================================
    # TRAIN REPO 7: uwiger/parse_trans (Apache-2.0) — AST pretty-printer + File I/O
    # =========================================================================
    _add_exec(
        train, errs,
        task_id="w31_erl_tr_parse_trans_01",
        split="train",
        oss_repo="uwiger/parse_trans",
        repo_files=[("src/parse_trans_pp.erl", "parse_trans_pp.erl")],
        watch_files=["pretty.erl"],
        escript_code="""
#!/usr/bin/env escript
%%! -pa .
main(_) ->
    {ok, Toks, _} = erl_scan:string("add(A, B) -> A + B."),
    {ok, Form} = erl_parse:parse_form(Toks),
    ok = parse_trans_pp:pp_src([Form], "pretty.erl"),
    {ok, Src} = file:read_file("pretty.erl"),
    Trimmed = string:trim(Src),
    io:format("~s~n", [json:encode(#{source => Trimmed, len => byte_size(Trimmed)})]).
""",
        schema_description=(
            'JSON object with keys `"exit_code"` (int), `"result"` (object with `"source"` (string) '
            'and `"len"` (int)), and `"final_files"` (object with key `"pretty.erl"`).'
        ),
        summary_note="Parses an Erlang function form and pretty-prints it to `pretty.erl` via `uwiger/parse_trans`.",
    )

    # Additional rich train rows across mochiweb, cuttlefish, hackney, jsx (actors, ETS, file I/O, bugfixes)
    _add_exec(
        train, errs,
        task_id="w31_erl_tr_mochiweb_ets_08",
        split="train",
        oss_repo="mochi/mochiweb",
        repo_files=[("src/mochiweb_headers.erl", "mochiweb_headers.erl")],
        escript_code="""
#!/usr/bin/env escript
%%! -pa .
main(_) ->
    T = ets:new(hdr_cache, [set]),
    H0 = mochiweb_headers:make([{"Host", "api.local"}, {"X-Req", "1"}]),
    ets:insert(T, {req1, H0}),
    [{req1, H1}] = ets:lookup(T, req1),
    H2 = mochiweb_headers:delete_any("x-req", mochiweb_headers:enter("X-Status", "ok", H1)),
    ets:insert(T, {req1, H2}),
    [{req1, H3}] = ets:lookup(T, req1),
    Host = list_to_binary(mochiweb_headers:get_value("host", H3)),
    St = list_to_binary(mochiweb_headers:get_value("x-status", H3)),
    Deleted = mochiweb_headers:get_value("x-req", H3) =:= undefined,
    io:format("~s~n", [json:encode(#{host => Host, status => St, deleted => Deleted})]).
""",
        schema_description=(
            'JSON object with keys `"exit_code"` (int) and `"result"` (object with `"host"` (string), '
            '`"status"` (string), `"deleted"` (bool)).'
        ),
        summary_note="Stores and updates `mochiweb_headers` inside an ETS table and verifies deletion.",
    )

    _add_exec(
        train, errs,
        task_id="w31_erl_tr_hackney_cidr_actors_04",
        split="train",
        oss_repo="benoitc/hackney",
        repo_files=[("src/hackney_cidr.erl", "hackney_cidr.erl")],
        extra_input_files={"ips.txt": "10.0.1.5\n172.16.0.1\n10.0.255.1\n192.168.0.1\n"},
        watch_files=["allowed.txt"],
        escript_code="""
#!/usr/bin/env escript
%%! -pa .
main(_) ->
    {ok, Bin} = file:read_file("ips.txt"),
    Ips = binary:split(Bin, <<"\\n">>, [global, trim_all]),
    Net = hackney_cidr:parse(<<"10.0.0.0/16">>),
    Self = self(),
    Indexed = lists:zip(lists:seq(1, length(Ips)), Ips),
    lists:foreach(fun({Idx, Ip}) ->
        spawn(fun() ->
            {ok, Addr} = inet:parse_address(binary_to_list(Ip)),
            Self ! {res, Idx, Ip, hackney_cidr:contains(Addr, Net)}
        end)
    end, Indexed),
    Results = lists:sort([receive {res, I, Ip, Ok} -> {I, Ip, Ok} end || _ <- Indexed]),
    Allowed = [Ip || {_, Ip, true} <- Results],
    ok = file:write_file("allowed.txt", iolist_to_binary([[Ip, <<"\\n">>] || Ip <- Allowed])),
    io:format("~s~n", [json:encode(#{allowed => Allowed, total => length(Ips), matched => length(Allowed)})]).
""",
        schema_description=(
            'JSON object with keys `"exit_code"` (int), `"result"` (object with `"allowed"` (list of strings), '
            '`"total"` (int), `"matched"` (int)), and `"final_files"` (object with key `"allowed.txt"`).'
        ),
        summary_note="Reads `ips.txt`, filters CIDR matches across parallel Erlang actors, and writes `allowed.txt`.",
    )

    _add_exec(
        train, errs,
        task_id="w31_erl_tr_cuttlefish_advanced_05",
        split="train",
        oss_repo="basho/cuttlefish",
        repo_files=[
            ("src/cuttlefish_util.erl", "cuttlefish_util.erl"),
            ("src/cuttlefish_advanced.erl", "cuttlefish_advanced.erl"),
        ],
        escript_code="""
#!/usr/bin/env escript
%%! -pa .
main(_) ->
    Base = [{app1, [{k1, 1}, {k2, 2}]}, {app2, [{x, 10}]}],
    Over = [{app1, [{k2, 99}, {k3, 3}]}, {app3, [{z, 7}]}],
    Merged = cuttlefish_advanced:overlay(Base, Over),
    A1 = lists:sort(proplists:get_value(app1, Merged)),
    Apps = lists:sort([atom_to_binary(A) || {A, _} <- Merged]),
    io:format("~s~n", [json:encode(#{
        apps => Apps,
        k1 => proplists:get_value(k1, A1),
        k2 => proplists:get_value(k2, A1),
        k3 => proplists:get_value(k3, A1)
    })]).
""",
        schema_description=(
            'JSON object with keys `"exit_code"` (int) and `"result"` (object with `"apps"` (sorted list of 3 strings) '
            'and integer keys `"k1"`, `"k2"`, `"k3"`).'
        ),
        summary_note="Overlays nested Erlang app configuration proplists using `cuttlefish_advanced:overlay/2`.",
    )

    _add_bugfix(
        train, errs,
        task_id="w31_erl_tr_bug_mochihex_tobin_04",
        split="train",
        oss_repo="mochi/mochiweb",
        repo_files=[("src/mochihex.erl", "mochihex.erl")],
        bug_file="mochihex.erl",
        bug_old="to_bin([C1, C2 | Rest], Acc) ->\n    to_bin(Rest, [(dehex(C1) bsl 4) bor dehex(C2) | Acc]).",
        bug_new="to_bin([C1, C2 | Rest], Acc) ->\n    to_bin(Rest, [(dehex(C2) bsl 4) bor dehex(C1) | Acc]).",
        bug_description="to_bin/2 shifts C2 into the high nibble instead of C1",
        test_escript="""
#!/usr/bin/env escript
%%! -pa .
main(_) ->
    case mochihex:to_bin("4142") of
        <<"AB">> -> io:format("WAVE31_PASS~n");
        Other -> io:format("FAIL ~p~n", [Other]), halt(1)
    end.
""",
    )

    _add_bugfix(
        train, errs,
        task_id="w31_erl_tr_bug_mochihex_hexdigit_05",
        split="train",
        oss_repo="mochi/mochiweb",
        repo_files=[("src/mochihex.erl", "mochihex.erl")],
        bug_file="mochihex.erl",
        bug_old="hexdigit(C) when C =< 15 ->\n    C + $a - 10.",
        bug_new="hexdigit(C) when C =< 15 ->\n    C + $A - 10.",
        bug_description="hexdigit/1 emits uppercase A..F instead of lowercase a..f",
        test_escript="""
#!/usr/bin/env escript
%%! -pa .
main(_) ->
    case mochihex:to_hex(<<16#de, 16#ad>>) of
        "dead" -> io:format("WAVE31_PASS~n");
        Other -> io:format("FAIL ~p~n", [Other]), halt(1)
    end.
""",
    )

    _add_bugfix(
        train, errs,
        task_id="w31_erl_tr_bug_cuttlefish_gb_04",
        split="train",
        oss_repo="basho/cuttlefish",
        repo_files=[
            ("src/cuttlefish_util.erl", "cuttlefish_util.erl"),
            ("src/cuttlefish_bytesize.erl", "cuttlefish_bytesize.erl"),
        ],
        bug_file="cuttlefish_bytesize.erl",
        bug_old="-define(KILOBYTE, 1024).\n-define(MEGABYTE, 1048576).",
        bug_new="-define(KILOBYTE, 1000).\n-define(MEGABYTE, 1048576).",
        bug_description="?KILOBYTE is defined as 1000 instead of 1024",
        test_escript="""
#!/usr/bin/env escript
%%! -pa .
main(_) ->
    case {cuttlefish_bytesize:parse("2KB"), cuttlefish_bytesize:to_string(4096)} of
        {2048, "4KB"} -> io:format("WAVE31_PASS~n");
        Other -> io:format("FAIL ~p~n", [Other]), halt(1)
    end.
""",
    )

    _add_bugfix(
        train, errs,
        task_id="w31_erl_tr_bug_hackney_deflate_size_05",
        split="train",
        oss_repo="benoitc/hackney",
        repo_files=[("src/hackney_deflate.erl", "hackney_deflate.erl")],
        bug_file="hackney_deflate.erl",
        bug_old="do_inflate(Z, Size0, Limit, continue, Acc) ->\n\t{Status, Output} = zlib:safeInflate(Z, []),\n\tSize = Size0 + iolist_size(Output),",
        bug_new="do_inflate(Z, Size0, Limit, continue, Acc) ->\n\t{Status, Output} = zlib:safeInflate(Z, []),\n\tSize = Size0,",
        bug_description="do_inflate/5 fails to accumulate iolist_size(Output) across continuation chunks, bypassing Limit",
        test_escript="""
#!/usr/bin/env escript
%%! -pa .
main(_) ->
    Big = binary:copy(<<"0123456789">>, 3000),
    Comp = zlib:compress(Big),
    Z = zlib:open(), ok = zlib:inflateInit(Z),
    R = hackney_deflate:inflate(Z, Comp, 18000),
    zlib:close(Z),
    case R of
        {error, size_error} -> io:format("WAVE31_PASS~n");
        Other -> io:format("FAIL ~p~n", [Other]), halt(1)
    end.
""",
    )

    _add_bugfix(
        train, errs,
        task_id="w31_erl_tr_bug_cuttlefish_adv_06",
        split="train",
        oss_repo="basho/cuttlefish",
        repo_files=[
            ("src/cuttlefish_util.erl", "cuttlefish_util.erl"),
            ("src/cuttlefish_advanced.erl", "cuttlefish_advanced.erl"),
        ],
        bug_file="cuttlefish_advanced.erl",
        bug_old="        GeneratedConfig,\n        AdvancedConfig).",
        bug_new="        AdvancedConfig,\n        GeneratedConfig).",
        bug_description="overlay/2 swaps GeneratedConfig and AdvancedConfig in lists:foldl so generated defaults overwrite advanced overrides",
        test_escript="""
#!/usr/bin/env escript
%%! -pa .
main(_) ->
    Res = cuttlefish_advanced:overlay([{a, [{k, 1}, {keep, 2}]}], [{a, [{k, 99}]}]),
    A = proplists:get_value(a, Res),
    case {proplists:get_value(k, A), proplists:get_value(keep, A)} of
        {99, 2} -> io:format("WAVE31_PASS~n");
        Other -> io:format("FAIL ~p~n", [Other]), halt(1)
    end.
""",
    )

    _add_bugfix(
        train, errs,
        task_id="w31_erl_tr_bug_mochihex_toint_06",
        split="train",
        oss_repo="mochi/mochiweb",
        repo_files=[("src/mochihex.erl", "mochihex.erl")],
        bug_file="mochihex.erl",
        bug_old="to_int(L) ->\n    erlang:list_to_integer(L, 16).",
        bug_new="to_int(L) ->\n    erlang:list_to_integer(L, 10).",
        bug_description="to_int/1 parses with base 10 instead of base 16",
        test_escript="""
#!/usr/bin/env escript
%%! -pa .
main(_) ->
    case {mochihex:to_int("ff"), mochihex:to_int("10")} of
        {255, 16} -> io:format("WAVE31_PASS~n");
        Other -> io:format("FAIL ~p~n", [Other]), halt(1)
    end.
""",
    )

    _add_exec(
        train, errs,
        task_id="w31_erl_tr_mochiutf8_clean_09",
        split="train",
        oss_repo="mochi/mochiweb",
        repo_files=[("src/mochiutf8.erl", "mochiutf8.erl")],
        escript_code="""
#!/usr/bin/env escript
%%! -pa .
main(_) ->
    Raw = <<"ok", 16#ff, "end">>,
    V0 = mochiutf8:valid_utf8_bytes(Raw),
    V1 = mochiutf8:valid_utf8_bytes(<<"okend">>),
    Folded = mochiutf8:bytes_foldl(fun(<<Cp>>, Acc) -> Acc + Cp end, 0, <<"ABC">>),
    io:format("~s~n", [json:encode(#{raw_valid => V0, clean_valid => V1, cp_sum => Folded})]).
""",
        schema_description=(
            'JSON object with keys `"exit_code"` (int) and `"result"` (object with `"raw_valid"`, '
            '`"clean_valid"` (bools) and `"cp_sum"` (int)).'
        ),
        summary_note="Sanitizes invalid UTF-8 bytes and folds codepoints via `mochiutf8`.",
    )

    _add_exec(
        train, errs,
        task_id="w31_erl_tr_hackney_bstr_token_05",
        split="train",
        oss_repo="benoitc/hackney",
        repo_files=[("src/hackney_bstr.erl", "hackney_bstr.erl")],
        escript_code="""
#!/usr/bin/env escript
%%! -pa .
main(_) ->
    Parts = hackney_bstr:split(<<"key=val=extra">>, <<"=">>, [trim]),
    Up = hackney_bstr:to_upper(<<"erlang">>),
    D = hackney_bstr:digits(<<"12345">>),
    io:format("~s~n", [json:encode(#{parts => Parts, up => Up, digits => D})]).
""",
        schema_description=(
            'JSON object with keys `"exit_code"` (int) and `"result"` (object with `"parts"` (list of 3 strings), '
            '`"up"` (string), `"digits"` (int)).'
        ),
        summary_note="Traces binary split, uppercase, and digits parsing in `hackney_bstr`.",
    )

    _add_exec(
        train, errs,
        task_id="w31_erl_tr_jsx_to_term_03",
        split="train",
        oss_repo="talentdeficit/jsx",
        repo_files=[
            ("src/jsx_config.hrl", "jsx_config.hrl"),
            ("src/jsx_config.erl", "jsx_config.erl"),
            ("src/jsx_to_term.erl", "jsx_to_term.erl"),
        ],
        escript_code="""
#!/usr/bin/env escript
%%! -pa .
main(_) ->
    Events = [start_object, {key, <<"items">>}, start_array,
              {integer, 10}, {integer, 20}, {integer, 30}, end_array,
              {key, <<"flag">>}, {literal, false}, end_object, end_json],
    St0 = jsx_to_term:init([return_maps]),
    M = lists:foldl(fun(Ev, St) -> jsx_to_term:handle_event(Ev, St) end, St0, Events),
    Items = maps:get(<<"items">>, M),
    Flag = maps:get(<<"flag">>, M),
    io:format("~s~n", [json:encode(#{sum => lists:sum(Items), flag => Flag, count => length(Items)})]).
""",
        schema_description=(
            'JSON object with keys `"exit_code"` (int) and `"result"` (object with `"sum"` (int), '
            '`"flag"` (bool), `"count"` (int)).'
        ),
        summary_note="Builds an Erlang map from SAX JSON events via `jsx_to_term:handle_event/2`.",
    )

    _add_exec(
        train, errs,
        task_id="w31_erl_tr_mochinum_io_10",
        split="train",
        oss_repo="mochi/mochiweb",
        repo_files=[("src/mochinum.erl", "mochinum.erl")],
        extra_input_files={"nums.txt": "0.25\n3.5\n12.125\n"},
        watch_files=["fmt.txt"],
        escript_code="""
#!/usr/bin/env escript
%%! -pa .
main(_) ->
    {ok, Bin} = file:read_file("nums.txt"),
    Lines = binary:split(Bin, <<"\\n">>, [global, trim_all]),
    Out = [list_to_binary(mochinum:digits(binary_to_float(L))) || L <- Lines],
    ok = file:write_file("fmt.txt", iolist_to_binary([[S, <<"\\n">>] || S <- Out])),
    io:format("~s~n", [json:encode(#{formatted => Out, count => length(Out)})]).
""",
        schema_description=(
            'JSON object with keys `"exit_code"` (int), `"result"` (object with `"formatted"` (list of 3 strings) '
            'and `"count"` (int)), and `"final_files"` (object with key `"fmt.txt"`).'
        ),
        summary_note="Reads floats from `nums.txt`, formats exact decimal representations via `mochinum:digits/1`, and writes `fmt.txt`.",
    )

    _add_exec(
        train, errs,
        task_id="w31_erl_tr_jsx_verify_04",
        split="train",
        oss_repo="talentdeficit/jsx",
        repo_files=[
            ("src/jsx_config.hrl", "jsx_config.hrl"),
            ("src/jsx_config.erl", "jsx_config.erl"),
            ("src/jsx_verify.erl", "jsx_verify.erl"),
        ],
        escript_code="""
#!/usr/bin/env escript
%%! -pa .
main(_) ->
    Events = [start_array, {integer, 1}, {string, <<"ok">>}, end_array, end_json],
    St0 = jsx_verify:init([]),
    Ok = lists:foldl(fun(Ev, St) -> jsx_verify:handle_event(Ev, St) end, St0, Events),
    io:format("~s~n", [json:encode(#{verified => Ok})]).
""",
        schema_description=(
            'JSON object with keys `"exit_code"` (int) and `"result"` (object with `"verified"` (bool)).'
        ),
        summary_note="Verifies a SAX JSON event stream using `talentdeficit/jsx` `jsx_verify`.",
    )

    _add_exec(
        train, errs,
        task_id="w31_erl_tr_quickrand_actors_02",
        split="train",
        oss_repo="okeuday/quickrand",
        repo_files=[("src/random_wh06_int.erl", "random_wh06_int.erl")],
        escript_code="""
#!/usr/bin/env escript
%%! -pa .
main(_) ->
    S0 = {7, 11, 13, 17},
    {Vals, _} = lists:mapfoldl(fun(_, St) -> random_wh06_int:uniform_s(1000, St) end, S0, lists:seq(1, 4)),
    io:format("~s~n", [json:encode(#{vals => Vals, max => lists:max(Vals), min => lists:min(Vals)})]).
""",
        schema_description=(
            'JSON object with keys `"exit_code"` (int) and `"result"` (object with `"vals"` (list of 4 ints), '
            '`"max"` (int), `"min"` (int)).'
        ),
        summary_note="Generates 4 deterministic PRNG draws via `lists:mapfoldl` over `random_wh06_int`.",
    )

    _add_exec(
        train, errs,
        task_id="w31_erl_tr_recon_ets_03",
        split="train",
        oss_repo="ferd/recon",
        repo_files=[("src/recon_map.erl", "recon_map.erl")],
        escript_code="""
#!/usr/bin/env escript
%%! -pa .
main(_) ->
    ok = recon_map:limit(cfg, #{kind => cfg}, [host, port]),
    renamed = recon_map:rename(cfg, config_view),
    M = #{kind => cfg, host => <<"db">>, port => 5432, pass => <<"hidden">>},
    {Tag, View} = recon_map:process_map(M),
    io:format("~s~n", [json:encode(#{
        tag => atom_to_binary(Tag),
        host => maps:get(host, View),
        port => maps:get(port, View),
        has_pass => maps:is_key(pass, View)
    })]).
""",
        schema_description=(
            'JSON object with keys `"exit_code"` (int) and `"result"` (object with `"tag"` (string), '
            '`"host"` (string), `"port"` (int), `"has_pass"` (bool)).'
        ),
        summary_note="Applies map field limiting and renaming rules via `ferd/recon` `recon_map`.",
    )

    _add_exec(
        train, errs,
        task_id="w31_erl_tr_hackney_cidr_v6_06",
        split="train",
        oss_repo="benoitc/hackney",
        repo_files=[("src/hackney_cidr.erl", "hackney_cidr.erl")],
        escript_code="""
#!/usr/bin/env escript
%%! -pa .
main(_) ->
    Net6 = hackney_cidr:parse(<<"2001:db8::/32">>),
    {ok, A1} = inet:parse_address("2001:db8::1"),
    {ok, A2} = inet:parse_address("2001:db9::1"),
    V1 = hackney_cidr:contains(A1, Net6),
    V2 = hackney_cidr:contains(A2, Net6),
    V3 = hackney_cidr:contains({127, 0, 0, 1}, hackney_cidr:parse(<<"127.0.0.0/8">>)),
    io:format("~s~n", [json:encode(#{v1 => V1, v2 => V2, v3 => V3})]).
""",
        schema_description=(
            'JSON object with keys `"exit_code"` (int) and `"result"` (object with bool keys '
            '`"v1"`, `"v2"`, `"v3"`).'
        ),
        summary_note="Checks IPv6 and loopback IPv4 CIDR matching in `hackney_cidr`.",
    )

    _add_bugfix(
        train, errs,
        task_id="w31_erl_tr_bug_mochihex_zero_07",
        split="train",
        oss_repo="mochi/mochiweb",
        repo_files=[("src/mochihex.erl", "mochihex.erl")],
        bug_file="mochihex.erl",
        bug_old='to_hex(0) ->\n    "0";',
        bug_new='to_hex(0) ->\n    "";',
        bug_description='to_hex(0) returns empty string "" instead of "0"',
        test_escript="""
#!/usr/bin/env escript
%%! -pa .
main(_) ->
    case {mochihex:to_hex(0), mochihex:to_hex(16)} of
        {"0", "10"} -> io:format("WAVE31_PASS~n");
        Other -> io:format("FAIL ~p~n", [Other]), halt(1)
    end.
""",
    )

    _add_bugfix(
        train, errs,
        task_id="w31_erl_tr_bug_cuttlefish_kb_str_07",
        split="train",
        oss_repo="basho/cuttlefish",
        repo_files=[
            ("src/cuttlefish_util.erl", "cuttlefish_util.erl"),
            ("src/cuttlefish_bytesize.erl", "cuttlefish_bytesize.erl"),
        ],
        bug_file="cuttlefish_bytesize.erl",
        bug_old='        {_, _, 0} ->\n            integer_to_list(Bytez div ?KILOBYTE) ++ "KB";',
        bug_new='        {_, _, 0} ->\n            integer_to_list(Bytez div ?KILOBYTE) ++ "MB";',
        bug_description='to_string/1 appends "MB" instead of "KB" for kilobyte multiples',
        test_escript="""
#!/usr/bin/env escript
%%! -pa .
main(_) ->
    case cuttlefish_bytesize:to_string(3072) of
        "3KB" -> io:format("WAVE31_PASS~n");
        Other -> io:format("FAIL ~p~n", [Other]), halt(1)
    end.
""",
    )

    # =========================================================================
    # EVAL REPO 1: ninenines/cowlib (ISC) — Disjoint from ALL train repos!
    # =========================================================================
    _add_exec(
        ev, errs,
        task_id="w31_erl_ev_cow_capsule_01",
        split="eval",
        oss_repo="ninenines/cowlib",
        repo_files=[
            ("src/cow_http3.erl", "cow_http3.erl"),
            ("src/cow_capsule.erl", "cow_capsule.erl"),
        ],
        escript_code="""
#!/usr/bin/env escript
%%! -pa .
main(_) ->
    Drain = iolist_to_binary(cow_capsule:wt_drain_session()),
    Close = iolist_to_binary(cow_capsule:wt_close_session(404, <<"gone">>)),
    Stream = <<Drain/binary, Close/binary, "TAIL">>,
    {ok, wt_drain_session, R1} = cow_capsule:parse(Stream),
    {ok, {wt_close_session, Code, Msg}, R2} = cow_capsule:parse(R1),
    io:format("~s~n", [json:encode(#{code => Code, msg => Msg, tail => R2})]).
""",
        schema_description=(
            'JSON object with keys `"exit_code"` (int) and `"result"` (object with `"code"` (int), '
            '`"msg"` (string), `"tail"` (string)).'
        ),
        summary_note="Encodes and binary-bit-syntax parses HTTP/3 WebTransport capsules via `ninenines/cowlib` `cow_capsule`.",
    )

    _add_exec(
        ev, errs,
        task_id="w31_erl_ev_cow_iolists_io_02",
        split="eval",
        oss_repo="ninenines/cowlib",
        repo_files=[("src/cow_iolists.erl", "cow_iolists.erl")],
        watch_files=["split.txt"],
        escript_code="""
#!/usr/bin/env escript
%%! -pa .
main(_) ->
    Nested = ["Er", [<<"la">>], $n, [["g-"], <<"OTP-28">>]],
    {B, A} = cow_iolists:split(6, Nested),
    Before = iolist_to_binary(B),
    After = iolist_to_binary(A),
    ok = file:write_file("split.txt", <<Before/binary, "|", After/binary, "\\n">>),
    io:format("~s~n", [json:encode(#{before => Before, 'after' => After})]).
""",
        schema_description=(
            'JSON object with keys `"exit_code"` (int), `"result"` (object with `"before"` and `"after"` strings), '
            'and `"final_files"` (object with key `"split.txt"`).'
        ),
        summary_note="Splits a deeply nested Erlang iolist at byte offset 6 via `cow_iolists:split/2` and writes `split.txt`.",
    )

    _add_bugfix(
        ev, errs,
        task_id="w31_erl_ev_bug_cow_base64url_01",
        split="eval",
        oss_repo="ninenines/cowlib",
        repo_files=[("src/cow_base64url.erl", "cow_base64url.erl")],
        bug_file="cow_base64url.erl",
        bug_old="encode(Dec, Opts) ->\n\tbase64:encode(Dec, #{\n\t\tmode => urlsafe,\n\t\tpadding => maps:get(padding, Opts, true)\n\t}).",
        bug_new="encode(Dec, Opts) ->\n\tbase64:encode(Dec, #{\n\t\tmode => standard,\n\t\tpadding => maps:get(padding, Opts, true)\n\t}).",
        bug_description="cow_base64url:encode/2 uses standard base64 alphabet instead of urlsafe",
        test_escript="""
#!/usr/bin/env escript
%%! -pa .
main(_) ->
    Dec = <<3, 236, 255, 224, 193>>,
    Enc = cow_base64url:encode(Dec, #{padding => false}),
    case Enc of
        <<"A-z_4ME">> -> io:format("WAVE31_PASS~n");
        Other -> io:format("FAIL ~p~n", [Other]), halt(1)
    end.
""",
    )

    _add_bugfix(
        ev, errs,
        task_id="w31_erl_ev_bug_cow_iolists_02",
        split="eval",
        oss_repo="ninenines/cowlib",
        repo_files=[("src/cow_iolists.erl", "cow_iolists.erl")],
        bug_file="cow_iolists.erl",
        bug_old="split(0, Rest, Acc) ->\n\t{ok, lists:reverse(Acc), Rest};",
        bug_new="split(0, Rest, Acc) ->\n\t{ok, Acc, Rest};",
        bug_description="split/3 forgets lists:reverse(Acc) when N reaches 0, returning reversed prefix bytes",
        test_escript="""
#!/usr/bin/env escript
%%! -pa .
main(_) ->
    {B, A} = cow_iolists:split(5, ["He", <<"llo">>, " world"]),
    case {iolist_to_binary(B), iolist_to_binary(A)} of
        {<<"Hello">>, <<" world">>} -> io:format("WAVE31_PASS~n");
        Other -> io:format("FAIL ~p~n", [Other]), halt(1)
    end.
""",
    )

    _add_bugfix(
        ev, errs,
        task_id="w31_erl_ev_bug_cow_capsule_03",
        split="eval",
        oss_repo="ninenines/cowlib",
        repo_files=[
            ("src/cow_http3.erl", "cow_http3.erl"),
            ("src/cow_capsule.erl", "cow_capsule.erl"),
        ],
        bug_file="cow_capsule.erl",
        bug_old="\t\t{Len1, Rest2} ->\n\t\t\tAppMsgLen = Len1 - 4,",
        bug_new="\t\t{Len1, Rest2} ->\n\t\t\tAppMsgLen = Len1 - 2,",
        bug_description="parse/1 subtracts 2 instead of 4 (AppCode is 32 bits = 4 bytes) when computing AppMsgLen",
        test_escript="""
#!/usr/bin/env escript
%%! -pa .
main(_) ->
    C = iolist_to_binary(cow_capsule:wt_close_session(200, <<"bye">>)),
    case cow_capsule:parse(C) of
        {ok, {wt_close_session, 200, <<"bye">>}, <<>>} -> io:format("WAVE31_PASS~n");
        Other -> io:format("FAIL ~p~n", [Other]), halt(1)
    end.
""",
    )

    _add_bugfix(
        ev, errs,
        task_id="w31_erl_ev_bug_cow_deflate_04",
        split="eval",
        oss_repo="ninenines/cowlib",
        repo_files=[("src/cow_deflate.erl", "cow_deflate.erl")],
        bug_file="cow_deflate.erl",
        bug_old="do_inflate(_, Size, Limit, _, _) when Size > Limit ->\n\t{error, size_error};",
        bug_new="do_inflate(_, Size, Limit, _, _) when Size >= Limit ->\n\t{error, size_error};",
        bug_description="do_inflate/5 rejects payloads when Size == Limit instead of strictly exceeding Limit",
        test_escript="""
#!/usr/bin/env escript
%%! -pa .
main(_) ->
    Comp = zlib:compress(<<"12345">>),
    Z = zlib:open(), ok = zlib:inflateInit(Z),
    R = cow_deflate:inflate(Z, Comp, 5),
    zlib:close(Z),
    case R of
        {ok, <<"12345">>} -> io:format("WAVE31_PASS~n");
        Other -> io:format("FAIL ~p~n", [Other]), halt(1)
    end.
""",
    )

    # =========================================================================
    # EVAL REPO 2: ferd/backoff (MIT) — Disjoint!
    # =========================================================================
    _add_exec(
        ev, errs,
        task_id="w31_erl_ev_backoff_03",
        split="eval",
        oss_repo="ferd/backoff",
        repo_files=[("src/backoff.erl", "backoff.erl")],
        escript_code="""
#!/usr/bin/env escript
%%! -pa .
main(_) ->
    B0 = backoff:init(100, 500),
    {D1, B1} = backoff:fail(B0),
    {D2, B2} = backoff:fail(B1),
    {D3, B3} = backoff:fail(B2),
    {D4, B4} = backoff:fail(B3),
    {Reset, _B5} = backoff:succeed(B4),
    io:format("~s~n", [json:encode(#{delays => [D1, D2, D3, D4], reset => Reset})]).
""",
        schema_description=(
            'JSON object with keys `"exit_code"` (int) and `"result"` (object with `"delays"` (list of 4 ints) '
            'and `"reset"` (int)).'
        ),
        summary_note="Traces capped exponential backoff progression and reset in `ferd/backoff`.",
    )

    # =========================================================================
    # EVAL REPO 3: ninenines/cowlib (ISC) — Actor Base64url Pipeline (Disjoint!)
    # =========================================================================
    _add_exec(
        ev, errs,
        task_id="w31_erl_ev_cow_base64url_actors_04",
        split="eval",
        oss_repo="ninenines/cowlib",
        repo_files=[("src/cow_base64url.erl", "cow_base64url.erl")],
        extra_input_files={"tokens.txt": "alpha+1\nbeta/2\ngamma=3\n"},
        watch_files=["b64url.txt"],
        escript_code="""
#!/usr/bin/env escript
%%! -pa .
main(_) ->
    {ok, Bin} = file:read_file("tokens.txt"),
    Lines = binary:split(Bin, <<"\\n">>, [global, trim_all]),
    Self = self(),
    Indexed = lists:zip(lists:seq(1, length(Lines)), Lines),
    lists:foreach(fun({I, L}) ->
        spawn(fun() ->
            Enc = cow_base64url:encode(L, #{padding => false}),
            Dec = cow_base64url:decode(Enc, #{padding => false}),
            Self ! {tok, I, Enc, Dec =:= L}
        end)
    end, Indexed),
    Res = lists:sort([receive {tok, I, E, Ok} -> {I, E, Ok} end || _ <- Indexed]),
    Encs = [E || {_, E, _} <- Res],
    AllOk = lists:all(fun({_, _, Ok}) -> Ok end, Res),
    ok = file:write_file("b64url.txt", iolist_to_binary([[E, <<"\\n">>] || E <- Encs])),
    io:format("~s~n", [json:encode(#{encoded => Encs, all_roundtrip_ok => AllOk})]).
""",
        schema_description=(
            'JSON object with keys `"exit_code"` (int), `"result"` (object with `"encoded"` (list of 3 strings) '
            'and `"all_roundtrip_ok"` (bool)), and `"final_files"` (object with key `"b64url.txt"`).'
        ),
        summary_note="Encodes and verifies roundtrip of tokens from `tokens.txt` across 3 Erlang actors using `cow_base64url`.",
    )

    # =========================================================================
    # EVAL REPO 4: basho/lager (Apache-2.0) — ETS config & log messages (Disjoint!)
    # =========================================================================
    _add_exec(
        ev, errs,
        task_id="w31_erl_ev_lager_ets_05",
        split="eval",
        oss_repo="basho/lager",
        repo_files=[
            ("include/lager.hrl", "lager.hrl"),
            ("src/lager_config.erl", "lager_config.erl"),
        ],
        escript_code="""
#!/usr/bin/env escript
%%! -pa .
main(_) ->
    _ = ets:new(lager_config, [named_table, public, set, {keypos, 1}]),
    true = lager_config:set({sink_a, level}, 4),
    true = lager_config:global_set(mode, 1),
    L = lager_config:get({sink_a, level}),
    M = lager_config:global_get(mode),
    Miss = lager_config:get({sink_a, missing}, 99),
    io:format("~s~n", [json:encode(#{level => L, mode => M, default_miss => Miss})]).
""",
        schema_description=(
            'JSON object with keys `"exit_code"` (int) and `"result"` (object with integer keys '
            '`"level"`, `"mode"`, `"default_miss"`).'
        ),
        summary_note="Reads/writes named ETS config table entries and defaults via `basho/lager` `lager_config`.",
    )

    _add_bugfix(
        ev, errs,
        task_id="w31_erl_ev_bug_lager_config_05",
        split="eval",
        oss_repo="basho/lager",
        repo_files=[
            ("include/lager.hrl", "lager.hrl"),
            ("src/lager_config.erl", "lager_config.erl"),
        ],
        bug_file="lager_config.erl",
        bug_old="    case ets:lookup(?TBL, {Sink, Key}) of\n        [] ->\n            Default;\n        [{{Sink, Key}, Res}] ->\n            Res\n    end",
        bug_new="    case ets:lookup(?TBL, {Sink, Key}) of\n        [] ->\n            undefined;\n        [{{Sink, Key}, Res}] ->\n            Res\n    end",
        bug_description="get/2 returns `undefined` instead of the caller-supplied `Default` when a key is missing in ETS",
        test_escript="""
#!/usr/bin/env escript
%%! -pa .
main(_) ->
    _ = ets:new(lager_config, [named_table, public, set, {keypos, 1}]),
    true = lager_config:set({s1, k1}, 42),
    case {lager_config:get({s1, k1}, 0), lager_config:get({s1, missing}, 77)} of
        {42, 77} -> io:format("WAVE31_PASS~n");
        Other -> io:format("FAIL ~p~n", [Other]), halt(1)
    end.
""",
    )

    return train, ev, errs
