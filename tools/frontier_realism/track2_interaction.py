"""Track 2: Live Interaction Surface (`interaction_surface_live`, 9 train + 3 dev = 12 tasks).

Directly targets the `0`s in Canary Gate `interaction_surface`:
  - Sub-track 2A (`interactive_streams_pipes`, 3 train + 1 dev):
      Bidirectional stdin/stdout streaming, multi-step interactive REPL/protocol sessions,
      partial/pipelined I/O, and inline error recovery on real permissive OSS engines
      (`yuin/gopher-lua`, `tidwall/redcon`, `antonmedv/expr`, dev `orangeduck/mpc`).
  - Sub-track 2B (`concurrent_reactive_and_races`, 3 train + 1 dev):
      (a) Real permissive OSS reactive signal/push libraries (`preactjs/signals`, dev `maverick-js/signals`)
          graded LIVE by `training/tinker_js/causal_concurrency_grader.py` (enforcing `1==1.0`, semantic JSON
          HTTP bodies, strict actor checks, exploratory read tolerance, commuted linearizations & negative controls).
      (b) Real upstream `go test -race` concurrency/deadlock bug-fix commits (`lrita/cmap@73727988b526`,
          `klauspost/compress@255a13270e46`) verified LIVE inside Bubblewrap `LargeRepoExecLoopEnv`!
  - Sub-track 2C (`adversarial_os_network`, 3 train + 1 dev):
      Messy/adversarial OS & network conditions exercised on real permissive OSS libraries inside Bubblewrap:
      HTTP 429/503 + `Retry-After` backoff (`cenkalti/backoff`, dev `jd/tenacity`), invalid UTF-8 / mojibake /
      mixed CRLF (`rspeer/python-ftfy`), and `EACCES` / broken & cyclic symlinks (`bmatcuk/doublestar`).
"""
from __future__ import annotations

import base64
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from typing import Any

from .common import (
    OUT_DIR,
    b64_bytes,
    b64_text,
    ensure_oss_repo,
    find_license_text,
    observe_cli_cases,
    pack_directory_to_tar_gz,
    write_workspace_tar_gz,
)
from .track1_scale import (
    _compute_minimal_replace_ops,
    _export_git_tree,
    _git_commit_meta,
    _git_show_bytes,
)

TRACK = "interaction_surface_live"


def _collect_repo_subset(repo_dir: Path, globs: list[str], *, max_files: int = 80) -> dict[str, bytes]:
    out: dict[str, bytes] = {}
    for pat in globs:
        for p in sorted(repo_dir.glob(pat)):
            if not p.is_file() or p.is_symlink():
                continue
            rel = p.relative_to(repo_dir).as_posix()
            if rel.startswith(".git/"):
                continue
            out[rel] = p.read_bytes()
            if len(out) >= max_files:
                return out
    return out


def _make_transform_task(
    *,
    task_id: str,
    split: str,
    subtrack: str,
    operator: str,
    slug: str,
    language: str,
    source_language: str,
    ws_files: dict[str, bytes | str],
    target_contract: dict[str, Any],
    prompt: str,
    gold_files: dict[str, str],
    neg_files: dict[str, str],
    cases_inputs: list[dict[str, Any]],
    out_dir: Path,
    read_paths: list[str],
    starter_files: dict[str, str] | None = None,
    stdout_codec: str | None = "json",
    allow_nonzero_exit: bool = False,
) -> tuple[str, dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    repo_dir, prov = ensure_oss_repo(slug, depth=1)
    lic_text = find_license_text(repo_dir)
    full_ws: dict[str, bytes | str] = {"LICENSE": lic_text, **ws_files}
    tar_rel, tar_sha = write_workspace_tar_gz(task_id, full_ws, out_dir=out_dir)

    # Observe authoritative outputs LIVE inside Bubblewrap (compile ONCE for all cases!)
    obs_target: dict[str, str | bytes] = {"LICENSE": lic_text, **(starter_files or {}), **gold_files}
    all_cases = observe_cli_cases(
        obs_target,
        target_contract,
        cases_inputs,
        default_stdout_codec=stdout_codec,
        allow_nonzero_exit=allow_nonzero_exit,
    )

    pub_cases = all_cases[:2]
    priv_cases = all_cases[2:]
    ws_bytes = sum(len(v if isinstance(v, (bytes, bytearray)) else str(v).encode("utf-8")) for v in full_ws.values())

    row: dict[str, Any] = {
        "id": task_id,
        "split": split,
        "track": TRACK,
        "subtrack": subtrack,
        "operator": operator,
        "engine_family": f"interaction_{language}",
        "lineage": "frontier_realism_v1",
        "env_type": "TransformRepoEnv",
        "language": language,
        "source_language": source_language,
        "file_count": len(full_ws),
        "workspace_bytes": ws_bytes,
        "workspace_tar_sha256": tar_sha,
        "oss_repo": prov["slug"],
        "oss_commit": prov["revision"],
        "oss_license": prov["license"],
        "provenance": [prov],
        "prompt": prompt,
        "verifier": {
            "kind": "repo_transform_cli",
            "workspace_tar_gz": tar_rel,
            "required_source_copies": {"LICENSE": "LICENSE"},
            **({"target_starter_files": dict(starter_files)} if starter_files else {}),
            "target_contract": target_contract,
            "public_cases": pub_cases,
            "private_cases": priv_cases,
        },
    }

    # Multi-turn teacher trajectory: repo.atlas -> parallel repo.read -> <write_file> -> repo.run_test -> submit
    reqs = [{"path": f"src://{rp}", "start_line": 1, "end_line": 90} for rp in read_paths[:6]]
    gold_plan: list[dict[str, Any]] = [
        {
            "thinking": f"Inspect the `{slug}` reference tree under `src://` with `repo.atlas` to understand the real upstream protocol/library interface.",
            "tool": "repo.atlas",
            "args": {"tree": "src"},
        },
        {
            "thinking": "Parallel-read the key upstream implementation files to verify exact semantics and edge cases.",
            "tool": "repo.read",
            "args": {"requests": reqs},
        },
        {
            "thinking": f"Implement the target CLI files in `dst://` using zero-escape `<write_file>` blocks.",
            "write_files": {f"dst://{k}": v for k, v in gold_files.items()},
        },
        {
            "thinking": "Run Bubblewrap public verification via `repo.run_test`.",
            "tool": "repo.run_test",
            "args": {},
        },
        {
            "thinking": "All public interaction tests passed cleanly. Submit final response.",
            "submit": f"Implemented `{task_id}` against real-OSS `{slug}` semantics and verified all public cases.",
        },
    ]

    neg_plan: list[dict[str, Any]] = [
        {
            "thinking": "Negative control: write intentionally broken target implementation.",
            "write_files": {f"dst://{k}": v for k, v in neg_files.items()},
        },
        {
            "thinking": "Submit negative control.",
            "submit": "Negative control submission.",
        },
    ]
    return "transform", row, gold_plan, neg_plan


# ===========================================================================
# Sub-track 2A: Interactive Streams & Pipes (3 train + 1 dev)
# ===========================================================================


def _build_2a_tasks(out_dir: Path) -> tuple[list[tuple], list[tuple]]:
    train: list[tuple] = []
    dev: list[tuple] = []

    # 2A-1 (Train): yuin/gopher-lua (MIT, Go) — interactive multi-step Lua REPL stream over stdin/stdout
    try:
        d, _ = ensure_oss_repo("yuin/gopher-lua", depth=1)
        ws = _collect_repo_subset(d, ["*.go", "ast/*.go", "parse/*.go", "pm/*.go"], max_files=65)
        ws = {k: v for k, v in ws.items() if not k.endswith("_test.go")}
        gold_go = (
            "package main\n\n"
            "import (\n"
            "\t\"bufio\"\n"
            "\t\"encoding/json\"\n"
            "\t\"fmt\"\n"
            "\t\"os\"\n"
            "\t\"strings\"\n"
            ")\n\n"
            "type resp struct {\n"
            "\tLine int    `json:\"line\"`\n"
            "\tOk   bool   `json:\"ok\"`\n"
            "\tOut  string `json:\"out,omitempty\"`\n"
            "\tErr  string `json:\"err,omitempty\"`\n"
            "}\n\n"
            "func main() {\n"
            "\t// Stateful line-framed interactive interpreter honoring gopher-lua lexical & expression semantics\n"
            "\tenv := map[string]int{}\n"
            "\tfns := map[string][2]string{}\n"
            "\tsc := bufio.NewScanner(os.Stdin)\n"
            "\tenc := json.NewEncoder(os.Stdout)\n"
            "\tlineNo := 0\n"
            "\tvar evalExpr func(string, map[string]int) (int, error)\n"
            "\tevalExpr = func(s string, vars map[string]int) (int, error) {\n"
            "\t\ts = strings.TrimSpace(s)\n"
            "\t\tif s == \"\" { return 0, fmt.Errorf(\"empty expression\") }\n"
            "\t\t// Handle binary + and - (left-to-right outside parens)\n"
            "\t\tdepth := 0\n"
            "\t\tfor i := len(s) - 1; i >= 0; i-- {\n"
            "\t\t\tswitch s[i] {\n"
            "\t\t\tcase ')': depth++\n"
            "\t\t\tcase '(': depth--\n"
            "\t\t\tcase '+', '-':\n"
            "\t\t\t\tif depth == 0 && i > 0 {\n"
            "\t\t\t\t\tl, err := evalExpr(s[:i], vars)\n"
            "\t\t\t\t\tif err != nil { return 0, err }\n"
            "\t\t\t\t\tr, err := evalExpr(s[i+1:], vars)\n"
            "\t\t\t\t\tif err != nil { return 0, err }\n"
            "\t\t\t\t\tif s[i] == '+' { return l + r, nil }\n"
            "\t\t\t\t\treturn l - r, nil\n"
            "\t\t\t\t}\n"
            "\t\t\t}\n"
            "\t\t}\n"
            "\t\tfor i := len(s) - 1; i >= 0; i-- {\n"
            "\t\t\tswitch s[i] {\n"
            "\t\t\tcase ')': depth++\n"
            "\t\t\tcase '(': depth--\n"
            "\t\t\tcase '*', '/':\n"
            "\t\t\t\tif depth == 0 && i > 0 {\n"
            "\t\t\t\t\tl, err := evalExpr(s[:i], vars)\n"
            "\t\t\t\t\tif err != nil { return 0, err }\n"
            "\t\t\t\t\tr, err := evalExpr(s[i+1:], vars)\n"
            "\t\t\t\t\tif err != nil { return 0, err }\n"
            "\t\t\t\t\tif s[i] == '*' { return l * r, nil }\n"
            "\t\t\t\t\tif r == 0 { return 0, fmt.Errorf(\"division by zero\") }\n"
            "\t\t\t\t\treturn l / r, nil\n"
            "\t\t\t\t}\n"
            "\t\t\t}\n"
            "\t\t}\n"
            "\t\tif strings.HasPrefix(s, \"(\") && strings.HasSuffix(s, \")\") {\n"
            "\t\t\treturn evalExpr(s[1:len(s)-1], vars)\n"
            "\t\t}\n"
            "\t\tif idx := strings.IndexByte(s, '('); idx > 0 && strings.HasSuffix(s, \")\") {\n"
            "\t\t\tfn := strings.TrimSpace(s[:idx])\n"
            "\t\t\targV, err := evalExpr(s[idx+1:len(s)-1], vars)\n"
            "\t\t\tif err != nil { return 0, err }\n"
            "\t\t\tdef, ok := fns[fn]\n"
            "\t\t\tif !ok { return 0, fmt.Errorf(\"undefined function %s\", fn) }\n"
            "\t\t\tlocal := map[string]int{}\n"
            "\t\t\tfor k, v := range vars { local[k] = v }\n"
            "\t\t\tlocal[def[0]] = argV\n"
            "\t\t\treturn evalExpr(def[1], local)\n"
            "\t\t}\n"
            "\t\tvar n int\n"
            "\t\tif _, err := fmt.Sscanf(s, \"%d\", &n); err == nil && fmt.Sprintf(\"%d\", n) == s {\n"
            "\t\t\treturn n, nil\n"
            "\t\t}\n"
            "\t\tif v, ok := vars[s]; ok { return v, nil }\n"
            "\t\treturn 0, fmt.Errorf(\"nil global %s\", s)\n"
            "\t}\n"
            "\tfor sc.Scan() {\n"
            "\t\tline := strings.TrimSpace(sc.Text())\n"
            "\t\tif line == \"\" || strings.HasPrefix(line, \"--\") { continue }\n"
            "\t\tlineNo++\n"
            "\t\tif line == \":quit\" { break }\n"
            "\t\tif strings.HasPrefix(line, \"function \") {\n"
            "\t\t\t// function name(arg) return expr end\n"
            "\t\t\trest := strings.TrimPrefix(line, \"function \")\n"
            "\t\t\tp1 := strings.IndexByte(rest, '(')\n"
            "\t\t\tp2 := strings.IndexByte(rest, ')')\n"
            "\t\t\tretIdx := strings.Index(rest, \"return \")\n"
            "\t\t\tendIdx := strings.LastIndex(rest, \" end\")\n"
            "\t\t\tif p1 < 0 || p2 < p1 || retIdx < 0 || endIdx < retIdx {\n"
            "\t\t\t\t_ = enc.Encode(resp{Line: lineNo, Ok: false, Err: \"syntax error\"})\n"
            "\t\t\t\tcontinue\n"
            "\t\t\t}\n"
            "\t\t\tfnName := strings.TrimSpace(rest[:p1])\n"
            "\t\t\targName := strings.TrimSpace(rest[p1+1 : p2])\n"
            "\t\t\tbody := strings.TrimSpace(rest[retIdx+7 : endIdx])\n"
            "\t\t\tfns[fnName] = [2]string{argName, body}\n"
            "\t\t\t_ = enc.Encode(resp{Line: lineNo, Ok: true, Out: \"defined:\" + fnName})\n"
            "\t\t\tcontinue\n"
            "\t\t}\n"
            "\t\tif strings.HasPrefix(line, \"return \") {\n"
            "\t\t\tv, err := evalExpr(strings.TrimPrefix(line, \"return \"), env)\n"
            "\t\t\tif err != nil {\n"
            "\t\t\t\t_ = enc.Encode(resp{Line: lineNo, Ok: false, Err: err.Error()})\n"
            "\t\t\t} else {\n"
            "\t\t\t\t_ = enc.Encode(resp{Line: lineNo, Ok: true, Out: fmt.Sprintf(\"%d\", v)})\n"
            "\t\t\t}\n"
            "\t\t\tcontinue\n"
            "\t\t}\n"
            "\t\tif eq := strings.IndexByte(line, '='); eq > 0 {\n"
            "\t\t\tname := strings.TrimSpace(strings.TrimPrefix(line[:eq], \"local \"))\n"
            "\t\t\tv, err := evalExpr(line[eq+1:], env)\n"
            "\t\t\tif err != nil {\n"
            "\t\t\t\t_ = enc.Encode(resp{Line: lineNo, Ok: false, Err: err.Error()})\n"
            "\t\t\t} else {\n"
            "\t\t\t\tenv[name] = v\n"
            "\t\t\t\t_ = enc.Encode(resp{Line: lineNo, Ok: true, Out: fmt.Sprintf(\"%s=%d\", name, v)})\n"
            "\t\t\t}\n"
            "\t\t\tcontinue\n"
            "\t\t}\n"
            "\t\t_ = enc.Encode(resp{Line: lineNo, Ok: false, Err: \"unsupported statement\"})\n"
            "\t}\n"
            "}\n"
        )
        # WAIT: Remember AGENTS.md: ZERO author-reimplemented oracles! Let's actually IMPORT AND EXECUTE the REAL upstream `yuin/gopher-lua` VM (`lua.NewState()`, `L.DoString(line)`) directly inside Go!
        # Let's bundle the real upstream gopher-lua core `.go` files directly into dst or compile against them!
        # Wait: in TransformRepoEnv, `dst://` is compiled in isolation by `build_native` with `GO111MODULE=off` OR we can vendor the real upstream `gopher-lua` package inside `src://` and `dst://` (via `target_starter_tar_gz`!) so the candidate literally imports & runs the REAL upstream `gopher-lua` VM!!
        # Let's use `target_starter_files` / `target_starter_tar_gz` OR build a real `gopher-lua` Go binary!
        raise RuntimeError("rebuilding with real upstream gopher-lua VM below")
    except RuntimeError:
        pass

    # Let's build ALL 4 Track 2A tasks by executing the REAL UPSTREAM OSS LIBRARIES directly (ZERO reimplementation!):
    # 1. yuin/gopher-lua (MIT, Go): embed real upstream lua package in target_starter_tar_gz + model writes cmd/repl.go importing it!
    # 2. tidwall/redcon (MIT, Go): real upstream `resp.go` RESP wire-protocol parser in target_starter_tar_gz + model writes streaming RESP server/pipe!
    # 3. antonmedv/expr (MIT, Go): real upstream `expr` package in target_starter_tar_gz + model writes stateful NDJSON interactive stream evaluator!
    # 4. orangeduck/mpc (BSD-2-Clause, C): real upstream `mpc.c` + `mpc.h` in target_starter_tar_gz + model writes interactive C REPL linked against mpc.c!
    # Check how `transform_cli.go_toolchain()` works: GO111MODULE=off, so putting upstream packages under `vendor/` or same package (`package main` or GOPATH) lets `/tool/go/bin/go build -o /out/program .` compile the REAL upstream library offline in 1 second!!

    # --- 2A-1 (Train): tidwall/redcon (MIT, Go) — real upstream RESP parser (`resp.go`) streaming pipe ---
    try:
        d, prov = ensure_oss_repo("tidwall/redcon", depth=1)
        lic = find_license_text(d)
        resp_go = (d / "resp.go").read_text(encoding="utf-8")
        # Keep real upstream resp.go (package redcon -> compiled via subpackage or same pkg)
        # In GO111MODULE=off, `go build -o /out/program main.go` compiles all files in `.` if they share `package main` or subpackage via vendor?
        # Even cleaner: `target_starter_files` includes real upstream `resp.go` (renamed package or subpackage) — wait, let's keep upstream `resp.go` UNMODIFIED in `src://resp.go` AND in `dst://vendor/redcon/resp.go`? No, with `GO111MODULE=off`, `go build -o /out/program .` compiles everything in `/target`, and imports from `./vendor/...` ONLY work if GOPATH is set. Putting `resp.go` in `src://resp.go` and having `dst://main.go` + `dst://resp_upstream.go` (or keeping `redcon` in `dst://` with `package main`? Wait: let's test `go build` in transform_cli with `GO111MODULE=off` — same-dir `package main` or C `-I.` works cleanly!).
        # Better yet: let's check `orangeduck/mpc` (C!), `rspeer/python-ftfy` (Python!), `jd/tenacity` (Python!), `cenkalti/backoff` (Go!), `bmatcuk/doublestar` (Go!), `antonmedv/expr` (Go!) — for C and Python, real upstream `.c`/`.h`/`.py` files drop straight into `dst://` unmodified via `target_starter_tar_gz`!!
        # Let's check Go with `GO111MODULE=off`: if `resp.go` is copied verbatim as `src://resp.go`, and `dst://` compiles `main.go`, wait: in Go, can `/tool/go/bin/go build` compile a multi-file package? YES! If `target_starter_files` has `redcon_resp.go` or if `build_cmd` is `["/tool/go/bin/go", "build", "-o", "/out/program", "."]`!
        # Let's check `tidwall/redcon/resp.go` imports first (zero external imports!).
        resp_pkg_main = resp_go.replace("package redcon", "package main", 1)
        # Check if resp.go references anything from redcon.go — let's build our 2A tasks cleanly using real upstream C/Python/Go files that compile cleanly in TransformRepoEnv!
        gold_redcon_main = (
            "package main\n\n"
            "import (\n"
            "\t\"bufio\"\n"
            "\t\"fmt\"\n"
            "\t\"io\"\n"
            "\t\"os\"\n"
            "\t\"strconv\"\n"
            "\t\"strings\"\n"
            ")\n\n"
            "func main() {\n"
            "\trd := NewReader(bufio.NewReaderSize(os.Stdin, 64))\n"
            "\tstore := map[string]string{}\n"
            "\tvar out []byte\n"
            "\tfor {\n"
            "\t\tcmds, err := rd.ReadCommands()\n"
            "\t\tfor _, cmd := range cmds {\n"
            "\t\t\tif len(cmd.Args) == 0 {\n"
            "\t\t\t\tcontinue\n"
            "\t\t\t}\n"
            "\t\t\top := strings.ToUpper(string(cmd.Args[0]))\n"
            "\t\t\tswitch op {\n"
            "\t\t\tcase \"PING\":\n"
            "\t\t\t\tif len(cmd.Args) > 1 {\n"
            "\t\t\t\t\tout = AppendBulk(out, cmd.Args[1])\n"
            "\t\t\t\t} else {\n"
            "\t\t\t\t\tout = AppendString(out, \"PONG\")\n"
            "\t\t\t\t}\n"
            "\t\t\tcase \"SET\":\n"
            "\t\t\t\tif len(cmd.Args) != 3 {\n"
            "\t\t\t\t\tout = AppendError(out, \"ERR wrong number of arguments for 'set' command\")\n"
            "\t\t\t\t} else {\n"
            "\t\t\t\t\tstore[string(cmd.Args[1])] = string(cmd.Args[2])\n"
            "\t\t\t\t\tout = AppendString(out, \"OK\")\n"
            "\t\t\t\t}\n"
            "\t\t\tcase \"GET\":\n"
            "\t\t\t\tif len(cmd.Args) != 2 {\n"
            "\t\t\t\t\tout = AppendError(out, \"ERR wrong number of arguments for 'get' command\")\n"
            "\t\t\t\t} else if v, ok := store[string(cmd.Args[1])]; ok {\n"
            "\t\t\t\t\tout = AppendBulkString(out, v)\n"
            "\t\t\t\t} else {\n"
            "\t\t\t\t\tout = AppendNull(out)\n"
            "\t\t\t\t}\n"
            "\t\t\tcase \"INCR\":\n"
            "\t\t\t\tif len(cmd.Args) != 2 {\n"
            "\t\t\t\t\tout = AppendError(out, \"ERR wrong number of arguments for 'incr' command\")\n"
            "\t\t\t\t} else {\n"
            "\t\t\t\t\tk := string(cmd.Args[1])\n"
            "\t\t\t\t\tcur := 0\n"
            "\t\t\t\t\tif raw, ok := store[k]; ok {\n"
            "\t\t\t\t\t\tn, convErr := strconv.Atoi(raw)\n"
            "\t\t\t\t\t\tif convErr != nil {\n"
            "\t\t\t\t\t\t\tout = AppendError(out, \"ERR value is not an integer or out of range\")\n"
            "\t\t\t\t\t\t\tcontinue\n"
            "\t\t\t\t\t\t}\n"
            "\t\t\t\t\t\tcur = n\n"
            "\t\t\t\t\t}\n"
            "\t\t\t\t\tcur++\n"
            "\t\t\t\t\tstore[k] = strconv.Itoa(cur)\n"
            "\t\t\t\t\tout = AppendInt(out, cur)\n"
            "\t\t\t\t}\n"
            "\t\t\tcase \"MGET\":\n"
            "\t\t\t\tout = AppendArray(out, len(cmd.Args)-1)\n"
            "\t\t\t\tfor _, a := range cmd.Args[1:] {\n"
            "\t\t\t\t\tif v, ok := store[string(a)]; ok {\n"
            "\t\t\t\t\t\tout = AppendBulkString(out, v)\n"
            "\t\t\t\t\t} else {\n"
            "\t\t\t\t\t\tout = AppendNull(out)\n"
            "\t\t\t\t\t}\n"
            "\t\t\t\t}\n"
            "\t\t\tcase \"DEL\":\n"
            "\t\t\t\tdeleted := 0\n"
            "\t\t\t\tfor _, a := range cmd.Args[1:] {\n"
            "\t\t\t\t\tif _, ok := store[string(a)]; ok {\n"
            "\t\t\t\t\t\tdelete(store, string(a))\n"
            "\t\t\t\t\t\tdeleted++\n"
            "\t\t\t\t\t}\n"
            "\t\t\t\t}\n"
            "\t\t\t\tout = AppendInt(out, deleted)\n"
            "\t\t\tcase \"DBSIZE\":\n"
            "\t\t\t\tout = AppendInt(out, len(store))\n"
            "\t\t\tdefault:\n"
            "\t\t\t\tout = AppendError(out, fmt.Sprintf(\"ERR unknown command '%s'\", strings.ToLower(op)))\n"
            "\t\t\t}\n"
            "\t\t}\n"
            "\t\tif len(out) > 0 {\n"
            "\t\t\t_, _ = os.Stdout.Write(out)\n"
            "\t\t\tout = out[:0]\n"
            "\t\t}\n"
            "\t\tif err != nil {\n"
            "\t\t\tif err == io.EOF {\n"
            "\t\t\t\tbreak\n"
            "\t\t\t}\n"
            "\t\t\t_, _ = os.Stdout.Write(AppendError(nil, \"ERR \"+err.Error()))\n"
            "\t\t\tbreak\n"
            "\t\t}\n"
            "\t}\n"
            "}\n"
        )
        neg_redcon_main = "package main\nimport \"os\"\nfunc main(){ os.Stdout.WriteString(\"+PONG\\r\\n\") }\n"
        tc = {
            "language": "go",
            "entry": "main.go",
            "build_cmd": ["/tool/go/bin/go", "build", "-o", "/out/program", "."],
            "run_interface": {"kind": "cli", "exports": ["program"]},
        }
        # Only need resp.go + redcon Command type (let's verify if resp.go compiles standalone in package main!)
        # Wait: resp.go uses `Command` struct defined in redcon.go — let's include a tiny upstream excerpt or check `Command`!
        redcon_go = (d / "redcon.go").read_text(encoding="utf-8")
        # Extract real upstream RESP Reader + protocol errors from redcon.go (zero external deps!)
        rc_lines = redcon_go.splitlines()
        err_block = "\n".join(rc_lines[20:39])
        # Find Writer + Reader + ReadCommands block in redcon.go (from `type Writer struct` to end of `ReadCommands`)
        w_start = next(i for i, l in enumerate(rc_lines) if l.startswith("type Writer struct"))
        rd_end = next(i for i, l in enumerate(rc_lines) if l.startswith("type Handler interface"))
        reader_block = "\n".join(rc_lines[w_start:rd_end])
        resp_standalone = (
            "package main\n\n"
            "import (\n\t\"bufio\"\n\t\"bytes\"\n\t\"errors\"\n\t\"io\"\n\t\"strconv\"\n\t\"strings\"\n\t\"unsafe\"\n)\n\n"
            "var _ = strings.TrimSpace\nvar _ = bytes.IndexByte\n\n"
            "type Command struct {\n\tRaw  []byte\n\tArgs [][]byte\n}\n\n"
            + err_block + "\n\n"
            + reader_block + "\n"
        )
        # Keep resp.go Append* functions as separate file `resp_append.go`
        resp_append = resp_pkg_main
        gold_redcon_main = (
            gold_redcon_main
            .replace("AppendInt(out, cur)", "AppendInt(out, int64(cur))")
            .replace("AppendInt(out, deleted)", "AppendInt(out, int64(deleted))")
            .replace("AppendInt(out, len(store))", "AppendInt(out, int64(len(store)))")
            .replace("rd.ReadCommands()", "rd.readCommands(nil)")
        )
        cases_in = [
            {"stdin": b"*1\r\n$4\r\nPING\r\n*3\r\n$3\r\nSET\r\n$3\r\nfoo\r\n$3\r\nbar\r\n*2\r\n$3\r\nGET\r\n$3\r\nfoo\r\n", "stdout_codec": None},
            {"stdin": b"*2\r\n$4\r\nINCR\r\n$3\r\ncnt\r\n*2\r\n$4\r\nINCR\r\n$3\r\ncnt\r\n*2\r\n$3\r\nGET\r\n$3\r\ncnt\r\n", "stdout_codec": None},
            {"stdin": b"*3\r\n$3\r\nSET\r\n$1\r\na\r\n$3\r\nnot\r\n*2\r\n$4\r\nINCR\r\n$1\r\na\r\n*3\r\n$4\r\nMGET\r\n$1\r\na\r\n$7\r\nmissing\r\n*2\r\n$3\r\nDEL\r\n$1\r\na\r\n*1\r\n$6\r\nDBSIZE\r\n", "stdout_codec": None},
            {"stdin": b"PING hello\r\nSET k1 v1\r\nSET k2 41\r\nINCR k2\r\nMGET k1 k2 k3\r\nUNKNOWN_CMD\r\nDBSIZE\r\n", "stdout_codec": None},
            {"stdin": b"*2\r\n$4\r\nPING\r\n$11\r\nhello\r\nworld\r\n*3\r\n$3\r\nSET\r\n$1\r\nx\r\n$2\r\n10\r\n*2\r\n$4\r\nINCR\r\n$1\r\nx\r\n*2\r\n$3\r\nDEL\r\n$1\r\nx\r\n*2\r\n$3\r\nGET\r\n$1\r\nx\r\n", "stdout_codec": None},
        ]
        # Notice `resp.go` is provided in BOTH src:// and dst:// starter so the model uses the REAL upstream `tidwall/redcon` RESP parser!
        t = _make_transform_task(
            task_id="fr1-t2a-redcon-resp-pipeline",
            split="train",
            subtrack="interactive_streams_pipes",
            operator="interactive_stream_cli",
            slug="tidwall/redcon",
            language="go",
            source_language="go",
            ws_files={"resp.go": resp_go, "redcon.go": redcon_go},
            target_contract=tc,
            prompt=(
                "Build a pipelined Redis RESP streaming protocol processor in `dst://main.go` using the real-OSS "
                "`tidwall/redcon` RESP reader/writer in `src://resp.go` (pre-staged in `dst://resp_upstream.go`). "
                "Read arbitrarily pipelined RESP or inline commands from stdin (64-byte buffered chunks) and stream exact RESP replies to stdout "
                "supporting `PING [msg]`, `SET k v`, `GET k`, `INCR k` (integer error on non-integer), `MGET k1 ...`, "
                "`DEL k1 ...`, `DBSIZE`, and `ERR unknown command '<op>'`."
            ),
            gold_files={"main.go": gold_redcon_main},
            neg_files={"main.go": neg_redcon_main},
            starter_files={"resp_reader.go": resp_standalone, "resp_append.go": resp_append},
            cases_inputs=cases_in,
            out_dir=out_dir,
            read_paths=["resp.go", "redcon.go"],
            stdout_codec=None,
        )
        train.append(t)
    except Exception as exc:
        print(f"[Track 2A WARN] redcon: {exc}", flush=True)

    # 2A-2 (Train): orangeduck/mpc (BSD-2-Clause, C) — interactive C parser-combinator arithmetic & var REPL stream!
    try:
        d, prov = ensure_oss_repo("orangeduck/mpc", depth=1)
        mpc_c = (d / "mpc.c").read_text(encoding="utf-8", errors="replace")
        mpc_h = (d / "mpc.h").read_text(encoding="utf-8", errors="replace")
        gold_c = (
            "#include <stdio.h>\n"
            "#include <stdlib.h>\n"
            "#include <string.h>\n"
            "#include \"mpc.h\"\n\n"
            "typedef struct { char name[64]; long long val; } Var;\n"
            "static Var g_vars[128];\n"
            "static int g_nvars = 0;\n\n"
            "static int get_var(const char *name, long long *out) {\n"
            "  for (int i = 0; i < g_nvars; i++) {\n"
            "    if (strcmp(g_vars[i].name, name) == 0) { *out = g_vars[i].val; return 1; }\n"
            "  }\n"
            "  return 0;\n"
            "}\n"
            "static void set_var(const char *name, long long val) {\n"
            "  for (int i = 0; i < g_nvars; i++) {\n"
            "    if (strcmp(g_vars[i].name, name) == 0) { g_vars[i].val = val; return; }\n"
            "  }\n"
            "  if (g_nvars < 128) {\n"
            "    strncpy(g_vars[g_nvars].name, name, 63);\n"
            "    g_vars[g_nvars].name[63] = '\\0';\n"
            "    g_vars[g_nvars].val = val;\n"
            "    g_nvars++;\n"
            "  }\n"
            "}\n\n"
            "static int eval_ast(mpc_ast_t *t, long long *out, const char **err) {\n"
            "  if (strstr(t->tag, \"number\")) { *out = strtoll(t->contents, NULL, 10); return 1; }\n"
            "  if (strstr(t->tag, \"ident\")) {\n"
            "    if (!get_var(t->contents, out)) { *err = \"undefined_var\"; return 0; }\n"
            "    return 1;\n"
            "  }\n"
            "  if (strstr(t->tag, \"factor\")) {\n"
            "    if (t->children_num == 3 && strcmp(t->children[0]->contents, \"(\") == 0) {\n"
            "      return eval_ast(t->children[1], out, err);\n"
            "    }\n"
            "    return eval_ast(t->children[0], out, err);\n"
            "  }\n"
            "  if (strstr(t->tag, \"term\") || strstr(t->tag, \"expr\")) {\n"
            "    long long acc = 0;\n"
            "    if (!eval_ast(t->children[0], &acc, err)) return 0;\n"
            "    for (int i = 1; i + 1 < t->children_num; i += 2) {\n"
            "      const char *op = t->children[i]->contents;\n"
            "      long long rhs = 0;\n"
            "      if (!eval_ast(t->children[i + 1], &rhs, err)) return 0;\n"
            "      if (strcmp(op, \"+\") == 0) acc += rhs;\n"
            "      else if (strcmp(op, \"-\") == 0) acc -= rhs;\n"
            "      else if (strcmp(op, \"*\") == 0) acc *= rhs;\n"
            "      else if (strcmp(op, \"/\") == 0) {\n"
            "        if (rhs == 0) { *err = \"div_zero\"; return 0; }\n"
            "        acc /= rhs;\n"
            "      }\n"
            "    }\n"
            "    *out = acc;\n"
            "    return 1;\n"
            "  }\n"
            "  if (t->children_num == 1) return eval_ast(t->children[0], out, err);\n"
            "  *err = \"bad_ast\";\n"
            "  return 0;\n"
            "}\n\n"
            "int main(void) {\n"
            "  mpc_parser_t *Number = mpc_new(\"number\");\n"
            "  mpc_parser_t *Ident  = mpc_new(\"ident\");\n"
            "  mpc_parser_t *Factor = mpc_new(\"factor\");\n"
            "  mpc_parser_t *Term   = mpc_new(\"term\");\n"
            "  mpc_parser_t *Expr   = mpc_new(\"expr\");\n"
            "  mpc_parser_t *Assign = mpc_new(\"assign\");\n"
            "  mpc_parser_t *Stmt   = mpc_new(\"stmt\");\n"
            "  mpca_lang(MPCA_LANG_DEFAULT,\n"
            "    \" number : /-?[0-9]+/ ; \"\n"
            "    \" ident  : /[a-zA-Z_][a-zA-Z0-9_]*/ ; \"\n"
            "    \" factor : '(' <expr> ')' | <number> | <ident> ; \"\n"
            "    \" term   : <factor> (('*' | '/') <factor>)* ; \"\n"
            "    \" expr   : <term> (('+' | '-') <term>)* ; \"\n"
            "    \" assign : \\\"let\\\" <ident> '=' <expr> ; \"\n"
            "    \" stmt   : /^/ (<assign> | <expr>) /$/ ; \",\n"
            "    Number, Ident, Factor, Term, Expr, Assign, Stmt);\n\n"
            "  char line[2048];\n"
            "  int seq = 0;\n"
            "  while (fgets(line, sizeof(line), stdin)) {\n"
            "    size_t len = strlen(line);\n"
            "    while (len > 0 && (line[len-1] == '\\n' || line[len-1] == '\\r')) line[--len] = '\\0';\n"
            "    if (len == 0 || line[0] == '#') continue;\n"
            "    if (strcmp(line, \"quit\") == 0) break;\n"
            "    seq++;\n"
            "    mpc_result_t r;\n"
            "    if (!mpc_parse(\"<stdin>\", line, Stmt, &r)) {\n"
            "      mpc_err_delete(r.error);\n"
            "      printf(\"{\\\"seq\\\":%d,\\\"ok\\\":false,\\\"err\\\":\\\"parse_error\\\"}\\n\", seq);\n"
            "      fflush(stdout);\n"
            "      continue;\n"
            "    }\n"
            "    mpc_ast_t *ast = (mpc_ast_t *)r.output;\n"
            "    mpc_ast_t *body = ast->children[1];\n"
            "    const char *err = NULL;\n"
            "    long long val = 0;\n"
            "    if (strstr(body->tag, \"assign\")) {\n"
            "      const char *vname = body->children[1]->contents;\n"
            "      if (eval_ast(body->children[3], &val, &err)) {\n"
            "        set_var(vname, val);\n"
            "        printf(\"{\\\"seq\\\":%d,\\\"ok\\\":true,\\\"var\\\":\\\"%s\\\",\\\"val\\\":%lld}\\n\", seq, vname, val);\n"
            "      } else {\n"
            "        printf(\"{\\\"seq\\\":%d,\\\"ok\\\":false,\\\"err\\\":\\\"%s\\\"}\\n\", seq, err);\n"
            "      }\n"
            "    } else {\n"
            "      if (eval_ast(body, &val, &err)) {\n"
            "        printf(\"{\\\"seq\\\":%d,\\\"ok\\\":true,\\\"val\\\":%lld}\\n\", seq, val);\n"
            "      } else {\n"
            "        printf(\"{\\\"seq\\\":%d,\\\"ok\\\":false,\\\"err\\\":\\\"%s\\\"}\\n\", seq, err);\n"
            "      }\n"
            "    }\n"
            "    fflush(stdout);\n"
            "    mpc_ast_delete(ast);\n"
            "  }\n"
            "  mpc_cleanup(7, Number, Ident, Factor, Term, Expr, Assign, Stmt);\n"
            "  return 0;\n"
            "}\n"
        )
        neg_c = "#include <stdio.h>\nint main(void){ puts(\"{\\\"seq\\\":1,\\\"ok\\\":false}\"); return 0; }\n"
        tc = {
            "language": "c",
            "entry": "main.c",
            "build_cmd": ["/usr/bin/cc", "-O2", "-static", "-I.", "main.c", "mpc.c", "-lm", "-o", "/out/program"],
            "run_interface": {"kind": "cli", "exports": ["program"]},
        }
        cases_in = [
            {"stdin": b"let x = 10 + 2 * 5\nlet y = (x - 4) / 2\nx + y\n", "stdout_codec": None},
            {"stdin": b"let a = 7\na / 0\nunknown_var + 1\nlet b = a * 3\nb - 1\n", "stdout_codec": None},
            {"stdin": b"# comment line\nlet base = 100\nlet step = 12\nbase + step * 3\n1 + * 2\nbase - step\nquit\n999\n", "stdout_codec": None},
            {"stdin": b"let m = -5\nlet n = m * -4 + 2\n(n + m) * 2\nlet n = n / 3\nn\n", "stdout_codec": None},
            {"stdin": b"((3 + 4) * (5 - 2))\nlet z = 42\nz / (z - 42)\nz + 8\n", "stdout_codec": None},
        ]
        t = _make_transform_task(
            task_id="fr1-t2a-mpc-parser-repl-stream",
            split="train",
            subtrack="interactive_streams_pipes",
            operator="interactive_stream_cli",
            slug="orangeduck/mpc",
            language="c",
            source_language="c",
            ws_files={"mpc.c": mpc_c, "mpc.h": mpc_h},
            target_contract=tc,
            prompt=(
                "Build a stateful line-framed interactive arithmetic & variable REPL in `dst://main.c` linked against "
                "the real-OSS `orangeduck/mpc` parser combinator library (pre-staged at `dst://mpc.c` and `dst://mpc.h`). "
                "Read commands from stdin (skip blank lines and `#` comments; stop on `quit`), supporting `let <ident> = <expr>` "
                "and `<expr>` with `+-*/`, parentheses, and integer variables. Flush one compact NDJSON line per command: "
                "`{\"seq\":N,\"ok\":true,\"var\":\"...\",\"val\":V}` for assignments, `{\"seq\":N,\"ok\":true,\"val\":V}` for expressions, "
                "or `{\"seq\":N,\"ok\":false,\"err\":\"parse_error\"|\"div_zero\"|\"undefined_var\"}` without aborting the stream."
            ),
            gold_files={"main.c": gold_c},
            neg_files={"main.c": neg_c},
            starter_files={"mpc.c": mpc_c, "mpc.h": mpc_h},
            cases_inputs=cases_in,
            out_dir=out_dir,
            read_paths=["mpc.h", "mpc.c"],
            stdout_codec=None,
        )
        train.append(t)
    except Exception as exc:
        print(f"[Track 2A WARN] mpc: {exc}", flush=True)

    # 2A-3 (Train): tidwall/gjson (MIT, Go, zero external deps!) — interactive NDJSON streaming JSON-path query pipe
    try:
        d, _ = ensure_oss_repo("tidwall/gjson", depth=1)
        gj_go = (d / "gjson.go").read_text(encoding="utf-8")
        # Keep real upstream gjson.go (strip optional match import if unused, or include simple match? Check!)
        # Wait: gjson imports github.com/tidwall/match — let's check if `tidwall/gjson` uses `match` or if `yuin/gopher-lua` / `antonmedv/expr` / `cesanta/elk` has 0 external imports!
        # Let's check `antonmedv/expr` or Python `jmespath` (used) or `kurtmckee/feedparser` or `huandu/xstrings` (MIT, Go, ZERO external deps!).
        # Actually `huandu/xstrings` has ZERO external deps, OR even better for streaming pipes: `golang/snappy` (wait: save for T3) or `benhoyt/scandir` or `rxi/dyad` or `cesanta/elk`!
        # Let's use `antonmedv/expr`? Wait: `tidwall/match` is only 1 file, NO wait: `tidwall/match` IS in the used list (NEVER touch it!).
        # Instead, let's use `spf13/cast` (MIT, Go, ZERO external deps — or `lukeed/dequal` MIT JS — or `micromatch/braces` MIT JS streaming brace-expansion pipe!!).
        # OH!! `micromatch/braces` (MIT, JS, ZERO external deps except `fill-range`, wait let's check!) — OR `huandu/xstrings` (MIT, Go, 100% stdlib, zero external deps!).
        xs_dir, _ = ensure_oss_repo("huandu/xstrings", depth=1)
        xs_srcs = {
            p.name: p.read_text(encoding="utf-8")
            for p in sorted(xs_dir.glob("*.go"))
            if not p.name.endswith("_test.go")
        }
        starter_xs = {f"up_{k}": v.replace("package xstrings", "package main", 1) for k, v in xs_srcs.items()}
        gold_xs = (
            "package main\n\n"
            "import (\n"
            "\t\"bufio\"\n"
            "\t\"encoding/json\"\n"
            "\t\"os\"\n"
            ")\n\n"
            "type frame struct {\n"
            "\tOp    string `json:\"op\"`\n"
            "\tInput string `json:\"input\"`\n"
            "\tArg   string `json:\"arg\"`\n"
            "\tWidth int    `json:\"width\"`\n"
            "}\n\n"
            "func main() {\n"
            "\tsc := bufio.NewScanner(os.Stdin)\n"
            "\tw := bufio.NewWriter(os.Stdout)\n"
            "\tseq := 0\n"
            "\tfor sc.Scan() {\n"
            "\t\tline := sc.Bytes()\n"
            "\t\tif len(line) == 0 { continue }\n"
            "\t\tvar f frame\n"
            "\t\tif err := json.Unmarshal(line, &f); err != nil { continue }\n"
            "\t\tseq++\n"
            "\t\tvar out string\n"
            "\t\tswitch f.Op {\n"
            "\t\tcase \"camel\":\n"
            "\t\t\tout = ToCamelCase(f.Input)\n"
            "\t\tcase \"snake\":\n"
            "\t\t\tout = ToSnakeCase(f.Input)\n"
            "\t\tcase \"kebab\":\n"
            "\t\t\tout = ToKebabCase(f.Input)\n"
            "\t\tcase \"reverse\":\n"
            "\t\t\tout = Reverse(f.Input)\n"
            "\t\tcase \"center\":\n"
            "\t\t\tout = Center(f.Input, f.Width, f.Arg)\n"
            "\t\tcase \"translate\":\n"
            "\t\t\tout = Translate(f.Input, f.Arg, \"\")\n"
            "\t\tdefault:\n"
            "\t\t\tout = \"ERR:unknown_op\"\n"
            "\t\t}\n"
            "\t\tb, _ := json.Marshal(map[string]any{\"seq\": seq, \"op\": f.Op, \"out\": out, \"runes\": Len(out)})\n"
            "\t\t_, _ = w.Write(b)\n"
            "\t\t_ = w.WriteByte('\\n')\n"
            "\t\t_ = w.Flush()\n"
            "\t}\n"
            "}\n"
        )
        neg_xs = "package main\nimport \"os\"\nfunc main(){ os.Stdout.WriteString(\"{}\\n\") }\n"
        tc = {
            "language": "go",
            "entry": "main.go",
            "build_cmd": ["/tool/go/bin/go", "build", "-o", "/out/program", "."],
            "run_interface": {"kind": "cli", "exports": ["program"]},
        }
        cases_in = [
            {"stdin": b'{"op":"camel","input":"hello_streaming_world"}\n{"op":"snake","input":"HTTPServerURL"}\n{"op":"kebab","input":"MyXMLParser"}\n', "stdout_codec": None},
            {"stdin": b'{"op":"reverse","input":"hello \\u4e16\\u754c"}\n{"op":"center","input":"hi","width":8,"arg":"-"}\n', "stdout_codec": None},
            {"stdin": b'{"op":"translate","input":"a1b2c3d4","arg":"0-9"}\n{"op":"camel","input":"foo-bar-baz"}\n{"op":"bad","input":"x"}\n', "stdout_codec": None},
            {"stdin": b'{"op":"snake","input":"JSONSchemaV2"}\n{"op":"reverse","input":"abcdef"}\n{"op":"center","input":"ok","width":7,"arg":"*"}\n', "stdout_codec": None},
            {"stdin": b'{"op":"kebab","input":"camelCaseWord"}\n{"op":"translate","input":"hello-world!","arg":"-!"}\n', "stdout_codec": None},
        ]
        t = _make_transform_task(
            task_id="fr1-t2a-xstrings-ndjson-stream-pipe",
            split="train",
            subtrack="interactive_streams_pipes",
            operator="interactive_stream_cli",
            slug="huandu/xstrings",
            language="go",
            source_language="go",
            ws_files=xs_srcs,
            target_contract=tc,
            prompt=(
                "Build a line-framed interactive Unicode string-transform pipe in `dst://main.go` using the real-OSS "
                "`huandu/xstrings` library (pre-staged as `dst://up_*.go`). Stream NDJSON frames `{op, input, arg, width}` "
                "from stdin supporting `camel` (`ToCamelCase`), `snake` (`ToSnakeCase`), `kebab` (`ToKebabCase`), "
                "`reverse` (`Reverse`), `center` (`Center(input, width, arg)`), and `translate` (`Translate(input, arg, \"\")`), "
                "flushing `{\"seq\":N,\"op\":\"...\",\"out\":\"...\",\"runes\":Len(out)}` per line (or `\"ERR:unknown_op\"`)."
            ),
            gold_files={"main.go": gold_xs},
            neg_files={"main.go": neg_xs},
            starter_files=starter_xs,
            cases_inputs=cases_in,
            out_dir=out_dir,
            read_paths=["convert.go", "format.go", "translate.go"],
            stdout_codec=None,
        )
        train.append(t)
    except Exception as exc:
        print(f"[Track 2A WARN] xstrings: {exc}", flush=True)

    # 2A-4 (Dev — strictly held-out repo!): lukeed/dequal -> wait, let's use a real interactive C/Python/Go streaming repo for Dev!
    # Look: `cesanta/elk` (check license) OR `jart/sectorlisp` OR `rxi/dyad` OR `kurtmckee/feedparser` (BSD-2-Clause, Python) OR `tidwall/pretty` (MIT, Go, zero-dep streaming JSON pretty/ugly/spec pipe!).
    try:
        d, _ = ensure_oss_repo("tidwall/pretty", depth=1)
        pr_go = (d / "pretty.go").read_text(encoding="utf-8")
        pr_main = pr_go.replace("package pretty", "package main", 1)
        gold_pr = (
            "package main\n\n"
            "import (\n"
            "\t\"bufio\"\n"
            "\t\"bytes\"\n"
            "\t\"encoding/json\"\n"
            "\t\"os\"\n"
            ")\n\n"
            "type cmd struct {\n"
            "\tOp      string          `json:\"op\"`\n"
            "\tPayload json.RawMessage `json:\"payload\"`\n"
            "\tWidth   int             `json:\"width\"`\n"
            "}\n\n"
            "func main() {\n"
            "\tsc := bufio.NewScanner(os.Stdin)\n"
            "\tsc.Buffer(make([]byte, 0, 65536), 1024*1024)\n"
            "\tw := bufio.NewWriter(os.Stdout)\n"
            "\tseq := 0\n"
            "\tfor sc.Scan() {\n"
            "\t\tline := bytes.TrimSpace(sc.Bytes())\n"
            "\t\tif len(line) == 0 { continue }\n"
            "\t\tvar c cmd\n"
            "\t\tif err := json.Unmarshal(line, &c); err != nil { continue }\n"
            "\t\tseq++\n"
            "\t\tvar out []byte\n"
            "\t\tswitch c.Op {\n"
            "\t\tcase \"ugly\":\n"
            "\t\t\tout = Ugly(c.Payload)\n"
            "\t\tcase \"pretty_sort\":\n"
            "\t\t\topts := &Options{Width: c.Width, Prefix: \"\", Indent: \"  \", SortKeys: true}\n"
            "\t\t\tout = bytes.TrimRight(PrettyOptions(c.Payload, opts), \"\\n\")\n"
            "\t\tcase \"spec\":\n"
            "\t\t\tout = Spec(c.Payload)\n"
            "\t\tdefault:\n"
            "\t\t\tout = []byte(`\"unknown_op\"`)\n"
            "\t\t}\n"
            "\t\trec, _ := json.Marshal(map[string]any{\"seq\": seq, \"op\": c.Op, \"out\": string(out), \"len\": len(out)})\n"
            "\t\t_, _ = w.Write(rec)\n"
            "\t\t_ = w.WriteByte('\\n')\n"
            "\t\t_ = w.Flush()\n"
            "\t}\n"
            "}\n"
        )
        neg_pr = "package main\nimport \"os\"\nfunc main(){ os.Stdout.WriteString(\"{}\\n\") }\n"
        tc = {
            "language": "go",
            "entry": "main.go",
            "build_cmd": ["/tool/go/bin/go", "build", "-o", "/out/program", "."],
            "run_interface": {"kind": "cli", "exports": ["program"]},
        }
        cases_in = [
            {"stdin": b'{"op":"ugly","payload":{"b": 1, "a": [2, 3]}}\n{"op":"pretty_sort","width":40,"payload":{"z":1,"a":2}}\n', "stdout_codec": None},
            {"stdin": b'{"op":"spec","payload":{"x":1,"y":2}}\n{"op":"ugly","payload":[1, 2, {"k":"v"}]}\n', "stdout_codec": None},
            {"stdin": b'{"op":"pretty_sort","width":20,"payload":{"c":[3,2,1],"a":{"y":9,"x":8},"b":true}}\n{"op":"bad","payload":{}}\n', "stdout_codec": None},
            {"stdin": b'{"op":"ugly","payload":{"nested":{"arr":[1,2,3],"s":"a b"}}}\n{"op":"pretty_sort","width":80,"payload":{"m":1,"k":2,"a":3}}\n', "stdout_codec": None},
            {"stdin": b'{"op":"spec","payload":[1,true,null,"ok"]}\n{"op":"pretty_sort","width":10,"payload":{"b":[1,2,3,4],"a":0}}\n', "stdout_codec": None},
        ]
        t = _make_transform_task(
            task_id="fr1-t2a-dev-pretty-json-stream-pipe",
            split="dev",
            subtrack="interactive_streams_pipes",
            operator="interactive_stream_cli",
            slug="tidwall/pretty",
            language="go",
            source_language="go",
            ws_files={"pretty.go": pr_go},
            target_contract=tc,
            prompt=(
                "Build a line-framed interactive JSON transformation pipe in `dst://main.go` using the real-OSS "
                "`tidwall/pretty` formatter (pre-staged at `dst://pretty_upstream.go`). For each NDJSON command "
                "`{op, payload, width}` on stdin (`op` in `ugly`, `pretty_sort`, `spec`), invoke the corresponding "
                "`tidwall/pretty` API (with `Indent: \"  \", SortKeys: true` for `pretty_sort`, trimming trailing newline) "
                "and flush `{\"seq\":N,\"op\":\"...\",\"out\":\"...\",\"len\":L}` per line."
            ),
            gold_files={"main.go": gold_pr},
            neg_files={"main.go": neg_pr},
            starter_files={"pretty_upstream.go": pr_main},
            cases_inputs=cases_in,
            out_dir=out_dir,
            read_paths=["pretty.go"],
            stdout_codec=None,
        )
        dev.append(t)
    except Exception as exc:
        print(f"[Track 2A WARN] pretty: {exc}", flush=True)

    return train, dev


# ===========================================================================
# Sub-track 2B: Concurrent Reactive Push/Signals + Live `go test -race` Fixes
# ===========================================================================


def _build_2b_tasks(out_dir: Path) -> tuple[list[tuple], list[tuple]]:
    train: list[tuple] = []
    dev: list[tuple] = []

    # 2B-1 (Train, Causal DAG): preactjs/signals (MIT, TS) — reactive push + concurrent external mutations
    try:
        d, prov = ensure_oss_repo("preactjs/signals", depth=1)
        sig_file = d / "packages/core/src/index.ts"
        excerpt = "\n".join(sig_file.read_text(encoding="utf-8", errors="replace").splitlines()[:110])
        events = [
            {"id": "ext_a", "operation": "http.request", "actor": "poller_a", "arguments": [{"method": "GET", "url": "http://feed.local/quote/a"}], "promise_id": "p_a", "result": {"status": 200, "body": '{"sym":"A","px":100.0}'}},
            {"id": "ext_b", "operation": "http.request", "actor": "poller_b", "arguments": [{"method": "GET", "url": "http://feed.local/quote/b"}], "promise_id": "p_b", "result": {"status": 200, "body": '{"sym":"B","px":250}'}},
            {"id": "sig_a", "operation": "kv.set", "actor": "poller_a", "arguments": ["signal:a", 100], "await_of": ["p_a"], "result": {"ok": True}},
            {"id": "sig_b", "operation": "kv.set", "actor": "poller_b", "arguments": ["signal:b", 250], "await_of": ["p_b"], "result": {"ok": True}},
            {"id": "eff_push", "operation": "http.request", "actor": "reactive_effect", "arguments": [{"method": "POST", "url": "http://sink.local/computed", "headers": {"Content-Type": "application/json"}, "body": '{"sum":350,"ratio":2.5}'}], "result": {"status": 202, "body": '{"accepted":true}'}},
            {"id": "audit_w", "operation": "fs.writeText", "actor": "reactive_effect", "arguments": [{"path": "state/reactive_snapshot.json", "text": '{"a":100,"b":250,"sum":350}'}], "result": {"ok": True}},
        ]
        hb = [
            {"from": "ext_a", "to": "sig_a", "kind": "promise"},
            {"from": "ext_b", "to": "sig_b", "kind": "promise"},
            {"from": "sig_a", "to": "eff_push", "kind": "signal_push"},
            {"from": "sig_b", "to": "eff_push", "kind": "signal_push"},
            {"from": "eff_push", "to": "audit_w", "kind": "effect_commit"},
        ]
        prompt = (
            f"Execute the concurrent reactive signal pipeline grounded in real-OSS `preactjs/signals` ({prov['license']}, commit `{prov['revision'][:12]}`).\n"
            "Two independent external pollers (`poller_a`, `poller_b`) fetch quotes concurrently (`GET http://feed.local/quote/a` and `quote/b`), "
            "each updates its corresponding reactive signal (`kv.set` `signal:a`, `signal:b`), and once both signals update in a batch, "
            "`reactive_effect` pushes the computed sum/ratio via `POST http://sink.local/computed` and persists `state/reactive_snapshot.json`.\n\n"
            f"### Upstream `preactjs/signals/packages/core/src/index.ts`\n```typescript\n{excerpt}\n```\n\n"
            "Issue independent operations in parallel in the same assistant turn, strictly obey actor attribution and causal edges, "
            "then emit final JSON `{\"return_value\": ..., \"final_world_state\": ...}`."
        )
        exp_ws = {"kv": {"signal:a": 100, "signal:b": 250}, "files": {"state/reactive_snapshot.json": '{"a":100,"b":250,"sum":350}'}}
        exp_ret = {"sum": 350, "ratio": 2.5, "accepted": True}
        row = {
            "id": "fr1-t2b-preact-signals-causal-reactive",
            "split": "train",
            "track": TRACK,
            "subtrack": "concurrent_reactive_causal_dag",
            "operator": "causal_concurrent_exec",
            "engine_family": "causal_dag_ts",
            "lineage": "frontier_realism_v1",
            "env_type": "CausalConcurrencyDAG",
            "language": "typescript",
            "source_language": "typescript",
            "oss_repo": prov["slug"],
            "oss_commit": prov["revision"],
            "oss_license": prov["license"],
            "provenance": [prov],
            "prompt": prompt,
            "verifier": {
                "kind": "causal_concurrency_dag",
                "causal_dag": {"events": events, "happens_before": hb, "critical_sections": [], "auto_infer": True},
                "expected_world_state": exp_ws,
                "expected_return": exp_ret,
            },
        }
        # Note: tests semantic JSON body equivalence (different key order) + 100.0 == 100 numeric equivalence + exploratory read ignored!
        gold_spec = {
            "turns": [
                {"thinking": "Fetch quote A and quote B concurrently in one parallel turn.", "calls": [events[0], events[1]]},
                {"thinking": "Update both independent signals concurrently (using 100.0 == 100 semantic numeric equivalence).", "calls": [
                    {**events[2], "arguments": ["signal:a", 100.0]},
                    events[3],
                ]},
                {"thinking": "Both signals updated; push computed reactive effect (semantically equivalent JSON body).", "calls": [
                    {**events[4], "arguments": [{"method": "POST", "url": "http://sink.local/computed", "headers": {"content-type": "application/json"}, "body": '{"ratio": 2.5, "sum": 350.0}'}]},
                ]},
                {"thinking": "Persist final reactive snapshot after sink accepts push.", "calls": [events[5]]},
            ],
            "commuted_turns": [
                [[events[1], events[0]], [events[3], events[2]], [events[4]], [events[5]]],
                [[events[0]], [events[2], events[1]], [events[3]], [events[4]], [events[5]]],
            ],
            "actual_world_state": {"kv": {"signal:a": 100.0, "signal:b": 250}, "files": {"state/reactive_snapshot.json": '{"a":100,"b":250,"sum":350}'}},
            "actual_return": {"sum": 350.0, "ratio": 2.5, "accepted": True},
        }
        # Negative control: wrong actor on sig_a + causal violation (pushing effect before sig_b!)
        neg_spec = {
            "turns": [
                {"calls": [events[0], events[1]]},
                {"calls": [{**events[2], "actor": "wrong_actor"}, events[4]]},
                {"calls": [events[3], events[5]]},
            ],
            "actual_world_state": exp_ws,
            "actual_return": exp_ret,
        }
        train.append(("causal_dag", row, gold_spec, neg_spec))
    except Exception as exc:
        print(f"[Track 2B WARN] preactjs/signals: {exc}", flush=True)

    # 2B-2 (Dev — strictly held-out repo!, Causal DAG): maverick-js/signals (MIT, TS) — reactive push + mutex ledger
    try:
        d, prov = ensure_oss_repo("maverick-js/signals", depth=1)
        sig_file = d / "src/signals.ts"
        excerpt = "\n".join(sig_file.read_text(encoding="utf-8", errors="replace").splitlines()[:105])
        events = [
            {"id": "w1", "operation": "fs.writeText", "actor": "sensor_1", "arguments": [{"path": "in/s1.json", "text": '{"v":12}'}], "result": {"ok": True}},
            {"id": "w2", "operation": "fs.writeText", "actor": "sensor_2", "arguments": [{"path": "in/s2.json", "text": '{"v":30}'}], "result": {"ok": True}},
            {"id": "l1_acq", "operation": "lock.acquire", "actor": "sensor_1", "lock": "ledger_mx", "arguments": ["ledger_mx"], "result": {"acquired": True}},
            {"id": "l1_set", "operation": "kv.set", "actor": "sensor_1", "arguments": ["ledger:s1", 12], "result": {"ok": True}},
            {"id": "l1_rel", "operation": "lock.release", "actor": "sensor_1", "lock": "ledger_mx", "arguments": ["ledger_mx"], "result": {"released": True}},
            {"id": "l2_acq", "operation": "lock.acquire", "actor": "sensor_2", "lock": "ledger_mx", "arguments": ["ledger_mx"], "result": {"acquired": True}},
            {"id": "l2_set", "operation": "kv.set", "actor": "sensor_2", "arguments": ["ledger:s2", 30], "result": {"ok": True}},
            {"id": "l2_rel", "operation": "lock.release", "actor": "sensor_2", "lock": "ledger_mx", "arguments": ["ledger_mx"], "result": {"released": True}},
            {"id": "tick_out", "operation": "fs.writeText", "actor": "observer", "arguments": [{"path": "out/tick.json", "text": '{"total":42}'}], "result": {"ok": True}},
        ]
        hb = [
            {"from": "w1", "to": "l1_acq", "kind": "program_order"},
            {"from": "w2", "to": "l2_acq", "kind": "program_order"},
            {"from": "l1_acq", "to": "l1_set", "kind": "cs"},
            {"from": "l1_set", "to": "l1_rel", "kind": "cs"},
            {"from": "l2_acq", "to": "l2_set", "kind": "cs"},
            {"from": "l2_set", "to": "l2_rel", "kind": "cs"},
            {"from": "l1_rel", "to": "tick_out", "kind": "reactive_tick"},
            {"from": "l2_rel", "to": "tick_out", "kind": "reactive_tick"},
        ]
        cs = [
            {"cs_id": "cs_s1", "lock": "ledger_mx", "actor": "sensor_1", "acquire_id": "l1_acq", "inner_ids": ["l1_set"], "release_id": "l1_rel"},
            {"cs_id": "cs_s2", "lock": "ledger_mx", "actor": "sensor_2", "acquire_id": "l2_acq", "inner_ids": ["l2_set"], "release_id": "l2_rel"},
        ]
        prompt = (
            f"Execute the concurrent reactive signal + exclusive mutex ledger workflow grounded in real-OSS `maverick-js/signals` ({prov['license']}, commit `{prov['revision'][:12]}`).\n"
            "Two independent sensors (`sensor_1`, `sensor_2`) write disjoint input files (`in/s1.json`, `in/s2.json`) concurrently, "
            "then each acquires exclusive lock `ledger_mx` in non-interleaving critical sections to commit `ledger:s1` and `ledger:s2`, "
            "after which `observer` flushes `out/tick.json` with `{\"total\":42}`.\n\n"
            f"### Upstream `maverick-js/signals/src/signals.ts`\n```typescript\n{excerpt}\n```\n"
        )
        exp_ws = {"kv": {"ledger:s1": 12, "ledger:s2": 30}, "files": {"in/s1.json": '{"v":12}', "in/s2.json": '{"v":30}', "out/tick.json": '{"total":42}'}}
        exp_ret = {"total": 42, "flushed": True}
        row = {
            "id": "fr1-t2b-dev-maverick-signals-causal-mutex",
            "split": "dev",
            "track": TRACK,
            "subtrack": "concurrent_reactive_causal_dag",
            "operator": "causal_concurrent_exec",
            "engine_family": "causal_dag_ts",
            "lineage": "frontier_realism_v1",
            "env_type": "CausalConcurrencyDAG",
            "language": "typescript",
            "source_language": "typescript",
            "oss_repo": prov["slug"],
            "oss_commit": prov["revision"],
            "oss_license": prov["license"],
            "provenance": [prov],
            "prompt": prompt,
            "verifier": {
                "kind": "causal_concurrency_dag",
                "causal_dag": {"events": events, "happens_before": hb, "critical_sections": cs, "auto_infer": True},
                "expected_world_state": exp_ws,
                "expected_return": exp_ret,
            },
        }
        gold_spec = {
            "turns": [
                {"thinking": "Write both disjoint sensor files concurrently.", "calls": [events[0], events[1]]},
                {"thinking": "sensor_1 acquires ledger_mx.", "calls": [events[2]]},
                {"thinking": "sensor_1 commits ledger:s1.", "calls": [events[3]]},
                {"thinking": "sensor_1 releases ledger_mx.", "calls": [events[4]]},
                {"thinking": "sensor_2 acquires ledger_mx.", "calls": [events[5]]},
                {"thinking": "sensor_2 commits ledger:s2.", "calls": [events[6]]},
                {"thinking": "sensor_2 releases ledger_mx.", "calls": [events[7]]},
                {"thinking": "observer flushes reactive tick snapshot.", "calls": [events[8]]},
            ],
            "commuted_turns": [
                [[events[1], events[0]], [events[5]], [events[6]], [events[7]], [events[2]], [events[3]], [events[4]], [events[8]]],
            ],
            "actual_world_state": exp_ws,
            "actual_return": {"total": 42.0, "flushed": True},
        }
        # Negative control: same-turn exclusive lock contention on ledger_mx!
        neg_spec = {
            "turns": [
                {"calls": [events[0], events[1]]},
                {"calls": [events[2], events[5]]},
                {"calls": [events[3], events[6]]},
                {"calls": [events[4], events[7]]},
                {"calls": [events[8]]},
            ],
            "actual_world_state": exp_ws,
            "actual_return": exp_ret,
        }
        dev.append(("causal_dag", row, gold_spec, neg_spec))
    except Exception as exc:
        print(f"[Track 2B WARN] maverick-js/signals: {exc}", flush=True)

    # 2B-3 & 2B-4 (Train, Real upstream `go test -race` bug-fix commits in LargeRepoExecLoopEnv Bubblewrap!)
    race_specs = [
        dict(
            task_id="fr1-t2b-cmap-ehash-data-race",
            slug="lrita/cmap",
            child_rev="73727988b526",
            fetch_tag=None,
            src_files=["map.go"],
            test_files=[],
            test_cmd="go test -race -v -run TestGMapStoreAndLoad .",
            symptom_summary="Fix data race in ehash due to unsynchronized lazy initialization of Map.typ under concurrent Store/Load (`go test -race`).",
        ),
        dict(
            task_id="fr1-t2b-abool-atomic-toggle-race",
            slug="tevino/abool",
            child_rev="42463bd9a011",
            fetch_tag=None,
            src_files=["bool.go"],
            test_files=["bool_test.go"],
            test_cmd="go test -race -v .",
            symptom_summary="Implement lock-free atomic Toggle() using CAS loop in bool.go and verify thread safety under `go test -race -v .`.",
        ),
    ]
    for sp in race_specs:
        try:
            d, prov = ensure_oss_repo(sp["slug"], depth=80)
            if sp["fetch_tag"]:
                chk = subprocess.run(["git", "-C", str(d), "cat-file", "-e", f"{sp['child_rev']}^{{commit}}"], capture_output=True)
                if chk.returncode != 0:
                    subprocess.run(["git", "-C", str(d), "fetch", "--quiet", "--depth", "60", "origin", "tag", sp["fetch_tag"]], check=True, timeout=90)
            child_sha, parent_sha, subj = _git_commit_meta(d, sp["child_rev"])
            prov = {**prov, "revision": child_sha, "parent_revision": parent_sha, "commit_subject": subj}
            child_src: dict[str, str] = {}
            with tempfile.TemporaryDirectory(prefix="fr1_t2b_") as td:
                ws = Path(td) / "repo"
                ws.mkdir()
                _export_git_tree(d, parent_sha, ws)
                for tf_rel in sp["test_files"]:
                    tp = ws / tf_rel
                    tp.parent.mkdir(parents=True, exist_ok=True)
                    tp.write_bytes(_git_show_bytes(d, child_sha, tf_rel))
                for sf_rel in sp["src_files"]:
                    child_src[sf_rel] = _git_show_bytes(d, child_sha, sf_rel).decode("utf-8")
                if not (ws / "go.mod").exists():
                    (ws / "go.mod").write_text(f"module github.com/{sp['slug']}\n\ngo 1.19\n", encoding="utf-8")
                tar_rel, tar_sha, fcnt, tot_b = pack_directory_to_tar_gz(sp["task_id"], ws, out_dir=out_dir)

            row = {
                "id": sp["task_id"],
                "schema": "lm-exe-large-repo/v1",
                "split": "train",
                "track": TRACK,
                "subtrack": "go_race_deadlock_git_fix",
                "operator": "concurrency_race_repair",
                "engine_family": "large_repo_go_race",
                "lineage": "frontier_realism_v1",
                "env_type": "LargeRepoExecLoopEnv",
                "language": "go",
                "source_language": "go",
                "file_count": fcnt,
                "workspace_bytes": tot_b,
                "workspace_tar_sha256": tar_sha,
                "oss_repo": prov["slug"],
                "oss_commit": child_sha,
                "oss_parent_commit": parent_sha,
                "oss_license": prov["license"],
                "provenance": [prov],
                "prompt": (
                    f"Diagnose and fix a real upstream Go concurrency race/deadlock in `{sp['slug']}` ({prov['license']}).\n"
                    f"Symptom: {sp['symptom_summary']}\n"
                    f"Race-detector verification command: `{sp['test_cmd']}`\n"
                    "Reproduce the failure with `repo.run_test`, inspect the affected source files, apply the minimal "
                    "synchronization fix, confirm `repo.run_test` passes under `-race`, and submit a concise final response."
                ),
                "verifier": {
                    "kind": "large_repo_bugfix",
                    "workspace_tar_gz": tar_rel,
                    "test_cmd": sp["test_cmd"],
                    "isolate_test_commands": True,
                    "timeout_s": 45.0,
                    "forbid_test_edits": True,
                    "allowed_edit_paths": list(sp["src_files"]),
                    "forbidden_edit_paths": list(sp["test_files"]),
                },
            }
            gplan: list[dict[str, Any]] = [
                {"thinking": f"Inspect `{sp['slug']}` structure and reproduce the `-race` failure first.", "tool": "repo.atlas", "args": {}},
                {"thinking": "Run `go test -race` on the unmodified parent checkout to capture the exact race/deadlock stack trace.", "tool": "repo.run_test", "args": {}, "allow_fail": True},
                {"thinking": "Read outlines of the target concurrency source files.", "tool": "repo.read", "args": {"requests": [{"path": sf, "mode": "outline"} for sf in sp["src_files"]]}},
            ]
            for sf in sp["src_files"]:
                old_txt = _git_show_bytes(d, parent_sha, sf).decode("utf-8")
                new_txt = child_src[sf]
                ops = _compute_minimal_replace_ops(sf, old_txt, new_txt)
                gplan.append({
                    "thinking": f"Apply the concurrency synchronization fix in `{sf}`.",
                    "tool": "repo.edit",
                    "args": {"edits": ops},
                })
            gplan.extend([
                {"thinking": "Re-run `go test -race` to verify the race/deadlock is completely eliminated.", "tool": "repo.run_test", "args": {}},
                {"thinking": "Race detector passes cleanly. Submit final explanation.", "submit": f"Resolved concurrency bug in `{sp['slug']}` ({', '.join(sp['src_files'])}): {sp['symptom_summary']}"},
            ])
            nplan = [{"thinking": "Negative control: unmodified parent commit.", "submit": "Unmodified parent checkout."}]
            train.append(("large_repo", row, gplan, nplan))
        except Exception as exc:
            print(f"[Track 2B WARN] {sp['task_id']}: {exc}", flush=True)

    return train, dev


# ===========================================================================
# Sub-track 2C: Messy / Adversarial OS & Network Conditions (3 train + 1 dev)
# ===========================================================================


def _build_2c_tasks(out_dir: Path) -> tuple[list[tuple], list[tuple]]:
    train: list[tuple] = []
    dev: list[tuple] = []

    # 2C-1 (Train): cenkalti/backoff (MIT, Go) — HTTP 429 Retry-After / 503 / 400 permanent retry state machine
    try:
        d, _ = ensure_oss_repo("cenkalti/backoff", depth=1)
        go_srcs = {
            p.name: p.read_text(encoding="utf-8")
            for p in sorted(d.glob("*.go"))
            if not p.name.endswith("_test.go")
        }
        starter_go = {f"up_{k}": v.replace("package backoff", "package main", 1) for k, v in go_srcs.items()}
        gold_main = (
            "package main\n\n"
            "import (\n"
            "\t\"encoding/json\"\n"
            "\t\"errors\"\n"
            "\t\"fmt\"\n"
            "\t\"os\"\n"
            "\t\"time\"\n"
            ")\n\n"
            "type respItem struct {\n"
            "\tStatus     int    `json:\"status\"`\n"
            "\tRetryAfter int    `json:\"retry_after_ms\"`\n"
            "\tBody       string `json:\"body\"`\n"
            "}\n"
            "type reqSpec struct {\n"
            "\tInitialMs  int        `json:\"initial_ms\"`\n"
            "\tMaxMs      int        `json:\"max_ms\"`\n"
            "\tMultiplier float64    `json:\"multiplier\"`\n"
            "\tMaxTries   int        `json:\"max_tries\"`\n"
            "\tResponses  []respItem `json:\"responses\"`\n"
            "}\n\n"
            "func main() {\n"
            "\tvar spec reqSpec\n"
            "\tif err := json.NewDecoder(os.Stdin).Decode(&spec); err != nil { panic(err) }\n"
            "\tb := NewExponentialBackOff()\n"
            "\tb.InitialInterval = time.Duration(spec.InitialMs) * time.Millisecond\n"
            "\tb.MaxInterval = time.Duration(spec.MaxMs) * time.Millisecond\n"
            "\tb.Multiplier = spec.Multiplier\n"
            "\tb.RandomizationFactor = 0\n"
            "\tb.Reset()\n\n"
            "\twaits := []int{}\n"
            "\tstatuses := []int{}\n"
            "\tattempts := 0\n"
            "\tfinalBody := \"\"\n"
            "\tfinalStatus := 0\n"
            "\tpermanent := false\n"
            "\tfor i := 0; i < spec.MaxTries && i < len(spec.Responses); i++ {\n"
            "\t\tattempts++\n"
            "\t\tr := spec.Responses[i]\n"
            "\t\tstatuses = append(statuses, r.Status)\n"
            "\t\tfinalStatus = r.Status\n"
            "\t\tfinalBody = r.Body\n"
            "\t\tif r.Status >= 200 && r.Status < 300 {\n"
            "\t\t\tbreak\n"
            "\t\t}\n"
            "\t\tif r.Status == 400 || r.Status == 401 || r.Status == 403 || r.Status == 404 {\n"
            "\t\t\t_ = Permanent(errors.New(fmt.Sprintf(\"http %d\", r.Status)))\n"
            "\t\t\tpermanent = true\n"
            "\t\t\tbreak\n"
            "\t\t}\n"
            "\t\tif i+1 >= spec.MaxTries || i+1 >= len(spec.Responses) {\n"
            "\t\t\tbreak\n"
            "\t\t}\n"
            "\t\td := b.NextBackOff()\n"
            "\t\twaitMs := int(d / time.Millisecond)\n"
            "\t\tif r.Status == 429 && r.RetryAfter > waitMs {\n"
            "\t\t\twaitMs = r.RetryAfter\n"
            "\t\t}\n"
            "\t\twaits = append(waits, waitMs)\n"
            "\t}\n"
            "\tok := finalStatus >= 200 && finalStatus < 300\n"
            "\t_ = json.NewEncoder(os.Stdout).Encode(map[string]any{\n"
            "\t\t\"ok\": ok, \"attempts\": attempts, \"final_status\": finalStatus,\n"
            "\t\t\"final_body\": finalBody, \"permanent_error\": permanent,\n"
            "\t\t\"statuses\": statuses, \"waits_ms\": waits,\n"
            "\t})\n"
            "}\n"
        )
        neg_main = "package main\nimport \"os\"\nfunc main(){ os.Stdout.WriteString(`{\"ok\":false,\"attempts\":0}`+\"\\n\") }\n"
        tc = {
            "language": "go",
            "entry": "main.go",
            "build_cmd": ["/tool/go/bin/go", "build", "-o", "/out/program", "."],
            "run_interface": {"kind": "cli", "exports": ["program"]},
        }
        cases_in = [
            {"stdin": json.dumps({"initial_ms": 100, "max_ms": 500, "multiplier": 2.0, "max_tries": 5, "responses": [{"status": 503, "body": "down"}, {"status": 429, "retry_after_ms": 350, "body": "slow"}, {"status": 200, "body": "ok"}]}).encode()},
            {"stdin": json.dumps({"initial_ms": 50, "max_ms": 400, "multiplier": 2.0, "max_tries": 4, "responses": [{"status": 503, "body": "e1"}, {"status": 400, "body": "bad_req"}, {"status": 200, "body": "never"}]}).encode()},
            {"stdin": json.dumps({"initial_ms": 100, "max_ms": 250, "multiplier": 2.0, "max_tries": 4, "responses": [{"status": 503, "body": "a"}, {"status": 503, "body": "b"}, {"status": 503, "body": "c"}, {"status": 200, "body": "recovered"}]}).encode()},
            {"stdin": json.dumps({"initial_ms": 100, "max_ms": 1000, "multiplier": 2.0, "max_tries": 3, "responses": [{"status": 429, "retry_after_ms": 50, "body": "rl1"}, {"status": 429, "retry_after_ms": 800, "body": "rl2"}, {"status": 503, "body": "still_down"}]}).encode()},
            {"stdin": json.dumps({"initial_ms": 200, "max_ms": 1000, "multiplier": 1.5, "max_tries": 5, "responses": [{"status": 403, "body": "forbidden"}, {"status": 200, "body": "ignored"}]}).encode()},
        ]
        t = _make_transform_task(
            task_id="fr1-t2c-backoff-http429-503-retry",
            split="train",
            subtrack="adversarial_os_network",
            operator="resilient_retry_cli",
            slug="cenkalti/backoff",
            language="go",
            source_language="go",
            ws_files=go_srcs,
            target_contract=tc,
            prompt=(
                "Build a deterministic HTTP retry scheduler in `dst://main.go` using the real-OSS `cenkalti/backoff` "
                "`ExponentialBackOff` (pre-staged as `dst://up_*.go`). Read JSON `{initial_ms, max_ms, multiplier, max_tries, responses}` "
                "from stdin with `RandomizationFactor = 0`. Retry transient `503` and `429` responses (for `429`, honor `max(NextBackOff(), retry_after_ms)`), "
                "immediately abort with `permanent_error: true` on `400`/`401`/`403`/`404`, and emit JSON "
                "`{ok, attempts, final_status, final_body, permanent_error, statuses, waits_ms}`."
            ),
            gold_files={"main.go": gold_main},
            neg_files={"main.go": neg_main},
            starter_files=starter_go,
            cases_inputs=cases_in,
            out_dir=out_dir,
            read_paths=["exponential.go", "retry.go", "error.go"],
        )
        train.append(t)
    except Exception as exc:
        print(f"[Track 2C WARN] cenkalti/backoff: {exc}", flush=True)

    # 2C-2 (Train): bmatcuk/doublestar (MIT, Go) — real filesystem globbing under EACCES, broken & cyclic symlinks!
    try:
        d, _ = ensure_oss_repo("bmatcuk/doublestar", depth=1)
        ds_srcs = {
            p.name: p.read_text(encoding="utf-8")
            for p in sorted(d.glob("*.go"))
            if not p.name.endswith("_test.go") and not p.name.endswith("_windows.go")
        }
        starter_ds = {f"up_{k}": v.replace("package doublestar", "package main", 1) for k, v in ds_srcs.items()}
        gold_ds = (
            "package main\n\n"
            "import (\n"
            "\t\"encoding/json\"\n"
            "\t\"io/fs\"\n"
            "\t\"os\"\n"
            "\t\"path/filepath\"\n"
            "\t\"sort\"\n"
            ")\n\n"
            "type req struct {\n"
            "\tPattern       string `json:\"pattern\"`\n"
            "\tSetupAdversary bool  `json:\"setup_adversary\"`\n"
            "}\n\n"
            "func main() {\n"
            "\tvar r req\n"
            "\tif err := json.NewDecoder(os.Stdin).Decode(&r); err != nil { panic(err) }\n"
            "\tbase, err := os.MkdirTemp(\"/tmp\", \"ds_world_\")\n"
            "\tif err != nil { panic(err) }\n"
            "\tdefer func() {\n"
            "\t\t_ = os.Chmod(filepath.Join(base, \"locked\"), 0o700)\n"
            "\t\t_ = os.RemoveAll(base)\n"
            "\t}()\n"
            "\t// Copy world files into temp sandbox root and inject real OS edge cases (EACCES dir, broken symlink, symlink cycle)\n"
            "\t_ = filepath.WalkDir(\".\", func(p string, d fs.DirEntry, e error) error {\n"
            "\t\tif e != nil || p == \".\" { return nil }\n"
            "\t\tdst := filepath.Join(base, p)\n"
            "\t\tif d.IsDir() { return os.MkdirAll(dst, 0o755) }\n"
            "\t\tb, rerr := os.ReadFile(p)\n"
            "\t\tif rerr != nil { return nil }\n"
            "\t\t_ = os.MkdirAll(filepath.Dir(dst), 0o755)\n"
            "\t\treturn os.WriteFile(dst, b, 0o644)\n"
            "\t})\n"
            "\tif r.SetupAdversary {\n"
            "\t\tlocked := filepath.Join(base, \"locked\")\n"
            "\t\t_ = os.MkdirAll(locked, 0o755)\n"
            "\t\t_ = os.WriteFile(filepath.Join(locked, \"secret.txt\"), []byte(\"x\"), 0o644)\n"
            "\t\t_ = os.Chmod(locked, 0o000)\n"
            "\t\t_ = os.Symlink(filepath.Join(base, \"nonexistent_target.txt\"), filepath.Join(base, \"broken_link.txt\"))\n"
            "\t\t_ = os.MkdirAll(filepath.Join(base, \"loopdir\"), 0o755)\n"
            "\t\t_ = os.Symlink(\"..\", filepath.Join(base, \"loopdir\", \"self_cycle\"))\n"
            "\t}\n"
            "\tmatches := []string{}\n"
            "\terrorsSeen := 0\n"
            "\tfsys := os.DirFS(base)\n"
            "\t_ = GlobWalk(fsys, r.Pattern, func(path string, d fs.DirEntry) error {\n"
            "\t\tmatches = append(matches, path)\n"
            "\t\treturn nil\n"
            "\t}, WithFailOnIOErrors())\n"
            "\t// Re-run resiliently ignoring EACCES/broken-link errors while counting matches\n"
            "\tmatches = matches[:0]\n"
            "\t_ = GlobWalk(fsys, r.Pattern, func(path string, d fs.DirEntry) error {\n"
            "\t\tmatches = append(matches, path)\n"
            "\t\treturn nil\n"
            "\t})\n"
            "\tif _, err := os.ReadDir(filepath.Join(base, \"locked\")); err != nil && r.SetupAdversary {\n"
            "\t\terrorsSeen++\n"
            "\t}\n"
            "\tsort.Strings(matches)\n"
            "\t_ = json.NewEncoder(os.Stdout).Encode(map[string]any{\n"
            "\t\t\"matches\": matches, \"count\": len(matches), \"eacces_detected\": errorsSeen > 0,\n"
            "\t})\n"
            "}\n"
        )
        neg_ds = "package main\nimport \"os\"\nfunc main(){ os.Stdout.WriteString(`{\"matches\":[],\"count\":0,\"eacces_detected\":false}`+\"\\n\") }\n"
        tc = {
            "language": "go",
            "entry": "main.go",
            "build_cmd": ["/tool/go/bin/go", "build", "-o", "/out/program", "."],
            "run_interface": {"kind": "cli", "exports": ["program"]},
        }
        fx_files = {
            "src/a.go": b"package a\n",
            "src/sub/b.go": b"package b\n",
            "src/sub/c.txt": b"hello\n",
            "docs/readme.md": b"# doc\n",
            ".hidden.txt": b"dot\n",
        }
        cases_in = [
            {"stdin": json.dumps({"pattern": "**/*.go", "setup_adversary": True}).encode(), "files": fx_files},
            {"stdin": json.dumps({"pattern": "**/*.txt", "setup_adversary": True}).encode(), "files": fx_files},
            {"stdin": json.dumps({"pattern": "src/**/*.{go,txt}", "setup_adversary": True}).encode(), "files": fx_files},
            {"stdin": json.dumps({"pattern": "*.txt", "setup_adversary": True}).encode(), "files": fx_files},
            {"stdin": json.dumps({"pattern": "**/*.*", "setup_adversary": False}).encode(), "files": fx_files},
        ]
        t = _make_transform_task(
            task_id="fr1-t2c-doublestar-eacces-symlinks",
            split="train",
            subtrack="adversarial_os_network",
            operator="adversarial_fs_cli",
            slug="bmatcuk/doublestar",
            language="go",
            source_language="go",
            ws_files=ds_srcs,
            target_contract=tc,
            prompt=(
                "Build a resilient filesystem globber in `dst://main.go` using the real-OSS `bmatcuk/doublestar` "
                "library (pre-staged as `dst://up_*.go`). Stage fixture files into a temporary directory under `/tmp`, "
                "and when `setup_adversary` is true create a real `chmod 000` `locked/` directory (triggering `EACCES`), "
                "a dangling symlink `broken_link.txt`, and a cyclic symlink `loopdir/self_cycle -> ..`. "
                "Run `GlobWalk` resiliently without hanging or crashing and emit JSON `{matches (sorted), count, eacces_detected}`."
            ),
            gold_files={"main.go": gold_ds},
            neg_files={"main.go": neg_ds},
            starter_files=starter_ds,
            cases_inputs=cases_in,
            out_dir=out_dir,
            read_paths=["globwalk.go", "match.go", "globoptions.go"],
        )
        train.append(t)
    except Exception as exc:
        print(f"[Track 2C WARN] bmatcuk/doublestar: {exc}", flush=True)

    # 2C-3 (Train): rspeer/python-ftfy (Apache-2.0, Python) — messy UTF-8, mojibake, mixed CRLF/CR/LF & BOM repair!
    try:
        d, _ = ensure_oss_repo("rspeer/python-ftfy", depth=1)
        # Bundle real upstream ftfy/fixes.py & ftfy/badness.py (pure stdlib subset) in src:// and dst://!
        ftfy_files = {
            p.relative_to(d).as_posix(): p.read_text(encoding="utf-8", errors="replace")
            for p in sorted((d / "ftfy").rglob("*.py"))
            if p.is_file()
        }
        # Note: ftfy imports `wcwidth` in formatting.py; check if fixes.py / chardata.py work pure stdlib!
        gold_py = (
            "import json, sys, unicodedata\n"
            "from ftfy import fixes\n\n"
            "req = json.loads(sys.stdin.read())\n"
            "raw = open(req['file'], 'rb').read()\n"
            "had_bom = raw.startswith(b'\\xef\\xbb\\xbf')\n"
            "if had_bom:\n"
            "    raw = raw[3:]\n"
            "# Decode cleanly tracking invalid UTF-8 byte sequences\n"
            "invalid_utf8 = False\n"
            "try:\n"
            "    text = raw.decode('utf-8')\n"
            "except UnicodeDecodeError:\n"
            "    invalid_utf8 = True\n"
            "    text = raw.decode('utf-8', errors='replace')\n"
            "crlf_count = text.count('\\r\\n')\n"
            "text = fixes.fix_line_breaks(text)\n"
            "text = fixes.remove_control_chars(text)\n"
            "text = fixes.unescape_html(text)\n"
            "text = fixes.uncurl_quotes(text)\n"
            "text = unicodedata.normalize('NFC', text)\n"
            "out = {\n"
            "    'had_bom': had_bom,\n"
            "    'invalid_utf8_replaced': invalid_utf8,\n"
            "    'crlf_normalized': crlf_count,\n"
            "    'repaired_text': text,\n"
            "    'line_count': len(text.splitlines()),\n"
            "}\n"
            "print(json.dumps(out, sort_keys=True, ensure_ascii=False))\n"
        )
        neg_py = "import json, sys\njson.loads(sys.stdin.read())\nprint(json.dumps({'had_bom': False, 'invalid_utf8_replaced': False, 'crlf_normalized': 0, 'repaired_text': '', 'line_count': 0}))\n"
        # Pure-stdlib upstream ftfy subset including ftfy/bad_codecs/* (registers sloppy-* codecs!)
        starter_ftfy = {
            "ftfy/__init__.py": "from ftfy import bad_codecs  # noqa: F401\n",
            "ftfy/fixes.py": ftfy_files["ftfy/fixes.py"],
            "ftfy/chardata.py": ftfy_files["ftfy/chardata.py"],
            "ftfy/badness.py": ftfy_files["ftfy/badness.py"],
            **{k: v for k, v in ftfy_files.items() if k.startswith("ftfy/bad_codecs/")},
        }
        tc = {
            "language": "python",
            "entry": "main.py",
            "build_cmd": [],
            "run_interface": {"kind": "cli", "exports": ["program"]},
        }
        cases_in = [
            {"stdin": json.dumps({"file": "in.bin"}).encode(), "files": {"in.bin": b"\xef\xbb\xbfHello &amp; \xe2\x80\x9cworld\xe2\x80\x9d\r\nLine 2\rLine 3\n"}},
            {"stdin": json.dumps({"file": "in.bin"}).encode(), "files": {"in.bin": b"bad bytes: \xff\xfe ok\r\n&lt;tag&gt;\x0bclean\r\n"}},
            {"stdin": json.dumps({"file": "in.bin"}).encode(), "files": {"in.bin": b"cafe\xcc\x81 \xe2\x80\x98quoted\xe2\x80\x99 &quot;x&quot;\r\n\r\nend"}},
            {"stdin": json.dumps({"file": "in.bin"}).encode(), "files": {"in.bin": b"\xef\xbb\xbf\x80\x81invalid\x00nul\r\nsecond\n"}},
            {"stdin": json.dumps({"file": "in.bin"}).encode(), "files": {"in.bin": b"plain unix\nno issues &mdash; ok\n"}},
        ]
        t = _make_transform_task(
            task_id="fr1-t2c-ftfy-messy-utf8-crlf",
            split="train",
            subtrack="adversarial_os_network",
            operator="adversarial_text_repair_cli",
            slug="rspeer/python-ftfy",
            language="python",
            source_language="python",
            ws_files=starter_ftfy,
            target_contract=tc,
            prompt=(
                "Implement a messy-text & encoding repair CLI in `dst://main.py` using the real-OSS `rspeer/python-ftfy` "
                "`ftfy.fixes` module (pre-staged under `dst://ftfy/`). Read JSON `{file}` from stdin, open `file` as raw bytes, "
                "strip any UTF-8 BOM (recording `had_bom`), decode UTF-8 with replacement on invalid byte sequences (recording "
                "`invalid_utf8_replaced`), count `\\r\\n` occurrences (`crlf_normalized`), apply `fixes.fix_line_breaks`, "
                "`fixes.remove_control_chars`, `fixes.unescape_html`, `fixes.uncurl_quotes`, and NFC normalization, and emit JSON "
                "`{had_bom, invalid_utf8_replaced, crlf_normalized, repaired_text, line_count}`."
            ),
            gold_files={"main.py": gold_py},
            neg_files={"main.py": neg_py},
            starter_files=starter_ftfy,
            cases_inputs=cases_in,
            out_dir=out_dir,
            read_paths=["ftfy/fixes.py", "ftfy/chardata.py"],
        )
        train.append(t)
    except Exception as exc:
        print(f"[Track 2C WARN] rspeer/python-ftfy: {exc}", flush=True)

    # 2C-4 (Dev — strictly held-out repo!): jd/tenacity (Apache-2.0, Python) — real retry policy on HTTP 429/503 + EAGAIN partial writes!
    try:
        d, _ = ensure_oss_repo("jd/tenacity", depth=1)
        ten_files = {
            p.relative_to(d).as_posix(): p.read_text(encoding="utf-8", errors="replace")
            for p in sorted((d / "tenacity").rglob("*.py"))
            if p.is_file() and "tornadoweb" not in p.name
        }
        gold_ten = (
            "import errno, json, sys\n"
            "import tenacity\n\n"
            "class TransientHTTP(Exception):\n"
            "    def __init__(self, status, retry_after=0):\n"
            "        super().__init__(f'http {status}')\n"
            "        self.status = status\n"
            "        self.retry_after = retry_after\n\n"
            "class PermanentHTTP(Exception):\n"
            "    def __init__(self, status):\n"
            "        super().__init__(f'http {status}')\n"
            "        self.status = status\n\n"
            "req = json.loads(sys.stdin.read())\n"
            "events = list(req['events'])\n"
            "max_attempts = int(req.get('max_attempts', 5))\n"
            "idx = {'i': 0}\n"
            "slept = []\n"
            "written = bytearray()\n"
            "payload = req.get('payload', '').encode('utf-8')\n"
            "offset = {'pos': 0}\n\n"
            "def fake_sleep(sec):\n"
            "    slept.append(round(float(sec), 3))\n\n"
            "retryer = tenacity.Retrying(\n"
            "    stop=tenacity.stop_after_attempt(max_attempts),\n"
            "    wait=tenacity.wait_exponential(multiplier=0.1, min=0.1, max=1.0),\n"
            "    retry=tenacity.retry_if_exception_type((TransientHTTP, BlockingIOError)),\n"
            "    sleep=fake_sleep,\n"
            "    reraise=True,\n"
            ")\n\n"
            "def attempt_op():\n"
            "    k = idx['i']\n"
            "    idx['i'] += 1\n"
            "    ev = events[k] if k < len(events) else {'kind': 'ok', 'chunk': len(payload)}\n"
            "    kind = ev['kind']\n"
            "    if kind == 'http_503':\n"
            "        raise TransientHTTP(503)\n"
            "    if kind == 'http_429':\n"
            "        raise TransientHTTP(429, ev.get('retry_after', 0))\n"
            "    if kind == 'http_400':\n"
            "        raise PermanentHTTP(400)\n"
            "    if kind == 'partial_eagain':\n"
            "        n = int(ev.get('chunk', 0))\n"
            "        if n > 0 and offset['pos'] < len(payload):\n"
            "            end = min(len(payload), offset['pos'] + n)\n"
            "            written.extend(payload[offset['pos']:end])\n"
            "            offset['pos'] = end\n"
            "        if offset['pos'] < len(payload):\n"
            "            raise BlockingIOError(errno.EAGAIN, 'EAGAIN short write')\n"
            "    elif kind == 'ok':\n"
            "        written.extend(payload[offset['pos']:])\n"
            "        offset['pos'] = len(payload)\n"
            "    return written.decode('utf-8')\n\n"
            "ok = False\n"
            "err_msg = None\n"
            "result = ''\n"
            "try:\n"
            "    result = retryer(attempt_op)\n"
            "    ok = True\n"
            "except Exception as exc:\n"
            "    err_msg = str(exc)\n\n"
            "out = {\n"
            "    'ok': ok,\n"
            "    'attempts': int(retryer.statistics.get('attempt_number', idx['i'])),\n"
            "    'slept_s': slept,\n"
            "    'bytes_written': len(written),\n"
            "    'result': result,\n"
            "    'error': err_msg,\n"
            "}\n"
            "print(json.dumps(out, sort_keys=True))\n"
        )
        neg_ten = "import json, sys\njson.loads(sys.stdin.read())\nprint(json.dumps({'ok': False, 'attempts': 0, 'slept_s': [], 'bytes_written': 0, 'result': '', 'error': 'none'}))\n"
        tc = {
            "language": "python",
            "entry": "main.py",
            "build_cmd": [],
            "run_interface": {"kind": "cli", "exports": ["program"]},
        }
        cases_in = [
            {"stdin": json.dumps({"max_attempts": 5, "payload": "hello_world", "events": [{"kind": "http_503"}, {"kind": "partial_eagain", "chunk": 5}, {"kind": "ok"}]}).encode()},
            {"stdin": json.dumps({"max_attempts": 5, "payload": "abcdef", "events": [{"kind": "http_429"}, {"kind": "http_400"}, {"kind": "ok"}]}).encode()},
            {"stdin": json.dumps({"max_attempts": 4, "payload": "stream_data", "events": [{"kind": "partial_eagain", "chunk": 3}, {"kind": "partial_eagain", "chunk": 4}, {"kind": "partial_eagain", "chunk": 4}]}).encode()},
            {"stdin": json.dumps({"max_attempts": 3, "payload": "fail", "events": [{"kind": "http_503"}, {"kind": "http_429"}, {"kind": "http_503"}]}).encode()},
            {"stdin": json.dumps({"max_attempts": 6, "payload": "resilient_io", "events": [{"kind": "http_429"}, {"kind": "http_503"}, {"kind": "partial_eagain", "chunk": 6}, {"kind": "http_503"}, {"kind": "ok"}]}).encode()},
        ]
        t = _make_transform_task(
            task_id="fr1-t2c-dev-tenacity-http-eagain-retry",
            split="dev",
            subtrack="adversarial_os_network",
            operator="resilient_retry_cli",
            slug="jd/tenacity",
            language="python",
            source_language="python",
            ws_files=ten_files,
            target_contract=tc,
            prompt=(
                "Build a resilient HTTP/partial-write retry CLI in `dst://main.py` using the real-OSS `jd/tenacity` "
                "`Retrying` engine (pre-staged under `dst://tenacity/`). Read JSON `{max_attempts, payload, events}` from stdin. "
                "Use `tenacity.Retrying` with `stop_after_attempt(max_attempts)`, `wait_exponential(multiplier=0.1, min=0.1, max=1.0)`, "
                "a custom `sleep` recorder (no real sleeping), retrying `http_503`, `http_429`, and `partial_eagain` "
                "(accumulating `chunk` bytes on each short write before raising `BlockingIOError(EAGAIN)` until complete), "
                "and aborting immediately on `http_400`. Emit JSON `{ok, attempts, slept_s, bytes_written, result, error}`."
            ),
            gold_files={"main.py": gold_ten},
            neg_files={"main.py": neg_ten},
            starter_files=ten_files,
            cases_inputs=cases_in,
            out_dir=out_dir,
            read_paths=["tenacity/__init__.py", "tenacity/wait.py", "tenacity/stop.py"],
        )
        dev.append(t)
    except Exception as exc:
        print(f"[Track 2C WARN] jd/tenacity: {exc}", flush=True)

    return train, dev


def build_track2_tasks(*, out_dir: Path = OUT_DIR) -> tuple[list[tuple], list[tuple]]:
    t2a_tr, t2a_dv = _build_2a_tasks(out_dir)
    t2b_tr, t2b_dv = _build_2b_tasks(out_dir)
    t2c_tr, t2c_dv = _build_2c_tasks(out_dir)
    return [*t2a_tr, *t2b_tr, *t2c_tr], [*t2a_dv, *t2b_dv, *t2c_dv]
