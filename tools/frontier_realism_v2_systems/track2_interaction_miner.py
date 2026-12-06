"""Track 2: Batch Automated Live Interaction Surface Miner (`interaction_surface_live`).

Target: 38-45 verified tasks (~30-36 train + ~8-9 dev), strictly unique permissive OSS repos,
expanding all three non-static `interaction_surface` buckets:
  - Subtrack 2A (`interactive_streams_pipes`, ~14-16 tasks):
      Stateful line-framed bidirectional NDJSON/REPL pipes with inline error recovery,
      session state, `quit` termination, and per-frame flushing over real OSS Go/Python/JS libraries.
  - Subtrack 2B (`concurrent_reactive_and_races`, ~14-16 tasks):
      (i) Real permissive OSS reactive signal/observable/event-emitter/state-machine repos graded LIVE
          by `training/tinker_js/causal_concurrency_grader.py` (with gold + commuted PASS + neg REJECT).
      (ii) Automated real upstream `go test -race` concurrency/deadlock bug-fix commits verified LIVE
          inside Bubblewrap `LargeRepoExecLoopEnv` (`parent` FAIL -> `child` PASS under `-race`).
  - Subtrack 2C (`adversarial_os_network`, ~12-15 tasks):
      Adversarial/messy OS & HTTP edge cases (HTTP 429/503 Retry-After, EACCES/broken & cyclic symlinks,
      invalid UTF-8/BOM/mixed CRLF/EAGAIN partial writes) exercised LIVE on real OSS Go/Python/JS repos.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import shutil
import subprocess
from typing import Any

from .common import (
    LINEAGE,
    OUT_DIR,
    compute_minimal_replace_ops,
    ensure_oss_repo,
    find_license_text,
    has_bug_comment,
    make_tempdir,
    normalize_repo_url,
    observe_cli_cases,
    pack_directory_to_tar_gz,
    parallel_map_fault_tolerant,
    write_workspace_tar_gz,
)
from .track3_stripped_miner import (
    _GO_FORBIDDEN_IMPORTS,
    _GO_SKIP_SUFFIXES,
    _INT_SAMPLES,
    _PAIR_SAMPLES,
    _STRING_SAMPLES,
    _extract_go_imports,
    _parse_go_pure_funcs,
    _slug_id,
    load_go_package_sources,
)
from .track5_no_crutch_miner import _JS_INTROSPECT_SCRIPT, _PY_INTROSPECT_SCRIPT, parse_introspect_json

TRACK = "interaction_surface_live"


def _make_transform_interaction_task(
    *,
    task_id: str,
    subtrack: str,
    operator: str,
    slug: str,
    prov: dict[str, str],
    lic_text: str,
    language: str,
    ws_files: dict[str, bytes | str],
    starter_files: dict[str, str],
    target_contract: dict[str, Any],
    prompt: str,
    gold_files: dict[str, str],
    neg_files: dict[str, str],
    cases_inputs: list[dict[str, Any]],
    read_paths: list[str],
    out_dir: Path,
    stdout_codec: str | None = None,
) -> tuple[str, dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    full_ws: dict[str, bytes | str] = {"LICENSE": lic_text, **ws_files}
    tar_rel, tar_sha = write_workspace_tar_gz(task_id, full_ws, out_dir=out_dir)

    obs_target: dict[str, str | bytes] = {"LICENSE": lic_text, **starter_files, **gold_files}
    all_cases = observe_cli_cases(obs_target, target_contract, cases_inputs, default_stdout_codec=stdout_codec)
    distinct = {c["expected"]["stdout"] for c in all_cases}
    if len(all_cases) < 5 or len(distinct) < 3:
        raise RuntimeError(f"{task_id}: insufficient distinct interaction outputs ({len(distinct)})")

    pub_cases = all_cases[:2]
    priv_cases = all_cases[2:]
    ws_bytes = sum(len(v if isinstance(v, (bytes, bytearray)) else str(v).encode("utf-8")) for v in full_ws.values())

    row: dict[str, Any] = {
        "id": task_id,
        "split": "train",
        "track": TRACK,
        "subtrack": subtrack,
        "operator": operator,
        "engine_family": f"interaction_{language}",
        "lineage": LINEAGE,
        "env_type": "TransformRepoEnv",
        "language": language,
        "source_language": language,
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

    reqs = [{"path": f"src://{rp}", "start_line": 1, "end_line": 95} for rp in read_paths[:6]]
    gold_plan: list[dict[str, Any]] = [
        {"thinking": f"Inspect `{slug}` under `src://` with `repo.atlas`.", "tool": "repo.atlas", "args": {"tree": "src"}},
        {"thinking": "Parallel-read the core upstream library files to check signatures and edge cases.", "tool": "repo.read", "args": {"requests": reqs}},
        {"thinking": "Write the interactive CLI target under `dst://` using zero-escape `<write_file>`.", "write_files": {f"dst://{k}": v for k, v in gold_files.items()}},
        {"thinking": "Run Bubblewrap public verification via `repo.run_test`.", "tool": "repo.run_test", "args": {}},
        {"thinking": "All live interaction tests passed cleanly. Submit final response.", "submit": f"Implemented `{task_id}` against real-OSS `{slug}` and verified all public cases."},
    ]
    neg_plan: list[dict[str, Any]] = [
        {"thinking": "Negative control: write broken implementation.", "write_files": {f"dst://{k}": v for k, v in neg_files.items()}},
        {"thinking": "Submit negative control.", "submit": "Negative control submission."},
    ]
    return "transform", row, gold_plan, neg_plan


# =====================================================================
# Subtrack 2A: Interactive Bidirectional Streams & Pipes (Go / Python / JS)
# =====================================================================


def _try_mine_2a_go_stream(repo_meta: dict[str, Any], *, out_dir: Path) -> Any:
    slug = repo_meta["slug"]
    repo_dir, prov = ensure_oss_repo(slug, depth=1)
    lic_text = find_license_text(repo_dir)

    loaded = load_go_package_sources(repo_dir, max_files=16, max_bytes=120_000, allow_main=False)
    if loaded is None:
        return None
    pkg_name, go_files = loaded
    funcs = _parse_go_pure_funcs("\n".join(go_files.values()))
    if not funcs:
        return None
    chosen = funcs[:2]
    starter = {
        f"up_{fn}": re.sub(rf"^(\s*)package\s+{re.escape(pkg_name)}\b", r"\1package main", txt, count=1, flags=re.MULTILINE)
        for fn, txt in go_files.items()
    }
    need_hex = any(k in ("s_bytes", "s_bytese", "b_b", "b_be") for _, k in chosen)
    cases_code = []
    for fname, kind in chosen:
        if kind in ("s_s", "s_b", "s_i", "s_i64", "s_u32", "s_u64", "s_f64", "s_ss", "s_any"):
            body = f'val = {fname}(a)'
        elif kind in ("s_se", "s_be", "s_ie", "s_i64e", "s_u64e", "s_f64e", "s_sse", "s_anye"):
            body = f'v, err := {fname}(a)\n\t\t\tif err != nil {{ errMsg = err.Error() }} else {{ val = v }}'
        elif kind == "s_bytes":
            body = f'val = hex.EncodeToString({fname}(a))'
        elif kind == "s_bytese":
            body = f'v, err := {fname}(a)\n\t\t\tif err != nil {{ errMsg = err.Error() }} else {{ val = hex.EncodeToString(v) }}'
        elif kind == "b_b":
            body = f'val = hex.EncodeToString({fname}([]byte(a)))'
        elif kind == "b_be":
            body = f'v, err := {fname}([]byte(a))\n\t\t\tif err != nil {{ errMsg = err.Error() }} else {{ val = hex.EncodeToString(v) }}'
        elif kind in ("b_s", "b_u32", "b_u64", "b_i", "b_bbool", "b_any"):
            body = f'val = {fname}([]byte(a))'
        elif kind in ("b_se", "b_anye"):
            body = f'v, err := {fname}([]byte(a))\n\t\t\tif err != nil {{ errMsg = err.Error() }} else {{ val = v }}'
        elif kind in ("ss_s", "ss_b", "ss_i", "ss_f", "ss_ss"):
            body = f'val = {fname}(a, b)'
        elif kind in ("ss_se", "ss_be", "ss_ie"):
            body = f'v, err := {fname}(a, b)\n\t\t\tif err != nil {{ errMsg = err.Error() }} else {{ val = v }}'
        elif kind in ("i_s", "i_i", "i_b"):
            body = f'val = {fname}(f.N)'
        elif kind == "i64_s":
            body = f'val = {fname}(int64(f.N))'
        elif kind == "u32_s":
            body = f'val = {fname}(uint32(f.N))'
        else:
            body = f'val = {fname}(uint64(f.N))'
        cases_code.append(f'\t\tcase "{fname}":\n\t\t\t{body}')

    hex_imp = '\t"encoding/hex"\n' if need_hex else ""
    gold_go = (
        "package main\n\n"
        "import (\n"
        '\t"bufio"\n'
        f"{hex_imp}"
        '\t"encoding/json"\n'
        '\t"os"\n'
        '\t"strings"\n'
        ")\n\n"
        "type streamFrame struct {\n"
        '\tOp  string `json:"op"`\n'
        '\tKey string `json:"key"`\n'
        '\tA   string `json:"a"`\n'
        '\tB   string `json:"b"`\n'
        '\tN   int    `json:"n"`\n'
        "}\n\n"
        "func main() {\n"
        "\tsc := bufio.NewScanner(os.Stdin)\n"
        "\tw := bufio.NewWriter(os.Stdout)\n"
        "\tstore := map[string]string{}\n"
        "\tseq := 0\n"
        "\tfor sc.Scan() {\n"
        "\t\tline := strings.TrimSpace(sc.Text())\n"
        '\t\tif line == "" || strings.HasPrefix(line, "#") { continue }\n'
        "\t\tvar f streamFrame\n"
        "\t\tif err := json.Unmarshal([]byte(line), &f); err != nil {\n"
        "\t\t\tseq++\n"
        '\t\t\tb, _ := json.Marshal(map[string]any{"seq": seq, "ok": false, "err": "bad_json"})\n'
        "\t\t\t_, _ = w.Write(b); _ = w.WriteByte('\\n'); _ = w.Flush()\n"
        "\t\t\tcontinue\n"
        "\t\t}\n"
        '\t\tif f.Op == "quit" { break }\n'
        "\t\tseq++\n"
        '\t\tif f.Op == "set" {\n'
        "\t\t\tstore[f.Key] = f.A\n"
        '\t\t\tb, _ := json.Marshal(map[string]any{"seq": seq, "ok": true, "op": "set", "key": f.Key, "stored": len(store)})\n'
        "\t\t\t_, _ = w.Write(b); _ = w.WriteByte('\\n'); _ = w.Flush()\n"
        "\t\t\tcontinue\n"
        "\t\t}\n"
        "\t\ta := f.A\n"
        '\t\tif a == "" && f.Key != "" { a = store[f.Key] }\n'
        "\t\tb := f.B\n"
        "\t\t_ = a; _ = b\n"
        "\t\tvar val any\n"
        '\t\terrMsg := ""\n'
        "\t\tswitch f.Op {\n"
        + "\n".join(cases_code)
        + '\n\t\tdefault:\n\t\t\terrMsg = "unknown_op"\n'
        "\t\t}\n"
        '\t\trec := map[string]any{"seq": seq, "op": f.Op, "ok": errMsg == ""}\n'
        '\t\tif errMsg != "" { rec["err"] = errMsg } else { rec["val"] = val }\n'
        "\t\toutB, _ := json.Marshal(rec)\n"
        "\t\t_, _ = w.Write(outB); _ = w.WriteByte('\\n'); _ = w.Flush()\n"
        "\t}\n"
        "}\n"
    )
    neg_go = 'package main\nimport "os"\nfunc main(){ os.Stdout.WriteString(`{"seq":1,"ok":false}`+"\\n") }\n'

    f0, k0 = chosen[0]
    cases_in = _build_stream_cases_generic(f0, k0, chosen[1] if len(chosen) > 1 else None)
    tc = {
        "language": "go",
        "entry": "main.go",
        "build_cmd": ["/tool/go/bin/go", "build", "-o", "/out/program", "."],
        "run_interface": {"kind": "cli", "exports": ["program"]},
    }
    ops_desc = ", ".join(f"`{fn}`" for fn, _ in chosen)
    prompt = (
        f"Build a stateful line-framed NDJSON interactive stream pipe in `dst://main.go` backed by real-OSS "
        f"`{slug}` ({prov['license']}; pre-staged as `dst://up_*.go`). Read frames from stdin (ignoring blank lines "
        "and `#` comments; halting cleanly on `{\"op\":\"quit\"}`; recovering inline with `{\"seq\":N,\"ok\":false,\"err\":\"bad_json\"}` "
        "on malformed JSON). Support session register storage `{\"op\":\"set\",\"key\":K,\"a\":V}`, register lookup via `key` when `a` is empty, "
        f"and operations {ops_desc}, flushing one NDJSON response per frame."
    )
    return _make_transform_interaction_task(
        task_id=f"fr2-t2a-go-stream-{_slug_id(slug)}",
        subtrack="interactive_streams_pipes",
        operator="interactive_stream_cli",
        slug=slug, prov=prov, lic_text=lic_text, language="go",
        ws_files=go_files, starter_files=starter, target_contract=tc,
        prompt=prompt, gold_files={"main.go": gold_go}, neg_files={"main.go": neg_go},
        cases_inputs=cases_in, read_paths=sorted(go_files.keys())[:6], out_dir=out_dir,
        stdout_codec=None,
    )


def _build_stream_cases_generic(
    f0: str,
    k0: str,
    f1_pair: tuple[str, str] | None,
    *,
    samples0: list[Any] | None = None,
) -> list[dict[str, Any]]:
    def _mk(op: str, kind: str, idx: int, use_s0: bool = False) -> dict[str, Any]:
        if use_s0 and samples0:
            s = samples0[idx % len(samples0)]
            if kind in ("ss_s", "ss_b", "ss_i", "ss_f", "str2"):
                return {"op": op, "a": s[0], "b": s[1]}
            if kind in ("i_s", "i_i", "i_b", "i64_s", "u64_s", "u32_s", "int1"):
                return {"op": op, "n": int(s)}
            return {"op": op, "a": str(s)}
        if kind in ("ss_s", "ss_b", "ss_i", "ss_f", "str2"):
            a, b = _PAIR_SAMPLES[idx % len(_PAIR_SAMPLES)]
            return {"op": op, "a": a, "b": b}
        if kind in ("i_s", "i_i", "i_b", "i64_s", "u64_s", "u32_s", "int1"):
            return {"op": op, "n": _INT_SAMPLES[idx % len(_INT_SAMPLES)]}
        return {"op": op, "a": _STRING_SAMPLES[idx % len(_STRING_SAMPLES)]}

    s0_a = (samples0[0] if samples0 and isinstance(samples0[0], str) else _STRING_SAMPLES[0])
    s0_b = (samples0[1] if samples0 and len(samples0) > 1 and isinstance(samples0[1], str) else _STRING_SAMPLES[3])
    s0_c = (samples0[2] if samples0 and len(samples0) > 2 and isinstance(samples0[2], str) else _STRING_SAMPLES[2])
    s1 = "\n".join([
        json.dumps({"op": "set", "key": "buf", "a": s0_a}),
        json.dumps({"op": f0, "key": "buf", "b": "sitting", "n": 42}),
        json.dumps(_mk(f0, k0, 1, use_s0=True)),
    ]) + "\n"
    s2 = "\n".join([
        "# comment line",
        "{malformed_json",
        json.dumps(_mk(f0, k0, 2, use_s0=True)),
        json.dumps({"op": "__bad_op__", "a": "x"}),
        json.dumps({"op": "quit"}),
        json.dumps(_mk(f0, k0, 3, use_s0=True)),
    ]) + "\n"
    s3 = "\n".join([
        json.dumps({"op": "set", "key": "k1", "a": s0_b}),
        json.dumps({"op": "set", "key": "k2", "a": _STRING_SAMPLES[4]}),
        json.dumps({"op": f0, "key": "k1", "b": "alpha", "n": 7}),
        json.dumps(_mk(f1_pair[0], f1_pair[1], 4) if f1_pair else _mk(f0, k0, 4, use_s0=True)),
    ]) + "\n"
    s4 = "\n".join([
        json.dumps(_mk(f0, k0, 3, use_s0=True)),
        "",
        json.dumps(_mk(f0, k0, 0, use_s0=True)),
        "not json at all",
        json.dumps(_mk(f0, k0, 4, use_s0=True)),
    ]) + "\n"
    s5 = "\n".join([
        json.dumps({"op": "set", "key": "r", "a": s0_c}),
        json.dumps({"op": f0, "key": "r", "b": "test", "n": 128}),
        json.dumps(_mk(f1_pair[0], f1_pair[1], 1) if f1_pair else _mk(f0, k0, 2, use_s0=True)),
        json.dumps({"op": "quit"}),
    ]) + "\n"
    return [{"argv": [], "stdin": s.encode("utf-8"), "stdout_codec": None} for s in (s1, s2, s3, s4, s5)]


def _try_mine_2a_py_stream(repo_meta: dict[str, Any], *, out_dir: Path) -> Any:
    slug = repo_meta["slug"]
    repo_dir, prov = ensure_oss_repo(slug, depth=1)
    lic_text = find_license_text(repo_dir)

    proc = subprocess.run(["/usr/bin/python3", "-BS", "-c", _PY_INTROSPECT_SCRIPT, str(repo_dir)], capture_output=True, text=True, timeout=15)
    if proc.returncode != 0 or not proc.stdout.strip():
        return None
    info = parse_introspect_json(proc.stdout)
    if not info:
        return None
    funcs = info.get("funcs") or []
    if not funcs:
        return None
    chosen = funcs[:2]
    search_base = repo_dir / info["search_base"]

    py_ws: dict[str, str] = {}
    for p in sorted(search_base.rglob("*.py")):
        if not p.is_file() or p.is_symlink() or any(x in p.parts for x in (".git", "__pycache__", "tests", "test", "docs", "examples")):
            continue
        if "test" in p.name.lower():
            continue
        txt = p.read_text(encoding="utf-8", errors="replace")
        if has_bug_comment(txt):
            return None
        py_ws[p.relative_to(search_base).as_posix()] = txt
        if len(py_ws) >= 40:
            break
    if not py_ws or sum(len(v) for v in py_ws.values()) > 500_000:
        return None

    imp_lines = "\n".join(f"import {m}" for m in sorted({f['module'] for f in chosen}))
    branches = []
    for idx, f in enumerate(chosen):
        call = f"{f['module']}.{f['func']}"
        expr = f"{call}(a)" if f["mode"] == "str1" else (f"{call}(int(frame.get('n', 0)))" if f["mode"] == "int1" else f"{call}(a, str(frame.get('b', '')))")
        kw = "if" if idx == 0 else "elif"
        branches.append(
            f"        {kw} op == {f['func']!r}:\n"
            f"            try:\n                rec = {{'seq': seq, 'op': op, 'ok': True, 'val': {expr}}}\n"
            f"            except Exception as exc:\n                rec = {{'seq': seq, 'op': op, 'ok': False, 'err': type(exc).__name__}}"
        )

    gold_py = (
        "import json, os, sys\n"
        "sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))\n"
        f"{imp_lines}\n\n"
        "def main():\n"
        "    store = {}\n"
        "    seq = 0\n"
        "    for raw in sys.stdin:\n"
        "        line = raw.strip()\n"
        "        if not line or line.startswith('#'):\n"
        "            continue\n"
        "        try:\n"
        "            frame = json.loads(line)\n"
        "        except Exception:\n"
        "            seq += 1\n"
        "            sys.stdout.write(json.dumps({'seq': seq, 'ok': False, 'err': 'bad_json'}, sort_keys=True) + '\\n')\n"
        "            sys.stdout.flush()\n"
        "            continue\n"
        "        op = str(frame.get('op', ''))\n"
        "        if op == 'quit':\n"
        "            break\n"
        "        seq += 1\n"
        "        if op == 'set':\n"
        "            k = str(frame.get('key', ''))\n"
        "            store[k] = str(frame.get('a', ''))\n"
        "            sys.stdout.write(json.dumps({'seq': seq, 'ok': True, 'op': 'set', 'key': k, 'stored': len(store)}, sort_keys=True) + '\\n')\n"
        "            sys.stdout.flush()\n"
        "            continue\n"
        "        a = str(frame.get('a', ''))\n"
        "        if not a and frame.get('key'):\n"
        "            a = store.get(str(frame['key']), '')\n"
        + "\n".join(branches)
        + "\n        else:\n            rec = {'seq': seq, 'op': op, 'ok': False, 'err': 'unknown_op'}\n"
        "        sys.stdout.write(json.dumps(rec, ensure_ascii=False, sort_keys=True) + '\\n')\n"
        "        sys.stdout.flush()\n\n"
        "if __name__ == '__main__':\n"
        "    main()\n"
    )
    neg_py = "print('{\"seq\":1,\"ok\":false}')\n"
    f0 = chosen[0]
    f1 = (chosen[1]["func"], chosen[1]["mode"]) if len(chosen) > 1 else None
    cases_in = _build_stream_cases_generic(f0["func"], f0["mode"], f1, samples0=f0.get("samples"))
    tc = {"language": "python", "entry": "main.py", "build_cmd": [], "run_interface": {"kind": "cli", "exports": ["program"]}}
    ops_desc = ", ".join(f"`{f['module']}.{f['func']}`" for f in chosen)
    prompt = (
        f"Build a stateful line-framed NDJSON interactive stream pipe in `dst://main.py` backed by real-OSS Python "
        f"library `{slug}` ({prov['license']}; pre-staged in `dst://`). Read NDJSON frames from stdin (skipping blank "
        "lines and `#` comments, halting on `quit`, recovering inline with `bad_json` on parse errors, maintaining a "
        f"`set` session register table), invoke {ops_desc}, and flush one sorted compact JSON line per frame."
    )
    return _make_transform_interaction_task(
        task_id=f"fr2-t2a-py-stream-{_slug_id(slug)}",
        subtrack="interactive_streams_pipes",
        operator="interactive_stream_cli",
        slug=slug, prov=prov, lic_text=lic_text, language="python",
        ws_files=py_ws, starter_files=py_ws, target_contract=tc,
        prompt=prompt, gold_files={"main.py": gold_py}, neg_files={"main.py": neg_py},
        cases_inputs=cases_in, read_paths=sorted(py_ws.keys())[:6], out_dir=out_dir,
        stdout_codec=None,
    )


# =====================================================================
# Subtrack 2B-i: Real-OSS Reactive Signals / Observables Causal DAGs
# =====================================================================


def _build_2b_causal_dag_tasks(
    pools: dict[str, list[dict[str, Any]]],
    used_repo_urls: set[str],
    *,
    target_count: int = 8,
) -> list[tuple]:
    cands = [r for r in pools.get("reactive_signals", []) if normalize_repo_url(r["slug"]) not in used_repo_urls]
    out: list[tuple] = []

    for r in cands:
        if len(out) >= target_count:
            break
        slug = r["slug"]
        nu = normalize_repo_url(slug)
        if nu in used_repo_urls:
            continue
        try:
            repo_dir, prov = ensure_oss_repo(slug, depth=1)
            # Find a real non-test TS/JS source file for authentic grounding
            src_file: Path | None = None
            for p in sorted(repo_dir.rglob("*")):
                if not p.is_file() or p.is_symlink():
                    continue
                if any(x in p.parts for x in (".git", "node_modules", "dist", "build", "test", "tests", "__tests__", "examples")):
                    continue
                if p.suffix.lower() in (".ts", ".js", ".mjs") and 400 <= p.stat().st_size <= 80_000:
                    txt = p.read_text(encoding="utf-8", errors="replace")
                    if not has_bug_comment(txt):
                        src_file = p
                        break
            if src_file is None:
                continue
            rel_src = src_file.relative_to(repo_dir).as_posix()
            excerpt = "\n".join(src_file.read_text(encoding="utf-8", errors="replace").splitlines()[:95])
            lang = "typescript" if src_file.suffix.lower() == ".ts" else "javascript"
            idx = len(out)
            archetype = idx % 4
            tag = _slug_id(slug)
            v1 = 10 + idx * 7
            v2 = 25 + idx * 11
            tot = v1 + v2

            if archetype == 0:
                # Concurrent HTTP pollers + promise awaits -> signal kv.set -> computed fan-in HTTP POST -> audit write
                events = [
                    {"id": "p_a", "operation": "http.request", "actor": "poller_a", "arguments": [{"method": "GET", "url": f"http://feed.local/{tag}/a"}], "promise_id": "pr_a", "result": {"status": 200, "body": json.dumps({"sym": "A", "px": v1})}},
                    {"id": "p_b", "operation": "http.request", "actor": "poller_b", "arguments": [{"method": "GET", "url": f"http://feed.local/{tag}/b"}], "promise_id": "pr_b", "result": {"status": 200, "body": json.dumps({"sym": "B", "px": v2})}},
                    {"id": "s_a", "operation": "kv.set", "actor": "poller_a", "arguments": [f"sig:{tag}:a", v1], "await_of": ["pr_a"], "result": {"ok": True}},
                    {"id": "s_b", "operation": "kv.set", "actor": "poller_b", "arguments": [f"sig:{tag}:b", v2], "await_of": ["pr_b"], "result": {"ok": True}},
                    {"id": "eff", "operation": "http.request", "actor": "computed_effect", "arguments": [{"method": "POST", "url": f"http://sink.local/{tag}/sum", "headers": {"Content-Type": "application/json"}, "body": json.dumps({"sum": tot, "a": v1, "b": v2})}], "result": {"status": 202, "body": '{"accepted":true}'}},
                    {"id": "snap", "operation": "fs.writeText", "actor": "computed_effect", "arguments": [{"path": f"state/{tag}.json", "text": json.dumps({"a": v1, "b": v2, "sum": tot})}], "result": {"ok": True}},
                ]
                hb = [
                    {"from": "p_a", "to": "s_a", "kind": "promise"},
                    {"from": "p_b", "to": "s_b", "kind": "promise"},
                    {"from": "s_a", "to": "eff", "kind": "signal_push"},
                    {"from": "s_b", "to": "eff", "kind": "signal_push"},
                    {"from": "eff", "to": "snap", "kind": "effect_commit"},
                ]
                cs: list[dict[str, Any]] = []
                exp_ws = {"kv": {f"sig:{tag}:a": v1, f"sig:{tag}:b": v2}, "files": {f"state/{tag}.json": json.dumps({"a": v1, "b": v2, "sum": tot})}}
                exp_ret = {"sum": tot, "accepted": True}
                gold_spec = {
                    "turns": [
                        {"thinking": "Fetch both upstream feeds concurrently.", "calls": [events[0], events[1]]},
                        {"thinking": "Commit both reactive signals concurrently.", "calls": [{**events[2], "arguments": [f"sig:{tag}:a", float(v1)]}, events[3]]},
                        {"thinking": "Emit reactive computed POST with semantically equivalent JSON body.", "calls": [{**events[4], "arguments": [{"method": "POST", "url": f"http://sink.local/{tag}/sum", "headers": {"content-type": "application/json"}, "body": json.dumps({"b": v2, "sum": float(tot), "a": v1})}]}]},
                        {"thinking": "Persist reactive state snapshot.", "calls": [events[5]]},
                    ],
                    "commuted_turns": [
                        [[events[1], events[0]], [events[3], events[2]], [events[4]], [events[5]]],
                        [[events[0]], [events[2], events[1]], [events[3]], [events[4]], [events[5]]],
                    ],
                    "actual_world_state": exp_ws,
                    "actual_return": {"sum": float(tot), "accepted": True},
                }
                neg_spec = {
                    "turns": [{"calls": [events[0], events[1]]}, {"calls": [{**events[2], "actor": "wrong_actor"}, events[4]]}, {"calls": [events[3], events[5]]}],
                    "actual_world_state": exp_ws,
                    "actual_return": exp_ret,
                }
                desc = "concurrent HTTP signal pollers with promise awaits, batched reactive fan-in POST, and snapshot persistence"

            elif archetype == 1:
                # Exclusive mutex critical sections across 2 actors + reactive observer flush
                mx = f"mx_{tag}"
                events = [
                    {"id": "w1", "operation": "fs.writeText", "actor": "writer_1", "arguments": [{"path": f"in/{tag}_1.json", "text": json.dumps({"v": v1})}], "result": {"ok": True}},
                    {"id": "w2", "operation": "fs.writeText", "actor": "writer_2", "arguments": [{"path": f"in/{tag}_2.json", "text": json.dumps({"v": v2})}], "result": {"ok": True}},
                    {"id": "a1", "operation": "lock.acquire", "actor": "writer_1", "lock": mx, "arguments": [mx], "result": {"acquired": True}},
                    {"id": "k1", "operation": "kv.set", "actor": "writer_1", "arguments": [f"led:{tag}:1", v1], "result": {"ok": True}},
                    {"id": "r1", "operation": "lock.release", "actor": "writer_1", "lock": mx, "arguments": [mx], "result": {"released": True}},
                    {"id": "a2", "operation": "lock.acquire", "actor": "writer_2", "lock": mx, "arguments": [mx], "result": {"acquired": True}},
                    {"id": "k2", "operation": "kv.set", "actor": "writer_2", "arguments": [f"led:{tag}:2", v2], "result": {"ok": True}},
                    {"id": "r2", "operation": "lock.release", "actor": "writer_2", "lock": mx, "arguments": [mx], "result": {"released": True}},
                    {"id": "obs", "operation": "fs.writeText", "actor": "observer", "arguments": [{"path": f"out/{tag}_tick.json", "text": json.dumps({"total": tot})}], "result": {"ok": True}},
                ]
                hb = [
                    {"from": "w1", "to": "a1", "kind": "program_order"},
                    {"from": "w2", "to": "a2", "kind": "program_order"},
                    {"from": "a1", "to": "k1", "kind": "cs"},
                    {"from": "k1", "to": "r1", "kind": "cs"},
                    {"from": "a2", "to": "k2", "kind": "cs"},
                    {"from": "k2", "to": "r2", "kind": "cs"},
                    {"from": "r1", "to": "obs", "kind": "reactive_tick"},
                    {"from": "r2", "to": "obs", "kind": "reactive_tick"},
                ]
                cs = [
                    {"cs_id": "cs1", "lock": mx, "actor": "writer_1", "acquire_id": "a1", "inner_ids": ["k1"], "release_id": "r1"},
                    {"cs_id": "cs2", "lock": mx, "actor": "writer_2", "acquire_id": "a2", "inner_ids": ["k2"], "release_id": "r2"},
                ]
                exp_ws = {"kv": {f"led:{tag}:1": v1, f"led:{tag}:2": v2}, "files": {f"in/{tag}_1.json": json.dumps({"v": v1}), f"in/{tag}_2.json": json.dumps({"v": v2}), f"out/{tag}_tick.json": json.dumps({"total": tot})}}
                exp_ret = {"total": tot, "flushed": True}
                gold_spec = {
                    "turns": [
                        {"thinking": "Write both disjoint input files concurrently.", "calls": [events[0], events[1]]},
                        {"thinking": "writer_1 acquires exclusive mutex.", "calls": [events[2]]},
                        {"thinking": "writer_1 writes kv entry inside critical section.", "calls": [events[3]]},
                        {"thinking": "writer_1 releases mutex.", "calls": [events[4]]},
                        {"thinking": "writer_2 acquires exclusive mutex.", "calls": [events[5]]},
                        {"thinking": "writer_2 writes kv entry inside critical section.", "calls": [events[6]]},
                        {"thinking": "writer_2 releases mutex.", "calls": [events[7]]},
                        {"thinking": "observer flushes aggregated reactive tick.", "calls": [events[8]]},
                    ],
                    "commuted_turns": [
                        [[events[1], events[0]], [events[5]], [events[6]], [events[7]], [events[2]], [events[3]], [events[4]], [events[8]]],
                        [[events[0]], [events[2], events[1]], [events[3]], [events[4]], [events[5]], [events[6]], [events[7]], [events[8]]],
                    ],
                    "actual_world_state": exp_ws,
                    "actual_return": {"total": float(tot), "flushed": True},
                }
                neg_spec = {
                    "turns": [{"calls": [events[0], events[1]]}, {"calls": [events[2], events[5]]}, {"calls": [events[3], events[6]]}, {"calls": [events[4], events[7]]}, {"calls": [events[8]]}],
                    "actual_world_state": exp_ws,
                    "actual_return": exp_ret,
                }
                desc = "concurrent writers entering exclusive mutex critical sections followed by reactive observer flush"

            elif archetype == 2:
                # FIFO channel send/recv + reactive consumer commit
                ch = f"bus_{tag}"
                events = [
                    {"id": "s1", "operation": "chan.send", "actor": "producer", "channel": ch, "arguments": [ch, {"seq": 1, "v": v1}], "result": {"sent": True}},
                    {"id": "s2", "operation": "chan.send", "actor": "producer", "channel": ch, "arguments": [ch, {"seq": 2, "v": v2}], "result": {"sent": True}},
                    {"id": "r1", "operation": "chan.recv", "actor": "consumer", "channel": ch, "arguments": [ch], "result": {"seq": 1, "v": v1}},
                    {"id": "r2", "operation": "chan.recv", "actor": "consumer", "channel": ch, "arguments": [ch], "result": {"seq": 2, "v": v2}},
                    {"id": "c1", "operation": "kv.set", "actor": "consumer", "arguments": [f"bus:{tag}:sum", tot], "result": {"ok": True}},
                    {"id": "w_out", "operation": "fs.writeText", "actor": "consumer", "arguments": [{"path": f"out/{tag}_bus.json", "text": json.dumps({"sum": tot, "events": 2})}], "result": {"ok": True}},
                ]
                hb = [
                    {"from": "s1", "to": "s2", "kind": "fifo_send"},
                    {"from": "s1", "to": "r1", "kind": "channel"},
                    {"from": "s2", "to": "r2", "kind": "channel"},
                    {"from": "r1", "to": "r2", "kind": "fifo_recv"},
                    {"from": "r2", "to": "c1", "kind": "reduce"},
                    {"from": "c1", "to": "w_out", "kind": "commit"},
                ]
                cs = []
                exp_ws = {"kv": {f"bus:{tag}:sum": tot}, "files": {f"out/{tag}_bus.json": json.dumps({"sum": tot, "events": 2})}}
                exp_ret = {"sum": tot, "events": 2}
                gold_spec = {
                    "turns": [
                        {"thinking": "Producer sends frame 1 into FIFO reactive channel.", "calls": [events[0]]},
                        {"thinking": "Producer sends frame 2 while consumer receives frame 1 concurrently.", "calls": [events[1], events[2]]},
                        {"thinking": "Consumer receives frame 2 in FIFO order.", "calls": [events[3]]},
                        {"thinking": "Consumer updates derived kv sum.", "calls": [events[4]]},
                        {"thinking": "Consumer writes final summary file.", "calls": [events[5]]},
                    ],
                    "commuted_turns": [
                        [[events[0]], [events[1]], [events[2]], [events[3]], [events[4]], [events[5]]],
                        [[events[0]], [events[2]], [events[1]], [events[3]], [events[4]], [events[5]]],
                    ],
                    "actual_world_state": exp_ws,
                    "actual_return": {"sum": float(tot), "events": 2},
                }
                neg_spec = {
                    "turns": [{"calls": [events[2], events[0]]}, {"calls": [events[1], events[3]]}, {"calls": [events[4], events[5]]}],
                    "actual_world_state": exp_ws,
                    "actual_return": exp_ret,
                }
                desc = "FIFO reactive event-bus channel pipelining between producer and consumer with derived state commit"

            else:
                # Parallel workers + barrier synchronization -> downstream reactive broadcast
                bar = f"sync_{tag}"
                events = [
                    {"id": "j1", "operation": "kv.set", "actor": "worker_a", "arguments": [f"part:{tag}:a", v1], "result": {"ok": True}},
                    {"id": "j2", "operation": "kv.set", "actor": "worker_b", "arguments": [f"part:{tag}:b", v2], "result": {"ok": True}},
                    {"id": "b1", "operation": "barrier.wait", "actor": "worker_a", "barrier": bar, "arguments": [bar], "result": {"released": True}},
                    {"id": "b2", "operation": "barrier.wait", "actor": "worker_b", "barrier": bar, "arguments": [bar], "result": {"released": True}},
                    {"id": "bc", "operation": "http.request", "actor": "broadcaster", "arguments": [{"method": "POST", "url": f"http://notify.local/{tag}", "headers": {"Content-Type": "application/json"}, "body": json.dumps({"total": tot, "parts": 2})}], "result": {"status": 200, "body": '{"ok":true}'}},
                    {"id": "log", "operation": "fs.writeText", "actor": "broadcaster", "arguments": [{"path": f"logs/{tag}.json", "text": json.dumps({"total": tot})}], "result": {"ok": True}},
                ]
                hb = [
                    {"from": "j1", "to": "b1", "kind": "program_order"},
                    {"from": "j2", "to": "b2", "kind": "program_order"},
                    {"from": "b1", "to": "bc", "kind": "barrier"},
                    {"from": "b2", "to": "bc", "kind": "barrier"},
                    {"from": "bc", "to": "log", "kind": "commit"},
                ]
                cs = []
                exp_ws = {"kv": {f"part:{tag}:a": v1, f"part:{tag}:b": v2}, "files": {f"logs/{tag}.json": json.dumps({"total": tot})}}
                exp_ret = {"total": tot, "broadcast": True}
                gold_spec = {
                    "turns": [
                        {"thinking": "Both independent workers compute and store partitions concurrently.", "calls": [events[0], events[1]]},
                        {"thinking": "Both workers synchronize at the shared barrier concurrently.", "calls": [events[2], events[3]]},
                        {"thinking": "Broadcaster pushes aggregated payload post-barrier.", "calls": [events[4]]},
                        {"thinking": "Broadcaster records final audit log.", "calls": [events[5]]},
                    ],
                    "commuted_turns": [
                        [[events[1], events[0]], [events[3], events[2]], [events[4]], [events[5]]],
                        [[events[0]], [events[2], events[1]], [events[3]], [events[4]], [events[5]]],
                    ],
                    "actual_world_state": exp_ws,
                    "actual_return": {"total": float(tot), "broadcast": True},
                }
                neg_spec = {
                    "turns": [{"calls": [events[0], events[1]]}, {"calls": [events[2], events[4]]}, {"calls": [events[3], events[5]]}],
                    "actual_world_state": exp_ws,
                    "actual_return": exp_ret,
                }
                desc = "parallel worker partition updates with barrier synchronization and downstream reactive broadcast"

            prompt = (
                f"Execute the concurrent reactive workflow ({desc}) grounded in real-OSS `{slug}` "
                f"({prov['license']}, commit `{prov['revision'][:12]}`).\n"
                f"### Upstream `{slug}/{rel_src}`\n```{lang}\n{excerpt}\n```\n\n"
                "Issue causally independent operations concurrently in the same turn, strictly enforce all happens-before edges, "
                "actor attribution, mutex exclusion / FIFO ordering / barrier guards, then emit final JSON "
                "`{\"return_value\": ..., \"final_world_state\": ...}`."
            )
            row = {
                "id": f"fr2-t2b-causal-{tag}",
                "split": "train",
                "track": TRACK,
                "subtrack": "concurrent_reactive_causal_dag",
                "operator": "causal_concurrent_exec",
                "engine_family": f"causal_dag_{lang}",
                "lineage": LINEAGE,
                "env_type": "CausalConcurrencyDAG",
                "language": lang,
                "source_language": lang,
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
            used_repo_urls.add(nu)
            out.append(("causal_dag", row, gold_spec, neg_spec))
        except Exception:
            continue
    return out


# =====================================================================
# Subtrack 2B-ii: Automated Real Upstream `go test -race` Commit Miner
# =====================================================================


def _git_export_tree(repo_dir: Path, rev: str, dest: Path) -> None:
    p1 = subprocess.Popen(["git", "-C", str(repo_dir), "archive", rev], stdout=subprocess.PIPE)
    p2 = subprocess.Popen(["tar", "-x", "-C", str(dest)], stdin=p1.stdout)
    assert p1.stdout is not None
    p1.stdout.close()
    rc2 = p2.wait(timeout=30)
    rc1 = p1.wait(timeout=30)
    if rc1 != 0 or rc2 != 0:
        raise RuntimeError(f"git archive failed for {rev}")


def _git_show_bytes(repo_dir: Path, rev: str, rel: str) -> bytes:
    return subprocess.check_output(["git", "-C", str(repo_dir), "show", f"{rev}:{rel}"], timeout=20)


def _try_mine_go_race_commit(repo_meta: dict[str, Any], *, out_dir: Path) -> Any:
    slug = repo_meta["slug"]
    repo_dir, prov = ensure_oss_repo(slug, depth=120, timeout_s=90)
    # Only consider pure-stdlib repos (fast, offline `go test -race` in Bubblewrap!)
    gomod = repo_dir / "go.mod"
    if gomod.is_file():
        gm_txt = gomod.read_text(encoding="utf-8", errors="replace")
        # Reject if external non-indirect requires exist
        reqs = [ln.strip() for ln in gm_txt.splitlines() if ln.strip() and not ln.strip().startswith(("module ", "go ", "//", "require (", ")", "toolchain "))]
        if any("." in r.split()[0] for r in reqs if r.split()):
            return None

    log_out = subprocess.check_output(
        ["git", "-C", str(repo_dir), "log", "--no-merges", "--grep=race\\|deadlock\\|mutex\\|atomic\\|concurrent\\|sync", "-i", "--format=%H\t%P\t%s", "-n", "25"],
        text=True,
        timeout=20,
    ).splitlines()
    if not log_out:
        return None

    env = {
        **os.environ,
        "GOPROXY": "off",
        "GOSUMDB": "off",
        "GOTOOLCHAIN": "local",
        "CGO_ENABLED": "1",
    }

    for ln in log_out[:12]:
        parts = ln.split("\t", 2)
        if len(parts) < 3 or not parts[1].strip():
            continue
        child_sha = parts[0].strip()
        parent_sha = parts[1].strip().split()[0]
        subj = parts[2].strip()
        diff_names = subprocess.check_output(
            ["git", "-C", str(repo_dir), "diff", "--name-only", parent_sha, child_sha],
            text=True,
            timeout=15,
        ).splitlines()
        src_go = [f for f in diff_names if f.endswith(".go") and not f.endswith("_test.go") and "/" not in f]
        test_go = [f for f in diff_names if f.endswith("_test.go") and "/" not in f]
        other_non_doc = [f for f in diff_names if not f.endswith((".go", ".md", ".txt"))]
        if not (1 <= len(src_go) <= 3) or other_non_doc:
            continue

        # Verify all touched files exist in both parent and child (clean edits)
        try:
            parent_srcs = {sf: _git_show_bytes(repo_dir, parent_sha, sf).decode("utf-8") for sf in src_go}
            child_srcs = {sf: _git_show_bytes(repo_dir, child_sha, sf).decode("utf-8") for sf in src_go}
            child_tests = {tf: _git_show_bytes(repo_dir, child_sha, tf) for tf in test_go}
        except Exception:
            continue
        if any(has_bug_comment(v) for v in [*parent_srcs.values(), *child_srcs.values()]):
            continue

        # Live test: parent (+ child regression tests) MUST FAIL under `go test -race`, child MUST PASS!
        with make_tempdir("fr2_race_") as td:
            ws = Path(td) / "repo"
            ws.mkdir()
            _git_export_tree(repo_dir, parent_sha, ws)
            for tf, raw in child_tests.items():
                (ws / tf).write_bytes(raw)
            if not (ws / "go.mod").exists():
                (ws / "go.mod").write_text(f"module github.com/{slug}\n\ngo 1.20\n", encoding="utf-8")
            else:
                # Ensure clean module file without external deps
                gm = (ws / "go.mod").read_text(encoding="utf-8", errors="replace")
                if "require" in gm:
                    continue

            p_res = subprocess.run(["go", "test", "-race", "-count=1", "."], cwd=ws, env=env, capture_output=True, text=True, timeout=30)
            if p_res.returncode == 0:
                continue  # parent didn't fail under -race

            # Apply child src files and verify child PASSES under -race!
            for sf, txt in child_srcs.items():
                (ws / sf).write_text(txt, encoding="utf-8")
            c_res = subprocess.run(["go", "test", "-race", "-count=1", "."], cwd=ws, env=env, capture_output=True, text=True, timeout=30)
            if c_res.returncode != 0:
                continue

            # Re-restore parent src files to pack clean workspace archive!
            for sf, txt in parent_srcs.items():
                (ws / sf).write_text(txt, encoding="utf-8")
            task_id = f"fr2-t2b-gorace-{_slug_id(slug)}"
            tar_rel, tar_sha, fcnt, tot_b = pack_directory_to_tar_gz(task_id, ws, out_dir=out_dir)

        test_cmd = "go test -race -count=1 ."
        prov_full = {**prov, "revision": child_sha, "parent_revision": parent_sha, "commit_subject": subj}
        row = {
            "id": task_id,
            "schema": "lm-exe-large-repo/v1",
            "split": "train",
            "track": TRACK,
            "subtrack": "go_race_deadlock_git_fix",
            "operator": "concurrency_race_repair",
            "engine_family": "large_repo_go_race",
            "lineage": LINEAGE,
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
            "provenance": [prov_full],
            "prompt": (
                f"Diagnose and fix a real upstream Go concurrency race/bug in `{slug}` ({prov['license']}).\n"
                f"Upstream issue summary: {subj}\n"
                f"Race-detector verification command: `{test_cmd}`\n"
                "Reproduce the failure with `repo.run_test`, inspect the affected source files, apply the minimal "
                "synchronization fix, confirm `repo.run_test` passes cleanly under `-race`, and submit a concise summary."
            ),
            "verifier": {
                "kind": "large_repo_bugfix",
                "workspace_tar_gz": tar_rel,
                "test_cmd": test_cmd,
                "isolate_test_commands": True,
                "timeout_s": 45.0,
                "forbid_test_edits": True,
                "allowed_edit_paths": list(src_go),
                "forbidden_edit_paths": list(test_go),
            },
        }
        gplan: list[dict[str, Any]] = [
            {"thinking": f"Inspect `{slug}` structure with `repo.atlas` before reproducing the `-race` failure.", "tool": "repo.atlas", "args": {}},
            {"thinking": "Run `go test -race` on the parent checkout to capture the race/failure trace.", "tool": "repo.run_test", "args": {}, "allow_fail": True},
            {"thinking": "Read outlines of the affected concurrency source files.", "tool": "repo.read", "args": {"requests": [{"path": sf, "mode": "outline"} for sf in src_go]}},
        ]
        for sf in src_go:
            ops = compute_minimal_replace_ops(sf, parent_srcs[sf], child_srcs[sf])
            gplan.append({"thinking": f"Apply the concurrency synchronization fix in `{sf}`.", "tool": "repo.edit", "args": {"edits": ops}})
        gplan.extend([
            {"thinking": "Re-run `go test -race` to confirm the race/bug is eliminated.", "tool": "repo.run_test", "args": {}},
            {"thinking": "Race detector passes cleanly. Submit final explanation.", "submit": f"Resolved upstream concurrency issue in `{slug}` ({', '.join(src_go)}): {subj}"},
        ])
        nplan = [{"thinking": "Negative control: unmodified parent commit.", "submit": "Unmodified parent checkout."}]
        return "large_repo", row, gplan, nplan
    return None


# =====================================================================
# Subtrack 2C: Adversarial / Messy OS & HTTP Edge Cases (Go / Python / JS)
# =====================================================================


def _try_mine_2c_adversarial_py(repo_meta: dict[str, Any], *, hazard_kind: str, out_dir: Path) -> Any:
    """Mine real permissive Python OSS repo exercised under adversarial HTTP 429/503, FS EACCES/cyclic symlinks, or messy UTF-8/CRLF/partial-write IO."""
    slug = repo_meta["slug"]
    repo_dir, prov = ensure_oss_repo(slug, depth=1)
    lic_text = find_license_text(repo_dir)

    proc = subprocess.run(["/usr/bin/python3", "-BS", "-c", _PY_INTROSPECT_SCRIPT, str(repo_dir)], capture_output=True, text=True, timeout=15)
    if proc.returncode != 0 or not proc.stdout.strip():
        return None
    info = parse_introspect_json(proc.stdout)
    if not info:
        return None
    funcs = [f for f in (info.get("funcs") or []) if f["mode"] == "str1"]
    if not funcs:
        return None
    f0 = funcs[0]
    search_base = repo_dir / info["search_base"]

    py_ws: dict[str, str] = {}
    for p in sorted(search_base.rglob("*.py")):
        if not p.is_file() or p.is_symlink() or any(x in p.parts for x in (".git", "__pycache__", "tests", "test", "docs", "examples")):
            continue
        if "test" in p.name.lower():
            continue
        txt = p.read_text(encoding="utf-8", errors="replace")
        if has_bug_comment(txt):
            return None
        py_ws[p.relative_to(search_base).as_posix()] = txt
        if len(py_ws) >= 40:
            break
    if not py_ws or sum(len(v) for v in py_ws.values()) > 500_000:
        return None

    mod_name, fn_name = f0["module"], f0["func"]
    tag = _slug_id(slug)
    good_s = [str(x) for x in (f0.get("samples") or _STRING_SAMPLES[:5]) if isinstance(x, str) and x.strip()]
    if len(good_s) < 3:
        good_s = ["Hello, World!", "HTTPServerURL2026", "alpha-beta_gamma", "frontier_realism_v2"]

    if hazard_kind == "http_retry":
        gold_py = (
            "import json, os, sys\n"
            "sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))\n"
            f"import {mod_name}\n\n"
            "def main():\n"
            "    spec = json.loads(sys.stdin.read())\n"
            "    init_ms = int(spec['initial_ms']); max_ms = int(spec['max_ms'])\n"
            "    mult = float(spec['multiplier']); max_tries = int(spec['max_tries'])\n"
            "    resps = spec['responses']\n"
            "    waits, statuses = [], []\n"
            "    cur_ms = float(init_ms)\n"
            "    permanent = False; final_status = 0; final_val = None; attempts = 0\n"
            "    for i in range(min(max_tries, len(resps))):\n"
            "        attempts += 1\n"
            "        r = resps[i]\n"
            "        st = int(r['status']); statuses.append(st); final_status = st\n"
            "        if 200 <= st < 300:\n"
            "            try:\n"
            f"                final_val = {mod_name}.{fn_name}(str(r.get('body', '')))\n"
            "            except Exception as exc:\n"
            "                final_val = {'err': type(exc).__name__}\n"
            "            break\n"
            "        if st in (400, 401, 403, 404):\n"
            "            permanent = True\n"
            "            break\n"
            "        if i + 1 >= max_tries or i + 1 >= len(resps):\n"
            "            break\n"
            "        w = min(int(cur_ms), max_ms)\n"
            "        if st == 429 and int(r.get('retry_after_ms', 0)) > w:\n"
            "            w = int(r['retry_after_ms'])\n"
            "        waits.append(w)\n"
            "        cur_ms = min(cur_ms * mult, float(max_ms))\n"
            "    out = {'ok': 200 <= final_status < 300, 'attempts': attempts, 'final_status': final_status,\n"
            "           'permanent_error': permanent, 'statuses': statuses, 'waits_ms': waits, 'val': final_val}\n"
            "    print(json.dumps(out, ensure_ascii=False, sort_keys=True))\n\n"
            "if __name__ == '__main__':\n"
            "    main()\n"
        )
        cases_in = [
            {"stdin": json.dumps({"initial_ms": 100, "max_ms": 500, "multiplier": 2.0, "max_tries": 5, "responses": [{"status": 503, "body": ""}, {"status": 429, "retry_after_ms": 350, "body": ""}, {"status": 200, "body": good_s[0]}]}).encode()},
            {"stdin": json.dumps({"initial_ms": 50, "max_ms": 400, "multiplier": 2.0, "max_tries": 4, "responses": [{"status": 503, "body": ""}, {"status": 403, "body": "denied"}, {"status": 200, "body": good_s[1]}]}).encode()},
            {"stdin": json.dumps({"initial_ms": 100, "max_ms": 250, "multiplier": 2.0, "max_tries": 4, "responses": [{"status": 503, "body": ""}, {"status": 503, "body": ""}, {"status": 503, "body": ""}, {"status": 200, "body": good_s[1]}]}).encode()},
            {"stdin": json.dumps({"initial_ms": 100, "max_ms": 900, "multiplier": 2.0, "max_tries": 3, "responses": [{"status": 429, "retry_after_ms": 50, "body": ""}, {"status": 429, "retry_after_ms": 750, "body": ""}, {"status": 503, "body": "down"}]}).encode()},
            {"stdin": json.dumps({"initial_ms": 150, "max_ms": 600, "multiplier": 1.5, "max_tries": 4, "responses": [{"status": 429, "retry_after_ms": 400, "body": ""}, {"status": 200, "body": good_s[2]}]}).encode()},
        ]
        prompt = (
            f"Build an HTTP 429/503 retry & response-processing CLI in `dst://main.py` using real-OSS `{slug}` "
            f"(`{mod_name}.{fn_name}`, pre-staged in `dst://`). Read JSON `{{initial_ms, max_ms, multiplier, max_tries, responses}}` "
            "from stdin; retry `503` and `429` (honoring `max(backoff_ms, retry_after_ms)` for 429, capped at `max_ms`), "
            "fail fast with `permanent_error=true` on `400/401/403/404`, and transform 2xx bodies with "
            f"`{mod_name}.{fn_name}`."
        )
        tid = f"fr2-t2c-http429-py-{tag}"
        op = "adversarial_http_retry_cli"

    elif hazard_kind == "fs_symlinks":
        gold_py = (
            "import errno, json, os, pathlib, sys, tempfile\n"
            "sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))\n"
            f"import {mod_name}\n\n"
            "def main():\n"
            "    spec = json.loads(sys.stdin.read())\n"
            "    with tempfile.TemporaryDirectory() as td:\n"
            "        root = pathlib.Path(td)\n"
            "        locked = []\n"
            "        for rel, content in spec.get('files', {}).items():\n"
            "            p = root / rel; p.parent.mkdir(parents=True, exist_ok=True); p.write_text(content, encoding='utf-8')\n"
            "        for rel, target in spec.get('symlinks', {}).items():\n"
            "            p = root / rel; p.parent.mkdir(parents=True, exist_ok=True); os.symlink(target, p)\n"
            "        for rel in spec.get('chmod000', []):\n"
            "            p = root / rel; os.chmod(p, 0o000); locked.append(p)\n"
            "        results = []\n"
            "        try:\n"
            "            for rel in spec.get('targets', []):\n"
            "                p = root / rel\n"
            "                try:\n"
            "                    txt = p.read_text(encoding='utf-8')\n"
            "                    try:\n"
            f"                        v = {mod_name}.{fn_name}(txt)\n"
            "                        results.append({'path': rel, 'ok': True, 'val': v})\n"
            "                    except Exception as exc:\n"
            "                        results.append({'path': rel, 'ok': False, 'err': type(exc).__name__})\n"
            "                except OSError as e:\n"
            "                    code = errno.errorcode.get(e.errno, 'OSERROR')\n"
            "                    results.append({'path': rel, 'ok': False, 'err': code})\n"
            "        finally:\n"
            "            for p in locked:\n"
            "                try: os.chmod(p, 0o600)\n"
            "                except OSError: pass\n"
            "    print(json.dumps({'count': len(results), 'results': results}, ensure_ascii=False, sort_keys=True))\n\n"
            "if __name__ == '__main__':\n"
            "    main()\n"
        )
        cases_in = [
            {"stdin": json.dumps({"files": {"ok.txt": good_s[0], "secret.txt": "hidden"}, "symlinks": {"broken.lnk": "missing.txt", "loop_a": "loop_b", "loop_b": "loop_a"}, "chmod000": ["secret.txt"], "targets": ["ok.txt", "broken.lnk", "loop_a", "secret.txt"]}).encode()},
            {"stdin": json.dumps({"files": {"a/b.txt": good_s[1]}, "symlinks": {"good.lnk": "a/b.txt", "dead.lnk": "nope"}, "chmod000": [], "targets": ["good.lnk", "dead.lnk"]}).encode()},
            {"stdin": json.dumps({"files": {"v1.txt": good_s[2], "no_perm.txt": "nope"}, "symlinks": {"cyc1": "cyc2", "cyc2": "cyc1"}, "chmod000": ["no_perm.txt"], "targets": ["v1.txt", "cyc1", "no_perm.txt"]}).encode()},
            {"stdin": json.dumps({"files": {".dotfile": good_s[0]}, "symlinks": {"d_lnk": ".dotfile"}, "chmod000": [], "targets": [".dotfile", "d_lnk", "missing_file"]}).encode()},
            {"stdin": json.dumps({"files": {"p.txt": good_s[1], "q.txt": good_s[2]}, "symlinks": {"b1": "does_not_exist"}, "chmod000": ["p.txt"], "targets": ["p.txt", "q.txt", "b1"]}).encode()},
        ]
        prompt = (
            f"Build an adversarial filesystem-hazard processor in `dst://main.py` using real-OSS `{slug}` "
            f"(`{mod_name}.{fn_name}`, pre-staged in `dst://`). Construct the sandboxed temp tree specified in stdin JSON "
            "`{files, symlinks, chmod000, targets}` (including broken symlinks `ENOENT`, cyclic symlinks `ELOOP`, and "
            "`chmod 0o000` unreadable `EACCES` files), transform readable targets via "
            f"`{mod_name}.{fn_name}`, record POSIX `errno.errorcode` names for unreadable/broken/cyclic targets, "
            "restore permissions on cleanup, and print sorted compact JSON."
        )
        tid = f"fr2-t2c-fs-eacces-py-{tag}"
        op = "adversarial_fs_hazards_cli"

    else:
        gold_py = (
            "import base64, json, os, sys\n"
            "sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))\n"
            f"import {mod_name}\n\n"
            "def safe_eval(ln):\n"
            "    try:\n"
            f"        return {{'ok': True, 'val': {mod_name}.{fn_name}(ln)}}\n"
            "    except Exception as exc:\n"
            "        return {'ok': False, 'err': type(exc).__name__}\n\n"
            "def main():\n"
            "    spec = json.loads(sys.stdin.read())\n"
            "    raw = b''.join(base64.b64decode(c) for c in spec['chunks_b64'])\n"
            "    had_bom = raw.startswith(b'\\xef\\xbb\\xbf')\n"
            "    if had_bom:\n"
            "        raw = raw[3:]\n"
            "    had_nul = b'\\x00' in raw\n"
            "    raw = raw.replace(b'\\x00', b'')\n"
            "    had_invalid_utf8 = False\n"
            "    try:\n"
            "        text = raw.decode('utf-8')\n"
            "    except UnicodeDecodeError:\n"
            "        had_invalid_utf8 = True\n"
            "        text = raw.decode('utf-8', errors='replace')\n"
            "    crlf = text.count('\\r\\n')\n"
            "    text = text.replace('\\r\\n', '\\n').replace('\\r', '\\n')\n"
            "    lines = [ln for ln in text.split('\\n') if ln]\n"
            "    vals = [safe_eval(ln) for ln in lines]\n"
            "    out = {'had_bom': had_bom, 'had_nul': had_nul, 'had_invalid_utf8': had_invalid_utf8,\n"
            "           'crlf_count': crlf, 'chunk_count': len(spec['chunks_b64']), 'line_count': len(lines), 'vals': vals}\n"
            "    print(json.dumps(out, ensure_ascii=False, sort_keys=True))\n\n"
            "if __name__ == '__main__':\n"
            "    main()\n"
        )
        import base64 as _b64
        def _c(chunks: list[bytes]) -> dict[str, Any]:
            return {"stdin": json.dumps({"chunks_b64": [_b64.b64encode(c).decode() for c in chunks]}).encode()}

        b0 = good_s[0].encode("utf-8")
        b1 = good_s[1].encode("utf-8")
        b2 = good_s[2].encode("utf-8")
        cases_in = [
            _c([b"\xef\xbb\xbf" + b0[:3], b0[3:] + b"\r\n" + b1 + b"\r\n"]),
            _c([b"alpha\xff\xfe-beta\r", b2 + b"\x00\n"]),
            _c([b1[:2], b1[2:] + b"\r\n", b0 + b"\n"]),
            _c([b"\xef\xbb\xbf\xc3", b"\xa9clair\r\n" + b2 + b"\r"]),
            _c([b"bad\x80\x81bytes\x00\n", b0 + b"\r\n"]),
        ]
        prompt = (
            f"Build an adversarial byte-stream sanitizer & processor in `dst://main.py` using real-OSS `{slug}` "
            f"(`{mod_name}.{fn_name}`, pre-staged in `dst://`). Reassemble partial base64 chunks from stdin JSON "
            "`{chunks_b64}`, detect & strip UTF-8 BOM and NUL bytes, recover invalid UTF-8 with `errors='replace'`, "
            f"normalize mixed CRLF/CR/LF endings while counting CRLFs, apply `{mod_name}.{fn_name}` to each non-empty line, "
            "and emit sorted compact JSON telemetry + results."
        )
        tid = f"fr2-t2c-utf8-crlf-py-{tag}"
        op = "adversarial_io_stream_cli"

    neg_py = "print('{\"ok\":false,\"count\":0}')\n"
    tc = {"language": "python", "entry": "main.py", "build_cmd": [], "run_interface": {"kind": "cli", "exports": ["program"]}}
    return _make_transform_interaction_task(
        task_id=tid, subtrack="adversarial_os_network", operator=op,
        slug=slug, prov=prov, lic_text=lic_text, language="python",
        ws_files=py_ws, starter_files=py_ws, target_contract=tc,
        prompt=prompt, gold_files={"main.py": gold_py}, neg_files={"main.py": neg_py},
        cases_inputs=cases_in, read_paths=sorted(py_ws.keys())[:6], out_dir=out_dir,
        stdout_codec="json",
    )


def _try_mine_2a_js_stream(repo_meta: dict[str, Any], *, out_dir: Path) -> Any:
    slug = repo_meta["slug"]
    repo_dir, prov = ensure_oss_repo(slug, depth=1)
    lic_text = find_license_text(repo_dir)

    proc = subprocess.run(["node", "-e", _JS_INTROSPECT_SCRIPT, str(repo_dir)], capture_output=True, text=True, timeout=15)
    if proc.returncode != 0 or not proc.stdout.strip():
        return None
    info = parse_introspect_json(proc.stdout)
    if not info:
        return None
    funcs = info.get("funcs") or []
    if not funcs:
        return None
    chosen = funcs[:2]
    entry_rel = info["entry_rel"]
    is_esm = bool(info["is_esm"])
    main_name = "stream_main.mjs" if is_esm else "stream_main.cjs"

    js_ws: dict[str, str] = {}
    for p in sorted(repo_dir.rglob("*")):
        if not p.is_file() or p.is_symlink() or any(x in p.parts for x in (".git", "node_modules", "test", "tests", "__tests__", "docs", "examples", "bench")):
            continue
        if p.suffix.lower() not in (".js", ".cjs", ".mjs", ".json") or p.name == "package-lock.json" or p.stat().st_size > 200_000:
            continue
        txt = p.read_text(encoding="utf-8", errors="replace")
        if has_bug_comment(txt):
            return None
        js_ws[p.relative_to(repo_dir).as_posix()] = txt
        if len(js_ws) >= 40:
            break
    if entry_rel not in js_ws:
        return None

    header = (
        f"import fs from 'node:fs';\nimport * as libNs from './{entry_rel}';\n"
        "const lib = libNs.default !== undefined ? libNs.default : libNs;\n"
        if is_esm
        else f"const fs = require('node:fs');\nconst lib = require('./{entry_rel}');\n"
    )
    branches = []
    for idx, f in enumerate(chosen):
        en = f["export_name"]
        op = "default" if en == "__default__" else en
        fn_e = "lib" if en == "__default__" else (f"(lib[{en!r}] || libNs[{en!r}])" if is_esm else f"lib[{en!r}]")
        call = f"{fn_e}(a)" if f["mode"] == "str1" else (f"{fn_e}(Number(frame.n ?? 0))" if f["mode"] == "int1" else f"{fn_e}(a, String(frame.b ?? ''))")
        kw = "if" if idx == 0 else "else if"
        branches.append(
            f"    {kw} (op === {op!r}) {{\n"
            f"      try {{ rec = {{ seq, op, ok: true, val: {call} }}; }}\n"
            f"      catch (e) {{ rec = {{ seq, op, ok: false, err: String(e.name || 'Error') }}; }}\n"
            "    }"
        )
    gold_js = (
        header
        + "const lines = fs.readFileSync(0, 'utf8').split(/\\r?\\n/);\n"
        + "const store = Object.create(null);\n"
        + "let seq = 0;\n"
        + "for (const raw of lines) {\n"
        + "  const line = raw.trim();\n"
        + "  if (!line || line.startsWith('#')) continue;\n"
        + "  let frame;\n"
        + "  try { frame = JSON.parse(line); }\n"
        + "  catch { seq++; process.stdout.write(JSON.stringify({ seq, ok: false, err: 'bad_json' }) + '\\n'); continue; }\n"
        + "  const op = String(frame.op ?? '');\n"
        + "  if (op === 'quit') break;\n"
        + "  seq++;\n"
        + "  if (op === 'set') {\n"
        + "    const k = String(frame.key ?? '');\n"
        + "    store[k] = String(frame.a ?? '');\n"
        + "    process.stdout.write(JSON.stringify({ seq, ok: true, op: 'set', key: k, stored: Object.keys(store).length }) + '\\n');\n"
        + "    continue;\n"
        + "  }\n"
        + "  const a = frame.a ? String(frame.a) : (frame.key ? String(store[frame.key] ?? '') : '');\n"
        + "  let rec;\n"
        + "\n".join(branches)
        + "\n    else { rec = { seq, op, ok: false, err: 'unknown_op' }; }\n"
        + "  process.stdout.write(JSON.stringify(rec) + '\\n');\n"
        + "}\n"
    )
    neg_js = "process.stdout.write('{\"seq\":1,\"ok\":false}\\n');\n"
    f0 = chosen[0]
    op0 = "default" if f0["export_name"] == "__default__" else f0["export_name"]
    f1 = (("default" if chosen[1]["export_name"] == "__default__" else chosen[1]["export_name"]), chosen[1]["mode"]) if len(chosen) > 1 else None
    cases_in = _build_stream_cases_generic(op0, f0["mode"], f1, samples0=f0.get("samples"))
    tc = {"language": "javascript", "entry": main_name, "build_cmd": [], "run_interface": {"kind": "cli", "exports": ["program"]}}
    ops_desc = ", ".join(f"`{'default' if f['export_name']=='__default__' else f['export_name']}`" for f in chosen)
    prompt = (
        f"Build a stateful line-framed NDJSON interactive stream pipe in `dst://{main_name}` backed by real-OSS Node.js "
        f"library `{slug}` (`{entry_rel}`, {prov['license']}; pre-staged in `dst://`). Read NDJSON frames from stdin "
        "(ignoring blank lines and `#` comments, halting on `quit`, recovering inline with `bad_json`, supporting `set` "
        f"session registers), dispatch {ops_desc}, and flush one JSON line per frame."
    )
    return _make_transform_interaction_task(
        task_id=f"fr2-t2a-js-stream-{_slug_id(slug)}",
        subtrack="interactive_streams_pipes",
        operator="interactive_stream_cli",
        slug=slug, prov=prov, lic_text=lic_text, language="javascript",
        ws_files=js_ws, starter_files=js_ws, target_contract=tc,
        prompt=prompt, gold_files={main_name: gold_js}, neg_files={main_name: neg_js},
        cases_inputs=cases_in, read_paths=[entry_rel, *[k for k in sorted(js_ws.keys()) if k != entry_rel][:5]],
        out_dir=out_dir, stdout_codec=None,
    )


def _try_mine_2c_adversarial_js(repo_meta: dict[str, Any], *, hazard_kind: str, out_dir: Path) -> Any:
    slug = repo_meta["slug"]
    repo_dir, prov = ensure_oss_repo(slug, depth=1)
    lic_text = find_license_text(repo_dir)

    proc = subprocess.run(["node", "-e", _JS_INTROSPECT_SCRIPT, str(repo_dir)], capture_output=True, text=True, timeout=15)
    if proc.returncode != 0 or not proc.stdout.strip():
        return None
    info = parse_introspect_json(proc.stdout)
    if not info:
        return None
    funcs = [f for f in (info.get("funcs") or []) if f["mode"] == "str1"]
    if not funcs:
        return None
    f0 = funcs[0]
    entry_rel = info["entry_rel"]
    is_esm = bool(info["is_esm"])
    main_name = "adv_main.mjs" if is_esm else "adv_main.cjs"

    js_ws: dict[str, str] = {}
    for p in sorted(repo_dir.rglob("*")):
        if not p.is_file() or p.is_symlink() or any(x in p.parts for x in (".git", "node_modules", "test", "tests", "__tests__", "docs", "examples", "bench")):
            continue
        if p.suffix.lower() not in (".js", ".cjs", ".mjs", ".json") or p.name == "package-lock.json" or p.stat().st_size > 200_000:
            continue
        txt = p.read_text(encoding="utf-8", errors="replace")
        if has_bug_comment(txt):
            return None
        js_ws[p.relative_to(repo_dir).as_posix()] = txt
        if len(js_ws) >= 40:
            break
    if entry_rel not in js_ws:
        return None

    en = f0["export_name"]
    fn_e = "lib" if en == "__default__" else (f"(lib[{en!r}] || libNs[{en!r}])" if is_esm else f"lib[{en!r}]")
    header = (
        f"import fs from 'node:fs';\nimport os from 'node:os';\nimport path from 'node:path';\nimport * as libNs from './{entry_rel}';\n"
        "const lib = libNs.default !== undefined ? libNs.default : libNs;\n"
        if is_esm
        else f"const fs = require('node:fs');\nconst os = require('node:os');\nconst path = require('node:path');\nconst lib = require('./{entry_rel}');\n"
    )
    tag = _slug_id(slug)
    good_s = [str(x) for x in (f0.get("samples") or _STRING_SAMPLES[:5]) if isinstance(x, str) and x.strip()]
    if len(good_s) < 3:
        good_s = ["Hello, World!", "HTTPServerURL2026", "alpha-beta_gamma", "frontier_realism_v2"]

    if hazard_kind == "http_retry":
        gold_js = (
            header
            + "const spec = JSON.parse(fs.readFileSync(0, 'utf8'));\n"
            + "const maxMs = Number(spec.max_ms), mult = Number(spec.multiplier), maxTries = Number(spec.max_tries);\n"
            + "let curMs = Number(spec.initial_ms), permanent = false, finalStatus = 0, finalVal = null, attempts = 0;\n"
            + "const waits = [], statuses = [];\n"
            + "const resps = spec.responses || [];\n"
            + "for (let i = 0; i < Math.min(maxTries, resps.length); i++) {\n"
            + "  attempts++;\n"
            + "  const r = resps[i]; const st = Number(r.status);\n"
            + "  statuses.push(st); finalStatus = st;\n"
            + f"  if (st >= 200 && st < 300) {{ try {{ finalVal = {fn_e}(String(r.body ?? '')); }} catch (e) {{ finalVal = {{ err: String(e.name || 'Error') }}; }} break; }}\n"
            + "  if (st === 400 || st === 401 || st === 403 || st === 404) { permanent = true; break; }\n"
            + "  if (i + 1 >= maxTries || i + 1 >= resps.length) break;\n"
            + "  let w = Math.min(Math.trunc(curMs), maxMs);\n"
            + "  if (st === 429 && Number(r.retry_after_ms || 0) > w) w = Number(r.retry_after_ms);\n"
            + "  waits.push(w); curMs = Math.min(curMs * mult, maxMs);\n"
            + "}\n"
            + "process.stdout.write(JSON.stringify({ ok: finalStatus >= 200 && finalStatus < 300, attempts, final_status: finalStatus, permanent_error: permanent, statuses, waits_ms: waits, val: finalVal }) + '\\n');\n"
        )
        cases_in = [
            {"stdin": json.dumps({"initial_ms": 100, "max_ms": 500, "multiplier": 2.0, "max_tries": 5, "responses": [{"status": 503, "body": ""}, {"status": 429, "retry_after_ms": 350, "body": ""}, {"status": 200, "body": good_s[0]}]}).encode()},
            {"stdin": json.dumps({"initial_ms": 50, "max_ms": 400, "multiplier": 2.0, "max_tries": 4, "responses": [{"status": 503, "body": ""}, {"status": 403, "body": "denied"}, {"status": 200, "body": good_s[1]}]}).encode()},
            {"stdin": json.dumps({"initial_ms": 100, "max_ms": 250, "multiplier": 2.0, "max_tries": 4, "responses": [{"status": 503, "body": ""}, {"status": 503, "body": ""}, {"status": 503, "body": ""}, {"status": 200, "body": good_s[1]}]}).encode()},
            {"stdin": json.dumps({"initial_ms": 100, "max_ms": 900, "multiplier": 2.0, "max_tries": 3, "responses": [{"status": 429, "retry_after_ms": 50, "body": ""}, {"status": 429, "retry_after_ms": 750, "body": ""}, {"status": 503, "body": "down"}]}).encode()},
            {"stdin": json.dumps({"initial_ms": 150, "max_ms": 600, "multiplier": 1.5, "max_tries": 4, "responses": [{"status": 429, "retry_after_ms": 400, "body": ""}, {"status": 200, "body": good_s[2]}]}).encode()},
        ]
        prompt = (
            f"Build an HTTP 429/503 retry & response-processing CLI in `dst://{main_name}` using real-OSS Node.js "
            f"`{slug}` (`{entry_rel}`, pre-staged in `dst://`). Retry 503 and 429 (honoring `Retry-After`), fail fast on "
            "400/401/403/404, and transform 2xx bodies with the upstream library."
        )
        tid = f"fr2-t2c-http429-js-{tag}"
        op = "adversarial_http_retry_cli"
    else:
        gold_js = (
            header
            + "const spec = JSON.parse(fs.readFileSync(0, 'utf8'));\n"
            + "const td = fs.mkdtempSync(path.join(os.tmpdir(), 'fr2_fs_'));\n"
            + "const locked = [];\n"
            + "const results = [];\n"
            + "try {\n"
            + "  for (const [rel, txt] of Object.entries(spec.files || {})) {\n"
            + "    const p = path.join(td, rel); fs.mkdirSync(path.dirname(p), { recursive: true }); fs.writeFileSync(p, txt, 'utf8');\n"
            + "  }\n"
            + "  for (const [rel, tgt] of Object.entries(spec.symlinks || {})) {\n"
            + "    const p = path.join(td, rel); fs.mkdirSync(path.dirname(p), { recursive: true }); fs.symlinkSync(tgt, p);\n"
            + "  }\n"
            + "  for (const rel of (spec.chmod000 || [])) {\n"
            + "    const p = path.join(td, rel); fs.chmodSync(p, 0o000); locked.push(p);\n"
            + "  }\n"
            + "  for (const rel of (spec.targets || [])) {\n"
            + "    const p = path.join(td, rel);\n"
            + "    try {\n"
            + "      const txt = fs.readFileSync(p, 'utf8');\n"
            + f"      results.push({{ path: rel, ok: true, val: {fn_e}(txt) }});\n"
            + "    } catch (e) {\n"
            + "      results.push({ path: rel, ok: false, err: String(e.code || 'OSERROR') });\n"
            + "    }\n"
            + "  }\n"
            + "} finally {\n"
            + "  for (const p of locked) { try { fs.chmodSync(p, 0o600); } catch {} }\n"
            + "  fs.rmSync(td, { recursive: true, force: true });\n"
            + "}\n"
            + "process.stdout.write(JSON.stringify({ count: results.length, results }) + '\\n');\n"
        )
        cases_in = [
            {"stdin": json.dumps({"files": {"ok.txt": good_s[0], "secret.txt": "hidden"}, "symlinks": {"broken.lnk": "missing.txt", "loop_a": "loop_b", "loop_b": "loop_a"}, "chmod000": ["secret.txt"], "targets": ["ok.txt", "broken.lnk", "loop_a", "secret.txt"]}).encode()},
            {"stdin": json.dumps({"files": {"a/b.txt": good_s[1]}, "symlinks": {"good.lnk": "a/b.txt", "dead.lnk": "nope"}, "chmod000": [], "targets": ["good.lnk", "dead.lnk"]}).encode()},
            {"stdin": json.dumps({"files": {"v1.txt": good_s[2], "no_perm.txt": "nope"}, "symlinks": {"cyc1": "cyc2", "cyc2": "cyc1"}, "chmod000": ["no_perm.txt"], "targets": ["v1.txt", "cyc1", "no_perm.txt"]}).encode()},
            {"stdin": json.dumps({"files": {".dotfile": good_s[0]}, "symlinks": {"d_lnk": ".dotfile"}, "chmod000": [], "targets": [".dotfile", "d_lnk", "missing_file"]}).encode()},
            {"stdin": json.dumps({"files": {"p.txt": good_s[1], "q.txt": good_s[2]}, "symlinks": {"b1": "does_not_exist"}, "chmod000": ["p.txt"], "targets": ["p.txt", "q.txt", "b1"]}).encode()},
        ]
        prompt = (
            f"Build an adversarial filesystem-hazard CLI in `dst://{main_name}` using real-OSS Node.js `{slug}` "
            f"(`{entry_rel}`, pre-staged in `dst://`). Materialize the temp tree `{{files, symlinks, chmod000, targets}}` "
            "(broken `ENOENT` & cyclic `ELOOP` symlinks + `chmod 0o000` `EACCES`), transform readable files with the "
            "upstream library, report POSIX error codes, clean up permissions, and emit compact JSON."
        )
        tid = f"fr2-t2c-fs-eacces-js-{tag}"
        op = "adversarial_fs_hazards_cli"

    neg_js = "process.stdout.write('{\"ok\":false,\"count\":0}\\n');\n"
    tc = {"language": "javascript", "entry": main_name, "build_cmd": [], "run_interface": {"kind": "cli", "exports": ["program"]}}
    return _make_transform_interaction_task(
        task_id=tid, subtrack="adversarial_os_network", operator=op,
        slug=slug, prov=prov, lic_text=lic_text, language="javascript",
        ws_files=js_ws, starter_files=js_ws, target_contract=tc,
        prompt=prompt, gold_files={main_name: gold_js}, neg_files={main_name: neg_js},
        cases_inputs=cases_in, read_paths=[entry_rel, *[k for k in sorted(js_ws.keys()) if k != entry_rel][:5]],
        out_dir=out_dir, stdout_codec="json",
    )


def mine_track2_tasks(
    pools: dict[str, list[dict[str, Any]]],
    used_repo_urls: set[str],
    *,
    out_dir: Path = OUT_DIR,
    target_total: int = 44,
    dev_ratio: float = 0.20,
    max_workers: int = 10,
) -> tuple[list[tuple], list[tuple]]:
    """Parallel fault-tolerant mining for Track 2 (Live Interaction Surface: 2A streams + 2B causal/race + 2C adversarial)."""
    def _fresh(pool_names: tuple[str, ...]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        seen: set[str] = set()
        for pn in pool_names:
            for r in pools.get(pn, []):
                nu = normalize_repo_url(r["slug"])
                if nu not in used_repo_urls and nu not in seen:
                    seen.add(nu)
                    out.append(r)
        return out

    # 1. Subtrack 2B-ii: Real upstream `go test -race` bug-fix commits! (Mine first while go_race_concurrent is completely fresh!)
    race_cands = _fresh(("go_race_concurrent", "go_libs"))
    print(f"[Track 2B-ii] Mining real upstream `go test -race` bugfix commits from {len(race_cands)} Go repos...", flush=True)
    race_res, _ = parallel_map_fault_tolerant(
        race_cands[:240],
        lambda r: _try_mine_go_race_commit(r, out_dir=out_dir),
        max_workers=8,
        target_success=8,
        label="Track2B-GoRace",
    )
    for it in race_res:
        used_repo_urls.add(normalize_repo_url(it[1]["oss_repo"]))

    # 2. Subtrack 2B-i: Real-OSS reactive signals causal DAGs (10 tasks!)
    print("[Track 2B-i] Mining real-OSS reactive/signal causal concurrency DAGs...", flush=True)
    causal_res = _build_2b_causal_dag_tasks(pools, used_repo_urls, target_count=10)
    print(f"[Track 2B-i] Ready: {len(causal_res)} causal DAG tasks", flush=True)

    # 3. Subtrack 2A: Interactive bidirectional NDJSON/REPL streams & pipes (Go + Python + JS = 15-16 tasks)
    go_stream_cands = _fresh(("go_extra_pure3", "go_extra_pure2", "go_extra_pure", "go_libs", "go_small_cli", "go_race_concurrent"))
    py_stream_cands = _fresh(("py_extra_pure2", "py_extra_pure", "python_libs"))
    js_stream_cands = _fresh(("js_extra_pure2", "js_extra_pure", "js_libs"))
    print(f"[Track 2A] Mining interactive streams across Go ({len(go_stream_cands)}), Python ({len(py_stream_cands)}), JS ({len(js_stream_cands)})...", flush=True)
    s2a_go, _ = parallel_map_fault_tolerant(
        go_stream_cands[:200],
        lambda r: _try_mine_2a_go_stream(r, out_dir=out_dir),
        max_workers=max_workers,
        target_success=7,
        label="Track2A-GoStream",
    )
    for it in s2a_go:
        used_repo_urls.add(normalize_repo_url(it[1]["oss_repo"]))

    s2a_py, _ = parallel_map_fault_tolerant(
        py_stream_cands[:120],
        lambda r: _try_mine_2a_py_stream(r, out_dir=out_dir),
        max_workers=max_workers,
        target_success=6,
        label="Track2A-PyStream",
    )
    for it in s2a_py:
        used_repo_urls.add(normalize_repo_url(it[1]["oss_repo"]))

    s2a_js, _ = parallel_map_fault_tolerant(
        js_stream_cands[:140],
        lambda r: _try_mine_2a_js_stream(r, out_dir=out_dir),
        max_workers=max_workers,
        target_success=6,
        label="Track2A-JSStream",
    )
    for it in s2a_js:
        used_repo_urls.add(normalize_repo_url(it[1]["oss_repo"]))

    # 4. Subtrack 2C: Adversarial OS & HTTP edge cases across Python + JS (HTTP 429/503, EACCES/cyclic symlinks, UTF-8/BOM/CRLF/partial chunks)
    py_adv_cands = _fresh(("py_extra_pure2", "py_extra_pure", "python_libs"))
    js_adv_cands = _fresh(("js_extra_pure2", "js_extra_pure", "js_libs"))
    hazards = ("http_retry", "fs_symlinks", "utf8_crlf")
    print(f"[Track 2C] Mining adversarial OS/HTTP tasks from Python ({len(py_adv_cands)}) and JS ({len(js_adv_cands)})...", flush=True)
    s2c_py, _ = parallel_map_fault_tolerant(
        list(enumerate(py_adv_cands)),
        lambda ix: _try_mine_2c_adversarial_py(ix[1], hazard_kind=hazards[ix[0] % 3], out_dir=out_dir),
        max_workers=max_workers,
        target_success=10,
        label="Track2C-AdvPy",
    )
    for it in s2c_py:
        used_repo_urls.add(normalize_repo_url(it[1]["oss_repo"]))

    js_hazards = ("http_retry", "fs_symlinks")
    s2c_js, _ = parallel_map_fault_tolerant(
        list(enumerate(js_adv_cands)),
        lambda ix: _try_mine_2c_adversarial_js(ix[1], hazard_kind=js_hazards[ix[0] % 2], out_dir=out_dir),
        max_workers=max_workers,
        target_success=8,
        label="Track2C-AdvJS",
    )
    for it in s2c_js:
        used_repo_urls.add(normalize_repo_url(it[1]["oss_repo"]))
    s2c_res = [*s2c_py, *s2c_js]

    # Deduplicate and stratified split by subtrack
    sub_groups = [s2a_go + s2a_py + s2a_js, causal_res, race_res, s2c_res]
    train: list[tuple] = []
    dev: list[tuple] = []
    seen_out: set[str] = set()
    for grp in sub_groups:
        clean_grp = []
        for it in grp:
            nu = normalize_repo_url(it[1]["oss_repo"])
            if nu in seen_out:
                continue
            seen_out.add(nu)
            clean_grp.append(it)
        n_dev = max(1, round(len(clean_grp) * dev_ratio)) if clean_grp else 0
        for idx, it in enumerate(clean_grp):
            sp = "dev" if idx < n_dev else "train"
            it[1]["split"] = sp
            (dev if sp == "dev" else train).append(it)

    print(
        f"[Track 2] Ready: {len(train)} train + {len(dev)} dev = {len(train)+len(dev)} tasks "
        f"(2A_stream={len(s2a_go)+len(s2a_py)+len(s2a_js)}, 2B_causal={len(causal_res)}, 2B_gorace={len(race_res)}, 2C_adv={len(s2c_res)})",
        flush=True,
    )
    return train, dev
