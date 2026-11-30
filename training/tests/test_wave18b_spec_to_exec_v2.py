"""Unit & live-bridge integration tests for Wave 18B: Stateful-World 18-Language Real-OSS spec_to_exec v2."""

from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path
import sys
import unittest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "training"))

from tinker_js.runner import Bridge, _step_action
from tinker_js.spec_to_exec import (
    audit_family_spec_invariance,
    audit_spec_naturalness,
    audit_spec_no_source_leakage,
    build_spec_to_exec_row,
    extract_source_text,
    is_real_oss_row,
    is_unfair_spec_to_exec_wrapper,
    prune_scripted_tool_declarations,
)

# Load builder module for direct unit testing
_W18B_SPEC = importlib.util.spec_from_file_location(
    "_build_wave18b_spec_to_exec_v2",
    str(REPO_ROOT / "tools" / "build-wave18b-spec-to-exec-v2.py"),
)
assert _W18B_SPEC is not None and _W18B_SPEC.loader is not None
_W18B_MOD = importlib.util.module_from_spec(_W18B_SPEC)
_W18B_SPEC.loader.exec_module(_W18B_MOD)

audit_scripted_tool_hygiene = _W18B_MOD.audit_scripted_tool_hygiene
clean_seb_v1_js_ts_py_rows = _W18B_MOD.clean_seb_v1_js_ts_py_rows


def _tool_decl(name: str, desc: str = "") -> dict:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": desc or f"Invoke {name}",
            "parameters": {
                "type": "object",
                "properties": {"arguments": {"type": "array"}},
                "required": ["arguments"],
            },
        },
    }


def _make_scripted_py_row(
    *,
    row_id: str,
    family: str,
    source: str,
    declared_tools: list[str],
    used_ops: list[tuple[str, list]],
    world_mode: str | None = None,
) -> dict:
    calls = [{"operation": op, "arguments": args, "status": "fulfilled", "result": "ok"} for op, args in used_ops]
    msgs: list[dict] = [
        {"role": "system", "content": "Execute task."},
        {"role": "tool_declare", "content": json.dumps([_tool_decl(t) for t in declared_tools])},
        {"role": "user", "content": "### Task Specification\nRead the config file using `fs.readText` and return its trimmed length.\n\n### Entry & Inputs\n- Entrypoint: `run_task`\n- Arguments (JSON array): `[\"/cfg.txt\"]`"},
    ]
    for idx, (op, args) in enumerate(used_ops):
        tc_id = f"call_{idx}"
        msgs.append({
            "role": "assistant",
            "content": [{"type": "thinking", "thinking": f"Invoke {op}"}],
            "tool_calls": [{"id": tc_id, "type": "function", "function": {"name": op, "arguments": json.dumps({"arguments": args})}}],
        })
        msgs.append({"role": "tool", "name": op, "tool_call_id": tc_id, "content": json.dumps({"status": "fulfilled", "value": "ok"})})
    msgs.append({
        "role": "assistant",
        "content": [
            {"type": "thinking", "thinking": "Done."},
            {"type": "text", "text": '```json\n{"kind":"return","value":2}\n```'},
        ],
    })
    task: dict = {
        "id": row_id,
        "family": family,
        "language": "py",
        "source": source,
        "entry": "run_task",
        "args": ["/cfg.txt"],
        "fixture": {"calls": calls},
        "metadata": {"real_oss": True, "repo": "example/real-oss-lib"},
    }
    if world_mode is not None:
        task["worldMode"] = world_mode
    return {
        "schema": "tinker-execution/v1",
        "id": row_id,
        "family": family,
        "sourceHash": f"hash-{family}",
        "language": "py",
        "task": task,
        "messages": msgs,
        "metadata": {"real_oss": True, "repo": "example/real-oss-lib"},
    }


class TestWave18BFiltersAndHygiene(unittest.TestCase):
    def test_excludes_ut_wrappers_and_hidden_import_env_traps(self) -> None:
        ut_row = _make_scripted_py_row(
            row_id="oss3-jquast__wcwidth-ut-wcwidth__clip-clip-0",
            family="oss3-py:jquast__wcwidth:ut:wcwidth__clip:clip",
            source="def run(pos_args, kw_args):\n    return _target_fn(*pos_args, **kw_args)\n",
            declared_tools=["env.get", "fs.exists"],
            used_ops=[("env.get", ["WCWIDTH_PYTHON"])],
        )
        self.assertTrue(is_unfair_spec_to_exec_wrapper(ut_row))

        auto_trap_row = _make_scripted_py_row(
            row_id="oss2-tobgu__pyrsistent-auto-field-0",
            family="oss2-py:tobgu__pyrsistent:auto:field",
            source="def is_type_cls(x):\n    return isinstance(x, type)\n",
            declared_tools=["env.get"],
            used_ops=[("env.get", ["PYRSISTENT_NO_C_EXTENSION"])],
        )
        self.assertTrue(is_unfair_spec_to_exec_wrapper(auto_trap_row))

        clean_row = _make_scripted_py_row(
            row_id="py-real-clean-cfg-0",
            family="py-real:clean/cfg",
            source="def run_task(path):\n    return len(fs.readText(path).strip())\n",
            declared_tools=["fs.exists", "fs.readText", "fs.writeText"],
            used_ops=[("fs.readText", ["/cfg.txt"])],
        )
        self.assertFalse(is_unfair_spec_to_exec_wrapper(clean_row))

        cleaned, stats = clean_seb_v1_js_ts_py_rows([ut_row, auto_trap_row, clean_row])
        self.assertEqual(len(cleaned), 1)
        self.assertEqual(cleaned[0]["id"], "py-real-clean-cfg-0")
        self.assertEqual(stats["excluded_unfair_ut_or_import_trap"], 2)

        # Verify unused scripted tools (including dangling fs.exists) were pruned!
        hygiene = audit_scripted_tool_hygiene(cleaned)
        self.assertTrue(hygiene["passed"], msg=f"Hygiene audit failed: {hygiene}")
        self.assertEqual(hygiene["ut_wrapper_count"], 0)
        self.assertEqual(hygiene["unused_scripted_tool_decl_count"], 0)
        self.assertEqual(hygiene["dangling_scripted_fs_exists_count"], 0)

    def test_prunes_unused_scripted_tools_but_preserves_stateful_tools(self) -> None:
        tools = [_tool_decl("code.load"), _tool_decl("fs.exists"), _tool_decl("fs.readText"), _tool_decl("fs.writeText")]
        scripted_row = _make_scripted_py_row(
            row_id="scripted-1",
            family="fam-scripted",
            source="def run_task(p):\n    return fs.readText(p)\n",
            declared_tools=["code.load", "fs.exists", "fs.readText", "fs.writeText"],
            used_ops=[("fs.readText", ["/a"])],
            world_mode=None,
        )
        pruned_scripted = prune_scripted_tool_declarations(tools, scripted_row["task"], scripted_row["messages"])
        self.assertEqual([t["function"]["name"] for t in pruned_scripted], ["fs.readText"])

        # Zero-call scripted task drops tool_declare completely
        pure_row = _make_scripted_py_row(
            row_id="pure-1",
            family="fam-pure",
            source="def run_task(x):\n    return x + 1\n",
            declared_tools=["fs.exists", "env.get"],
            used_ops=[],
            world_mode=None,
        )
        self.assertEqual(prune_scripted_tool_declarations(tools, pure_row["task"], pure_row["messages"]), [])

        # Stateful task retains fs.exists, fs.readText, fs.writeText (strips code.load only)
        stateful_row = copy.deepcopy(scripted_row)
        stateful_row["task"]["worldMode"] = "stateful"
        kept_stateful = prune_scripted_tool_declarations(tools, stateful_row["task"], stateful_row["messages"])
        self.assertEqual([t["function"]["name"] for t in kept_stateful], ["fs.exists", "fs.readText", "fs.writeText"])

    def test_unwrap_handover_preserves_all_external_calls_and_strips_code_tools(self) -> None:
        row = {
            "schema": "tinker-execution/v1",
            "id": "w17a-demo-handover",
            "family": "w17a-demo-fam",
            "sourceHash": "sh-demo-1",
            "language": "rust",
            "task": {
                "id": "w17a-demo-handover",
                "family": "w17a-demo-fam",
                "language": "rust",
                "executionKind": "cli",
                "worldMode": "stateful",
                "enableHandover": True,
                "argv": ["app", "--sync"],
                "initialWorld": {"files": {"/in/a.txt": "hello"}, "env": {"API": "http://api.local"}},
                "files": {"src/main.rs": "fn main() { println!(\"ok\"); }", "src/lib.rs": "pub fn f() -> i32 { 1 }"},
                "entryFile": "src/main.rs",
                "metadata": {"oss_repo": "demo/real-oss-cli", "realOss": True},
            },
            "messages": [
                {"role": "system", "content": "Execute Rust CLI."},
                {"role": "tool_declare", "content": json.dumps([_tool_decl("code.load"), _tool_decl("context.handover"), _tool_decl("fs.exists"), _tool_decl("fs.readText"), _tool_decl("fs.writeText")])},
                {"role": "user", "content": "Execute multi-file Rust CLI."},
                {"role": "assistant", "content": [{"type": "thinking", "thinking": "Load main"}], "tool_calls": [{"id": "c0", "type": "function", "function": {"name": "code.load", "arguments": "{\"path\":\"src/main.rs\"}"}}]},
                {"role": "tool", "name": "code.load", "tool_call_id": "c0", "content": "{}"},
                {"role": "assistant", "content": [{"type": "thinking", "thinking": "Read file"}], "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "fs.readText", "arguments": "{\"arguments\":[\"/in/a.txt\"]}"}}]},
                {"role": "tool", "name": "fs.readText", "tool_call_id": "c1", "content": "{\"status\":\"fulfilled\",\"value\":\"hello\"}"},
                {"role": "assistant", "content": [{"type": "thinking", "thinking": "Compact window"}], "tool_calls": [{"id": "c2", "type": "function", "function": {"name": "context.handover", "arguments": "{\"state\":\"done read\"}"}}]},
                {"role": "tool", "name": "context.handover", "tool_call_id": "c2", "content": "{\"status\":\"fulfilled\",\"value\":{\"compacted\":true}}"},
                {"role": "user", "content": "Execute multi-file Rust CLI (compacted window): ..."},
                {"role": "assistant", "content": [{"type": "thinking", "thinking": "Write output"}], "tool_calls": [{"id": "c3", "type": "function", "function": {"name": "fs.writeText", "arguments": "{\"arguments\":[\"/out/b.txt\",\"HELLO\"]}"}}]},
                {"role": "tool", "name": "fs.writeText", "tool_call_id": "c3", "content": "{\"status\":\"fulfilled\",\"value\":null}"},
                {"role": "assistant", "content": [{"type": "thinking", "thinking": "Complete CLI"}], "text": None},
            ],
            "metadata": {"oss_repo": "demo/real-oss-cli", "realOss": True, "enableHandover": True, "handoverCount": 1},
        }
        row["messages"][-1] = {
            "role": "assistant",
            "content": [
                {"type": "thinking", "thinking": "Complete CLI"},
                {"type": "text", "text": '```json\n{"type":"complete","kind":"cli","exitCode":0,"stdout":"ok\\n","stderr":""}\n```'},
            ],
        }
        self.assertTrue(is_real_oss_row(row))

        clean_spec = (
            "## Goal\n"
            "Read `/in/a.txt` using `fs.readText`, convert its contents to uppercase, write the result to `/out/b.txt` "
            "using `fs.writeText`, and print `ok` followed by a newline to standard output with exit code 0."
        )
        built = build_spec_to_exec_row(
            row,
            spec_body=clean_spec,
            spec_source="inkling-2-mini",
            unwrap_handover=True,
            prune_unused_scripted_tools=True,
        )
        self.assertIsNotNone(built)
        assert built is not None
        self.assertFalse(built["task"]["enableHandover"])
        user_msgs = [m for m in built["messages"] if m.get("role") == "user"]
        self.assertEqual(len(user_msgs), 1)
        tool_calls = [
            tc["function"]["name"]
            for m in built["messages"]
            if m.get("role") == "assistant"
            for tc in (m.get("tool_calls") or [])
        ]
        self.assertEqual(tool_calls, ["fs.readText", "fs.writeText"])

        inv = audit_family_spec_invariance([built])
        self.assertTrue(inv["passed"], msg=f"Invariance audit failed: {inv}")
        hyg = audit_scripted_tool_hygiene([built])
        self.assertTrue(hyg["passed"], msg=f"Hygiene audit failed: {hyg}")


class TestWave18BLiveBridgeStatefulAndSqlWasm(unittest.TestCase):
    def test_stateful_spec_to_exec_allows_extra_benign_fs_exists_before_read(self) -> None:
        """Live-bridge proof: on a stateful-world spec_to_exec task, making an extra benign `fs.exists`
        check before `fs.readText` returns live `true`/`false` and STILL PASSES verification!"""
        js_source = (
            "async function syncNote(inPath, outPath) {\n"
            "  const body = await fsReadText(inPath);\n"
            "  const out = body.trim().toUpperCase();\n"
            "  await fsWriteText(outPath, out);\n"
            "  return { len: out.length, out };\n"
            "}\n"
        )
        task = {
            "id": "w18b-test-stateful-extra-exists",
            "family": "w18b-test-stateful-extra-exists",
            "language": "js",
            "executionMode": "native",
            "source": js_source,
            "entry": "syncNote",
            "args": ["/in/note.txt", "/out/note.txt"],
            "worldMode": "stateful",
            "initialWorld": {
                "fs": {"/in/note.txt": "  hello world  "},
                "env": {},
                "kv": {},
            },
            "expectedFinalWorld": {
                "fs": {"/in/note.txt": "  hello world  ", "/out/note.txt": "HELLO WORLD"},
                "env": {},
                "kv": {},
            },
            "expectedOutcome": {
                "kind": "return",
                "arguments": ["/in/note.txt", "/out/note.txt"],
                "value": {"len": 11, "out": "HELLO WORLD"},
            },
            "metadata": {
                "taskMode": "spec_to_exec",
                "specToExec": True,
                "real_oss": True,
                "repo": "example/stateful-io",
            },
        }
        bridge = Bridge(REPO_ROOT, timeout=25.0)
        sid = None
        try:
            started = bridge.request("start", task=task)
            sid = started["sessionId"]

            # Step 1: Student proactively checks fs.exists("/in/note.txt") BEFORE fs.readText!
            exists_msg = {
                "role": "assistant",
                "content": [{"type": "thinking", "thinking": "Check if input file exists first."}],
                "tool_calls": [{
                    "id": "call_extra_exists",
                    "type": "function",
                    "function": {"name": "fs.exists", "arguments": json.dumps({"arguments": ["/in/note.txt"]})},
                }],
            }
            r1 = bridge.request("step", sessionId=sid, action=exists_msg, generatedTokens=12)
            self.assertFalse(r1.get("done"), msg=f"Extra benign fs.exists should NOT fail stateful session: {r1}")
            obs1 = json.loads(r1["messages"][0]["content"])
            self.assertEqual(obs1["status"], "fulfilled")
            self.assertIs(obs1["value"], True)

            # Step 2: Student reads /in/note.txt
            read_msg = {
                "role": "assistant",
                "content": [{"type": "thinking", "thinking": "Read input file."}],
                "tool_calls": [{
                    "id": "call_read",
                    "type": "function",
                    "function": {"name": "fs.readText", "arguments": json.dumps({"arguments": ["/in/note.txt"]})},
                }],
            }
            r2 = bridge.request("step", sessionId=sid, action=read_msg, generatedTokens=24)
            self.assertFalse(r2.get("done"))

            # Step 3: Student writes /out/note.txt
            write_msg = {
                "role": "assistant",
                "content": [{"type": "thinking", "thinking": "Write uppercased output."}],
                "tool_calls": [{
                    "id": "call_write",
                    "type": "function",
                    "function": {"name": "fs.writeText", "arguments": json.dumps({"arguments": ["/out/note.txt", "HELLO WORLD"]})},
                }],
            }
            r3 = bridge.request("step", sessionId=sid, action=write_msg, generatedTokens=36)
            self.assertFalse(r3.get("done"))

            # Step 4: Student submits flat semantic completion (no "type":"complete", no "$ref")
            final_text = '```json\n{"kind":"return","value":{"len":11,"out":"HELLO WORLD"}}\n```'
            r4 = bridge.request("step", sessionId=sid, action=final_text, generatedTokens=48)
            self.assertTrue(r4.get("done"))
            grade = r4.get("grade") or {}
            self.assertTrue(grade.get("success"), msg=f"Expected PASS after extra benign fs.exists, got: {grade}")
        finally:
            if sid is not None:
                try:
                    bridge.request("close", sessionId=sid)
                except Exception:
                    pass
            bridge.close()

    def test_sql_flat_spec_to_exec_completion_live_bridge(self) -> None:
        task = {
            "id": "w18b-test-sql-flat",
            "family": "w18b-test-sql-flat",
            "language": "sql",
            "sqlMode": "inline",
            "worldMode": "readonly",
            "ordered": True,
            "schema": "CREATE TABLE items (id INTEGER PRIMARY KEY, name TEXT, qty INTEGER);",
            "initialTables": {
                "items": {
                    "columns": ["id", "name", "qty"],
                    "rows": [[1, "apple", 3], [2, "pear", 0], [3, "plum", 5]],
                }
            },
            "query": "SELECT name, qty FROM items WHERE qty > 0 ORDER BY qty DESC;",
            "metadata": {"taskMode": "spec_to_exec", "specToExec": True, "oss_repo": "example/sql-oss"},
        }
        self.assertEqual(extract_source_text(task), task["query"])
        bridge = Bridge(REPO_ROOT, timeout=25.0)
        sid = None
        try:
            started = bridge.request("start", task=task)
            sid = started["sessionId"]
            flat_completion = '```json\n{"kind":"return","value":{"columns":["name","qty"],"rows":[["plum",5],["apple",3]]}}\n```'
            resp = bridge.request("step", sessionId=sid, action=flat_completion, generatedTokens=20)
            self.assertTrue(resp.get("done"))
            self.assertTrue((resp.get("grade") or {}).get("success"), msg=f"SQL flat completion failed: {resp}")
        finally:
            if sid is not None:
                try:
                    bridge.request("close", sessionId=sid)
                except Exception:
                    pass
            bridge.close()


class TestWave18BBuiltArtifactsAudits(unittest.TestCase):
    """Validate built Wave 18B train pack & Frozen SpecExecBench v2 artifacts when present on disk."""

    def test_built_wave18b_and_spec_exec_bench_v2_invariants(self) -> None:
        train_path = REPO_ROOT / "runs" / "wave18b-spec-to-exec-v2" / "polyglot15-sft-rl.jsonl"
        bench_path = REPO_ROOT / "runs" / "spec-exec-bench-v2" / "benchmark.jsonl"
        if not train_path.is_file() or not bench_path.is_file():
            self.skipTest("Wave 18B built artifacts not present in worktree")

        train_rows = [json.loads(ln) for ln in train_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        bench_rows = [json.loads(ln) for ln in bench_path.read_text(encoding="utf-8").splitlines() if ln.strip()]

        self.assertGreaterEqual(len(train_rows), 300)
        self.assertGreaterEqual(len(bench_rows), 120)

        train_langs = {r["language"] for r in train_rows}
        bench_langs = {r["language"] for r in bench_rows}
        self.assertEqual(train_langs, _W18B_MOD.EXPECTED_15_POLYGLOT_LANGS)
        self.assertEqual(bench_langs, _W18B_MOD.EXPECTED_18_ALL_LANGS)

        inv_train = audit_family_spec_invariance(train_rows)
        inv_bench = audit_family_spec_invariance(bench_rows)
        inv_union = audit_family_spec_invariance(train_rows + bench_rows)
        self.assertTrue(inv_train["passed"], msg=f"Train invariance failed: {inv_train}")
        self.assertTrue(inv_bench["passed"], msg=f"Bench invariance failed: {inv_bench}")
        self.assertTrue(inv_union["passed"], msg=f"Union invariance failed: {inv_union}")

        hyg_train = audit_scripted_tool_hygiene(train_rows)
        hyg_bench = audit_scripted_tool_hygiene(bench_rows)
        self.assertTrue(hyg_train["passed"], msg=f"Train hygiene failed: {hyg_train}")
        self.assertTrue(hyg_bench["passed"], msg=f"Bench hygiene failed: {hyg_bench}")
        self.assertEqual(hyg_bench["ut_wrapper_count"], 0)
        self.assertEqual(hyg_bench["unused_scripted_tool_decl_count"], 0)
        self.assertEqual(hyg_bench["dangling_scripted_fs_exists_count"], 0)

        # Disjointness between Wave 18B train & SpecExecBench v2
        self.assertEqual(len({r["family"] for r in train_rows} & {r["family"] for r in bench_rows}), 0)
        self.assertEqual(len({r["sourceHash"] for r in train_rows} & {r["sourceHash"] for r in bench_rows}), 0)


if __name__ == "__main__":
    unittest.main()
