"""Unit and integration tests for Wave 18: `spec_to_exec` (NL Spec -> Pseudocode -> Live Verified Execution)."""

from __future__ import annotations

import copy
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "training"))

from tinker_js.adapter import TinkerAdapter, _supervised_action_kind
from tinker_js.learning import DIFFICULTY_SAMPLING_DEFAULTS, difficulty_weight
from tinker_js.runner import Bridge, DEFAULTS, load_config, rollout
from tinker_js.spec_to_exec import (
    SPEC_TO_EXEC_SYSTEM_PROMPT,
    audit_family_spec_invariance,
    audit_spec_naturalness,
    audit_spec_no_source_leakage,
    build_spec_to_exec_opsd_teacher_messages,
    build_spec_to_exec_prompt_messages,
    build_spec_to_exec_row,
    clean_pseudocode_plan,
    distill_nl_spec_with_inkling,
    extract_nl_spec_deterministic,
    extract_spec_body_from_user_message,
    extract_spec_to_exec_prompt_prefix,
    flatten_completion_action,
    is_real_oss_row,
    is_spec_to_exec_row,
    js_ts_ast_to_pseudocode,
    polyglot_to_pseudocode,
    python_ast_to_pseudocode,
    spec_hash,
)


# ---------------------------------------------------------------------------
# Realistic OSS-style snippets (inspired by python-dotenv / express / cJSON)
# ---------------------------------------------------------------------------

PY_OSS_SOURCE = '''
def load_service_profile(config_path: str, fallback_mode: str = "safe") -> dict:
    """Load JSON service profile from virtual filesystem and resolve active environment mode.

    Reads the configuration text from `config_path`, checks the `SERVICE_ENV`
    environment variable, writes a normalized audit line via `platform.log`, and
    returns a dictionary with keys `mode`, `retries`, and `source`.
    """
    raw = fs.readText(config_path)
    if not raw or not raw.strip():
        raise ValueError("empty configuration file")
    env_mode = env.get("SERVICE_ENV")
    mode = env_mode if env_mode else fallback_mode
    retries = 3 if mode == "prod" else 1
    platform.log(f"profile:{mode}:{retries}")
    return {"mode": mode, "retries": retries, "source": raw.strip()}
'''

JS_OSS_SOURCE = '''
/**
 * Parse a key=value dotenv payload from disk and persist the resolved secret tag.
 * Throws Error("missing_secret") when the secret entry is absent.
 */
async function syncDotenvTag(filePath, prefix) {
  const text = await fs.readText(filePath);
  const lines = text.split("\\n");
  let secret = "";
  for (const line of lines) {
    const trimmed = line.trim();
    if (!trimmed || trimmed.startsWith("#")) continue;
    const eq = trimmed.indexOf("=");
    if (eq > 0 && trimmed.slice(0, eq).trim() === "API_SECRET") {
      secret = trimmed.slice(eq + 1).trim();
    }
  }
  if (!secret) {
    throw new Error("missing_secret");
  }
  const tag = prefix + ":" + secret;
  await kv.set("service:tag", tag);
  return {tag, ok: true};
}
'''

TS_OSS_SOURCE = '''
/**
 * Normalize an HTTP route path and query flag according to Express-style conventions.
 */
export function normalizeRoute(rawPath: string, strict: boolean): {path: string; trailing: boolean} {
  const cleaned = rawPath.trim();
  if (!cleaned) {
    return {path: "/", trailing: false};
  }
  const hasTrailing = cleaned.length > 1 && cleaned.endsWith("/");
  const path = !strict && hasTrailing ? cleaned.slice(0, -1) : cleaned;
  return {path, trailing: hasTrailing};
}
'''

RUST_OSS_SOURCE = '''
/// Compute a simple checksum over ASCII bytes and log the digest length.
pub fn checksum_bytes(input: &str) -> u32 {
    let mut acc: u32 = 0;
    for b in input.bytes() {
        acc = acc.wrapping_add(b as u32);
    }
    println!("len={}", input.len());
    return acc;
}
'''


class _FakeModelInput:
    def __init__(self, tokens: list[int]):
        self._tokens = list(tokens)

    @classmethod
    def from_ints(cls, tokens: list[int]) -> "_FakeModelInput":
        return cls(tokens)

    def to_ints(self) -> list[int]:
        return list(self._tokens)


class _FakeRenderer:
    """Minimal deterministic tokenizer/renderer capturing every rendered message for OPSD assertions."""

    def __init__(self) -> None:
        self.rendered_prompts: list[list[dict]] = []

    def _encode_messages(self, messages: list[dict]) -> list[int]:
        # Deterministic byte-level encoding offset by 100 so special tokens 10/11/12 never collide.
        raw = json.dumps(messages, sort_keys=True, ensure_ascii=False).encode("utf-8")
        return [100 + b for b in raw[:2048]]

    def build_generation_prompt(self, messages: list[dict], *, effort: float = 0.5) -> _FakeModelInput:
        self.rendered_prompts.append(copy.deepcopy(list(messages)))
        return _FakeModelInput(self._encode_messages(list(messages)))

    def build_supervised_example(self, messages: list[dict]) -> tuple[_FakeModelInput, list[float]]:
        prefix = self._encode_messages(list(messages[:-1]))
        last = messages[-1]
        has_thinking = isinstance(last.get("content"), list) and any(
            isinstance(p, dict) and p.get("type") == "thinking" for p in last["content"]
        )
        action = ([10, 11, 200, 12] if has_thinking else []) + (self._encode_messages([last])[:32] or [150, 151])
        tokens = prefix + action
        weights = [0.0] * len(prefix) + [1.0] * len(action)
        return _FakeModelInput(tokens), weights


class _FakeTokenizer:
    _SPECIAL = {
        "<|message_model|>": 10,
        "<|content_thinking|>": 11,
        "<|end_message|>": 12,
    }
    _REV = {v: k for k, v in _SPECIAL.items()}

    def convert_tokens_to_ids(self, tok: str) -> int:
        return self._SPECIAL.get(tok, -1)

    def decode(self, token_ids: list[int]) -> str:
        return "".join(self._REV.get(int(t), chr(max(32, min(126, int(t) - 100)))) for t in token_ids)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        if text in self._SPECIAL:
            return [self._SPECIAL[text]]
        return [100 + b for b in text.encode("utf-8")]


class _FakeSamplingClient:
    def __init__(self, logprob_val: float = -0.2) -> None:
        self.logprob_val = logprob_val
        self.scored_inputs: list[list[int]] = []

    def compute_logprobs(self, model_input: _FakeModelInput, *, prompt_logprobs_last_n: int = 1) -> Any:
        toks = model_input.to_ints()
        self.scored_inputs.append(toks)
        vals = [self.logprob_val] * len(toks)
        return types.SimpleNamespace(result=lambda *_a, **_kw: vals)


class TestWave18AstToPseudocode(unittest.TestCase):
    def test_python_ast_to_pseudocode_captures_control_flow_and_side_effects(self) -> None:
        pc = python_ast_to_pseudocode(
            PY_OSS_SOURCE,
            entry="load_service_profile",
            declared_tools=["fs.readText", "env.get", "platform.log"],
        )
        self.assertIn("PROCEDURE load_service_profile(", pc)
        self.assertIn("SET raw = CALL fs.readText(config_path)", pc)
        self.assertIn("IF not raw or not raw.strip():", pc)
        self.assertIn("RAISE ValueError(", pc)
        self.assertIn("SET env_mode = CALL env.get(", pc)
        self.assertIn("CALL platform.log(", pc)
        self.assertIn("RETURN {", pc)

    def test_js_and_ts_ast_to_pseudocode_captures_branches_loops_and_effects(self) -> None:
        js_pc = js_ts_ast_to_pseudocode(
            JS_OSS_SOURCE,
            language="js",
            entry="syncDotenvTag",
            declared_tools=["fs.readText", "kv.set"],
        )
        self.assertIn("ASYNC PROCEDURE syncDotenvTag(filePath, prefix):", js_pc)
        self.assertIn("CALL AWAIT fs.readText(filePath)", js_pc)
        self.assertIn("FOR line IN lines:", js_pc)
        self.assertIn("THROW new Error(", js_pc)
        self.assertIn("CALL AWAIT kv.set(", js_pc)
        self.assertIn("RETURN {", js_pc)

        ts_pc = js_ts_ast_to_pseudocode(
            TS_OSS_SOURCE,
            language="ts",
            entry="normalizeRoute",
        )
        self.assertIn("PROCEDURE normalizeRoute(rawPath, strict):", ts_pc)
        self.assertIn("IF !cleaned:", ts_pc)
        self.assertIn("RETURN {", ts_pc)

    def test_polyglot_rust_pseudocode_fallback(self) -> None:
        rs_pc = polyglot_to_pseudocode(RUST_OSS_SOURCE, language="rust", entry="checksum_bytes")
        self.assertIn("PROCEDURE checksum_bytes(", rs_pc)
        self.assertIn("FOR b in input.bytes():", rs_pc)
        self.assertIn("CALL println!", rs_pc)
        self.assertIn("RETURN acc", rs_pc)

    def test_clean_pseudocode_plan_strips_harness_and_language_type_noise(self) -> None:
        noisy = (
            "PROCEDURE main(void):\n"
            "  SET s = __loadMod()\n"
            "  DO char req[2048], target_hdr[64]\n"
            "  SET auto body = host::fs_read_text(\"/in/artifact.txt\").value_or(\"\")\n"
            "  SET std::string digest = picosha2::hash256(body)\n"
            "  SET castedSpecs = specs as unknown as Record<keyof S, ValidatorSpec<unknown>>\n"
            "  DO Host.fsWriteText(\"/out/verify.txt\", digest)\n"
            "  DO std::cout << digest << \"\\n\"\n"
        )
        cleaned = clean_pseudocode_plan(noisy)
        self.assertNotIn("__loadMod", cleaned)
        self.assertNotIn("char req[2048]", cleaned)
        self.assertNotIn("host::", cleaned)
        self.assertNotIn(".value_or(", cleaned)
        self.assertNotIn("std::", cleaned)
        self.assertNotIn("as unknown as", cleaned)
        self.assertNotIn("Host.fsWriteText", cleaned)
        self.assertIn('SET body = CALL fs.readText("/in/artifact.txt") or ""', cleaned)
        self.assertIn('CALL fs.writeText("/out/verify.txt", digest)', cleaned)
        self.assertIn('PRINT digest + "\\n"', cleaned)

    def test_audit_spec_naturalness_rejects_code_syntax_and_harness_noise(self) -> None:
        bad_samples = [
            "Compute `cleanedEnv` from {} as SpecsOutput<S>.",
            "Compute castedSpecs from specs as unknown as Record<keyof S, ValidatorSpec<unknown>>.",
            "Compute `s` from __loadMod() and call host::fs_read_text('/in/a.txt').value_or('').",
            "Read buffer of size_t mlen into const char *method using Host.fsReadText('/x').",
        ]
        for bad in bad_samples:
            res = audit_spec_naturalness(bad)
            self.assertFalse(res["passed"], msg=f"Should have rejected noisy spec: {bad}")

        good_spec = (
            "## Goal\n"
            "Read the UTF-8 artifact from `/in/artifact.txt` using `fs.readText` (defaulting to an empty string if missing), "
            "compare the first 12 lowercase hex characters of its SHA-256 digest against the `expected_prefix` key from `kv.get`, "
            "write `MATCH:<digest>` or `MISMATCH:<digest>` to `/out/verify.txt` via `fs.writeText`, persist `last_digest` via `kv.set`, "
            "and print the exact same line to standard output with exit code 0."
        )
        ok = audit_spec_naturalness(good_spec)
        self.assertTrue(ok["passed"], msg=f"Clean NL spec unexpectedly failed: {ok}")


class TestWave18AntiCheatAndSpecInvariance(unittest.TestCase):
    def _make_pair_rows(self) -> tuple[dict, dict]:
        tools = [
            {"type": "function", "function": {"name": "code.load", "description": "Load code", "parameters": {"type": "object"}}},
            {"type": "function", "function": {"name": "fs.readText", "description": "Read virtual file text", "parameters": {"type": "object"}}},
            {"type": "function", "function": {"name": "env.get", "description": "Read env var", "parameters": {"type": "object"}}},
            {"type": "function", "function": {"name": "platform.log", "description": "Emit log line", "parameters": {"type": "object"}}},
        ]
        base_task = {
            "id": "oss-py-profile-0",
            "family": "oss-py:dotenv/load_service_profile",
            "language": "py",
            "source": PY_OSS_SOURCE,
            "entry": "load_service_profile",
            "worldMode": "stateful",
            "metadata": {"sourceOrigin": "oss-stateful-io-pair", "repo": "theskumar/python-dotenv", "tier": 3},
        }
        row_a = {
            "id": "oss-py-profile-prod",
            "family": "oss-py:dotenv/load_service_profile",
            "sourceHash": "sha256-profile-abc",
            "language": "py",
            "task": {
                **copy.deepcopy(base_task),
                "id": "oss-py-profile-prod",
                "args": ["/etc/service.txt", "safe"],
                "initialWorld": {"files": {"/etc/service.txt": "alpha"}, "env": {"SERVICE_ENV": "prod"}, "kv": {}},
            },
            "messages": [
                {"role": "system", "content": "Execute Python."},
                {"role": "tool_declare", "content": json.dumps(tools)},
                {"role": "user", "content": "Execute:\n```python\n" + PY_OSS_SOURCE + "\n```"},
                {"role": "assistant", "content": [{"type": "thinking", "thinking": "Load code"}], "tool_calls": [{"id": "c0", "type": "function", "function": {"name": "code.load", "arguments": "{\"arguments\":[]}"}}]},
                {"role": "tool", "tool_call_id": "c0", "name": "code.load", "content": "{\"status\":\"fulfilled\",\"value\":[]}"},
                {"role": "assistant", "content": [{"type": "thinking", "thinking": "Read config"}], "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "fs.readText", "arguments": "{\"arguments\":[\"/etc/service.txt\"]}"}}]},
                {"role": "tool", "tool_call_id": "c1", "name": "fs.readText", "content": "{\"status\":\"fulfilled\",\"value\":\"alpha\"}"},
                {"role": "assistant", "content": [{"type": "thinking", "thinking": "Done"}], "tool_calls": []},
            ],
            "metadata": {"sourceOrigin": "oss-stateful-io-pair", "tier": 3},
        }
        # Replace last assistant message with legacy completion action (including type & arguments)
        row_a["messages"][-1] = {
            "role": "assistant",
            "content": [
                {"type": "thinking", "thinking": "Return prod profile"},
                {"type": "text", "text": '```json\n{"type":"complete","kind":"return","arguments":["/etc/service.txt","safe"],"value":{"mode":"prod","retries":3,"source":"alpha"}}\n```'},
            ],
        }
        row_b = copy.deepcopy(row_a)
        row_b["id"] = "oss-py-profile-dev"
        row_b["task"]["id"] = "oss-py-profile-dev"
        row_b["task"]["args"] = ["/etc/other.txt", "dev"]
        row_b["task"]["initialWorld"] = {"files": {"/etc/other.txt": "beta"}, "env": {}, "kv": {}}
        row_b["messages"][-1] = {
            "role": "assistant",
            "content": [
                {"type": "thinking", "thinking": "Return dev profile"},
                {"type": "text", "text": '```json\n{"type":"complete","kind":"return","arguments":["/etc/other.txt","dev"],"value":{"mode":"dev","retries":1,"source":"beta"}}\n```'},
            ],
        }
        return row_a, row_b

    def test_counterfactual_pair_shares_byte_identical_spec_and_zero_source_leakage(self) -> None:
        row_a, row_b = self._make_pair_rows()
        built_a = build_spec_to_exec_row(row_a)
        built_b = build_spec_to_exec_row(row_b)
        self.assertIsNotNone(built_a)
        self.assertIsNotNone(built_b)
        assert built_a is not None and built_b is not None

        # Byte-identical NL spec body across counterfactual variants!
        spec_a = extract_spec_body_from_user_message(built_a["messages"][2]["content"])
        spec_b = extract_spec_body_from_user_message(built_b["messages"][2]["content"])
        self.assertEqual(spec_a, spec_b)
        self.assertEqual(built_a["metadata"]["specHash"], built_b["metadata"]["specHash"])
        self.assertEqual(spec_hash(spec_a), built_a["metadata"]["specHash"])

        # Inputs differ ONLY in runtime args & initialWorld
        self.assertIn("/etc/service.txt", built_a["messages"][2]["content"])
        self.assertIn("/etc/other.txt", built_b["messages"][2]["content"])

        # code.load stripped from tool_declare AND from conversation turns!
        td_names = [t["function"]["name"] for t in json.loads(built_a["messages"][1]["content"])]
        self.assertNotIn("code.load", td_names)
        self.assertIn("fs.readText", td_names)
        self.assertFalse(any(m.get("name") == "code.load" for m in built_a["messages"]))

        # Turn 0 thinking includes ### Pseudocode Plan and ### Execution
        first_asst = next(m for m in built_a["messages"] if m["role"] == "assistant")
        first_think = first_asst["content"][0]["thinking"]
        self.assertIn("### Pseudocode Plan", first_think)
        self.assertIn("### Execution", first_think)

        # Final completion is 100% flat semantic JSON (no `type`, no `arguments`, no `$ref`)
        final_text = built_a["messages"][-1]["content"][1]["text"]
        self.assertEqual(_supervised_action_kind(final_text), "completion")
        self.assertNotIn('"arguments"', final_text)
        self.assertNotIn('"type":"complete"', final_text)
        self.assertIn('"kind":"return"', final_text)

        # Programmatic anti-cheat audit passes 100%
        audit = audit_family_spec_invariance([built_a, built_b])
        self.assertTrue(audit["passed"], msg=f"Audit failed: {audit}")

    def test_distiller_never_sees_args_or_fixtures_and_rejects_leaked_code(self) -> None:
        row_a, row_b = self._make_pair_rows()
        seen_prompts: list[str] = []
        cache: dict[str, dict[str, str]] = {}

        def clean_sampler(prompt: str) -> str:
            seen_prompts.append(prompt)
            return (
                "Read the UTF-8 configuration file at the provided path using fs.readText. "
                "If empty, raise ValueError with message 'empty configuration file'. "
                "Otherwise inspect SERVICE_ENV via env.get, default to fallback_mode, set retries to 3 for prod else 1, "
                "log 'profile:<mode>:<retries>' via platform.log, and return {mode, retries, source}."
            )

        spec1, src1 = distill_nl_spec_with_inkling(
            row_a["task"], ["fs.readText", "env.get", "platform.log"],
            family=row_a["family"], source_hash=row_a["sourceHash"],
            sampler=clean_sampler, cache=cache,
        )
        spec2, src2 = distill_nl_spec_with_inkling(
            row_b["task"], ["fs.readText", "env.get", "platform.log"],
            family=row_b["family"], source_hash=row_b["sourceHash"],
            sampler=clean_sampler, cache=cache,
        )
        self.assertEqual(src1, "inkling-2-mini")
        self.assertEqual(src2, "inkling-2-mini")
        self.assertEqual(spec1, spec2)
        # Sampler called ONCE for the whole (family, sourceHash)!
        self.assertEqual(len(seen_prompts), 1)
        # Concrete runtime args / initialWorld NEVER passed to distiller!
        self.assertNotIn("/etc/service.txt", seen_prompts[0])
        self.assertNotIn("alpha", seen_prompts[0])

        # A leaky sampler returning fenced Python source MUST be rejected -> deterministic fallback!
        leaky_spec, leaky_src = distill_nl_spec_with_inkling(
            row_a["task"], ["fs.readText"],
            family="leaky-fam", source_hash="leaky-hash",
            sampler=lambda _p: "```python\n" + PY_OSS_SOURCE + "\n```",
            cache={},
        )
        self.assertEqual(leaky_src, "deterministic")
        self.assertTrue(audit_spec_no_source_leakage(leaky_spec, PY_OSS_SOURCE)["passed"])

    def test_flatten_completion_action_resolves_non_cyclic_refs_and_rejects_cycles(self) -> None:
        legacy = {
            "type": "complete",
            "kind": "return",
            "arguments": [{"id": 7, "tags": ["a", "b"]}],
            "value": {"copied": {"$js": "ref", "path": "/arguments/0"}, "ok": True},
        }
        flat = flatten_completion_action(legacy)
        self.assertEqual(flat, {"kind": "return", "value": {"copied": {"id": 7, "tags": ["a", "b"]}, "ok": True}})

        cyclic = {
            "type": "complete",
            "kind": "return",
            "arguments": [],
            "value": {"self": {"$py": "ref", "path": "/value"}},
        }
        self.assertIsNone(flatten_completion_action(cyclic))

    def test_is_real_oss_row_blocks_synthetic_and_authored_rows(self) -> None:
        self.assertFalse(is_real_oss_row({"id": "x", "family": "authored-hard", "metadata": {"sourceOrigin": "authored-hard-effectful"}}))
        self.assertFalse(is_real_oss_row({"id": "y", "family": "synthetic-toy", "metadata": {"real_oss": False}}))
        self.assertTrue(is_real_oss_row({"id": "z", "family": "oss-effectful:dotenv/parse", "metadata": {"sourceOrigin": "oss-effectful", "repo": "motdotla/dotenv"}}))


class TestWave18LiveBridgeRollout(unittest.TestCase):
    def test_live_js_and_python_bridge_spec_to_exec_rollout_hides_source_and_passes_grading(self) -> None:
        js_task = {
            "id": "spec2exec::live-js-test",
            "family": "oss-test:js-sync",
            "language": "js",
            "executionMode": "native",
            "source": (
                "const fs = require('node:fs');\n"
                "function run(filePath, prefix) {\n"
                "  const raw = fs.readFileSync(filePath, 'utf8');\n"
                "  const envVal = process.env.APP_MODE || 'dev';\n"
                "  const val = prefix + ':' + envVal + ':' + raw.trim();\n"
                "  return {result: val, len: val.length};\n"
                "}\n"
            ),
            "entry": "run",
            "args": ["/cfg/app.txt", "svc"],
            "fixture": {
                "calls": [
                    {"operation": "fs.readText", "arguments": ["/cfg/app.txt"], "status": "fulfilled", "result": "  hello  "},
                    {"operation": "env.get", "arguments": ["APP_MODE"], "status": "fulfilled", "result": "prod"},
                ],
            },
            "metadata": {"taskMode": "spec_to_exec", "specToExec": True, "sourceOrigin": "oss-effectful"},
        }
        js_tools = [
            {"type": "function", "function": {"name": "fs.readText", "description": "Read text file", "parameters": {"type": "object", "properties": {"arguments": {"type": "array"}}, "required": ["arguments"]}}},
            {"type": "function", "function": {"name": "env.get", "description": "Read env var", "parameters": {"type": "object", "properties": {"arguments": {"type": "array"}}, "required": ["arguments"]}}},
        ]
        spec_body = extract_nl_spec_deterministic(js_task, js_tools, language="js")
        spec_prompt = build_spec_to_exec_prompt_messages(spec_body, js_task, js_tools)

        observed_prompts: list[list[dict]] = []

        class ScriptedLiveAdapter:
            backend_name = "scripted-live"

            def __init__(self, turns: list[dict]):
                self._turns = list(turns)
                self._idx = 0

            def sample(self, messages: list[dict], **_kwargs) -> dict:
                observed_prompts.append(copy.deepcopy(messages))
                msg = self._turns[self._idx]
                self._idx += 1
                return {
                    "message": msg,
                    "text": msg["content"][1]["text"] if isinstance(msg.get("content"), list) and len(msg["content"]) > 1 else "",
                    "token_ids": [1, 2, 3],
                    "prompt_tokens": [10, 11],
                    "logprobs": [-0.1, -0.1, -0.1],
                    "complete": True,
                }

        scripted_turns = [
            {
                "role": "assistant",
                "content": [{"type": "thinking", "thinking": "### Pseudocode Plan\nRead file, read APP_MODE env, return flat object."}],
                "tool_calls": [{"id": "t1", "type": "function", "function": {"name": "fs.readText", "arguments": '{"arguments":["/cfg/app.txt"]}'}}],
            },
            {
                "role": "assistant",
                "content": [{"type": "thinking", "thinking": "### Execution\nRead '  hello  ', now read APP_MODE env var."}],
                "tool_calls": [{"id": "t2", "type": "function", "function": {"name": "env.get", "arguments": '{"arguments":["APP_MODE"]}'}}],
            },
            {
                "role": "assistant",
                "content": [
                    {"type": "thinking", "thinking": "### Execution\nAPP_MODE='prod' -> val='svc:prod:hello' (len 14)."},
                    {"type": "text", "text": '```json\n{"kind":"return","value":{"result":"svc:prod:hello","len":14}}\n```'},
                ],
            },
        ]

        py_task = {
            "id": "spec2exec::live-py-test",
            "family": "oss-test:py-sync",
            "language": "py",
            "source": (
                "import os\n"
                "def load_cfg(path, tag):\n"
                "    with open(path, 'r', encoding='utf-8') as f:\n"
                "        body = f.read().strip()\n"
                "    mode = os.environ.get('SVC_MODE', 'dev')\n"
                "    return {'tag': f'{tag}:{mode}', 'body': body}\n"
            ),
            "entry": "load_cfg",
            "args": ["/etc/svc.conf", "api"],
            "fixture": {
                "calls": [
                    {"operation": "fs.readText", "arguments": ["/etc/svc.conf"], "status": "fulfilled", "result": "  ready\n"},
                    {"operation": "env.get", "arguments": ["SVC_MODE"], "status": "fulfilled", "result": "prod"},
                ],
            },
            "metadata": {"taskMode": "spec_to_exec", "specToExec": True, "sourceOrigin": "oss-effectful"},
        }
        py_spec = extract_nl_spec_deterministic(py_task, js_tools, language="py")
        py_prompt = build_spec_to_exec_prompt_messages(py_spec, py_task, js_tools)
        py_turns = [
            {
                "role": "assistant",
                "content": [{"type": "thinking", "thinking": "### Pseudocode Plan\nRead file, get env, return flat dict."}],
                "tool_calls": [{"id": "p1", "type": "function", "function": {"name": "fs.readText", "arguments": '{"arguments":["/etc/svc.conf"]}'}}],
            },
            {
                "role": "assistant",
                "content": [{"type": "thinking", "thinking": "### Execution\nRead body='ready', check SVC_MODE."}],
                "tool_calls": [{"id": "p2", "type": "function", "function": {"name": "env.get", "arguments": '{"arguments":["SVC_MODE"]}'}}],
            },
            {
                "role": "assistant",
                "content": [
                    {"type": "thinking", "thinking": "### Execution\nSVC_MODE='prod' -> return flat completion."},
                    {"type": "text", "text": '```json\n{"kind":"return","value":{"tag":"api:prod","body":"ready"}}\n```'},
                ],
            },
        ]

        cfg = load_config(overrides={"max_turns": 6})
        bridge = Bridge(REPO_ROOT, timeout=30)
        try:
            rec = rollout(
                bridge,
                ScriptedLiveAdapter(scripted_turns),
                js_task,
                cfg,
                seed=17,
                prompt_override=spec_prompt,
            )
            self.assertTrue(rec["grade"]["success"], msg=f"Live JS spec_to_exec rollout failed: {rec['grade']}")
            # Verify student NEVER saw JS source code on turn 0!
            turn0_msgs = observed_prompts[0]
            self.assertEqual(turn0_msgs[0]["content"], SPEC_TO_EXEC_SYSTEM_PROMPT)
            user_text = turn0_msgs[-1]["content"]
            self.assertIn("### Task Specification", user_text)
            self.assertNotIn("function run(", user_text)
            self.assertTrue(audit_spec_no_source_leakage(user_text, js_task["source"], language="js")["passed"])

            # Verify live Python bridge spec_to_exec rollout passes grading & hides source too!
            observed_prompts.clear()
            py_rec = rollout(
                bridge,
                ScriptedLiveAdapter(py_turns),
                py_task,
                cfg,
                seed=19,
                prompt_override=py_prompt,
            )
            self.assertTrue(py_rec["grade"]["success"], msg=f"Live Python spec_to_exec rollout failed: {py_rec['grade']}")
            py_user_text = observed_prompts[0][-1]["content"]
            self.assertNotIn("def load_cfg(", py_user_text)
            self.assertTrue(audit_spec_no_source_leakage(py_user_text, py_task["source"], language="py")["passed"])

            # Verify rollout refuses to leak bridge source prompt if spec_to_exec lacks prompt_override!
            with self.assertRaises(ValueError):
                rollout(bridge, ScriptedLiveAdapter(scripted_turns), js_task, cfg, seed=17)
        finally:
            bridge.close()


class TestWave18PrivilegedOpsdAndDifficultyBoost(unittest.TestCase):
    def _make_fake_adapter(self) -> tuple[TinkerAdapter, _FakeRenderer, _FakeSamplingClient]:
        renderer = _FakeRenderer()
        tokenizer = _FakeTokenizer()
        fake_sdk = types.SimpleNamespace(
            renderer=renderer,
            tokenizer=tokenizer,
            types=types.SimpleNamespace(ModelInput=_FakeModelInput),
        )
        client = _FakeSamplingClient(logprob_val=-0.15)
        adapter = TinkerAdapter({"effort": 0.5, "max_context_tokens": 65536}, runtime=fake_sdk)
        adapter.sampling_client = client
        return adapter, renderer, client

    def test_privileged_hidden_source_opsd_injects_source_oracle_for_teacher_only(self) -> None:
        task = {
            "id": "spec2exec::py-opsd-1",
            "family": "oss-py:dotenv/load_service_profile",
            "language": "py",
            "source": PY_OSS_SOURCE,
            "entry": "load_service_profile",
            "args": ["/etc/service.txt", "safe"],
            "metadata": {"taskMode": "spec_to_exec", "specToExec": True},
        }
        tools = [{"type": "function", "function": {"name": "fs.readText", "description": "Read text"}}]
        spec_body = extract_nl_spec_deterministic(task, tools, language="py")
        student_prefix = build_spec_to_exec_prompt_messages(spec_body, task, tools)
        messages = student_prefix + [
            {
                "role": "assistant",
                "content": [
                    {"type": "thinking", "thinking": "### Pseudocode Plan\nPROCEDURE load_service_profile:\n  CALL fs.readText\n\n### Execution\nStart"},
                    {"type": "text", "text": '```json\n{"kind":"return","value":{"mode":"safe","retries":1,"source":"ok"}}\n```'},
                ],
            }
        ]

        # 1. Direct helper check
        teacher_msgs = build_spec_to_exec_opsd_teacher_messages(
            student_prefix,
            task,
            pseudocode_plan="PROCEDURE load_service_profile:\n  CALL fs.readText",
            reference_trace="Start -> return",
        )
        student_user = student_prefix[-1]["content"]
        teacher_user = teacher_msgs[-1]["content"]
        self.assertNotIn("<source_oracle>", student_user)
        self.assertNotIn("def load_service_profile(", student_user)
        self.assertIn("<source_oracle>", teacher_user)
        self.assertIn("<hidden_source language=\"py\">", teacher_user)
        self.assertIn("def load_service_profile(", teacher_user)
        self.assertIn("<pseudocode_plan>", teacher_user)
        self.assertIn("<reference_trace>", teacher_user)

        # 2. Adapter extract_turn_targets + score_rollout_turn_failure check
        adapter, renderer, client = self._make_fake_adapter()
        turns = adapter.extract_turn_targets(messages, task=task)
        self.assertEqual(len(turns), 1)
        self.assertIsNotNone(turns[0]["teacher_thinking_prompt_tokens"])
        self.assertIn("spec_to_exec_task", turns[0])
        # Verify the teacher prompt rendered by extract_turn_targets had <source_oracle>
        teacher_rendered = [
            m for prompt in renderer.rendered_prompts for m in prompt
            if m.get("role") == "user" and "<source_oracle>" in str(m.get("content", ""))
        ]
        self.assertTrue(len(teacher_rendered) >= 1)

        # Test multiturn failure OPSD scoring on a student sample
        renderer.rendered_prompts.clear()
        fake_sample = {
            "prompt_tokens": [100, 101],
            "token_ids": [10, 11, 200, 201, 202, 12, 205],
            "logprobs": [-0.5, -0.5, -0.8, -0.9, -0.7, -0.2, -0.1],
        }
        credit = adapter.score_rollout_turn_failure(
            fake_sample,
            student_prefix,
            turns[0],
            opsd_coef=0.5,
            opsd_clip=5.0,
            anchor_weight=0.25,
            task=task,
        )
        self.assertEqual(credit["opsd_tokens_scored"], 4)  # tokens 200, 201, 202, 12
        self.assertIsNotNone(credit["opsd_token_deltas"])
        self.assertTrue(any(
            "<source_oracle>" in str(m.get("content", ""))
            for prompt in renderer.rendered_prompts for m in prompt
        ))

        # 3. Non-spec_to_exec OPSD stays 100% intact (uses <mechanistic_trace>, NO <source_oracle>)
        renderer.rendered_prompts.clear()
        normal_task = {**task, "metadata": {"taskMode": "standard", "specToExec": False}}
        normal_turns = adapter.extract_turn_targets(messages, task=normal_task)
        self.assertEqual(len(normal_turns), 1)
        self.assertTrue(any(
            "<mechanistic_trace>" in str(m.get("content", "")) and "<source_oracle>" not in str(m.get("content", ""))
            for prompt in renderer.rendered_prompts for m in prompt
        ))

    def test_spec_to_exec_boost_difficulty_sampling_and_config_validation(self) -> None:
        self.assertIn("spec_to_exec_boost", DIFFICULTY_SAMPLING_DEFAULTS)
        cfg = load_config(overrides={
            "difficulty_sampling": {"enabled": True, "spec_to_exec_boost": 2.5},
        })
        self.assertEqual(cfg["difficulty_sampling"]["spec_to_exec_boost"], 2.5)

        with self.assertRaises(ValueError):
            load_config(overrides={
                "difficulty_sampling": {"enabled": True, "spec_to_exec_boost": 0.0},
            })

        spec_row = {
            "id": "r-spec",
            "task": {"language": "py", "metadata": {"taskMode": "spec_to_exec", "tier": 2}},
            "metadata": {"specToExec": True, "features": ["spec-to-exec"], "tier": 2},
        }
        plain_row = {
            "id": "r-plain",
            "task": {"language": "py", "metadata": {"tier": 2}},
            "metadata": {"features": [], "tier": 2},
        }
        w_spec = difficulty_weight(spec_row, cfg, {})
        w_plain = difficulty_weight(plain_row, cfg, {})
        self.assertAlmostEqual(w_spec, w_plain * 2.5, places=6)


class TestWave18GeneratedArtifactsZeroLeakage(unittest.TestCase):
    def test_specexecbench_v1_and_wave18_corpora_zero_leakage_and_quotas(self) -> None:
        sft_path = REPO_ROOT / "runs" / "wave18-spec-to-exec" / "sft.jsonl"
        rl_path = REPO_ROOT / "runs" / "wave18-spec-to-exec" / "rl.jsonl"
        bench_path = REPO_ROOT / "runs" / "spec-exec-bench-v1" / "benchmark.jsonl"
        if not (sft_path.is_file() and rl_path.is_file() and bench_path.is_file()):
            self.skipTest("Wave 18 generated JSONL artifacts not present in this checkout")

        sft_rows = [json.loads(line) for line in sft_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        rl_rows = [json.loads(line) for line in rl_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        bench_rows = [json.loads(line) for line in bench_path.read_text(encoding="utf-8").splitlines() if line.strip()]

        self.assertGreaterEqual(len(sft_rows), 800)
        self.assertGreaterEqual(len(rl_rows), 1000)
        self.assertGreaterEqual(len(bench_rows), 60)

        # Benchmark side-effectful rate >= 60% and multi-language + counterfactual pairs
        bench_ext = sum(1 for r in bench_rows if int(r["metadata"].get("externalCalls") or 0) > 0)
        self.assertGreaterEqual(bench_ext / len(bench_rows), 0.60)
        bench_langs = {r["language"] for r in bench_rows}
        self.assertTrue({"js", "ts", "py"}.issubset(bench_langs))

        # Strict family & sourceHash disjointness: SpecExecBench v1 vs sft.jsonl & rl.jsonl
        bench_fams = {r["family"] for r in bench_rows}
        bench_hashes = {r["sourceHash"] for r in bench_rows}
        sft_fams = {r["family"] for r in sft_rows}
        sft_hashes = {r["sourceHash"] for r in sft_rows}
        rl_train = [r for r in rl_rows if r.get("split") == "train"]
        rl_val = [r for r in rl_rows if r.get("split") == "validation"]
        self.assertGreater(len(rl_train), 0)
        self.assertGreater(len(rl_val), 0)

        rl_fams = {r["family"] for r in rl_rows}
        rl_hashes = {r["sourceHash"] for r in rl_rows}
        self.assertEqual(len(bench_fams & sft_fams), 0)
        self.assertEqual(len(bench_hashes & sft_hashes), 0)
        self.assertEqual(len(bench_fams & rl_fams), 0)
        self.assertEqual(len(bench_hashes & rl_hashes), 0)
        self.assertEqual(len({r["family"] for r in rl_train} & {r["family"] for r in rl_val}), 0)
        self.assertEqual(len({r["sourceHash"] for r in rl_train} & {r["sourceHash"] for r in rl_val}), 0)

        # 100% replay-verified & 100% anti-cheat family spec invariance + zero source leakage
        for r in bench_rows:
            self.assertTrue(r["metadata"].get("replayVerified"))
            self.assertTrue(is_spec_to_exec_row(r))
            self.assertTrue(is_real_oss_row(r))

        audit = audit_family_spec_invariance(bench_rows + sft_rows[:200] + rl_val)
        self.assertTrue(audit["passed"], msg=f"Anti-cheat invariance audit failed: {audit}")
        self.assertEqual(audit["naturalness_failure_count"], 0)


if __name__ == "__main__":
    unittest.main()
