"""Unit tests for `tools/enrich-wave30-39-traces.py` native runtime trace enrichment."""

from __future__ import annotations

import glob
import importlib.util
import json
from pathlib import Path
import sys
import unittest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = REPO_ROOT / "tools" / "enrich-wave30-39-traces.py"


def _load_enrich_module():
    spec = importlib.util.spec_from_file_location("enrich_wave30_39_traces", str(SCRIPT_PATH))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _find_sample_row(wave_glob: str, *, language: str, kind_substr: str) -> dict:
    for path in sorted(glob.glob(str(REPO_ROOT / "runs" / wave_glob / "train.jsonl"))):
        with open(path, "r", encoding="utf-8") as fh:
            for line in fh:
                row = json.loads(line)
                v = row.get("verifier") or {}
                t = row.get("task") or {}
                kind = str(v.get("kind") or ("bridge" if t else ""))
                lang = str(v.get("language") or t.get("language") or row.get("language") or "").lower()
                if kind_substr in kind and lang == language:
                    return row
    raise AssertionError(f"No train row found for {wave_glob} lang={language} kind={kind_substr}")


class EnrichWave30To39TracesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.mod = _load_enrich_module()

    def test_native_traces_across_six_languages(self) -> None:
        cases = [
            ("wave32-*", "python", "exec_json"),
            ("wave30b-*", "ruby", "exec_json"),
            ("wave31-*", "prolog", "exec_json"),
            ("wave30-*", "go", "exec_json"),
            ("wave31-*", "erlang", "exec_json"),
            ("wave33-*", "php", "bridge"),
        ]
        for wglob, lang, kind_sub in cases:
            row = _find_sample_row(wglob, language=lang, kind_substr=kind_sub)
            trace_text, event_count, err = self.mod.trace_single_row_native(row, timeout_s=6.0)
            with self.subTest(lang=lang, row_id=row["id"]):
                self.assertEqual(err, "", f"Unexpected tracer error for {lang} ({row['id']}): {err}")
                self.assertGreater(len(trace_text), 20, f"Trace too short for {lang}")
                self.assertLessEqual(len(trace_text), self.mod.MAX_TRACE_CHARS)
                self.assertGreater(event_count, 0)
                self.assertFalse(self.mod.is_boilerplate_thinking_stub(trace_text))
                self.assertFalse(self.mod.has_repetition_loop(trace_text, threshold=5))

    def test_boilerplate_repetition_and_leak_filters(self) -> None:
        stub = "Let's trace the real multi-file GO workspace step by step."
        self.assertTrue(self.mod.is_boilerplate_thinking_stub(stub))

        looping = "\n".join(["repeat line alpha"] * 6)
        self.assertTrue(self.mod.has_repetition_loop(looping, threshold=5))

        secret_json = '{"exit_code":0,"secret_answer":[101,202,303,404]}'
        cleaned, _cnt = self.mod.scrub_and_format_events(
            [
                "call parser.parse(input='abc')",
                f"ret main -> {secret_json}",
                "ret parser.parse -> 42",
            ],
            leak_strings=[secret_json],
        )
        self.assertNotIn(secret_json, cleaned)
        self.assertIn("parser.parse", cleaned)

    def test_zero_eval_contamination_in_sidecar_if_generated(self) -> None:
        eval_ids: set[str] = set()
        for ep in sorted(glob.glob(str(REPO_ROOT / "runs" / "wave3*" / "eval.jsonl"))):
            with open(ep, "r", encoding="utf-8") as fh:
                for line in fh:
                    s = line.strip()
                    if s:
                        eval_ids.add(str(json.loads(s)["id"]))
        self.assertGreater(len(eval_ids), 0)

        # Verify Source B loader firewall rejects eval IDs even if passed in train_ids
        sample_eval_id = next(iter(eval_ids))
        cots = self.mod.load_verified_passing_cots({sample_eval_id}, eval_ids)
        self.assertNotIn(sample_eval_id, cots)

        out_path = self.mod.DEFAULT_OUTPUT
        audit_path = self.mod.DEFAULT_AUDIT
        if out_path.is_file() and audit_path.is_file():
            audit = json.loads(audit_path.read_text(encoding="utf-8"))
            self.assertEqual(audit["hygiene"]["eval_contamination_count"], 0)
            self.assertEqual(audit["hygiene"]["boilerplate_stubs"], 0)
            with open(out_path, "r", encoding="utf-8") as fh:
                for line in fh:
                    rec = json.loads(line)
                    self.assertNotIn(rec["id"], eval_ids)
                    self.assertLessEqual(len(rec["trace"]), self.mod.MAX_TRACE_CHARS)
                    self.assertFalse(self.mod.is_boilerplate_thinking_stub(rec["trace"]))


if __name__ == "__main__":
    unittest.main()
