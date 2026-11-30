"""Tests for Wave 19: Targeted Bottleneck 8-Language Real-OSS `strace -f` Scaling Pack.

Verifies:
  1. Manifest & audit invariants (`>= 224` tasks, `>= 28`/lang across perl, lua, bash, c,
     wasm, awk, zig, rust; `>= 48` unique OSS repos and `>= 6`/lang; 100% `strace -f`
     chronological capture on non-WASM; 100% V8 2x + both `compact-ir` & `flat-wat` on WASM;
     100% live-bridge replay; 100% 65,536-token Inkling preflight including
     `expand_handover_sft_examples`; 0 required leaks).
  2. Complete real-OSS provenance (`oss_repo`, `oss_url`, `oss_commit`, `oss_license`, `oss_files`)
     on every task in `wave19-bottleneck-oss.jsonl`.
  3. Independent 0-leakage verification (`id`, `family`, `sourceHash`, `oss_repo`) against ALL
     7 frozen benchmarks + Wave 17A & Wave 17B train packs.
  4. Sample live-bridge replay across ALL 8 bottleneck languages (including `context.handover`
     compaction and `expand_handover_sft_examples` segment verification).
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import unittest

_REPO_ROOT = Path(__file__).resolve().parents[2]
_TOOLS_DIR = str(_REPO_ROOT / "tools")
if _TOOLS_DIR not in sys.path:
    sys.path.insert(0, _TOOLS_DIR)

from tinker_js.runner import Bridge, _step_action, expand_handover_sft_examples
from wave19_oss_lib import FROZEN_AND_WAVE17_REFS, extract_oss_repo

LANG_8 = ("perl", "lua", "bash", "c", "wasm", "awk", "zig", "rust")


def _find_wave19_dir() -> Path | None:
    cand = _REPO_ROOT / "runs" / "wave19-bottleneck-oss"
    if (cand / "manifest.json").is_file():
        return cand
    return None


def _load_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if s:
                rows.append(json.loads(s))
    return rows


class TestWave19BottleneckOss(unittest.TestCase):
    def test_manifest_and_audit_invariants(self) -> None:
        wdir = _find_wave19_dir()
        self.assertIsNotNone(wdir, "Wave 19 manifest.json must exist")
        assert wdir is not None

        manifest = json.loads((wdir / "manifest.json").read_text(encoding="utf-8"))
        self.assertGreaterEqual(manifest["totalTasks"], 224)
        self.assertGreaterEqual(manifest["uniqueOssRepos"], 48)
        self.assertGreaterEqual(manifest["uniquePairs"], 112)
        self.assertEqual(manifest["ossProvenanceComplete"], manifest["totalTasks"])
        self.assertEqual(manifest["straceChronologicalTasks"], manifest["nonWasmTasks"])
        self.assertEqual(manifest["straceChronologicalRate"], 1.0)
        self.assertEqual(manifest["wasmV8Verified2x"], manifest["wasmTasks"])
        self.assertGreater(manifest["wasmFormats"].get("compact-ir", 0), 0)
        self.assertGreater(manifest["wasmFormats"].get("flat-wat", 0), 0)
        self.assertGreaterEqual(manifest["handoverTasks"], 28)

        by_lang = manifest["byLanguage"]
        repos_per_lang = manifest["reposPerLanguage"]
        for lang in LANG_8:
            self.assertGreaterEqual(by_lang.get(lang, 0), 28, f"{lang} tasks < 28")
            self.assertGreaterEqual(repos_per_lang.get(lang, 0), 6, f"{lang} repos < 6")

        replay = manifest["liveBridgeReplay"]
        self.assertTrue(replay["bridgeHealth18of18"])
        self.assertEqual(replay["failed"], 0)
        self.assertEqual(replay["passed"], manifest["totalTasks"])

        inkling = manifest["inklingPreflight"]
        self.assertEqual(inkling["failed"], 0)
        self.assertEqual(inkling["passed"], manifest["totalTasks"])
        self.assertLessEqual(inkling["totalTokens"]["max"], 65536)
        self.assertLessEqual(inkling["expandedSegmentTokens"]["max"], 65536)
        self.assertGreater(inkling["expandedSegmentsChecked"], manifest["totalTasks"])

        self.assertEqual(manifest["zeroLeakageRequiredLeaks"], 0)

        audit_path = wdir / "audit.json"
        if audit_path.is_file():
            audit = json.loads(audit_path.read_text(encoding="utf-8"))
            self.assertEqual(audit["zeroLeakageAudit"]["requiredLeaks"], 0)

    def test_oss_provenance_and_zero_leakage_against_frozen_and_wave17(self) -> None:
        wdir = _find_wave19_dir()
        if wdir is None or not (wdir / "wave19-bottleneck-oss.jsonl").is_file():
            self.skipTest("wave19-bottleneck-oss.jsonl not present")
        rows = _load_jsonl(wdir / "wave19-bottleneck-oss.jsonl")
        self.assertGreaterEqual(len(rows), 224)

        my_ids: set[str] = set()
        my_fams: set[str] = set()
        my_sh: set[str] = set()
        my_repos: set[str] = set()
        repos_by_lang: dict[str, set[str]] = {}

        for row in rows:
            meta = row.get("metadata") or {}
            lang = str((row.get("task") or {}).get("language") or "")
            self.assertIn(lang, LANG_8)
            for req_key in ("oss_repo", "oss_url", "oss_commit", "oss_license", "oss_files"):
                self.assertTrue(meta.get(req_key), f"Missing {req_key} on {row.get('id')}")
            self.assertIn("/", str(meta["oss_repo"]))
            self.assertTrue(str(meta["oss_url"]).startswith("https://github.com/"))
            self.assertGreaterEqual(len(str(meta["oss_commit"])), 12)
            self.assertIsInstance(meta["oss_files"], list)
            self.assertGreater(len(meta["oss_files"]), 0)

            rid = str(row["id"])
            self.assertNotIn(rid, my_ids, f"Duplicate id: {rid}")
            my_ids.add(rid)
            my_fams.add(str(row["family"]))
            if row.get("sourceHash"):
                my_sh.add(str(row["sourceHash"]))
            rr = extract_oss_repo(row)
            my_repos.add(rr)
            repos_by_lang.setdefault(lang, set()).add(rr)

        for lang in LANG_8:
            self.assertGreaterEqual(len(repos_by_lang.get(lang, set())), 6)
        self.assertGreaterEqual(len(my_repos), 48)

        # Verify 0 overlap against all 7 frozen benchmarks + Wave 17A/17B
        for ref_path in FROZEN_AND_WAVE17_REFS:
            if not ref_path.is_file():
                continue
            with ref_path.open("r", encoding="utf-8") as fh:
                for line in fh:
                    s = line.strip()
                    if not s:
                        continue
                    rec = json.loads(s)
                    self.assertNotIn(str(rec.get("id") or ""), my_ids, f"id leak in {ref_path}")
                    self.assertNotIn(str(rec.get("family") or ""), my_fams, f"family leak in {ref_path}")
                    rsh = str(rec.get("sourceHash") or "")
                    if rsh:
                        self.assertNotIn(rsh, my_sh, f"sourceHash leak in {ref_path}")
                    rr = extract_oss_repo(rec)
                    if rr:
                        self.assertNotIn(rr, my_repos, f"oss_repo leak {rr} in {ref_path}")

    def test_sample_live_bridge_replay_across_all_8_languages(self) -> None:
        wdir = _find_wave19_dir()
        if wdir is None or not (wdir / "wave19-bottleneck-oss.jsonl").is_file():
            self.skipTest("wave19-bottleneck-oss.jsonl not present")
        rows = _load_jsonl(wdir / "wave19-bottleneck-oss.jsonl")

        # Pick 1 handover task + 1 standard task for each non-WASM language, and 1 compact-ir + 1 flat-wat for WASM
        samples: list[dict] = []
        for lang in LANG_8:
            lrows = [r for r in rows if (r.get("task") or {}).get("language") == lang]
            self.assertGreaterEqual(len(lrows), 28)
            if lang == "wasm":
                c_row = next(r for r in lrows if (r.get("task") or {}).get("format") == "compact-ir")
                f_row = next(r for r in lrows if (r.get("task") or {}).get("format") == "flat-wat")
                samples.extend([c_row, f_row])
            else:
                ho_row = next(r for r in lrows if (r.get("metadata") or {}).get("enableHandover"))
                std_row = next(r for r in lrows if not (r.get("metadata") or {}).get("enableHandover"))
                samples.extend([ho_row, std_row])

        handovers_seen = 0
        with Bridge(_REPO_ROOT, timeout=60) as bridge:
            for row in samples:
                task = row["task"]
                messages = row["messages"]
                segs = expand_handover_sft_examples(row)
                if (row.get("metadata") or {}).get("enableHandover"):
                    self.assertGreaterEqual(len(segs), 2, f"Handover row {row['id']} must expand into >=2 SFT segments")
                else:
                    self.assertEqual(len(segs), 1)

                started = bridge.request("start", task=task)
                sid = started["sessionId"]
                try:
                    pos = 0
                    done = False
                    grade = {}
                    while pos < len(messages):
                        msg = messages[pos]
                        if msg.get("role") != "assistant":
                            pos += 1
                            continue
                        expected_obs = []
                        look = pos + 1
                        while look < len(messages) and messages[look].get("role") == "tool":
                            expected_obs.append(messages[look])
                            look += 1
                        resp = bridge.request("step", sessionId=sid, action=_step_action(msg), generatedTokens=0)
                        actual_obs = resp.get("messages") or []
                        self.assertEqual(len(actual_obs), len(expected_obs), f"obs len mismatch on {row['id']} at {pos}")
                        for exp, act in zip(expected_obs, actual_obs):
                            self.assertEqual(exp.get("name"), act.get("name"))
                            self.assertEqual(exp.get("content"), act.get("content"))
                        if resp.get("compacted"):
                            handovers_seen += 1
                            comp_msgs = resp.get("compactedMessages") or []
                            self.assertEqual(messages[look], comp_msgs[-1])
                            look += 1
                        if resp.get("done"):
                            done = True
                            grade = resp.get("grade") or bridge.request("grade", sessionId=sid, totalGeneratedTokens=0)
                            self.assertEqual(look, len(messages))
                            break
                        pos = look
                    self.assertTrue(done and grade.get("success"), f"Replay failed for {row['id']}: {grade}")
                finally:
                    bridge.request("close", sessionId=sid)

        self.assertGreaterEqual(handovers_seen, 7)


if __name__ == "__main__":
    unittest.main()
