#!/usr/bin/env python3
"""Build Stage 5 Transpile Turn-1 `copy_from` Interactive SFT & Extra Reference Oracles.

Produces two zero-leakage, train-split-only artifacts:
  1. `runs/curriculum-v17/stage5_transpile_copyfrom_sft.jsonl`
     50–80 clean, strictly loop-free, LIVE-VERIFIED (`TransformRepoEnv` passed==True)
     multi-turn interactive `transpile` trajectories drawn exclusively from train-split
     tasks in `runs/curriculum-v17/stage5_consolidate/stage5_transpile_vloop.jsonl`:
       - Every trajectory with actionable `required_source_copies` executes `repo.edit`
         with `"copy_from"` ON TURN 1 (before writing target code), locking in required
         upstream notice copies (`dst://source-notices/LICENSE`, `dst://LICENSE`,
         `dst://source-notices/COPYING`, etc.) immediately.
       - Followed by clean batched `repo.read` calls with explicit `start_line`/`end_line`
         slices, modular bounded `repo.edit` code writes, `repo.run_test`, and a concise
         final text submission (no `<tool_call>`).
       - Uses concise structured `thinking` (never drafting full target files in thinking).
       - Applies `enhance_messages_prompts` cleanly and verifies 100% of rows render cleanly
         under `build_multimodal_sft_datums` (`max_ctx=65536`, `bad=0`, `loops=0`).
  2. `runs/curriculum-v17/stage5_transpile_extra_oracles.json`
     Train-split-ONLY enrichment JSON (does NOT mutate `stage5_reference_oracles.json`)
     covering the previously uncovered `transpile` train tasks (up to 31 of the 35 missing)
     using verified real-OSS reference target trees/artifacts already on disk under `runs/`
     (`reference_outline <= 2400` chars, zero eval leakage).
"""
from __future__ import annotations

import argparse
import base64
import collections
import concurrent.futures
import contextlib
import gzip
import importlib.util
import json
import os
import random
import re
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT / "training"), str(REPO_ROOT / "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from tinker_js.likelihood_opsd_rl import detect_repetition_loop, detect_token_repetition_loop  # noqa: E402
from tinker_js.multimodal_stage17 import build_multimodal_sft_datums  # noqa: E402
from tinker_js.prompt_standards import enhance_messages_prompts  # noqa: E402
from tinker_multimodal import repo_snapshot  # noqa: E402
from tinker_multimodal.multi_env import create_interactive_env  # noqa: E402

MANIFEST_PATH = REPO_ROOT / "tools/operator_portfolio/specialist-inputs.json"
VLOOP_TRANSPILE_PATH = REPO_ROOT / "runs/curriculum-v17/stage5_consolidate/stage5_transpile_vloop.jsonl"
EXISTING_ORACLES_PATH = REPO_ROOT / "runs/curriculum-v17/stage5_reference_oracles.json"
OUT_SFT_PATH = REPO_ROOT / "runs/curriculum-v17/stage5_transpile_copyfrom_sft.jsonl"
OUT_EXTRA_ORACLES_PATH = REPO_ROOT / "runs/curriculum-v17/stage5_transpile_extra_oracles.json"

HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
MAX_ASST_CHARS = 34000
MAX_EDIT_BATCH_CHARS = 22000
MAX_SINGLE_FILE_CHARS = 27000
MAX_TOTAL_CONV_CHARS = 175000
MAX_OUTLINE_CHARS = 2400
MAX_CTX = 65536
DEFAULT_MODEL = "thinkingmachines/Inkling-2-Mini:peft:65536:free"

COMMON_ID_SUFFIXES = (
    "/sft",
    "/reference",
    "/native-reference",
    "/native-precompile",
    "/reference-repair",
    "/interactive",
    "/interactive-reference",
    "/one_shot",
    "/incremental",
    "/public-fixtures",
    "-ref",
    "-verified",
)


# ---------------------------------------------------------------------------
# 1. Zero-Leakage Blocklist & Loop Checks
# ---------------------------------------------------------------------------


def _normalize_id_variants(raw_id: str) -> set[str]:
    out = {raw_id}
    cur = raw_id
    changed = True
    while changed:
        changed = False
        for suf in COMMON_ID_SUFFIXES:
            if cur.endswith(suf) and len(cur) > len(suf):
                cur = cur[: -len(suf)]
                out.add(cur)
                changed = True
    m = re.sub(r"/(bounded-native-window|reference-window|interactive-reference)(-\d+|/\d+)?$", "", raw_id)
    if m != raw_id:
        out.add(m)
    return out


def build_eval_blocklist() -> tuple[set[str], set[str]]:
    """Return (eval64_ids, full_eval_dev_heldout_blocklist)."""
    spec_mod = importlib.util.spec_from_file_location("eval_stage5_mod", REPO_ROOT / "tools/eval-stage5-operators.py")
    assert spec_mod and spec_mod.loader
    mod = importlib.util.module_from_spec(spec_mod)
    spec_mod.loader.exec_module(mod)

    eval64_tasks, leak_count = mod.load_held_panel(["transpile", "pseudo", "interpreter", "specialize"])
    if leak_count > 0:
        raise RuntimeError(f"eval-stage5-operators.py itself reported {leak_count} train/eval leaks")

    eval64_ids: set[str] = set()
    for t in eval64_tasks:
        for k in ("id", "task_id"):
            if t.get(k):
                eval64_ids.add(str(t[k]))

    blocklist: set[str] = set(eval64_ids)

    # All rows from every file in STAGE5_HELD_PANEL
    for items in mod.STAGE5_HELD_PANEL.values():
        for rel_path, _, _ in items:
            p = REPO_ROOT / rel_path
            if not p.is_file():
                continue
            for line in p.open(encoding="utf-8"):
                if not line.strip():
                    continue
                r = json.loads(line)
                for k in ("id", "task_id"):
                    if r.get(k):
                        blocklist.add(str(r[k]))

    # Scan all dev/held/heldout/eval/val/test JSONLs across specialist-inputs & transpile runs dirs
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    scan_dirs: set[Path] = set()
    for pools in manifest.get("specialists", {}).values():
        for items in pools.values():
            for it in items:
                p = REPO_ROOT / it["path"]
                scan_dirs.add(p.parent)
                if p.parent.parent != REPO_ROOT / "runs":
                    scan_dirs.add(p.parent.parent)
    extra_scan = (
        "runs/font-specialization",
        "runs/lm-mix-transfer",
        "runs/inkling-v17-stage5-flowchart-f3",
        "runs/markup-ports",
        "runs/markup-ports-release-1",
        "runs/sqlite-diffable-ports",
        "runs/wave53-native-closures",
        "runs/repo-transform-effects",
        "runs/mustache-course",
        "runs/mustache-course/release",
        "runs/whole-package-ports/semver",
        "runs/whole-package-ports/base58",
        "runs/whole-package-ports/jmespath",
        "runs/editorconfig-ports",
        "runs/cpython-stateful",
        "runs/dotenv-workload",
        "runs/bulk-ports/curriculum",
        "runs/unified-diff-ports",
        "runs/directed-native-ports",
        "runs/location-code-ports",
        "runs/rake-build",
        "runs/reference-oss-ports",
        "runs/reference-reciprocal-ports",
        "runs/reference-native-io",
        "runs/translation-toml-ladder",
    )
    for rel in extra_scan:
        scan_dirs.add(REPO_ROOT / rel)

    for d in sorted(scan_dirs):
        if not d.is_dir():
            continue
        for p in d.glob("*.jsonl"):
            low = p.name.lower()
            if any(tok in low for tok in ("dev", "held", "eval", "val", "test")):
                try:
                    for line in p.open(encoding="utf-8"):
                        if not line.strip():
                            continue
                        r = json.loads(line)
                        for k in ("id", "task_id"):
                            if r.get(k):
                                blocklist.add(str(r[k]))
                except Exception:
                    pass

    return eval64_ids, blocklist


def is_blocked_id(tid: str, blocklist: set[str]) -> bool:
    if not tid:
        return True
    if tid in blocklist:
        return True
    return any(v in blocklist for v in _normalize_id_variants(tid))


def is_blocked_row(row: dict[str, Any], blocklist: set[str]) -> bool:
    split = str(row.get("split") or "").strip().lower()
    if split and split not in ("train", "training"):
        return True
    for k in ("id", "task_id", "parent_task_id"):
        v = row.get(k)
        if v and is_blocked_id(str(v), blocklist):
            return True
    return False


def _assistant_texts(msg: dict[str, Any]) -> tuple[str, str]:
    c = msg.get("content")
    if isinstance(c, str):
        return "", c
    if isinstance(c, list):
        th: list[str] = []
        tx: list[str] = []
        for part in c:
            if isinstance(part, dict):
                if part.get("type") == "thinking" and part.get("thinking"):
                    th.append(str(part["thinking"]))
                elif part.get("type") == "text" and part.get("text"):
                    tx.append(str(part["text"]))
                elif "thinking" in part and part["thinking"]:
                    th.append(str(part["thinking"]))
                elif "text" in part and part["text"]:
                    tx.append(str(part["text"]))
        return "\n".join(th), "\n".join(tx)
    return "", str(c or "")


def _msg_char_len(msg: dict[str, Any]) -> int:
    c = msg.get("content", "")
    if isinstance(c, str):
        return len(c)
    return len(json.dumps(c, ensure_ascii=False))


def messages_have_loop(messages: list[dict[str, Any]]) -> bool:
    for m in messages:
        if m.get("role") != "assistant":
            continue
        th, tx = _assistant_texts(m)
        if th and bool(detect_repetition_loop(th).get("is_loop")):
            return True
        if tx and bool(detect_repetition_loop(tx).get("is_loop")):
            return True
        combined = f"{th}\n{tx}".strip()
        if combined and bool(detect_repetition_loop(combined).get("is_loop")):
            return True
    return False


def messages_stats(messages: list[dict[str, Any]]) -> tuple[int, int, int]:
    tot = 0
    max_a = 0
    n_a = 0
    for m in messages:
        ln = _msg_char_len(m)
        tot += ln
        if m.get("role") == "assistant":
            n_a += 1
            if ln > max_a:
                max_a = ln
    return tot, max_a, n_a


def clean_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    cleaned: list[dict[str, Any]] = []
    for m in messages:
        role = m.get("role")
        if role not in ("system", "user", "assistant", "tool", "tool_declare"):
            continue
        nm: dict[str, Any] = {"role": role, "content": m.get("content", "")}
        if m.get("name"):
            nm["name"] = m["name"]
        if m.get("tool_calls"):
            nm["tool_calls"] = m["tool_calls"]
        if "trainable" in m:
            nm["trainable"] = m["trainable"]
        cleaned.append(nm)
    return enhance_messages_prompts(cleaned)


# ---------------------------------------------------------------------------
# 2. Extended Train-Split-ONLY Transpile Reference Artifact Resolver
# ---------------------------------------------------------------------------


def _load_dir_files(root: Path) -> dict[str, bytes]:
    files: dict[str, bytes] = {}
    if not root.is_dir():
        return files
    for p in sorted(root.rglob("*")):
        if not p.is_file() or p.is_symlink():
            continue
        rel = p.relative_to(root).as_posix()
        if "__pycache__" in p.parts or rel.endswith(".pyc"):
            continue
        files[rel] = p.read_bytes()
    return files


def _extract_edit_files_from_messages(messages: list[dict[str, Any]]) -> dict[str, bytes]:
    files: dict[str, bytes] = {}
    for m in messages:
        if m.get("role") != "assistant":
            continue
        _, vis = _assistant_texts(m)
        for match in re.finditer(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", vis, flags=re.S):
            try:
                call = json.loads(match.group(1))
            except Exception:
                continue
            if call.get("name") != "repo.edit":
                continue
            args = call.get("arguments") or {}
            edits = args.get("edits")
            if not isinstance(edits, list):
                edits = [args] if isinstance(args, dict) else []
            for ed in edits:
                if not isinstance(ed, dict):
                    continue
                raw_f = ed.get("file") or ed.get("path")
                if not raw_f:
                    continue
                rel = str(raw_f).removeprefix("dst://").removeprefix("dst/")
                if isinstance(ed.get("content"), str):
                    files[rel] = ed["content"].encode("utf-8")
                elif "json_content" in ed:
                    files[rel] = (json.dumps(ed["json_content"], ensure_ascii=False) + "\n").encode("utf-8")
                elif isinstance(ed.get("content_base64"), str):
                    try:
                        files[rel] = base64.b64decode(ed["content_base64"])
                    except Exception:
                        pass
                elif isinstance(ed.get("old"), str) and isinstance(ed.get("new"), str) and rel in files:
                    try:
                        cur_text = files[rel].decode("utf-8")
                        if ed["old"] in cur_text:
                            count = 0 if ed.get("replace_all") else 1
                            new_text = cur_text.replace(ed["old"], ed["new"], -1 if count == 0 else 1)
                            files[rel] = new_text.encode("utf-8")
                    except UnicodeDecodeError:
                        pass
    return files


def _extract_patch_edits_from_messages(messages: list[dict[str, Any]]) -> list[dict[str, str]]:
    edits_out: list[dict[str, str]] = []
    for m in messages:
        if m.get("role") != "assistant":
            continue
        _, vis = _assistant_texts(m)
        for match in re.finditer(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", vis, flags=re.S):
            try:
                call = json.loads(match.group(1))
            except Exception:
                continue
            if call.get("name") != "repo.edit":
                continue
            args = call.get("arguments") or {}
            edits = args.get("edits") if isinstance(args.get("edits"), list) else [args]
            for ed in edits:
                if isinstance(ed, dict) and ed.get("file") and "old" in ed and "new" in ed:
                    edits_out.append({
                        "file": str(ed["file"]),
                        "old": str(ed["old"]),
                        "new": str(ed["new"]),
                    })
    return edits_out


class TranspileReferenceIndex:
    """Indexes verified train-split-ONLY target artifacts for all 187 Stage 5 transpile vloop tasks."""

    def __init__(self, blocklist: set[str]):
        self.blocklist = blocklist
        self.hash_to_store: dict[str, Path] = {}
        self.gz_blob_store: dict[str, bytes] = {}
        # task_id -> ("tree", tree_sha) | ("files", {rel: bytes}) | ("patches", [dict])
        self.by_task_id: dict[str, tuple[str, Any]] = {}
        self.priorities: dict[str, int] = {}
        self._build_index()

    def _record(self, tid: str, kind: str, payload: Any, *, priority: int = 1) -> None:
        if not tid or is_blocked_id(tid, self.blocklist):
            return
        cur_p = self.priorities.get(tid, -1)
        if priority < cur_p:
            return
        if priority == cur_p and tid in self.by_task_id:
            # Prefer tree over extracted files at same priority
            if self.by_task_id[tid][0] == "tree" and kind != "tree":
                return
        self.by_task_id[tid] = (kind, payload)
        self.priorities[tid] = priority

    def _index_store_dir(self, sd: Path) -> None:
        if not sd.is_dir() or "dev-artifacts" in sd.name:
            return
        try:
            for f in sd.iterdir():
                if f.is_file() and HEX64_RE.match(f.name):
                    self.hash_to_store.setdefault(f.name, sd)
        except OSError:
            pass

    def _load_tree_files(self, tree_sha: str) -> dict[str, bytes] | None:
        if tree_sha in self.hash_to_store:
            store = self.hash_to_store[tree_sha]
            with tempfile.TemporaryDirectory(prefix="s5tref_") as td:
                dst = Path(td) / "tree"
                try:
                    repo_snapshot.restore(dst, store, tree_sha)
                    files = _load_dir_files(dst)
                    if files:
                        return files
                except Exception:
                    pass
        if tree_sha in self.gz_blob_store:
            try:
                manifest = json.loads(self.gz_blob_store[tree_sha].decode("utf-8"))
                files: dict[str, bytes] = {}
                for entry in manifest:
                    if len(entry) >= 4 and entry[2] == "file":
                        bsha = entry[3]
                        if bsha in self.gz_blob_store:
                            files[str(entry[0])] = self.gz_blob_store[bsha]
                if files:
                    return files
            except Exception:
                pass
        return None

    def _build_index(self) -> None:
        manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        source_dirs: set[Path] = set()
        transpile_pools = manifest.get("specialists", {}).get("transpile", {})
        for items in transpile_pools.values():
            for it in items:
                p = REPO_ROOT / it["path"]
                source_dirs.add(p.parent)
                if p.parent.parent != REPO_ROOT / "runs":
                    source_dirs.add(p.parent.parent)

        # 1. Index repo_snapshot blob store dirs (strictly excluding dev-artifacts)
        for d in sorted(source_dirs):
            if not d.is_dir():
                continue
            for sub in [d] + [x for x in d.iterdir() if x.is_dir()]:
                if sub.name in ("artifacts", "train-artifacts", "objects", "blobs", "verified", "artifact"):
                    self._index_store_dir(sub)
                elif sub.is_dir() and sub.name not in (".git", "node_modules", "venv"):
                    for sub2 in sub.iterdir():
                        if sub2.is_dir() and sub2.name in ("artifacts", "train-artifacts", "objects", "blobs", "artifact"):
                            self._index_store_dir(sub2)

        # 2. Load directed-native-ports reference-artifacts.json.gz
        dnp_gz = REPO_ROOT / "runs/directed-native-ports/reference-artifacts.json.gz"
        if dnp_gz.is_file():
            try:
                raw_dict = json.loads(gzip.decompress(dnp_gz.read_bytes()))
                if isinstance(raw_dict, dict):
                    for k, v in raw_dict.items():
                        if isinstance(v, str):
                            self.gz_blob_store[k] = base64.b64decode(v)
            except Exception:
                pass

        # 3. Scan JSON report/registry/course/observed files for tree_sha256 mappings
        def walk_json(obj: Any) -> None:
            if isinstance(obj, dict):
                art = obj.get("artifact")
                if isinstance(art, dict) and art.get("tree_sha256"):
                    tsha = str(art["tree_sha256"])
                    if tsha in self.hash_to_store or tsha in self.gz_blob_store:
                        tid = obj.get("task_id") or obj.get("id")
                        if tid:
                            for v in _normalize_id_variants(str(tid)):
                                self._record(v, "tree", tsha, priority=3)
                for k, v in obj.items():
                    if isinstance(v, dict):
                        sub_art = v.get("artifact") if isinstance(v.get("artifact"), dict) else v
                        tsha = sub_art.get("tree_sha256") if isinstance(sub_art, dict) else None
                        if tsha and (tsha in self.hash_to_store or tsha in self.gz_blob_store):
                            if not any(tok in str(k).lower() for tok in ("/dev", "dev/", "_dev", "-dev")):
                                for var in _normalize_id_variants(str(k)):
                                    self._record(var, "tree", str(tsha), priority=3)
                        walk_json(v)
                    elif isinstance(v, list):
                        walk_json(v)
            elif isinstance(obj, list):
                for it in obj:
                    if isinstance(it, (dict, list)):
                        walk_json(it)

        json_names = (
            "report.json",
            "registry.json",
            "registry-entries.json",
            "course.json",
            "course-references.json",
            "audit.json",
            "directed-observed.json",
            "observed.json",
            "teacher-replay.json",
        )
        for d in sorted(source_dirs):
            if not d.is_dir():
                continue
            for fn in json_names:
                p = d / fn
                if p.is_file():
                    try:
                        walk_json(json.loads(p.read_text(encoding="utf-8")))
                    except Exception:
                        pass

        # 4. Scan train-only JSONL files in transpile dirs + stage5_transpile_ll.jsonl
        jsonl_files: list[Path] = []
        ll_p = REPO_ROOT / "runs/curriculum-v17/stage5_consolidate/stage5_transpile_ll.jsonl"
        if ll_p.is_file():
            jsonl_files.append(ll_p)
        for d in sorted(source_dirs):
            if not d.is_dir():
                continue
            for p in sorted(d.glob("*.jsonl")):
                low = p.name.lower()
                if any(tok in low for tok in ("dev", "held", "eval", "val", "test")):
                    continue
                jsonl_files.append(p)

        seen_jp: set[Path] = set()
        for jp in jsonl_files:
            rp = jp.resolve()
            if rp in seen_jp:
                continue
            seen_jp.add(rp)
            try:
                for line in jp.open(encoding="utf-8"):
                    if not line.strip():
                        continue
                    r = json.loads(line)
                    if is_blocked_row(r, self.blocklist):
                        continue
                    tids: set[str] = set()
                    for k in ("task_id", "id"):
                        if r.get(k):
                            tids |= _normalize_id_variants(str(r[k]))
                    if not tids:
                        continue
                    art = r.get("artifact")
                    tsha = art.get("tree_sha256") if isinstance(art, dict) else None
                    if tsha and (tsha in self.hash_to_store or tsha in self.gz_blob_store):
                        for t in tids:
                            self._record(t, "tree", str(tsha), priority=3)
                    msgs = r.get("messages")
                    if isinstance(msgs, list) and msgs:
                        extracted = _extract_edit_files_from_messages(msgs)
                        if extracted:
                            prio = 2 if jp.name in ("teacher.jsonl", "reference-train.jsonl") else 1
                            for t in tids:
                                self._record(t, "files", extracted, priority=prio)
            except Exception:
                pass

        # ------------------------------------------------------------------
        # 5. Targeted Train-Split-ONLY Resolvers for the 35 Uncovered Tasks
        # ------------------------------------------------------------------

        # 5a. Verified passing `runs/shell-write-feedback-check/sol/*/work` directories (train-only)
        sol_root = REPO_ROOT / "runs/shell-write-feedback-check/sol"
        if sol_root.is_dir():
            for sub in sorted(sol_root.iterdir()):
                if not sub.is_dir():
                    continue
                rp = sub / "row.private.json"
                res_p = sub / "result.json"
                work_d = sub / "work"
                if not (rp.is_file() and res_p.is_file() and work_d.is_dir()):
                    continue
                try:
                    row_meta = json.loads(rp.read_text(encoding="utf-8"))
                    res_meta = json.loads(res_p.read_text(encoding="utf-8"))
                except Exception:
                    continue
                if not res_meta.get("passed") or is_blocked_row(row_meta, self.blocklist):
                    continue
                files = _load_dir_files(work_d)
                if not files:
                    continue
                tids: set[str] = set()
                for k in ("task_id", "id"):
                    if row_meta.get(k):
                        tids |= _normalize_id_variants(str(row_meta[k]))
                # Also map performance/ aliases for verified w53-zlib-0 & upstream-toml-python-to-go
                extra_tids: set[str] = set()
                for t in tids:
                    if t in ("w53-zlib-0", "upstream-toml-python-to-go"):
                        extra_tids.add(f"performance/{t}")
                # Prefer compact verified sol work (priority=4) over larger upstream trees for mustache!
                for t in tids | extra_tids:
                    self._record(t, "files", files, priority=4)

        # 5b. Mustache train routes: `runs/mustache-course/implementations/<dst>` (priority=3)
        #     Strictly only for `mustache/<src>-to-<dst>/shared/train`!
        m_impl_root = REPO_ROOT / "runs/mustache-course/implementations"
        m_train_ports = REPO_ROOT / "runs/mustache-course/release/train-ports.jsonl"
        if m_impl_root.is_dir() and m_train_ports.is_file():
            impl_cache: dict[str, dict[str, bytes]] = {}
            for line in m_train_ports.open(encoding="utf-8"):
                if not line.strip():
                    continue
                r = json.loads(line)
                if is_blocked_row(r, self.blocklist):
                    continue
                tid = str(r.get("id") or "")
                m = re.match(r"^mustache/([^/]+)-to-([^/]+)/shared/train$", tid)
                if not m:
                    continue
                dst_impl = m.group(2)
                if dst_impl not in impl_cache:
                    impl_cache[dst_impl] = _load_dir_files(m_impl_root / dst_impl)
                if impl_cache[dst_impl]:
                    self._record(tid, "files", impl_cache[dst_impl], priority=3)

        # 5c. Mustache blind renderer module (`mustache/chevron-to-javascript/source-faithful/renderer-module/train`)
        m_blind = REPO_ROOT / "runs/mustache-course/blind-release/teacher.jsonl"
        if m_blind.is_file():
            for line in m_blind.open(encoding="utf-8"):
                if not line.strip():
                    continue
                r = json.loads(line)
                if is_blocked_row(r, self.blocklist):
                    continue
                extracted = _extract_edit_files_from_messages(r.get("messages") or [])
                if "engine/renderer.mjs" in extracted:
                    self._record(
                        "mustache/chevron-to-javascript/source-faithful/renderer-module/train",
                        "files",
                        extracted,
                        priority=3,
                    )
                    break

        # 5d. SQLite-diffable component train tasks (`sqlite-diffable/{dump,load,objects}/train`)
        sd_work = REPO_ROOT / "runs/sqlite-diffable-ports/teacher/work"
        if sd_work.is_dir():
            sd_files = _load_dir_files(sd_work)
            if sd_files:
                for comp in ("dump", "load", "objects"):
                    self._record(f"sqlite-diffable/{comp}/train", "files", sd_files, priority=3)
                self._record("sqlite-diffable/whole/wal-public/train", "files", sd_files, priority=3)

        # 5e. Repo-transform-effects train tasks (`repo-effect-urllib3`, `repo-effect-sqlitedict`)
        rte_art = REPO_ROOT / "runs/repo-transform-effects-replay/artifacts"
        rte_train = REPO_ROOT / "runs/repo-transform-effects-replay/train.jsonl"
        if rte_art.is_dir() and rte_train.is_file():
            self._index_store_dir(rte_art)
            for line in rte_train.open(encoding="utf-8"):
                if not line.strip():
                    continue
                r = json.loads(line)
                if is_blocked_row(r, self.blocklist):
                    continue
                tid = str(r.get("task_id") or r.get("id") or "")
                art = r.get("artifact") or {}
                tsha = art.get("tree_sha256")
                if tid and tsha and tsha in self.hash_to_store:
                    self._record(tid, "tree", str(tsha), priority=3)

        # 5f. Native markdown ports train tasks (`native-markdown-port/{markdown-it-py,markdown-it,kramdown,marked}`)
        #     Strictly train projects ONLY (never pulldown-cmark which is dev!).
        mp_train_projects = ("markdown-it-py", "markdown-it", "kramdown", "marked")
        mp_ga_root = REPO_ROOT / "runs/markup-ports/grader-artifacts"
        if mp_ga_root.is_dir():
            for proj in mp_train_projects:
                tid = f"native-markdown-port/{proj}"
                if is_blocked_id(tid, self.blocklist):
                    continue
                ra = mp_ga_root / proj / "repo-artifacts"
                if not ra.is_dir():
                    continue
                self._index_store_dir(ra)
                tree_sha = None
                for b in sorted(ra.iterdir()):
                    if not (b.is_file() and HEX64_RE.match(b.name)):
                        continue
                    try:
                        obj = json.loads(b.read_text(encoding="utf-8"))
                        if isinstance(obj, list) and obj and isinstance(obj[0], list) and len(obj[0]) >= 4:
                            tree_sha = b.name
                            break
                    except Exception:
                        pass
                if tree_sha:
                    self._record(tid, "tree", tree_sha, priority=3)

        # 5g. Attrs navigation bugfix (`attrs-add-generator-setattr`) patch edits
        attrs_teacher = REPO_ROOT / "runs/inkling-v17-stage5-attrs-navigation/teacher.jsonl"
        if attrs_teacher.is_file():
            for line in attrs_teacher.open(encoding="utf-8"):
                if not line.strip():
                    continue
                r = json.loads(line)
                if is_blocked_row(r, self.blocklist):
                    continue
                tid = str(r.get("task_id") or r.get("id") or "")
                patches = _extract_patch_edits_from_messages(r.get("messages") or [])
                if tid and patches:
                    self._record(tid, "patches", patches, priority=3)

    def resolve_task(self, row: dict[str, Any]) -> tuple[str, Any] | None:
        if is_blocked_row(row, self.blocklist):
            return None
        tid = str(row.get("id") or row.get("task_id") or "")
        for var in _normalize_id_variants(tid):
            hit = self.by_task_id.get(var)
            if hit is not None:
                kind, payload = hit
                if kind == "tree":
                    files = self._load_tree_files(payload)
                    if files:
                        return ("files", files)
                elif kind == "files":
                    return ("files", payload)
                elif kind == "patches":
                    return ("patches", payload)
        return None


# ---------------------------------------------------------------------------
# 3. Reference Oracle Outline Builder (<= 2400 chars per task)
# ---------------------------------------------------------------------------


def _summarize_code_file(rel: str, raw: bytes, budget: int) -> str:
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        return f"Binary {rel} ({len(raw)}B)"
    lines = text.splitlines()
    sigs = [
        ln.strip()
        for ln in lines
        if re.match(
            r"^(export\s+|module\.exports|def\s+|class\s+|func\s+|function\s+|const\s+\w+\s*=|static\s+|int\s+|void\s+|struct\s+|package\s+|module\s+)",
            ln.strip(),
        )
    ]
    header = f"File {rel} ({len(lines)}L, {len(raw)}B)"
    if sigs:
        sig_str = "; ".join(sigs[:10])[:360]
        header += f" | defs: {sig_str}"
    rem = budget - len(header) - 8
    if rem > 120:
        snippet = text[:rem]
        if len(text) > rem:
            snippet = snippet[: rem - 3] + "..."
        return f"{header}\n{snippet}"
    return header[:budget]


def build_reference_outline(row: dict[str, Any], resolved: tuple[str, Any]) -> dict[str, Any]:
    """Build compact <=2400-char reference oracle entry matching stage5_reference_oracles.json schema."""
    ver = row.get("verifier") or {}
    tc = ver.get("target_contract") or {}
    req_copies_map = ver.get("required_source_copies") or {}
    required_copies = [
        {"file": f"dst://{dst}", "copy_from": f"src://{src}"}
        for dst, src in sorted(req_copies_map.items())
    ]
    edit_files = ver.get("target_edit_files") or []
    kind, payload = resolved
    lang = str(tc.get("language") or row.get("language") or "")

    if kind == "patches":
        patches: list[dict[str, str]] = payload
        target_files = sorted({p["file"] for p in patches})
        lines = [f"op=transpile lang={lang} kind={ver.get('kind')} edited_files={target_files}"]
        for p in patches:
            lines.append(f"--- PATCH {p['file']} ---")
            lines.append("NEW:\n" + p["new"].strip())
        outline = "\n".join(lines)
        if len(outline) > MAX_OUTLINE_CHARS:
            outline = outline[: MAX_OUTLINE_CHARS - 3] + "..."
        return {
            "operator": "transpile",
            "target_files": target_files,
            "required_copies": required_copies,
            "reference_outline": outline,
        }

    files: dict[str, bytes] = payload
    # Include required_source_copies destinations in target_files list for clarity
    all_target_files = sorted(set(files.keys()) | set(req_copies_map.keys()))
    entry = str(tc.get("entry") or "")

    priority: list[str] = []
    for f in edit_files:
        if f in files and f not in priority:
            priority.append(f)
    if entry and entry in files and entry not in priority:
        priority.append(entry)
    for f in sorted(files.keys()):
        if f not in priority and not any(tok in f.upper() for tok in ("LICENSE", "NOTICE", "COPYING")):
            priority.append(f)
    for f in sorted(files.keys()):
        if f not in priority:
            priority.append(f)

    header_lines = [
        f"op=transpile lang={lang} entry={entry or (priority[0] if priority else '?')} files={len(all_target_files)}",
    ]
    if edit_files:
        header_lines.append(f"target_edit_files={edit_files}")
    if required_copies:
        header_lines.append(f"required_copies={required_copies}")
    if len(all_target_files) > 1:
        header_lines.append(f"all_files={all_target_files[:20]}")

    header = "\n".join(header_lines)
    remaining = MAX_OUTLINE_CHARS - len(header) - 2
    sections: list[str] = [header]

    top_files = priority[:3]
    for idx, rel in enumerate(top_files):
        if remaining < 120:
            break
        share = remaining if idx == len(top_files) - 1 else max(300, remaining // (len(top_files) - idx))
        sec = _summarize_code_file(rel, files[rel], share)
        sections.append(sec)
        remaining -= len(sec) + 2

    outline = "\n\n".join(sections)
    if len(outline) > MAX_OUTLINE_CHARS:
        outline = outline[: MAX_OUTLINE_CHARS - 3] + "..."
    return {
        "operator": "transpile",
        "target_files": all_target_files,
        "required_copies": required_copies,
        "reference_outline": outline,
    }


# ---------------------------------------------------------------------------
# 4. Turn-1 `copy_from` + Live-Verified Interactive Trajectory Synthesis
# ---------------------------------------------------------------------------


def _format_tool_call(name: str, arguments: dict[str, Any]) -> str:
    return (
        "<tool_call>\n"
        + json.dumps({"name": name, "arguments": arguments}, ensure_ascii=False, separators=(",", ":"))
        + "\n</tool_call>"
    )


def _select_range_reads(ws_src: Path, ws_dst: Path, target_edit_files: list[str]) -> list[dict[str, Any]]:
    """Select up to 5 compact, high-signal source/starter reads using explicit start_line/end_line slices."""
    src_files = sorted(
        p.relative_to(ws_src).as_posix()
        for p in ws_src.rglob("*")
        if p.is_file() and not p.is_symlink()
    )
    # Prioritize entry/source code files over notices, docs, and binaries
    code_first = [
        f
        for f in src_files
        if not any(tok in f.upper() for tok in ("LICENSE", "NOTICE", "COPYING", "CHANGELOG", "README"))
        and not f.endswith((".png", ".jpg", ".ttf", ".otf", ".woff", ".woff2", ".bin", ".gz", ".tar", ".lock"))
    ]
    # Put top-level entry / main / index / lib files first
    code_first.sort(key=lambda f: (0 if ("main" in f.lower() or "cli" in f.lower() or "index" in f.lower()) else 1, f.count("/"), f))
    chosen_src = (code_first or src_files)[:4]

    reqs: list[dict[str, Any]] = []
    for rel in chosen_src:
        fp = ws_src / rel
        try:
            text = fp.read_text(encoding="utf-8", errors="replace")
            n_lines = max(1, len(text.splitlines()))
        except OSError:
            n_lines = 80
        end_line = min(n_lines, 90)
        reqs.append({
            "path": f"src://{rel}",
            "mode": "range",
            "start_line": 1,
            "end_line": end_line,
            "maxBytes": 2800,
        })

    for rel in target_edit_files[:2]:
        dfp = ws_dst / rel
        if dfp.is_file() and dfp.stat().st_size > 0 and len(reqs) < 5:
            try:
                n_lines = max(1, len(dfp.read_text(encoding="utf-8", errors="replace").splitlines()))
            except OSError:
                n_lines = 80
            reqs.append({
                "path": f"dst://{rel}",
                "mode": "range",
                "start_line": 1,
                "end_line": min(n_lines, 90),
                "maxBytes": 2400,
            })
    return reqs


def _partition_edit_ops(
    ws_src: Path,
    ws_dst: Path,
    ref_files: dict[str, bytes],
    required_source_copies: dict[str, str],
    target_edit_files: list[str] | None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]] | None:
    """Return (copy_from_ops, code_edit_ops) or None if unrepresentable within size limits."""
    allowed = set(target_edit_files) if target_edit_files else None

    src_by_path: dict[str, bytes] = {}
    src_by_bytes: dict[bytes, str] = {}
    for p in sorted(ws_src.rglob("*")):
        if p.is_file() and not p.is_symlink():
            rel = p.relative_to(ws_src).as_posix()
            raw = p.read_bytes()
            src_by_path[rel] = raw
            src_by_bytes.setdefault(raw, rel)

    copy_ops: list[dict[str, Any]] = []
    code_ops: list[dict[str, Any]] = []
    handled: set[str] = set()

    # 1. Explicit required_source_copies ALWAYS go into Turn-1 copy_ops (when allowed & not already identical in starter)
    for dst_rel, src_rel in sorted(required_source_copies.items()):
        if allowed is not None and dst_rel not in allowed:
            continue
        src_fp = ws_src / src_rel
        dst_fp = ws_dst / dst_rel
        if src_fp.is_file() and dst_fp.is_file() and dst_fp.read_bytes() == src_fp.read_bytes():
            handled.add(dst_rel)
            continue
        copy_ops.append({"file": f"dst://{dst_rel}", "copy_from": f"src://{src_rel}"})
        handled.add(dst_rel)

    # 2. Remaining target files (order: manifests/configs -> helper modules -> entry file)
    def _sort_key(rel: str) -> tuple[int, str]:
        low = rel.lower()
        if low.endswith(("go.mod", "package.json", "cargo.toml", "pyproject.toml")):
            return (0, rel)
        if any(tok in rel.upper() for tok in ("LICENSE", "NOTICE", "COPYING")):
            return (1, rel)
        if "main" in low or "cli" in low:
            return (3, rel)
        return (2, rel)

    for rel in sorted(ref_files.keys(), key=_sort_key):
        if rel in handled:
            continue
        if allowed is not None and rel not in allowed:
            continue
        raw = ref_files[rel]
        starter_fp = ws_dst / rel
        if starter_fp.is_file() and starter_fp.read_bytes() == raw:
            continue

        # Notice/identical source asset -> copy_from!
        if rel in src_by_path and src_by_path[rel] == raw:
            if any(tok in rel.upper() for tok in ("LICENSE", "NOTICE", "COPYING")):
                copy_ops.append({"file": f"dst://{rel}", "copy_from": f"src://{rel}"})
            else:
                code_ops.append({"file": f"dst://{rel}", "copy_from": f"src://{rel}"})
            handled.add(rel)
            continue
        if any(tok in rel.upper() for tok in ("LICENSE", "NOTICE", "COPYING")) and raw in src_by_bytes:
            copy_ops.append({"file": f"dst://{rel}", "copy_from": f"src://{src_by_bytes[raw]}"})
            handled.add(rel)
            continue

        # Prefer json_content for JSON files
        if rel.endswith(".json"):
            try:
                parsed = json.loads(raw.decode("utf-8"))
                op = {"file": f"dst://{rel}", "json_content": parsed}
                if len(json.dumps(op, ensure_ascii=False, separators=(",", ":"))) > MAX_SINGLE_FILE_CHARS:
                    return None
                code_ops.append(op)
                handled.add(rel)
                continue
            except Exception:
                pass

        try:
            text = raw.decode("utf-8")
            op = {"file": f"dst://{rel}", "content": text}
            if len(json.dumps(op, ensure_ascii=False, separators=(",", ":"))) > MAX_SINGLE_FILE_CHARS:
                return None
            code_ops.append(op)
        except UnicodeDecodeError:
            b64 = base64.b64encode(raw).decode("ascii")
            op = {"file": f"dst://{rel}", "content_base64": b64}
            if len(json.dumps(op, ensure_ascii=False, separators=(",", ":"))) > MAX_SINGLE_FILE_CHARS:
                return None
            code_ops.append(op)
        handled.add(rel)

    if not copy_ops and not code_ops:
        return None
    return copy_ops, code_ops


def _chunk_edit_ops(ops: list[dict[str, Any]], max_batch_chars: int = MAX_EDIT_BATCH_CHARS) -> list[list[dict[str, Any]]]:
    batches: list[list[dict[str, Any]]] = []
    cur: list[dict[str, Any]] = []
    cur_len = 0
    for op in ops:
        op_len = len(json.dumps(op, ensure_ascii=False, separators=(",", ":"))) + 4
        if cur and (cur_len + op_len > max_batch_chars or len(cur) >= 10):
            batches.append(cur)
            cur = [op]
            cur_len = op_len
        else:
            cur.append(op)
            cur_len += op_len
    if cur:
        batches.append(cur)
    return batches


def synthesize_transpile_trajectory(
    task_row: dict[str, Any],
    ref_files: dict[str, bytes],
    source_tag: str,
) -> dict[str, Any] | None:
    """Synthesize and LIVE-VERIFY (`TransformRepoEnv` passed==True) a Turn-1 copy_from trajectory."""
    tid = str(task_row.get("id") or task_row.get("task_id") or "")
    ver = task_row.get("verifier") or {}
    if ver.get("kind") != "repo_transform_cli":
        return None
    tc = ver.get("target_contract") or {}
    lang = str(tc.get("language") or task_row.get("language") or "target")
    entry = str(tc.get("entry") or "main")
    req_copies = ver.get("required_source_copies") or {}
    target_edit_files = ver.get("target_edit_files")

    try:
        with tempfile.TemporaryDirectory(prefix="s5tcf_") as td:
            env_obj = create_interactive_env(
                task_row,
                artifact_dir=Path(td),
                max_turns=18,
                obs_role="tool",
            )
            ctx = env_obj if hasattr(env_obj, "__enter__") else contextlib.nullcontext(env_obj)
            with ctx as env:
                ws_root = env._require_ws()
                ws_src = ws_root / "src"
                ws_dst = ws_root / "dst"

                part = _partition_edit_ops(ws_src, ws_dst, ref_files, req_copies, target_edit_files)
                if part is None:
                    return None
                copy_ops, code_ops = part
                code_batches = _chunk_edit_ops(code_ops)
                if len(code_batches) > 10:
                    return None

                turn1_copy_from = False

                # TURN 1 (when required_source_copies are actionable): execute repo.edit copy_from FIRST!
                if copy_ops:
                    copy_desc = ", ".join(f"{o['file']} <- {o['copy_from']}" for o in copy_ops)
                    think_t1 = (
                        f"Plan:\n"
                        f"1. Stage the required upstream notice copies immediately via `repo.edit` `copy_from` ({copy_desc}) so compliance is guaranteed before coding.\n"
                        f"2. Read the key source files in `src://` with bounded `start_line`/`end_line` slices.\n"
                        f"3. Implement the {lang} target modules (`dst://{entry}`), verify via `repo.run_test`, and submit concisely."
                    )
                    sc = env.step(_format_tool_call("repo.edit", {"edits": copy_ops}), thinking=think_t1)
                    if not (sc.tool_result and sc.tool_result.get("ok")):
                        return None
                    turn1_copy_from = True

                # TURN 2 (or TURN 1 if no copy_ops): batched repo.read with explicit start_line/end_line
                read_reqs = _select_range_reads(ws_src, ws_dst, target_edit_files or [])
                if read_reqs:
                    read_paths = [r["path"] for r in read_reqs]
                    if turn1_copy_from:
                        think_read = (
                            f"Notice copies are staged in `dst://`. Now inspect key source slices with bounded line ranges "
                            f"({', '.join(read_paths)}) to confirm the CLI contract, parser/algorithm edge cases, and module layout before writing {lang} code."
                        )
                    else:
                        think_read = (
                            f"Plan:\n"
                            f"1. Inspect the core `src://` files with bounded `start_line`/`end_line` slices ({', '.join(read_paths)}).\n"
                            f"2. Write modular {lang} target files (`dst://{entry}`) via `repo.edit`, verify with `repo.run_test`, and submit concisely."
                        )
                    read_call = (
                        _format_tool_call("repo.read", {"requests": read_reqs})
                        if len(read_reqs) > 1
                        else _format_tool_call("repo.read", read_reqs[0])
                    )
                    sr = env.step(read_call, thinking=think_read)
                    if not sr.is_tool_call:
                        return None

                # TURNS 3..k: modular bounded repo.edit code writes (NEVER drafting full files in thinking!)
                for b_idx, batch in enumerate(code_batches, start=1):
                    fnames = [str(o.get("file") or "") for o in batch]
                    shown = ", ".join(fnames[:5]) + ("..." if len(fnames) > 5 else "")
                    notes: list[str] = []
                    if any("json_content" in o for o in batch):
                        notes.append("using `json_content` for JSON files")
                    if any("copy_from" in o for o in batch):
                        notes.append("copying unchanged source assets via `copy_from`")
                    note_str = f" ({'; '.join(notes)})" if notes else ""
                    think_edit = (
                        f"Write modular {lang} implementation batch {b_idx}/{len(code_batches)} directly to `dst://` "
                        f"({shown}){note_str}."
                    )
                    se = env.step(_format_tool_call("repo.edit", {"edits": batch}), thinking=think_edit)
                    if not (se.tool_result and se.tool_result.get("ok")):
                        return None

                # TURN k+1: repo.run_test
                st = env.step(
                    _format_tool_call("repo.run_test", {}),
                    thinking=f"Run `repo.run_test` to build `dst://{entry}` and verify all public CLI cases"
                    + (" and required upstream notice copies." if copy_ops else "."),
                )
                if not (st.tool_result and st.tool_result.get("passed")):
                    return None

                # TURN k+2: concise final text submit (NO <tool_call>)
                notice_note = " and required upstream notice copies" if copy_ops else ""
                sf = env.step(
                    f"Public verification passed for all cases{notice_note}. Submitting the verified {lang} target workspace (`dst://{entry}`).",
                    thinking=f"All public tests{notice_note} passed. Submit concisely with no further tool calls.",
                )
                if not (sf.done and sf.passed):
                    return None

                msgs = clean_messages(env.messages)
                tot_c, max_a, n_a = messages_stats(msgs)
                if n_a < 3 or max_a > MAX_ASST_CHARS or tot_c > MAX_TOTAL_CONV_CHARS:
                    return None
                if messages_have_loop(msgs):
                    return None

                # Double-check thinking conciseness & Turn-1 copy_from invariant
                asst_msgs = [m for m in msgs if m.get("role") == "assistant"]
                if turn1_copy_from:
                    t1_vis = _assistant_texts(asst_msgs[0])[1]
                    if '"name":"repo.edit"' not in t1_vis or '"copy_from"' not in t1_vis:
                        return None
                for am in asst_msgs:
                    th, _ = _assistant_texts(am)
                    if len(th) > 1000:
                        return None

                return {
                    "id": f"s5_tcf::synth::transpile::{tid}",
                    "task_id": tid,
                    "split": "train",
                    "operator": "transpile",
                    "source_bucket": source_tag,
                    "track": str(task_row.get("track") or source_tag),
                    "language": lang,
                    "oss_repo": task_row.get("oss_repo"),
                    "has_required_source_copies": bool(req_copies),
                    "has_turn1_copy_from": turn1_copy_from,
                    "n_assistant_turns": n_a,
                    "verified_live": True,
                    "messages": msgs,
                }
    except Exception:
        return None


def _worker_synth(args: tuple[dict[str, Any], dict[str, bytes], str]) -> dict[str, Any] | None:
    row, ref_files, tag = args
    return synthesize_transpile_trajectory(row, ref_files, tag)


# ---------------------------------------------------------------------------
# 5. Balanced Candidate Selection (50–80 Live-Verified Trajectories)
# ---------------------------------------------------------------------------


def _task_family(tid: str) -> str:
    if tid.startswith("whole-package/"):
        parts = tid.split("/")
        return f"whole-package/{parts[1]}" if len(parts) > 1 else "whole-package"
    if tid.startswith("mustache/"):
        return "mustache"
    if tid.startswith("editorconfig/"):
        return "editorconfig"
    if tid.startswith("cpython-"):
        return "cpython"
    if tid.startswith("python-dotenv"):
        return "dotenv"
    if tid.startswith("ruby-rake"):
        return "rake"
    if tid.startswith("sqlite-diffable"):
        return "sqlite-diffable"
    if tid.startswith("reference-oss-ports/"):
        return "reference-oss-ports"
    if tid.startswith("location-code/"):
        return "location-code"
    if tid.startswith("bulk-ports/"):
        return "bulk-ports"
    if tid.startswith("w53-") or tid.startswith("performance/"):
        return "w53-native"
    return tid.split("/")[0]


def select_candidates(
    vloop_rows: list[dict[str, Any]],
    ref_index: TranspileReferenceIndex,
    blocklist: set[str],
) -> list[tuple[dict[str, Any], dict[str, bytes], str, bool]]:
    """Select compact, diverse train-split transpile candidates prioritizing actionable required_source_copies."""
    actionable_by_fam: dict[str, list[tuple[dict[str, Any], dict[str, bytes], str, bool]]] = collections.defaultdict(list)
    non_copy_cands: list[tuple[dict[str, Any], dict[str, bytes], str, bool]] = []

    for r in vloop_rows:
        if is_blocked_row(r, blocklist):
            continue
        ver = r.get("verifier") or {}
        if ver.get("kind") != "repo_transform_cli":
            continue
        tid = str(r.get("id") or r.get("task_id") or "")
        res = ref_index.resolve_task(r)
        if res is None or res[0] != "files":
            continue
        files: dict[str, bytes] = res[1]
        tef = ver.get("target_edit_files")
        allowed = set(tef) if tef else None
        eff_files = {k: v for k, v in files.items() if allowed is None or k in allowed}
        if not eff_files:
            continue
        max_b = max(len(v) for v in eff_files.values())
        tot_b = sum(len(v) for v in eff_files.values())
        if max_b > MAX_SINGLE_FILE_CHARS - 2000 or tot_b > 110000:
            continue

        rc = ver.get("required_source_copies") or {}
        starter = ver.get("target_starter_files") or {}
        editable_rc = {d: s for d, s in rc.items() if (allowed is None or d in allowed) and d not in starter}
        fam = _task_family(tid)
        tag = f"synth_transpile_{fam.replace('/', '_')}"

        if editable_rc:
            actionable_by_fam[fam].append((r, files, tag, True))
        elif not rc:
            non_copy_cands.append((r, files, tag, False))

    # Deterministic family-balanced selection targeting ~90 candidates so after live verification
    # and render/loop gating we can pick a crisp, balanced 65–76 row set (inside 50–80).
    fam_caps = {
        "whole-package/base58": 12,
        "whole-package/semver": 12,
        "whole-package/jmespath": 12,
        "mustache": 16,
        "editorconfig": 10,
        "cpython": 4,
        "dotenv": 4,
        "rake": 4,
        "sqlite-diffable": 4,
        "reference-oss-ports": 16,
        "location-code": 10,
    }
    ordered_fams = list(fam_caps.keys()) + sorted(k for k in actionable_by_fam if k not in fam_caps)

    selected: list[tuple[dict[str, Any], dict[str, bytes], str, bool]] = []
    for fam in ordered_fams:
        items = actionable_by_fam.get(fam, [])
        # Round-robin across target languages within each family (compact-first per language)
        by_lang: dict[str, list[tuple[dict[str, Any], dict[str, bytes], str, bool]]] = collections.defaultdict(list)
        for it in items:
            lang = str(((it[0].get("verifier") or {}).get("target_contract") or {}).get("language") or it[0].get("language") or "")
            by_lang[lang].append(it)
        for lg in by_lang:
            by_lang[lg].sort(key=lambda x: (sum(len(v) for v in x[1].values()), str(x[0].get("id"))))
        cap = fam_caps.get(fam, 8)
        fam_picked: list[tuple[dict[str, Any], dict[str, bytes], str, bool]] = []
        langs = sorted(by_lang.keys())
        while len(fam_picked) < cap:
            prog = False
            for lg in langs:
                if by_lang[lg]:
                    fam_picked.append(by_lang[lg].pop(0))
                    prog = True
                    if len(fam_picked) >= cap:
                        break
            if not prog:
                break
        selected.extend(fam_picked)

    # Add up to 10 compact non-copy_from candidates so the model also sees clean non-copy_from turns
    non_copy_cands.sort(key=lambda x: (sum(len(v) for v in x[1].values()), str(x[0].get("id"))))
    # Prefer diverse families among non-copy_from
    nc_by_fam: dict[str, list[tuple[dict[str, Any], dict[str, bytes], str, bool]]] = collections.defaultdict(list)
    for item in non_copy_cands:
        nc_by_fam[_task_family(str(item[0].get("id")))].append(item)
    nc_picked: list[tuple[dict[str, Any], dict[str, bytes], str, bool]] = []
    nc_fams = sorted(nc_by_fam.keys())
    while len(nc_picked) < 10:
        prog = False
        for f in nc_fams:
            if nc_by_fam[f]:
                nc_picked.append(nc_by_fam[f].pop(0))
                prog = True
                if len(nc_picked) >= 10:
                    break
        if not prog:
            break
    selected.extend(nc_picked)
    return selected


# ---------------------------------------------------------------------------
# 6. Renderer & Loop Verification (`build_multimodal_sft_datums`)
# ---------------------------------------------------------------------------


def verify_rendered_dataset(
    rows: list[dict[str, Any]],
    eval64_ids: set[str],
    blocklist: set[str],
    model: str = DEFAULT_MODEL,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    from tinker_cookbook import model_info, renderers, tokenizer_utils
    from tinker_cookbook.renderers import TrainOnWhat

    tokenizer = tokenizer_utils.get_tokenizer(model)
    renderer = renderers.get_renderer(model_info.get_recommended_renderer_name(model), tokenizer)

    kept: list[dict[str, Any]] = []
    bad_rows: list[str] = []
    loop_rows: list[str] = []
    tok_lens: list[int] = []
    eval64_leaks = 0
    blocklist_leaks = 0

    for row in rows:
        for k in ("id", "task_id"):
            v = row.get(k)
            if v:
                s = str(v)
                if s in eval64_ids or any(var in eval64_ids for var in _normalize_id_variants(s)):
                    eval64_leaks += 1
                if s in blocklist or any(var in blocklist for var in _normalize_id_variants(s)):
                    blocklist_leaks += 1

        if messages_have_loop(row["messages"]):
            loop_rows.append(str(row.get("id")))
            continue

        has_tok_loop = False
        for m in row["messages"]:
            if m.get("role") != "assistant":
                continue
            th, vis = _assistant_texts(m)
            if th:
                th_toks = tokenizer.encode(th)
                if len(th_toks) >= 64 and detect_token_repetition_loop(th_toks, min_repeats=4)[0]:
                    has_tok_loop = True
                    break
            if vis:
                vis_toks = tokenizer.encode(vis)
                rep_thresh = 8 if ('"name":"repo.edit"' in vis or '"name": "repo.edit"' in vis) else 4
                if len(vis_toks) >= 120 and detect_token_repetition_loop(vis_toks, min_repeats=rep_thresh)[0]:
                    has_tok_loop = True
                    break
        if has_tok_loop:
            loop_rows.append(str(row.get("id")))
            continue

        try:
            datums, max_len = build_multimodal_sft_datums(
                renderer,
                TrainOnWhat.CUSTOMIZED,
                row,
                effort=0.5,
                max_ctx=MAX_CTX,
                repo_root=REPO_ROOT,
            )
            if not datums or max_len > MAX_CTX:
                bad_rows.append(f"{row.get('id')}:len={max_len}")
                continue
            zero_w = False
            for d in datums:
                weights = d.loss_fn_inputs["weights"].data
                if not any(float(w) > 0.0 for w in weights):
                    bad_rows.append(f"{row.get('id')}:zero_weights")
                    zero_w = True
                    break
            if zero_w:
                continue
            tok_lens.append(max_len)
            kept.append(row)
        except Exception as exc:
            bad_rows.append(f"{row.get('id')}:{exc}")

    tok_lens.sort()
    report = {
        "input_rows": len(rows),
        "kept_rows": len(kept),
        "bad_count": len(bad_rows),
        "bad_samples": bad_rows[:10],
        "loop_count": len(loop_rows),
        "loop_samples": loop_rows[:10],
        "eval64_leaks": eval64_leaks,
        "blocklist_leaks": blocklist_leaks,
        "max_ctx": MAX_CTX,
        "tokens_min": tok_lens[0] if tok_lens else 0,
        "tokens_median": tok_lens[len(tok_lens) // 2] if tok_lens else 0,
        "tokens_p95": tok_lens[int(0.95 * (len(tok_lens) - 1))] if tok_lens else 0,
        "tokens_max": tok_lens[-1] if tok_lens else 0,
    }
    return kept, report


def _select_final_balanced_subset(rows: list[dict[str, Any]], max_rows: int = 76) -> list[dict[str, Any]]:
    """Keep a diverse, balanced 50–80 row subset prioritizing Turn-1 copy_from across all transpile families."""
    if len(rows) <= max_rows:
        return rows
    t1_copy = [r for r in rows if r.get("has_turn1_copy_from")]
    non_copy = [r for r in rows if not r.get("has_turn1_copy_from")]

    # Reserve up to 6 clean non-copy_from demos, fill rest (~70) with balanced Turn-1 copy_from across families
    non_copy_keep = non_copy[: min(6, len(non_copy))]
    copy_budget = max_rows - len(non_copy_keep)

    by_fam: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for r in t1_copy:
        by_fam[_task_family(str(r["task_id"]))].append(r)

    # Priority families matching held-out eval domains first, then round-robin
    priority_fams = [
        "whole-package/base58",
        "whole-package/semver",
        "whole-package/jmespath",
        "mustache",
        "editorconfig",
        "cpython",
        "dotenv",
        "rake",
        "sqlite-diffable",
        "reference-oss-ports",
        "location-code",
    ]
    all_fams = [f for f in priority_fams if f in by_fam] + sorted(f for f in by_fam if f not in priority_fams)
    for f in all_fams:
        by_fam[f].sort(key=lambda r: r["id"])

    picked: list[dict[str, Any]] = []
    # Cap location-code at 8 (preferring C/C++/Go/Ruby/JS/Py diversity) so it doesn't crowd out
    # semver/base58/jmespath/mustache/editorconfig/oss-ports
    fam_limits = {"location-code": 8}
    fam_counts: collections.Counter[str] = collections.Counter()

    while len(picked) < copy_budget:
        prog = False
        for f in all_fams:
            if by_fam[f] and fam_counts[f] < fam_limits.get(f, 999):
                picked.append(by_fam[f].pop(0))
                fam_counts[f] += 1
                prog = True
                if len(picked) >= copy_budget:
                    break
        if not prog:
            break

    return picked + non_copy_keep


# ---------------------------------------------------------------------------
# 7. Main Pipeline
# ---------------------------------------------------------------------------


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-sft", type=Path, default=OUT_SFT_PATH)
    ap.add_argument("--out-extra-oracles", type=Path, default=OUT_EXTRA_ORACLES_PATH)
    ap.add_argument("--max-rows", type=int, default=76)
    ap.add_argument("--workers", type=int, default=max(1, min(12, os.cpu_count() or 4)))
    ap.add_argument("--seed", type=int, default=517)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    args = ap.parse_args()

    t0 = time.monotonic()
    print("[1/6] Building strict eval/dev/heldout zero-leakage blocklist...", flush=True)
    eval64_ids, blocklist = build_eval_blocklist()
    print(f"      eval64_ids={len(eval64_ids)}, total_blocklist={len(blocklist)}", flush=True)

    print("[2/6] Loading 187 Stage 5 transpile vloop train tasks & indexing reference artifacts...", flush=True)
    vloop_rows = [json.loads(l) for l in VLOOP_TRANSPILE_PATH.open(encoding="utf-8") if l.strip()]
    for r in vloop_rows:
        if is_blocked_row(r, blocklist):
            raise RuntimeError(f"Blocked/non-train row found in {VLOOP_TRANSPILE_PATH}: {r.get('id')}")
    print(f"      Loaded {len(vloop_rows)} train-split transpile vloop tasks (0 blocked).", flush=True)

    ref_index = TranspileReferenceIndex(blocklist)
    print(
        f"      Indexed {len(ref_index.hash_to_store)} snapshot blobs, "
        f"{len(ref_index.gz_blob_store)} gz blobs, {len(ref_index.by_task_id)} task artifact entries.",
        flush=True,
    )

    print("[3/6] Building train-split-ONLY stage5_transpile_extra_oracles.json (read-only against existing oracles)...", flush=True)
    existing_oracles = json.loads(EXISTING_ORACLES_PATH.read_text(encoding="utf-8")) if EXISTING_ORACLES_PATH.is_file() else {}
    existing_transpile = sum(1 for r in vloop_rows if str(r.get("id") or r.get("task_id") or "") in existing_oracles)
    extra_oracles: dict[str, dict[str, Any]] = {}
    still_missing: list[str] = []

    for r in vloop_rows:
        tid = str(r.get("id") or r.get("task_id") or "")
        if not tid or tid in existing_oracles or tid in extra_oracles:
            continue
        resolved = ref_index.resolve_task(r)
        if resolved is None:
            still_missing.append(tid)
            continue
        entry = build_reference_outline(r, resolved)
        assert len(entry["reference_outline"]) <= MAX_OUTLINE_CHARS
        if is_blocked_id(tid, blocklist):
            raise RuntimeError(f"Leakage detected in extra oracle entry: {tid}")
        extra_oracles[tid] = entry

    args.out_extra_oracles.parent.mkdir(parents=True, exist_ok=True)
    args.out_extra_oracles.write_text(
        json.dumps(extra_oracles, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(
        f"      Existing transpile oracles: {existing_transpile}/{len(vloop_rows)} | "
        f"Newly covered extra oracles: {len(extra_oracles)}/{len(vloop_rows) - existing_transpile} | "
        f"Combined: {existing_transpile + len(extra_oracles)}/{len(vloop_rows)} | "
        f"Still uncovered ({len(still_missing)}): {still_missing}",
        flush=True,
    )

    print("[4/6] Selecting & LIVE-VERIFYING Turn-1 copy_from transpile trajectories in TransformRepoEnv...", flush=True)
    candidates = select_candidates(vloop_rows, ref_index, blocklist)
    n_rc_cands = sum(1 for c in candidates if c[3])
    print(
        f"      Prepared {len(candidates)} live candidates ({n_rc_cands} actionable copy_from, "
        f"{len(candidates) - n_rc_cands} clean non-copy_from) across {args.workers} workers...",
        flush=True,
    )

    synth_rows: list[dict[str, Any]] = []
    ok_by_tag: collections.Counter[str] = collections.Counter()
    fail_by_tag: collections.Counter[str] = collections.Counter()
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(_worker_synth, (r, files, tag)): (r, tag) for (r, files, tag, _) in candidates}
        for fut in concurrent.futures.as_completed(futs):
            _, tag = futs[fut]
            try:
                res = fut.result()
            except Exception:
                res = None
            if res is not None:
                synth_rows.append(res)
                ok_by_tag[tag] += 1
            else:
                fail_by_tag[tag] += 1

    synth_rows.sort(key=lambda r: r["id"])
    print(f"      Live-verified PASSED trajectories: {len(synth_rows)}/{len(candidates)}", flush=True)
    print(f"      Passed by source: {dict(sorted(ok_by_tag.items()))}", flush=True)
    if fail_by_tag:
        print(f"      Skipped/failed by source: {dict(sorted(fail_by_tag.items()))}", flush=True)

    print(f"[5/6] Verifying all {len(synth_rows)} live-verified rows under build_multimodal_sft_datums (max_ctx={MAX_CTX})...", flush=True)
    verified_rows, vrep = verify_rendered_dataset(synth_rows, eval64_ids, blocklist, model=args.model)
    print("      First verification pass:", json.dumps(vrep, indent=2), flush=True)
    if vrep["eval64_leaks"] > 0 or vrep["blocklist_leaks"] > 0:
        raise RuntimeError(f"LEAKAGE DETECTED: {vrep}")

    selected_rows = _select_final_balanced_subset(verified_rows, max_rows=args.max_rows)
    rng = random.Random(args.seed)
    rng.shuffle(selected_rows)

    print(f"[6/6] Writing {len(selected_rows)} verified trajectories to {args.out_sft} & re-verifying final file...", flush=True)
    args.out_sft.parent.mkdir(parents=True, exist_ok=True)
    with args.out_sft.open("w", encoding="utf-8") as fh:
        for r in selected_rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    final_rows = [json.loads(l) for l in args.out_sft.open(encoding="utf-8") if l.strip()]
    _, final_vrep = verify_rendered_dataset(final_rows, eval64_ids, blocklist, model=args.model)
    assert final_vrep["bad_count"] == 0, f"Unexpected bad rows in final file: {final_vrep}"
    assert final_vrep["loop_count"] == 0, f"Unexpected loop rows in final file: {final_vrep}"
    assert final_vrep["eval64_leaks"] == 0 and final_vrep["blocklist_leaks"] == 0

    n_turn1_cf = sum(1 for r in final_rows if r.get("has_turn1_copy_from"))
    n_req_copies = sum(1 for r in final_rows if r.get("has_required_source_copies"))
    by_family = collections.Counter(_task_family(str(r["task_id"])) for r in final_rows)
    by_lang = collections.Counter(str(r.get("language") or "?") for r in final_rows)
    turn_counts = [int(r.get("n_assistant_turns") or 0) for r in final_rows]

    summary = {
        "elapsed_s": round(time.monotonic() - t0, 1),
        "out_sft": str(args.out_sft),
        "out_extra_oracles": str(args.out_extra_oracles),
        "candidates_attempted": len(candidates),
        "live_verified_passed": len(synth_rows),
        "render_verified_clean": len(verified_rows),
        "final_sft_rows": len(final_rows),
        "rows_with_required_source_copies": n_req_copies,
        "rows_with_turn1_copy_from": n_turn1_cf,
        "assistant_turns_min_median_max": (
            [min(turn_counts), sorted(turn_counts)[len(turn_counts) // 2], max(turn_counts)]
            if turn_counts
            else [0, 0, 0]
        ),
        "per_family": dict(sorted(by_family.items())),
        "per_language": dict(sorted(by_lang.items())),
        "final_render_verification": final_vrep,
        "extra_oracles": {
            "existing_transpile_oracles": existing_transpile,
            "new_extra_oracles": len(extra_oracles),
            "combined_transpile_oracles": existing_transpile + len(extra_oracles),
            "total_transpile_vloop_train": len(vloop_rows),
            "still_uncovered": still_missing,
            "max_outline_chars": max((len(v["reference_outline"]) for v in extra_oracles.values()), default=0),
            "eval_leakage": 0,
        },
    }
    print("\n=== STAGE 5 TRANSPILE COPY_FROM SFT + EXTRA ORACLES SUMMARY ===")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
