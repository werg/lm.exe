#!/usr/bin/env python3
"""Stage 5/6 On-Policy Data Flywheel:
  Engine 1: On-Policy Student-Prefix Repair Continuations (`prefix_repair_sft.jsonl`)
  Engine 2: Alternating Encoder <-> Executor Co-Training (`encoder_executor_apply.jsonl`)

Mines REAL Stage 5 specialist rollouts & passing artifacts under:
  - runs/inkling-v17-stage5-spec-{transpile,pseudo,specialize,interpreter}/
  - runs/inkling-v17-stage5b-v2-turbo-{spec-pseudo-f23,transpile-interp-w54}/

Strictly enforces:
  - Train-split task IDs ONLY (0 overlap with all eval/dev/heldout IDs across the repo).
  - Engine 1: exact on-policy failed student prefix (1..4 non-loop turns) replayed inside
    live TransformRepoEnv, followed by a synthesized & LIVE-VERIFIED (`passed == True`)
    repair continuation suffix (`copy_from`, `json_content`, targeted code fix,
    `repo.run_test`, final text submission). Prefix assistant turns are marked
    `"trainable": false`; repair continuation assistant turns are marked `"trainable": true`.
  - Engine 2: real model-generated verified `lm.pseudo/1` and `host-js` artifacts checked
    out from `repo-artifacts/`, executed natively in Bubblewrap / isolated workers on
    concealed upstream inputs + cross-verified fresh edge-case inputs to emit
    `neural_package_apply` and `neural_interpreter_apply` single-turn rows, each verified
    via `dispatch_unified_verifier` (gold PASS + corrupted REJECT).
  - 100% of rows in both JSONLs verified through `build_multimodal_sft_datums`
    (`max_ctx=65536`, `bad=0`, `loops=0`, positive loss weights, exact prefix masking).
"""
from __future__ import annotations

import argparse
import base64
import collections
import concurrent.futures
import contextlib
import copy
import gzip
import hashlib
import importlib.util
import json
import os
import random
import re
import shutil
import subprocess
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
from tinker_js.multimodal_stage17 import (  # noqa: E402
    build_multimodal_sft_datums,
    dispatch_unified_verifier,
)
from tinker_js.prompt_standards import enhance_messages_prompts  # noqa: E402
from tinker_multimodal import repo_snapshot  # noqa: E402
from tinker_multimodal.downstream_package import verify_downstream  # noqa: E402
from tinker_multimodal.encoder_downstream import executor_prompt  # noqa: E402
from tinker_multimodal.multi_env import create_interactive_env  # noqa: E402
from tinker_multimodal.pseudo_notation import restore_module  # noqa: E402
from tinker_multimodal.pseudo_package import execute as pseudo_pkg_execute  # noqa: E402
from tinker_multimodal.pseudo_runner import apply_arguments as pseudo_apply_arguments  # noqa: E402
from tinker_multimodal.pseudo_runner import run as pseudo_plural_run  # noqa: E402
from tinker_multimodal.pseudo_text import reference as pseudo_text_reference  # noqa: E402
from tinker_multimodal.pseudo_text import render as pseudo_text_render  # noqa: E402
from tinker_multimodal.repo_artifact import checkout as artifact_checkout  # noqa: E402
from tinker_multimodal.semantic_json import observation as semantic_observation  # noqa: E402
from tinker_multimodal.transform_cli import invoke as bwrap_invoke  # noqa: E402

MANIFEST_PATH = REPO_ROOT / "tools/operator_portfolio/specialist-inputs.json"
DEFAULT_MODEL = "thinkingmachines/Inkling-2-Mini:peft:65536:free"
MAX_CTX = 65536
MAX_ASST_CHARS = 34000
MAX_EDIT_BATCH_CHARS = 22000
MAX_SINGLE_FILE_CHARS = 28000
MAX_TOTAL_CONV_CHARS = 175000
HEX64_RE = re.compile(r"^[0-9a-f]{64}$")

STAGE5_RUN_DIRS = [
    ("spec-transpile", REPO_ROOT / "runs/inkling-v17-stage5-spec-transpile"),
    ("spec-pseudo", REPO_ROOT / "runs/inkling-v17-stage5-spec-pseudo"),
    ("spec-specialize", REPO_ROOT / "runs/inkling-v17-stage5-spec-specialize"),
    ("spec-interpreter", REPO_ROOT / "runs/inkling-v17-stage5-spec-interpreter"),
    ("turbo-spec-pseudo-f23", REPO_ROOT / "runs/inkling-v17-stage5b-v2-turbo-spec-pseudo-f23"),
    ("turbo-transpile-interp-w54", REPO_ROOT / "runs/inkling-v17-stage5b-v2-turbo-transpile-interp-w54"),
]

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
    "/teacher",
)


# ---------------------------------------------------------------------------
# 1. Zero-Leakage Blocklist & Text/Loop Helpers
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
    """Return (eval_panel_ids, full_repo_eval_dev_heldout_blocklist)."""
    spec_mod = importlib.util.spec_from_file_location("eval_stage5_mod", REPO_ROOT / "tools/eval-stage5-operators.py")
    assert spec_mod and spec_mod.loader
    mod = importlib.util.module_from_spec(spec_mod)
    spec_mod.loader.exec_module(mod)

    all_ops = list(mod.STAGE5_HELD_PANEL.keys())
    eval_tasks, leak_count = mod.load_held_panel(all_ops)
    if leak_count > 0:
        raise RuntimeError(f"eval-stage5-operators.py itself reported {leak_count} train/eval leaks")

    eval_panel_ids: set[str] = set()
    for t in eval_tasks:
        for k in ("id", "task_id"):
            if t.get(k):
                eval_panel_ids.add(str(t[k]))

    blocklist: set[str] = set(eval_panel_ids)

    # Every row from every file in STAGE5_HELD_PANEL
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

    # Explicit Futamura F2/F3 dev and Stage 6 frontier dev
    for explicit_rel in (
        "runs/stage5-futamura-f23-interactive/dev.jsonl",
        "runs/stage6-frontier-higher-order/dev.jsonl",
        "runs/jq-interpreter-ladder-final/dev.jsonl",
        "runs/jq-interpreter-ladder/dev.jsonl",
    ):
        p = REPO_ROOT / explicit_rel
        if p.is_file():
            for line in p.open(encoding="utf-8"):
                if not line.strip():
                    continue
                r = json.loads(line)
                for k in ("id", "task_id"):
                    if r.get(k):
                        blocklist.add(str(r[k]))

    # Scan sibling dev/held/heldout/eval/val/test JSONLs across all specialist input dirs & stage5/6 dirs
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    scan_dirs: set[Path] = set()
    for pools in manifest.get("specialists", {}).values():
        for items in pools.values():
            for it in items:
                p = REPO_ROOT / it["path"]
                scan_dirs.add(p.parent)
                if p.parent.parent != REPO_ROOT / "runs":
                    scan_dirs.add(p.parent.parent)
    for extra in (
        "runs/font-specialization",
        "runs/lm-mix-transfer",
        "runs/lm-mix-gettext",
        "runs/inkling-v17-stage5-flowchart-f3",
        "runs/stage5-futamura-f23-interactive",
        "runs/stage6-frontier-higher-order",
        "runs/futamura-property-projections",
        "runs/futamura-cmix",
        "runs/esolang-native-units/release",
        "runs/catseye-breadth/host-course",
        "runs/executor-revision-pairs",
        "runs/universal-ir-positional",
        "runs/universal-ir-package-routes-v2",
        "runs/universal-ir-package-expansion",
        "runs/ir-bulk-packages/debian/merged",
        "runs/whole-package-ports/semver",
        "runs/whole-package-ports/base58",
        "runs/whole-package-ports/jmespath",
        "runs/mustache-course/release",
        "runs/mustache-course/f1",
        "runs/editorconfig-ports",
        "runs/cpython-stateful",
        "runs/dotenv-workload",
        "runs/jq-interpreter-ladder-final",
    ):
        scan_dirs.add(REPO_ROOT / extra)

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

    return eval_panel_ids, blocklist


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
    for k in ("id", "task_id", "parent_task_id", "source_task_id"):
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


def _text_has_loop(text: str) -> bool:
    if not text or len(text) < 80:
        return False
    return bool(detect_repetition_loop(text).get("is_loop"))


def messages_have_loop(messages: list[dict[str, Any]]) -> bool:
    for m in messages:
        if m.get("role") != "assistant":
            continue
        th, tx = _assistant_texts(m)
        if th and _text_has_loop(th):
            return True
        if tx and _text_has_loop(tx):
            return True
        combined = f"{th}\n{tx}".strip()
        if combined and _text_has_loop(combined):
            return True
    return False


def clean_messages(messages: list[dict[str, Any]], *, enhance: bool = True) -> list[dict[str, Any]]:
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
            nm["trainable"] = bool(m["trainable"])
        cleaned.append(nm)
    return enhance_messages_prompts(cleaned) if enhance else cleaned


def _format_tool_call(name: str, arguments: dict[str, Any]) -> str:
    return "<tool_call>\n" + json.dumps({"name": name, "arguments": arguments}, ensure_ascii=False) + "\n</tool_call>"


def _extract_tool_call_sig(visible: str) -> tuple[str, str] | None:
    m = re.search(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", visible, flags=re.S)
    if not m:
        return None
    raw = m.group(1).strip()
    try:
        obj = json.loads(raw)
        name = str(obj.get("name") or "")
        args_s = json.dumps(obj.get("arguments"), sort_keys=True, ensure_ascii=False)
        return (name, args_s)
    except Exception:
        return ("__parse_error__", raw[:200])


# ---------------------------------------------------------------------------
# 2. Unified Train-Split-Only Task & Reference Artifact Index (All 5 Operators)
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


def _extract_files_from_messages(messages: list[dict[str, Any]]) -> dict[str, bytes]:
    files: dict[str, bytes] = {}
    for m in messages:
        if m.get("role") != "assistant":
            continue
        _, vis = _assistant_texts(m)
        stripped = vis.strip()
        if stripped.startswith("{") and '"edits"' in stripped:
            try:
                obj = json.loads(stripped)
                if isinstance(obj, dict) and isinstance(obj.get("edits"), list):
                    for ed in obj["edits"]:
                        if isinstance(ed, dict) and (ed.get("file") or ed.get("path")):
                            rel = str(ed.get("file") or ed.get("path")).removeprefix("dst://").removeprefix("dst/")
                            if rel.startswith("scratch://") or rel.startswith("scratch/"):
                                continue
                            if isinstance(ed.get("content"), str):
                                files[rel] = ed["content"].encode("utf-8")
                            elif "json_content" in ed:
                                files[rel] = (json.dumps(ed["json_content"], ensure_ascii=False) + "\n").encode("utf-8")
                            elif isinstance(ed.get("content_base64"), str):
                                try:
                                    files[rel] = base64.b64decode(ed["content_base64"])
                                except Exception:
                                    pass
            except Exception:
                pass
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
                raw_s = str(raw_f)
                if raw_s.startswith("scratch://") or raw_s.startswith("scratch/"):
                    continue
                rel = raw_s.removeprefix("dst://").removeprefix("dst/")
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
                            cnt = -1 if ed.get("replace_all") else 1
                            files[rel] = cur_text.replace(ed["old"], ed["new"], cnt).encode("utf-8")
                    except UnicodeDecodeError:
                        pass
    return files


def load_all_train_tasks(blocklist: set[str]) -> tuple[dict[str, tuple[str, str, dict[str, Any]]], dict[str, tuple[str, dict[str, Any]]]]:
    """Return:
      - transform_tasks: task_id -> (operator, source_path, row) for repo_transform_cli tasks
      - probe_tasks: task_id -> (source_path, row) for native_language_probe_encode tasks
    Strictly train-split ONLY and zero blocklist overlap.
    """
    transform_tasks: dict[str, tuple[str, str, dict[str, Any]]] = {}
    probe_tasks: dict[str, tuple[str, dict[str, Any]]] = {}

    def _add(op: str, path: Path, row: dict[str, Any]) -> None:
        if is_blocked_row(row, blocklist):
            return
        vkind = (row.get("verifier") or {}).get("kind")
        tids = [str(row[k]) for k in ("id", "task_id") if row.get(k)]
        if not tids:
            return
        if vkind == "repo_transform_cli":
            for tid in tids:
                if not is_blocked_id(tid, blocklist):
                    transform_tasks.setdefault(tid, (op, str(path.relative_to(REPO_ROOT)), row))
        elif vkind == "native_language_probe_encode":
            for tid in tids:
                if not is_blocked_id(tid, blocklist):
                    probe_tasks.setdefault(tid, (str(path.relative_to(REPO_ROOT)), row))

    # 1. Explicit Futamura F2/F3 train & consolidated Stage 5 vloop pools
    for op, rel in (
        ("futamura_f23", "runs/stage5-futamura-f23-interactive/train.jsonl"),
        ("transpile", "runs/curriculum-v17/stage5_consolidate/stage5_transpile_vloop.jsonl"),
        ("pseudo", "runs/curriculum-v17/stage5_consolidate/stage5_pseudo_vloop.jsonl"),
        ("specialize", "runs/curriculum-v17/stage5_consolidate/stage5_specialize_vloop.jsonl"),
        ("interpreter", "runs/curriculum-v17/stage5_consolidate/stage5_interpreter_vloop.jsonl"),
        ("interpreter", "runs/jq-interpreter-ladder-final/train.jsonl"),
    ):
        p = REPO_ROOT / rel
        if not p.is_file():
            continue
        for line in p.open(encoding="utf-8"):
            if line.strip():
                _add(op, p, json.loads(line))

    # 2. All visual_loop_sources from specialist-inputs.json
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    for sp_name, pools in manifest.get("specialists", {}).items():
        for it in pools.get("visual_loop_sources", []):
            p = REPO_ROOT / it["path"]
            if not p.is_file():
                continue
            for line in p.open(encoding="utf-8"):
                if line.strip():
                    _add(sp_name, p, json.loads(line))

    return transform_tasks, probe_tasks


class UnifiedReferenceIndex:
    """Indexes train-split-ONLY verified target file trees across all 5 Stage 5 operators."""

    def __init__(self, blocklist: set[str]):
        self.blocklist = blocklist
        self.hash_to_store: dict[str, Path] = {}
        self.gz_blob_store: dict[str, bytes] = {}
        # task_id -> (priority, kind, payload) where kind in ("tree", "files")
        self.by_task_id: dict[str, tuple[int, str, Any]] = {}
        self._build_index()

    def _record(self, tid: str, kind: str, payload: Any, *, priority: int = 1) -> None:
        if not tid or is_blocked_id(tid, self.blocklist):
            return
        cur = self.by_task_id.get(tid)
        if cur is not None:
            cur_p, cur_k, _ = cur
            if priority < cur_p:
                return
            if priority == cur_p and cur_k == "tree" and kind != "tree":
                return
        self.by_task_id[tid] = (priority, kind, payload)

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
            with tempfile.TemporaryDirectory(prefix="s5fly_ref_") as td:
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

    def resolve_files(self, tid: str) -> dict[str, bytes] | None:
        for var in _normalize_id_variants(tid):
            entry = self.by_task_id.get(var)
            if entry is None:
                continue
            _, kind, payload = entry
            if kind == "tree":
                files = self._load_tree_files(str(payload))
                if files:
                    return files
            elif kind == "files" and isinstance(payload, dict) and payload:
                return dict(payload)
        return None

    def _build_index(self) -> None:
        # 1. Index Stage 5 passing rollouts & distill repo-artifacts (highest priority = 5!)
        for _, rdir in STAGE5_RUN_DIRS:
            store = rdir / "repo-artifacts"
            self._index_store_dir(store)
            for fn in ("distill_trajectories.jsonl", "rollout_trajectories.jsonl"):
                p = rdir / fn
                if not p.is_file():
                    continue
                for line in p.open(encoding="utf-8"):
                    if not line.strip():
                        continue
                    r = json.loads(line)
                    if not r.get("passed"):
                        continue
                    tid = str(r.get("task_id") or r.get("id") or "")
                    if not tid or is_blocked_id(tid, self.blocklist):
                        continue
                    art = r.get("artifact")
                    if not isinstance(art, dict):
                        for m in reversed(r.get("messages") or []):
                            if m.get("role") == "tool" and '"artifact"' in str(m.get("content", "")):
                                try:
                                    d = json.loads(m["content"])
                                    if isinstance(d.get("artifact"), dict) and d.get("passed"):
                                        art = d["artifact"]
                                        break
                                except Exception:
                                    pass
                    if isinstance(art, dict) and art.get("tree_sha256"):
                        tsha = str(art["tree_sha256"])
                        if tsha in self.hash_to_store:
                            for v in _normalize_id_variants(tid):
                                self._record(v, "tree", tsha, priority=5)
                            continue
                    if r.get("messages"):
                        files = _extract_files_from_messages(r["messages"])
                        if files:
                            for v in _normalize_id_variants(tid):
                                self._record(v, "files", files, priority=4)

        # 2. Index train-only repo_snapshot stores across specialist-inputs + futamura_f23
        manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        source_dirs: set[Path] = {
            REPO_ROOT / "runs/stage5-futamura-f23-interactive",
            REPO_ROOT / "runs/lm-mix-gettext",
            REPO_ROOT / "runs/futamura-property-projections",
            REPO_ROOT / "runs/futamura-cmix",
            REPO_ROOT / "runs/font-specialization",
        }
        for pools in manifest.get("specialists", {}).values():
            for items in pools.values():
                for it in items:
                    p = REPO_ROOT / it["path"]
                    source_dirs.add(p.parent)
                    if p.parent.parent != REPO_ROOT / "runs":
                        source_dirs.add(p.parent.parent)

        for d in sorted(source_dirs):
            if not d.is_dir():
                continue
            for sub in [d] + [x for x in d.iterdir() if x.is_dir()]:
                if sub.name in ("artifacts", "train-artifacts", "repo-artifacts", "objects", "blobs", "verified", "artifact"):
                    self._index_store_dir(sub)
                elif sub.is_dir() and sub.name not in (".git", "node_modules", "venv"):
                    for sub2 in sub.iterdir():
                        if sub2.is_dir() and sub2.name in ("artifacts", "train-artifacts", "repo-artifacts", "objects", "blobs", "artifact"):
                            self._index_store_dir(sub2)

        for p in (REPO_ROOT / "runs/ir-bulk-packages").rglob("*artifacts"):
            if p.is_dir() and "dev-artifacts" not in p.name:
                self._index_store_dir(p)

        # 3. directed-native-ports gzipped reference blobs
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

        # 4. Direct lm-mix-gettext f1 residuals on disk
        gt_dir = REPO_ROOT / "runs/lm-mix-gettext"
        if gt_dir.is_dir():
            for f in sorted(gt_dir.glob("*-f1.ir.json")):
                slug = f.name[: -len("-f1.ir.json")]
                self._record(f"gettext/jed/f1/{slug}", "files", {"index.ir.json": f.read_bytes()}, priority=3)

        # 5. Scan JSON metadata/report/registry files for tree_sha256 mappings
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

        # 6. Scan train-only teacher JSONLs (including Futamura F2/F3 teacher, stage5a_v2, copyfrom, scratch, stage5_*_ll)
        teacher_jsonls: list[Path] = [
            REPO_ROOT / "runs/stage5-futamura-f23-interactive/teacher.jsonl",
            REPO_ROOT / "runs/curriculum-v17/stage5a_v2_interactive_sft.jsonl",
            REPO_ROOT / "runs/curriculum-v17/stage5_transpile_copyfrom_sft.jsonl",
            REPO_ROOT / "runs/curriculum-v17/stage5_scratch_familiarization_sft.jsonl",
            REPO_ROOT / "runs/curriculum-v17/stage5_consolidate/stage5_transpile_ll.jsonl",
            REPO_ROOT / "runs/curriculum-v17/stage5_consolidate/stage5_pseudo_ll.jsonl",
            REPO_ROOT / "runs/curriculum-v17/stage5_consolidate/stage5_specialize_ll.jsonl",
            REPO_ROOT / "runs/curriculum-v17/stage5_consolidate/stage5_interpreter_ll.jsonl",
        ]
        for pools in manifest.get("specialists", {}).values():
            for it in pools.get("likelihood_rl_sources", []):
                teacher_jsonls.append(REPO_ROOT / it["path"])

        seen_jp: set[Path] = set()
        for jp in teacher_jsonls:
            if not jp.is_file():
                continue
            rp = jp.resolve()
            if rp in seen_jp:
                continue
            seen_jp.add(rp)
            low = jp.name.lower()
            if any(tok in low for tok in ("dev", "held", "eval", "val", "test")):
                continue
            try:
                for line in jp.open(encoding="utf-8"):
                    if not line.strip():
                        continue
                    r = json.loads(line)
                    if is_blocked_row(r, self.blocklist):
                        continue
                    msgs = r.get("messages")
                    if not isinstance(msgs, list) or not msgs:
                        continue
                    tids = [str(r[k]) for k in ("task_id", "source_task_id", "id") if r.get(k)]
                    if not tids:
                        continue
                    # Also strip prefix like "s5a_v2::synth::pseudo::" or "s5_copyfrom::"
                    expanded_tids: set[str] = set()
                    for t in tids:
                        expanded_tids.update(_normalize_id_variants(t))
                        if "::" in t:
                            expanded_tids.update(_normalize_id_variants(t.split("::")[-1]))
                    files = _extract_files_from_messages(msgs)
                    if files:
                        for et in expanded_tids:
                            self._record(et, "files", files, priority=2)
            except Exception:
                pass


# ---------------------------------------------------------------------------
# 3. Engine 1 — On-Policy Student-Prefix Repair Continuations
# ---------------------------------------------------------------------------


def _classify_tool_feedback(tool_text: str) -> str | None:
    """Classify a live tool response into a concrete recoverable failure mode, or None if ok.

    Strictly parses the structured JSON tool response first so benign text inside a
    successful `repo.read` / `repo.atlas` / `repo.list` (e.g. a file named `compiler.js`)
    is NEVER misclassified as a tool or build error.
    """
    try:
        obj = json.loads(tool_text)
    except Exception:
        return None
    if not isinstance(obj, dict):
        return None

    # Gather actual error/failure reason strings from structured failure fields ONLY
    err_parts: list[str] = []
    is_failure = False
    if obj.get("ok") is False:
        is_failure = True
        for k in ("error", "reason", "detail"):
            if obj.get(k):
                err_parts.append(str(obj[k]))
    if obj.get("passed") is False:
        is_failure = True
        for k in ("reason", "code_reason", "error"):
            if obj.get(k):
                err_parts.append(str(obj[k]))
    res_list = obj.get("results")
    if isinstance(res_list, list):
        for sub in res_list:
            if isinstance(sub, dict) and sub.get("ok") is False:
                is_failure = True
                if sub.get("error"):
                    err_parts.append(str(sub["error"]))

    if not is_failure:
        return None

    err_text = " | ".join(err_parts)
    low = err_text.lower()

    if "must contain the exact bytes of src://" in err_text or "missing_source_copy" in low:
        return "missing_source_copy"
    if (
        "tool_call_parse_error" in low
        or "expecting ',' delimiter" in low
        or "expecting property name" in low
        or "unterminated string" in low
        or "invalid \\escape" in low
        or "extra data:" in low
        or "incorrect operand count" in low
        or "unknown module notation" in low
        or "plural.mjs" in low
        or "core.mjs" in low
        or "syntaxerror" in low
    ):
        return "json_or_ir_syntax_error"
    if "entry must identify a file" in low or "missing_entry" in low or "target edit outside dst" in low or "edit outside allowed" in low:
        return "wrong_entry_or_path"
    if "package_semantic_mismatch" in low or "semantic_mismatch" in low or "apply_mismatch" in low:
        return "semantic_mismatch"
    if "build_failed" in low or "compilation failed" in low or "undefined reference" in low or "referenceerror" in low or "typeerror" in low or "runtime error" in low:
        return "build_or_runtime_error"
    if (
        "supported modes" in low
        or "atlas" in low
        or "public verification takes no arguments" in low
        or "missing_required_arg" in low
        or "node path does not exist" in low
        or "copy_from" in low
        or "unknown tool" in low
        or "no structural index" in low
        or "not found" in low
    ):
        return "tool_usage_or_path_error"
    if obj.get("passed") is False:
        return "public_test_failed"
    return "tool_error"


def _select_student_prefix(rollout: dict[str, Any]) -> tuple[list[tuple[str | None, str]], str, str] | None:
    """Extract a clean, strictly non-looping student prefix from a failed rollout.

    Returns `(prefix_turns, failure_category, trigger_excerpt)` where each element of
    `prefix_turns` is `(thinking, visible)` for real student turns `1..k`.
    Prefers cutting right AFTER the first high-signal failure turn (up to turn 8 so
    `missing_source_copy` and `semantic_mismatch` after partial edits are captured while
    leaving >= 4 turns for repair); otherwise cuts after turns 1..4 of clean initial progress.
    """
    msgs = rollout.get("messages") or []
    turns: list[tuple[str | None, str, str | None]] = []
    i = 0
    while i < len(msgs):
        m = msgs[i]
        if m.get("role") == "assistant":
            th, vis = _assistant_texts(m)
            th_clean = th.strip() or None
            vis_clean = vis.strip()
            tool_resp = None
            if i + 1 < len(msgs) and msgs[i + 1].get("role") == "tool":
                tool_resp = str(msgs[i + 1].get("content") or "")
            turns.append((th_clean, vis_clean, tool_resp))
        i += 1

    if not turns:
        return None

    clean_turns: list[tuple[str | None, str, str | None, str | None]] = []
    seen_sigs: collections.Counter[tuple[str, str]] = collections.Counter()
    prev_sig: tuple[str, str] | None = None
    cum_chars = 0
    for idx, (th, vis, tresp) in enumerate(turns[:8]):
        if not vis or tresp is None:
            break
        if len(vis) + len(th or "") > 20000:
            break
        if (th and _text_has_loop(th)) or _text_has_loop(vis):
            break
        sig = _extract_tool_call_sig(vis)
        if sig is None:
            break
        if prev_sig is not None and sig == prev_sig and sig[0] != "__parse_error__":
            break
        if sig[0] != "__parse_error__" and seen_sigs[sig] >= 2:
            break
        seen_sigs[sig] += 1
        prev_sig = sig
        cum_chars += len(vis) + len(th or "") + len(tresp)
        if cum_chars > 52000:
            break
        fcat = _classify_tool_feedback(tresp)
        clean_turns.append((th, vis, tresp, fcat))

    if not clean_turns:
        return None

    # Priority 1: cut right after the highest-signal real failure turn in clean_turns
    # (for turns > 4, only accept high-signal test/edit failures like missing_source_copy,
    # semantic_mismatch, json_or_ir_syntax_error, wrong_entry_or_path, build_or_runtime_error)
    high_signal_late = {
        "missing_source_copy",
        "semantic_mismatch",
        "json_or_ir_syntax_error",
        "wrong_entry_or_path",
        "build_or_runtime_error",
    }
    priority_order = {
        "missing_source_copy": 0,
        "semantic_mismatch": 1,
        "json_or_ir_syntax_error": 2,
        "wrong_entry_or_path": 3,
        "build_or_runtime_error": 4,
        "public_test_failed": 5,
        "tool_usage_or_path_error": 6,
        "tool_error": 7,
    }
    best_fail_idx = None
    best_prio = 999
    for idx, (_, _, _, fcat) in enumerate(clean_turns):
        if fcat is None:
            continue
        if idx >= 4 and fcat not in high_signal_late:
            continue
        pr = priority_order.get(fcat, 99)
        if pr < best_prio:
            best_prio = pr
            best_fail_idx = idx

    if best_fail_idx is not None:
        cut = best_fail_idx + 1
        _, _, tresp, fcat = clean_turns[best_fail_idx]
        prefix = [(th, vis) for (th, vis, _, _) in clean_turns[:cut]]
        return prefix, str(fcat), (tresp or "")[:240]

    # Priority 2: clean initial exploration / partial edit prefix (turns 1..3) where the rollout later stalled/truncated
    cut = min(3, len(clean_turns))
    prefix = [(th, vis) for (th, vis, _, _) in clean_turns[:cut]]
    cat = "stalled_after_partial_edit" if any('"repo.edit"' in vis or '"name": "repo.edit"' in vis for _, vis in prefix) else "stalled_after_exploration"
    return prefix, cat, (clean_turns[cut - 1][2] or "")[:240]


def _build_edit_batches(
    target_files: dict[str, bytes],
    required_copies: dict[str, str],
    src_root: Path,
    dst_root: Path,
    target_entry: str,
    structural_edits: bool,
) -> list[list[dict[str, Any]]]:
    """Build bounded repo.edit batches using `copy_from` for notices and `json_content` for JSON/IR."""
    edits: list[dict[str, Any]] = []

    # 1. Always lock in required upstream notice copies verbatim via copy_from
    req_dst_set: set[str] = set()
    for dst_rel, src_rel in sorted(required_copies.items()):
        src_p = src_root / src_rel
        dst_p = dst_root / dst_rel
        req_dst_set.add(dst_rel)
        if src_p.is_file():
            if not dst_p.is_file() or dst_p.read_bytes() != src_p.read_bytes():
                edits.append({"file": f"dst://{dst_rel}", "copy_from": f"src://{src_rel}"})

    # 2. Target implementation files (entry first, then remaining sorted)
    ordered_rels = sorted(target_files.keys(), key=lambda r: (0 if r == target_entry else 1, r))
    for rel in ordered_rels:
        if rel in req_dst_set:
            continue
        raw = target_files[rel]
        if len(raw) > MAX_SINGLE_FILE_CHARS:
            return []
        # Skip if dst already has exact identical bytes
        dst_p = dst_root / rel
        if dst_p.is_file() and not dst_p.is_symlink() and dst_p.read_bytes() == raw:
            continue
        # Use json_content for valid JSON objects/arrays in .json / .ir.json files!
        if rel.endswith((".json", ".ir.json")):
            try:
                parsed = json.loads(raw.decode("utf-8"))
                if isinstance(parsed, (dict, list)):
                    edits.append({"file": f"dst://{rel}", "json_content": parsed})
                    continue
            except Exception:
                pass
        try:
            text = raw.decode("utf-8")
            edits.append({"file": f"dst://{rel}", "content": text})
        except UnicodeDecodeError:
            if structural_edits:
                edits.append({"file": f"dst://{rel}", "content_base64": base64.b64encode(raw).decode("ascii")})
            else:
                return []

    if not edits:
        # Even if student happened to already write matching files, ensure entry or notice is confirmed
        return []

    # Chunk into bounded batches <= MAX_EDIT_BATCH_CHARS
    batches: list[list[dict[str, Any]]] = []
    cur: list[dict[str, Any]] = []
    cur_chars = 0
    for ed in edits:
        ed_sz = len(json.dumps(ed, ensure_ascii=False))
        if ed_sz > MAX_ASST_CHARS - 2000:
            return []
        if cur and cur_chars + ed_sz > MAX_EDIT_BATCH_CHARS:
            batches.append(cur)
            cur = [ed]
            cur_chars = ed_sz
        else:
            cur.append(ed)
            cur_chars += ed_sz
    if cur:
        batches.append(cur)
    return batches


def _repair_diagnostic_thinking(
    failure_cat: str,
    last_tool_text: str,
    target_entry: str,
    has_copy_from: bool,
    has_json_content: bool,
    edited_files: list[str],
    batch_idx: int,
    total_batches: int,
) -> str:
    """Concise, authentic on-policy diagnostic reasoning for the repair continuation turn."""
    if batch_idx > 0:
        return (
            f"Applying repair batch {batch_idx + 1}/{total_batches} for {', '.join(edited_files[:4])} "
            f"to complete the target package before running public verification."
        )
    parts: list[str] = []
    if failure_cat == "missing_source_copy":
        parts.append(
            "Public verification failed because required upstream notice file(s) were missing or modified in dst://. "
            "I will copy them verbatim using `copy_from` in `repo.edit` alongside the verified target implementation."
        )
    elif failure_cat == "json_or_ir_syntax_error":
        parts.append(
            "The previous edit failed with a JSON/IR syntax or escaping error. "
            + (
                "Using `json_content` in `repo.edit` avoids double-escaping JSON strings for `.ir.json`/`.json` files. "
                if has_json_content
                else "I will emit a single clean, properly encoded `repo.edit` payload. "
            )
            + f"Writing the corrected `{target_entry}` now."
        )
    elif failure_cat in ("semantic_mismatch", "public_test_failed"):
        parts.append(
            f"The previous `repo.run_test` failed with a semantic mismatch against the public contract. "
            f"Comparing the failing behavior with the source implementation, I will update `{target_entry}` "
            "to match exact upstream semantics and re-test."
        )
    elif failure_cat == "wrong_entry_or_path":
        parts.append(
            f"The previous action used an invalid path or missed the required target entry `dst://{target_entry}`. "
            f"I will write directly to the exact contract paths under `dst://`."
        )
    elif failure_cat == "build_or_runtime_error":
        parts.append(
            f"The previous build/execution failed. I will write a clean, self-contained implementation for "
            f"`dst://{target_entry}` that compiles and passes all public tests."
        )
    elif failure_cat in ("tool_usage_or_path_error", "tool_error"):
        parts.append(
            f"The previous tool call failed due to invalid arguments or path format. "
            f"I have the source layout and contract; I will now write `dst://{target_entry}` cleanly via `repo.edit`."
        )
    else:
        parts.append(
            f"Continuing directly from the inspected source files to write the complete target implementation "
            f"at `dst://{target_entry}` without redundant reads."
        )
    if has_copy_from and failure_cat != "missing_source_copy":
        parts.append("Including required upstream `copy_from` notice file(s) in the same atomic edit batch.")
    return " ".join(parts)


def _worker_build_prefix_repair(payload: tuple[Any, ...]) -> dict[str, Any] | None:
    """Live-replay the exact student prefix in TransformRepoEnv and live-verify the repair continuation."""
    (
        op,
        run_tag,
        rollout_id,
        task_id,
        task_row,
        prefix_turns,
        failure_cat,
        trigger_excerpt,
        target_files,
        source_path,
    ) = payload

    verifier = task_row.get("verifier") or {}
    contract = verifier.get("target_contract") or {}
    target_entry = str(contract.get("entry") or "")
    required_copies = dict(verifier.get("required_source_copies") or {})
    structural_edits = bool(verifier.get("structural_edits", False))

    try:
        with tempfile.TemporaryDirectory(prefix="s5fly_e1_") as td:
            td_path = Path(td)
            env_obj = create_interactive_env(
                task_row,
                artifact_dir=td_path,
                max_turns=12,
                repo_store=td_path / "repo-artifacts",
                obs_role="tool",
            )
            ctx = env_obj if hasattr(env_obj, "__enter__") else contextlib.nullcontext(env_obj)
            with ctx as env:
                # 1. Replay exact on-policy student prefix turns 1..k
                last_tool_text = ""
                for th, vis in prefix_turns:
                    if env.done:
                        return None
                    step_res = env.step(vis, thinking=th)
                    if not step_res.is_tool_call or env.done:
                        # Prefix ended the episode prematurely; not a live repair state
                        return None
                    if env.messages and env.messages[-1].get("role") == "tool":
                        last_tool_text = str(env.messages[-1].get("content") or "")

                # Re-classify failure category from the ACTUAL live replayed tool observation if stronger
                live_cat = _classify_tool_feedback(last_tool_text)
                effective_cat = live_cat or failure_cat

                # Record exact boundary between masked student prefix and trainable repair continuation
                prefix_msg_len = len(env.messages)
                prefix_asst_count = sum(1 for m in env.messages if m.get("role") == "assistant")
                if prefix_asst_count != len(prefix_turns):
                    return None

                ws_root = env._require_ws()
                src_root = ws_root / "src"
                dst_root = ws_root / "dst"

                # Build repair edit batches from the exact current live dst/ state
                batches = _build_edit_batches(
                    target_files,
                    required_copies,
                    src_root,
                    dst_root,
                    target_entry,
                    structural_edits,
                )
                if not batches:
                    return None
                # Ensure we have enough remaining turns for edits + repo.run_test + final submit
                remaining_turns = 12 - len(prefix_turns)
                if len(batches) + 2 > remaining_turns:
                    return None

                has_copy_from = any("copy_from" in ed for b in batches for ed in b)
                has_json_content = any("json_content" in ed for b in batches for ed in b)

                # 2. Execute repair repo.edit batch(es)
                for b_idx, batch in enumerate(batches):
                    ed_files = [str(ed.get("file", "")).removeprefix("dst://") for ed in batch]
                    th_edit = _repair_diagnostic_thinking(
                        effective_cat,
                        last_tool_text,
                        target_entry,
                        has_copy_from,
                        has_json_content,
                        ed_files,
                        b_idx,
                        len(batches),
                    )
                    vis_edit = _format_tool_call("repo.edit", {"edits": batch})
                    step_res = env.step(vis_edit, thinking=th_edit)
                    if not step_res.is_tool_call or env.done:
                        return None
                    if not (step_res.tool_result or {}).get("ok"):
                        return None

                # 3. Run public verification via repo.run_test {}
                th_test = (
                    f"Run public verification on the repaired `dst://{target_entry}` workspace to confirm all "
                    "public checks and required notices pass before submitting."
                )
                vis_test = _format_tool_call("repo.run_test", {})
                step_res = env.step(vis_test, thinking=th_test)
                if not step_res.is_tool_call or env.done:
                    return None
                if not (step_res.tool_result or {}).get("passed"):
                    return None

                # 4. Final text submission -> LIVE private + public verification!
                th_final = (
                    "All public checks passed with the repaired implementation and required notices in place. "
                    "Submitting the verified solution now."
                )
                vis_final = (
                    f"Repaired and verified `dst://{target_entry}` (resolving `{effective_cat}`) "
                    "with all public tests passing. Ready for final private verification."
                )
                final_res = env.step(vis_final, thinking=th_final)
                if final_res.is_tool_call or not bool(final_res.passed):
                    return None

                # 5. Annotate trainable=False on student prefix assistant turns, trainable=True on repair suffix
                final_msgs: list[dict[str, Any]] = []
                n_masked = 0
                n_trained = 0
                for idx, m in enumerate(env.messages):
                    nm = copy.deepcopy(m)
                    if nm.get("role") == "assistant":
                        if idx < prefix_msg_len:
                            nm["trainable"] = False
                            n_masked += 1
                        else:
                            nm["trainable"] = True
                            n_trained += 1
                    final_msgs.append(nm)

                if n_masked != len(prefix_turns) or n_trained < 2:
                    return None

                cleaned = clean_messages(final_msgs, enhance=True)
                total_chars = sum(_msg_char_len(m) for m in cleaned)
                max_asst = max((_msg_char_len(m) for m in cleaned if m.get("role") == "assistant"), default=0)
                if total_chars > MAX_TOTAL_CONV_CHARS or max_asst > MAX_ASST_CHARS:
                    return None
                if messages_have_loop(cleaned):
                    return None

                row_id = f"flywheel_prefix_repair::{op}::{task_id}::{hashlib.sha256(rollout_id.encode()).hexdigest()[:8]}"
                return {
                    "id": row_id,
                    "task_id": task_id,
                    "source_rollout_id": rollout_id,
                    "source_run": run_tag,
                    "source_task_file": source_path,
                    "operator": op,
                    "track": f"onpolicy_prefix_repair_{op}",
                    "failure_category": effective_cat,
                    "split": "train",
                    "passed": True,
                    "prefix_turns_masked": n_masked,
                    "repair_turns_trainable": n_trained,
                    "used_copy_from": has_copy_from,
                    "used_json_content": has_json_content,
                    "target_language": contract.get("language"),
                    "target_entry": target_entry,
                    "trigger_excerpt": trigger_excerpt[:200],
                    "messages": cleaned,
                }
    except Exception:
        return None


def run_engine1(
    transform_tasks: dict[str, tuple[str, str, dict[str, Any]]],
    ref_index: UnifiedReferenceIndex,
    blocklist: set[str],
    *,
    workers: int = 8,
    target_max_rows: int = 100,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Mine failed Stage 5 rollouts and build 60-100 live-verified prefix-repair trajectories."""
    print("[Engine 1] Mining non-loop failed Stage 5 rollouts for TransformRepoEnv prefix repair...", flush=True)
    # Candidate pool: deduplicate by (task_id, prefix_sha) so we get diverse real prefixes
    candidates_by_op: dict[str, list[tuple[int, tuple[Any, ...]]]] = collections.defaultdict(list)
    seen_prefix_keys: set[tuple[str, str]] = set()
    scanned_failed = 0
    matched_with_ref = 0

    cat_priority = {
        "missing_source_copy": 0,
        "json_or_ir_syntax_error": 1,
        "semantic_mismatch": 2,
        "wrong_entry_or_path": 3,
        "build_or_runtime_error": 4,
        "public_test_failed": 5,
        "tool_usage_or_path_error": 6,
        "stalled_after_partial_edit": 7,
        "tool_error": 8,
        "stalled_after_exploration": 9,
    }

    for run_tag, rdir in STAGE5_RUN_DIRS:
        p = rdir / "rollout_trajectories.jsonl"
        if not p.is_file():
            continue
        for line_idx, line in enumerate(p.open(encoding="utf-8")):
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("passed") or r.get("loop_detected"):
                continue
            tid = str(r.get("task_id") or r.get("id") or "")
            if not tid or is_blocked_id(tid, blocklist):
                continue
            info = transform_tasks.get(tid)
            if info is None:
                continue
            scanned_failed += 1
            op, src_path, task_row = info
            target_files = ref_index.resolve_files(tid)
            if not target_files:
                continue
            sel = _select_student_prefix(r)
            if sel is None:
                continue
            prefix_turns, fcat, trigger_excerpt = sel
            pref_sig = hashlib.sha256(
                json.dumps([[th or "", vis] for th, vis in prefix_turns], ensure_ascii=False).encode()
            ).hexdigest()[:16]
            if (tid, pref_sig) in seen_prefix_keys:
                continue
            seen_prefix_keys.add((tid, pref_sig))
            matched_with_ref += 1
            rid = str(r.get("id") or f"{run_tag}:{line_idx}")
            prio = cat_priority.get(fcat, 20)
            payload = (op, run_tag, rid, tid, task_row, prefix_turns, fcat, trigger_excerpt, target_files, src_path)
            candidates_by_op[op].append((prio, payload))

    print(
        f"[Engine 1] Scanned {scanned_failed} failed TransformRepoEnv rollouts -> "
        f"{matched_with_ref} distinct non-loop prefix candidates across { {k: len(v) for k, v in sorted(candidates_by_op.items())} }",
        flush=True,
    )

    # Order candidates per operator: prefer high-signal failure categories and distinct task IDs first
    selected_jobs: list[tuple[Any, ...]] = []
    # Generous per-operator job budget so after live verification we still hit 60-100 balanced rows
    op_job_caps = {
        "transpile": 45,
        "pseudo": 36,
        "specialize": 30,
        "interpreter": 32,
        "futamura_f23": 16,
    }
    for op, items in sorted(candidates_by_op.items()):
        # Sort by (priority, task_id) and interleave unique tasks before taking 2nd prefix per task
        items.sort(key=lambda x: (x[0], x[1][3], x[1][2]))
        by_tid: dict[str, list[tuple[int, tuple[Any, ...]]]] = collections.defaultdict(list)
        for it in items:
            by_tid[it[1][3]].append(it)
        cap = op_job_caps.get(op, 25)
        picked_op: list[tuple[Any, ...]] = []
        # Round-robin across unique tasks up to 2 distinct failure prefixes per task (more for futamura_f23 which has 4 unique tasks)
        max_per_tid = 3 if op == "futamura_f23" else 2
        for round_i in range(max_per_tid):
            tid_order = sorted(by_tid.keys(), key=lambda t: (by_tid[t][0][0], t))
            for tid in tid_order:
                if round_i < len(by_tid[tid]):
                    picked_op.append(by_tid[tid][round_i][1])
                    if len(picked_op) >= cap:
                        break
            if len(picked_op) >= cap:
                break
        selected_jobs.extend(picked_op)

    print(f"[Engine 1] Live-replaying & verifying {len(selected_jobs)} repair trajectories with {workers} workers...", flush=True)
    verified: list[dict[str, Any]] = []
    ok_by_op: collections.Counter[str] = collections.Counter()
    fail_by_op: collections.Counter[str] = collections.Counter()

    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
        futs = {pool.submit(_worker_build_prefix_repair, job): job[0] for job in selected_jobs}
        for fut in concurrent.futures.as_completed(futs):
            op = futs[fut]
            try:
                res = fut.result()
            except Exception:
                res = None
            if res is not None:
                verified.append(res)
                ok_by_op[op] += 1
            else:
                fail_by_op[op] += 1

    print(
        f"[Engine 1] Live-verified PASSED: {len(verified)}/{len(selected_jobs)} "
        f"| ok_by_op={dict(sorted(ok_by_op.items()))} | skipped_by_op={dict(sorted(fail_by_op.items()))}",
        flush=True,
    )

    # Balance across operators up to target_max_rows (keeping all futamura_f23 / minority ops first)
    verified.sort(key=lambda r: (cat_priority.get(r["failure_category"], 99), r["operator"], r["id"]))
    if len(verified) > target_max_rows:
        by_op: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
        for r in verified:
            by_op[r["operator"]].append(r)
        balanced: list[dict[str, Any]] = []
        op_order = ["futamura_f23", "specialize", "interpreter", "pseudo", "transpile"]
        while len(balanced) < target_max_rows:
            prog = False
            for op in op_order:
                if by_op[op]:
                    balanced.append(by_op[op].pop(0))
                    prog = True
                    if len(balanced) >= target_max_rows:
                        break
            if not prog:
                break
        verified = balanced

    rng = random.Random(seed)
    rng.shuffle(verified)

    stats = {
        "scanned_failed_rollouts": scanned_failed,
        "distinct_prefix_candidates": matched_with_ref,
        "attempted_live_repairs": len(selected_jobs),
        "live_verified_passed_total": sum(ok_by_op.values()),
        "selected_rows": len(verified),
        "by_operator": dict(collections.Counter(r["operator"] for r in verified)),
        "by_failure_category": dict(collections.Counter(r["failure_category"] for r in verified)),
        "by_source_run": dict(collections.Counter(r["source_run"] for r in verified)),
        "used_copy_from_rows": sum(1 for r in verified if r["used_copy_from"]),
        "used_json_content_rows": sum(1 for r in verified if r["used_json_content"]),
    }
    return verified, stats


# ---------------------------------------------------------------------------
# 4. Engine 2 — Alternating Encoder <-> Executor Co-Training
# ---------------------------------------------------------------------------


def _corrupt_json_value(raw_json: str) -> str:
    """Produce a structurally valid JSON string that is guaranteed semantically different from `raw_json`."""
    obj = json.loads(raw_json)
    if isinstance(obj, dict) and set(obj.keys()) == {"calls", "world", "root_mode"}:
        corrupted = copy.deepcopy(obj)
        if corrupted["calls"]:
            c0 = corrupted["calls"][0]
            if "return" in c0:
                val = c0["return"]
                if isinstance(val, bool):
                    c0["return"] = not val
                elif isinstance(val, (int, float)):
                    c0["return"] = val + 99991
                elif isinstance(val, str):
                    c0["return"] = val + "__CORRUPTED__"
                elif isinstance(val, list):
                    c0["return"] = val + ["__CORRUPTED__"]
                elif isinstance(val, dict):
                    c0["return"] = {**val, "__corrupted__": True}
                else:
                    c0["return"] = "__CORRUPTED__"
            else:
                c0["error"] = {"name": "CorruptedError", "message": "corrupted"}
        else:
            corrupted["root_mode"] = int(corrupted.get("root_mode", 448)) ^ 1
        return json.dumps(corrupted, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    if isinstance(obj, list):
        if obj and all(type(x) is int for x in obj):
            corrupted = list(obj)
            corrupted[0] = corrupted[0] + 1
            return json.dumps(corrupted, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        return json.dumps(obj + ["__CORRUPTED__"], ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    if isinstance(obj, dict):
        corrupted = dict(obj)
        corrupted["__corrupted_sentinel__"] = 99991
        return json.dumps(corrupted, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    if isinstance(obj, bool):
        return json.dumps(not obj)
    if isinstance(obj, (int, float)):
        return json.dumps(obj + 99991)
    if isinstance(obj, str):
        return json.dumps(obj + "__CORRUPTED__")
    return json.dumps("__CORRUPTED__")


def _extract_native_js_modules_from_task(task_row: dict[str, Any]) -> dict[str, str] | None:
    """Extract the upstream CommonJS .js source modules from a repo_transform_cli task for cross-verification."""
    v = task_row.get("verifier") or {}
    ws_files = v.get("workspace_files")
    if isinstance(ws_files, dict) and ws_files:
        mods = {str(k): str(val) for k, val in ws_files.items() if str(k).endswith(".js") and isinstance(val, str)}
        if mods:
            return mods
    tar_rel = v.get("source_tar_gz") or v.get("repo_tar_gz") or task_row.get("source_tar_gz") or task_row.get("repo_tar_gz")
    if not tar_rel:
        return None
    tar_path = Path(tar_rel)
    if not tar_path.is_absolute():
        tar_path = REPO_ROOT / tar_path
    if not tar_path.is_file():
        return None
    import tarfile

    mods: dict[str, str] = {}
    with tempfile.TemporaryDirectory(prefix="s5fly_nat_") as td:
        root = Path(td)
        with tarfile.open(tar_path, "r:*") as tf:
            tf.extractall(root, filter="data")
        for p in sorted(root.rglob("*.js")):
            if p.is_file() and not p.is_symlink():
                try:
                    mods[p.relative_to(root).as_posix()] = p.read_text(encoding="utf-8")
                except UnicodeDecodeError:
                    pass
    return mods or None


def _fresh_commonjs_fixtures(task_id: str) -> list[dict[str, Any]]:
    """Fresh edge-case inputs for bulk-package CommonJS artifacts (always cross-verified against native JS!)."""
    if task_id == "bulk-package/array-slice":
        return [
            {"calls": [{"args": [[10, 20, 30, 40, 50], -3, -1]}]},
            {"calls": [{"args": [["a", "b", "c", "d"], 1]}]},
            {"calls": [{"args": [[1, 2, 3], 5, 10]}]},
            {"calls": [{"args": [[7, 8, 9, 10], -10, 2]}]},
            {"calls": [{"args": [[], 0, 0]}]},
        ]
    if task_id == "bulk-package/path-is-absolute":
        return [
            {"calls": [{"args": ["/usr/local/bin"]}]},
            {"calls": [{"args": ["relative/path/file.txt"]}]},
            {"calls": [{"args": [""]}]},
            {"calls": [{"args": ["C:\\Windows\\System32"]}]},
            {"calls": [{"args": ["./index.js"]}]},
        ]
    if task_id == "bulk-package/is-obj":
        return [
            {"calls": [{"args": [{"k": [1, 2]}]}]},
            {"calls": [{"args": [None]}]},
            {"calls": [{"args": [[1, 2, 3]]}]},
            {"calls": [{"args": [42]}]},
        ]
    if task_id == "bulk-package/pascalcase":
        return [
            {"calls": [{"args": ["foo-bar_baz"]}]},
            {"calls": [{"args": ["XMLHttpRequest"]}]},
            {"calls": [{"args": ["  hello   world  "]}]},
            {"calls": [{"args": ["a.b.c"]}]},
        ]
    if task_id == "bulk-package/is-unc-path":
        return [
            {"calls": [{"args": ["\\\\server\\share\\file.txt"]}]},
            {"calls": [{"args": ["//server/share"]}]},
            {"calls": [{"args": ["/unix/path"]}]},
        ]
    if task_id == "bulk-package/is-valid-glob":
        return [
            {"calls": [{"args": ["src/**/*.js"]}]},
            {"calls": [{"args": [["*.md", "!README.md"]]}]},
            {"calls": [{"args": [""]}]},
            {"calls": [{"args": [123]}]},
        ]
    return []


def _fresh_jq_cases_for_rung(rung: str) -> list[tuple[str, list[Any]]]:
    """Fresh jq filter/input pairs tailored to the declared jq ladder rung (cross-verified via native /usr/bin/jq!)."""
    common: list[tuple[str, list[Any]]] = [
        (".a, .b", [{"a": 10, "b": 20}, {"a": 30, "b": 40}]),
        (".items[]", [{"items": ["x", "y", "z"]}]),
        (".user.name", [{"user": {"name": "ada"}}, {"user": {"name": "grace"}}]),
        (".[1]", [[100, 200, 300], ["p", "q"]]),
        (".nested.arr[0]", [{"nested": {"arr": [7, 8, 9]}}]),
    ]
    if rung in ("precedence", "semantic-operations", "parser", "parser-and-semantics", "whole-interpreter"):
        common.extend([
            (".a + .b * 2", [{"a": 3, "b": 4}, {"a": 10, "b": -2}]),
            ("(.a + .b) * 2", [{"a": 3, "b": 4}]),
            (".x | . + 1 | . * 3", [{"x": 5}, {"x": 0}]),
        ])
    return common


def _run_native_jq(filter_src: str, inputs: list[Any], jq_sha256: str | None = None) -> list[Any] | None:
    """Execute filter_src on inputs with sandboxed native /usr/bin/jq."""
    jq_bin = shutil.which("jq")
    if not jq_bin:
        return None
    if jq_sha256:
        with open(jq_bin, "rb") as fh:
            if hashlib.file_digest(fh, "sha256").hexdigest() != jq_sha256:
                return None
    stdin_lines = "\n".join(json.dumps(x, ensure_ascii=False) for x in inputs) + "\n"
    try:
        mounts = ["--ro-bind", jq_bin, "/jq", "--tmpfs", "/tmp", "--dev", "/dev"]
        for d in ("/lib", "/lib64", "/usr/lib"):
            if Path(d).exists():
                mounts += ["--ro-bind", d, d]
        code, stdout, _, _ = bwrap_invoke(mounts, ["/jq", "-c", "--", filter_src], cwd="/tmp", stdin=stdin_lines.encode(), seconds=3)
        if code != 0:
            return None
        return [json.loads(line) for line in stdout.decode("utf-8").splitlines() if line.strip()]
    except Exception:
        return None


def _run_host_js_interpreter(source: str, cases_args: list[list[Any]]) -> list[dict[str, Any]] | None:
    payload = {"format": "host-js", "source": source, "programs": cases_args}
    try:
        proc = subprocess.run(
            ["node", str(REPO_ROOT / "tools/interpreter_encoder/languages/apply.mjs")],
            input=json.dumps(payload),
            text=True,
            capture_output=True,
            timeout=3 * len(cases_args) + 10,
        )
        if proc.returncode != 0:
            return None
        return json.loads(proc.stdout)["results"]
    except Exception:
        return None


def _verify_and_package_apply_row(row: dict[str, Any], gold_text: str) -> dict[str, Any] | None:
    """Verify gold PASS + corrupted REJECT through dispatch_unified_verifier."""
    g_res = dispatch_unified_verifier(row, gold_text)
    if not g_res.get("passed"):
        return None
    corrupted = _corrupt_json_value(gold_text)
    c_res = dispatch_unified_verifier(row, corrupted)
    if c_res.get("passed"):
        return None
    return row


def _worker_build_encoder_apply(job: tuple[Any, ...]) -> list[dict[str, Any]]:
    """Execute one model-generated verified artifact on concealed + fresh cross-verified inputs."""
    (
        aid,
        run_tag,
        src_jsonl_name,
        store_path,
        task_id,
        art_meta,
        task_kind,
        task_row,
    ) = job

    lang = str(art_meta.get("language") or "")
    exports = list((art_meta.get("run_interface") or {}).get("exports") or [])
    entry = str(art_meta.get("entry") or "")
    tree_sha = str(art_meta.get("tree_sha256") or "")
    rows_out: list[dict[str, Any]] = []

    try:
        with artifact_checkout(Path(store_path), aid) as (meta, root):
            # --- Case 1: lm.pseudo/1 CommonJS package -> neural_package_apply ---
            if lang == "lm.pseudo/1" and exports == ["commonjs"] and task_kind == "transform":
                modules = {
                    p.relative_to(root).as_posix().removesuffix(".ir.json"): restore_module(json.loads(p.read_text(encoding="utf-8")))
                    for p in sorted(root.rglob("*.ir.json"))
                }
                if not modules:
                    return []
                entry_mod = entry.removesuffix(".ir.json")
                files_rendered = {k: pseudo_text_render(v) for k, v in modules.items()}
                priv_cases = list((task_row.get("verifier") or {}).get("private_cases") or [])

                # 1a. Execute on concealed private cases (up to 10 evenly spaced per artifact)
                if len(priv_cases) > 10:
                    idxs = [int(i * len(priv_cases) / 10) for i in range(10)]
                    picked_priv = [(idx, priv_cases[idx]) for idx in idxs]
                else:
                    picked_priv = list(enumerate(priv_cases))

                for c_idx, case in picked_priv:
                    fixture = case["fixture"]
                    native_obs = case["observable"]
                    try:
                        actual, _ = pseudo_pkg_execute("pseudo", modules, entry_mod, fixture)
                    except Exception:
                        continue
                    expected_json = json.dumps(native_obs, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
                    actual_json = json.dumps(actual, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
                    if not verify_downstream({"verifier": {"expected_json": expected_json}}, actual_json)["passed"]:
                        continue
                    start_mod = fixture.get("entry", entry_mod)
                    prompt = executor_prompt(modules, start_mod, fixture, files=files_rendered)
                    if len(prompt) > 48000:
                        continue
                    row = {
                        "id": f"flywheel_apply::pkg::{task_id}::{tree_sha[:10]}::priv{c_idx}",
                        "task_id": task_id,
                        "artifact_id": aid,
                        "artifact_tree_sha256": tree_sha,
                        "source_run": run_tag,
                        "source_file": src_jsonl_name,
                        "artifact_language": lang,
                        "case_origin": "concealed_private_case",
                        "track": "onpolicy_encoder_executor_package_apply",
                        "split": "train",
                        "passed": True,
                        "messages": [
                            {"role": "user", "content": prompt},
                            {"role": "assistant", "content": actual_json, "trainable": True},
                        ],
                        "verifier": {"kind": "neural_package_apply", "expected_json": actual_json},
                    }
                    checked = _verify_and_package_apply_row(row, actual_json)
                    if checked is not None:
                        rows_out.append(checked)

                # 1b. Execute on fresh valid edge-case inputs cross-verified against original native upstream JS!
                fresh_list = _fresh_commonjs_fixtures(task_id)
                if fresh_list:
                    native_mods = _extract_native_js_modules_from_task(task_row)
                    if native_mods:
                        for f_idx, fixture in enumerate(fresh_list):
                            try:
                                nat_obs, _ = pseudo_pkg_execute("native", native_mods, entry_mod, fixture)
                                ir_obs, _ = pseudo_pkg_execute("pseudo", modules, entry_mod, fixture)
                            except Exception:
                                continue
                            nat_json = json.dumps(nat_obs, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
                            ir_json = json.dumps(ir_obs, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
                            if not verify_downstream({"verifier": {"expected_json": nat_json}}, ir_json)["passed"]:
                                continue
                            start_mod = fixture.get("entry", entry_mod)
                            prompt = executor_prompt(modules, start_mod, fixture, files=files_rendered)
                            if len(prompt) > 48000:
                                continue
                            row = {
                                "id": f"flywheel_apply::pkg::{task_id}::{tree_sha[:10]}::fresh{f_idx}",
                                "task_id": task_id,
                                "artifact_id": aid,
                                "artifact_tree_sha256": tree_sha,
                                "source_run": run_tag,
                                "source_file": src_jsonl_name,
                                "artifact_language": lang,
                                "case_origin": "fresh_native_cross_verified",
                                "track": "onpolicy_encoder_executor_package_apply",
                                "split": "train",
                                "passed": True,
                                "messages": [
                                    {"role": "user", "content": prompt},
                                    {"role": "assistant", "content": ir_json, "trainable": True},
                                ],
                                "verifier": {"kind": "neural_package_apply", "expected_json": ir_json},
                            }
                            checked = _verify_and_package_apply_row(row, ir_json)
                            if checked is not None:
                                rows_out.append(checked)

            # --- Case 2: lm.pseudo/1 gettext plural index(count) -> neural_interpreter_apply ---
            elif lang == "lm.pseudo/1" and exports == ["index(count)"] and task_kind == "transform":
                ir = restore_module(json.loads((root / entry).read_text(encoding="utf-8")))
                ir_text = pseudo_text_render(ir)
                guide = pseudo_text_reference(compact_data=True)
                priv_cases = list((task_row.get("verifier") or {}).get("private_cases") or [])
                for c_idx, case in enumerate(priv_cases[:3]):
                    counts = list(case["counts"])
                    expected = list(case["indices"])
                    # Limit vector to <= 40 items for crisp executor supervision
                    if len(counts) > 40:
                        step = max(1, len(counts) // 32)
                        counts = counts[::step][:32]
                        expected = expected[::step][:32]
                    try:
                        outputs = pseudo_plural_run("apply", ir=ir, counts=counts)
                    except Exception:
                        continue
                    if not (isinstance(outputs, list) and all(type(v) is int for v in outputs) and outputs == expected):
                        continue
                    gold_json = json.dumps(outputs, separators=(",", ":"), allow_nan=False)
                    prompt = (
                        "Execute index(count) in this frozen lm.pseudo/1 module on every integer in the supplied counts list. "
                        "Return the exact plural indices in order as a single JSON array of integers only.\n"
                        + guide
                        + "\nFrozen lm.pseudo/1 module:\n"
                        + ir_text
                        + "\nCounts: "
                        + json.dumps(counts, separators=(",", ":"))
                    )
                    row = {
                        "id": f"flywheel_apply::plural::{task_id}::{tree_sha[:10]}::priv{c_idx}",
                        "task_id": task_id,
                        "artifact_id": aid,
                        "artifact_tree_sha256": tree_sha,
                        "source_run": run_tag,
                        "source_file": src_jsonl_name,
                        "artifact_language": lang,
                        "case_origin": "concealed_private_case",
                        "track": "onpolicy_encoder_executor_plural_apply",
                        "split": "train",
                        "passed": True,
                        "messages": [
                            {"role": "user", "content": prompt},
                            {"role": "assistant", "content": gold_json, "trainable": True},
                        ],
                        "verifier": {"kind": "neural_interpreter_apply", "expected_json": gold_json},
                    }
                    checked = _verify_and_package_apply_row(row, gold_json)
                    if checked is not None:
                        rows_out.append(checked)

                # Also add 1 fresh boundary counts slice from private_cases if >= 32 items (different offset)
                if priv_cases and len(priv_cases[0]["counts"]) >= 24:
                    full_c = priv_cases[0]["counts"]
                    full_e = priv_cases[0]["indices"]
                    idxs = sorted({0, 1, 2, 3, 4, 5, 10, 11, 12, 13, 14, 19, 20, 21, 22, len(full_c) - 1} & set(range(len(full_c))))
                    sub_c = [full_c[i] for i in idxs]
                    sub_e = [full_e[i] for i in idxs]
                    try:
                        outputs = pseudo_plural_run("apply", ir=ir, counts=sub_c)
                    except Exception:
                        outputs = None
                    if isinstance(outputs, list) and all(type(v) is int for v in outputs) and outputs == sub_e:
                        gold_json = json.dumps(outputs, separators=(",", ":"), allow_nan=False)
                        prompt = (
                            "Execute index(count) in this frozen lm.pseudo/1 module on every integer in the supplied counts list. "
                            "Return the exact plural indices in order as a single JSON array of integers only.\n"
                            + guide
                            + "\nFrozen lm.pseudo/1 module:\n"
                            + ir_text
                            + "\nCounts: "
                            + json.dumps(sub_c, separators=(",", ":"))
                        )
                        row = {
                            "id": f"flywheel_apply::plural::{task_id}::{tree_sha[:10]}::boundary",
                            "task_id": task_id,
                            "artifact_id": aid,
                            "artifact_tree_sha256": tree_sha,
                            "source_run": run_tag,
                            "source_file": src_jsonl_name,
                            "artifact_language": lang,
                            "case_origin": "concealed_boundary_slice",
                            "track": "onpolicy_encoder_executor_plural_apply",
                            "split": "train",
                            "passed": True,
                            "messages": [
                                {"role": "user", "content": prompt},
                                {"role": "assistant", "content": gold_json, "trainable": True},
                            ],
                            "verifier": {"kind": "neural_interpreter_apply", "expected_json": gold_json},
                        }
                        checked = _verify_and_package_apply_row(row, gold_json)
                        if checked is not None:
                            rows_out.append(checked)

            # --- Case 3: lm.pseudo/1 binary schema parse(hex) -> neural_interpreter_apply ---
            elif lang == "lm.pseudo/1" and exports == ["parse(hex)"] and task_kind == "transform":
                ir = restore_module(json.loads((root / entry).read_text(encoding="utf-8")))
                ir_text = pseudo_text_render(ir)
                guide = pseudo_text_reference(compact_data=True)
                priv_cases = list((task_row.get("verifier") or {}).get("private_cases") or [])
                for c_idx, case in enumerate(priv_cases):
                    hex_in = str(case["hex"])
                    expected = case["value"]
                    try:
                        actual = pseudo_plural_run("apply-one", ir=ir, args=[hex_in])
                    except Exception:
                        continue
                    if semantic_observation(json.dumps(actual).encode()) != semantic_observation(json.dumps(expected).encode()):
                        continue
                    gold_json = json.dumps(actual, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
                    prompt = (
                        "Execute parse(hex) in this frozen lm.pseudo/1 binary parser module on the supplied hexadecimal byte string. "
                        "Return the exact parsed JSON value only.\n"
                        + guide
                        + "\nFrozen lm.pseudo/1 module:\n"
                        + ir_text
                        + "\nInput hex: "
                        + json.dumps(hex_in)
                    )
                    if len(prompt) > 48000:
                        continue
                    row = {
                        "id": f"flywheel_apply::schema::{task_id}::{tree_sha[:10]}::priv{c_idx}",
                        "task_id": task_id,
                        "artifact_id": aid,
                        "artifact_tree_sha256": tree_sha,
                        "source_run": run_tag,
                        "source_file": src_jsonl_name,
                        "artifact_language": lang,
                        "case_origin": "concealed_private_case",
                        "track": "onpolicy_encoder_executor_schema_apply",
                        "split": "train",
                        "passed": True,
                        "messages": [
                            {"role": "user", "content": prompt},
                            {"role": "assistant", "content": gold_json, "trainable": True},
                        ],
                        "verifier": {"kind": "neural_interpreter_apply", "expected_json": gold_json},
                    }
                    checked = _verify_and_package_apply_row(row, gold_json)
                    if checked is not None:
                        rows_out.append(checked)

            # --- Case 4: lm.pseudo/1 apply(filter,inputs) (jq-fade-lm.pseudo & property-projections) ---
            elif lang == "lm.pseudo/1" and exports == ["apply(filter,inputs)"]:
                ir = restore_module(json.loads((root / entry).read_text(encoding="utf-8")))
                ir_text = pseudo_text_render(ir)
                guide = pseudo_text_reference(compact_data=True)
                if task_kind == "transform":
                    priv_cases = list((task_row.get("verifier") or {}).get("private_cases") or [])
                    if priv_cases:
                        results = pseudo_apply_arguments(ir, [c["arguments"] for c in priv_cases])
                        for c_idx, (case, out) in enumerate(zip(priv_cases, results)):
                            if "value" not in out:
                                continue
                            val = out["value"]
                            if semantic_observation(json.dumps(val).encode()) != semantic_observation(case["expected_json"].encode()):
                                continue
                            gold_json = json.dumps(val, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
                            prompt = (
                                "Mentally apply the frozen lm.pseudo/1 module's exported function to the supplied arguments. "
                                "Return one semantic JSON value only.\n"
                                + guide
                                + "\nFrozen lm.pseudo/1 module:\n"
                                + ir_text
                                + "\nArguments:\n"
                                + json.dumps(case["arguments"], ensure_ascii=False, sort_keys=True, separators=(",", ":"))
                            )
                            if len(prompt) > 48000:
                                continue
                            row = {
                                "id": f"flywheel_apply::ir_interp::{task_id}::{tree_sha[:10]}::priv{c_idx}",
                                "task_id": task_id,
                                "artifact_id": aid,
                                "artifact_tree_sha256": tree_sha,
                                "source_run": run_tag,
                                "source_file": src_jsonl_name,
                                "artifact_language": lang,
                                "case_origin": "concealed_private_case",
                                "track": "onpolicy_encoder_executor_interpreter_apply",
                                "split": "train",
                                "passed": True,
                                "messages": [
                                    {"role": "user", "content": prompt},
                                    {"role": "assistant", "content": gold_json, "trainable": True},
                                ],
                                "verifier": {"kind": "neural_interpreter_apply", "expected_json": gold_json},
                            }
                            checked = _verify_and_package_apply_row(row, gold_json)
                            if checked is not None:
                                rows_out.append(checked)

                    # Fresh native jq cross-verified cases for lm.pseudo/1 jq artifacts too!
                    rung = str(task_row.get("rung") or "")
                    fresh_jq = _fresh_jq_cases_for_rung(rung)
                    if fresh_jq:
                        fresh_args = [[f, inp] for f, inp in fresh_jq]
                        try:
                            f_results = pseudo_apply_arguments(ir, fresh_args)
                        except Exception:
                            f_results = []
                        for f_idx, ((flt, inps), out) in enumerate(zip(fresh_jq, f_results)):
                            val = out.get("value")
                            if not isinstance(val, list):
                                continue
                            nat_val = _run_native_jq(flt, inps, v.get("jq_sha256"))
                            if nat_val is None:
                                continue
                            if semantic_observation(json.dumps(val).encode()) != semantic_observation(json.dumps(nat_val).encode()):
                                continue
                            gold_json = json.dumps(val, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
                            prompt = (
                                "Mentally execute the frozen lm.pseudo/1 jq interpreter module on the supplied [filter, inputs] arguments. "
                                "Use the supplied interpreter to determine exact emissions. Return one JSON array only.\n"
                                + guide
                                + "\nFrozen interpreter:\n"
                                + ir_text
                                + "\nGuest arguments:\n"
                                + json.dumps([flt, inps], ensure_ascii=False, sort_keys=True, separators=(",", ":"))
                            )
                            if len(prompt) > 48000:
                                continue
                            row = {
                                "id": f"flywheel_apply::jq_ir::{task_id}::{tree_sha[:10]}::fresh{f_idx}",
                                "task_id": task_id,
                                "artifact_id": aid,
                                "artifact_tree_sha256": tree_sha,
                                "source_run": run_tag,
                                "source_file": src_jsonl_name,
                                "artifact_language": lang,
                                "case_origin": "fresh_native_jq_cross_verified",
                                "track": "onpolicy_encoder_executor_interpreter_apply",
                                "split": "train",
                                "passed": True,
                                "messages": [
                                    {"role": "user", "content": prompt},
                                    {"role": "assistant", "content": gold_json, "trainable": True},
                                ],
                                "verifier": {"kind": "neural_interpreter_apply", "expected_json": gold_json},
                            }
                            checked = _verify_and_package_apply_row(row, gold_json)
                            if checked is not None:
                                rows_out.append(checked)
                elif task_kind == "probe":
                    v = task_row.get("verifier") or {}
                    query_cases = list(v.get("query") or [])
                    if query_cases:
                        results = pseudo_apply_arguments(ir, [c["arguments"] for c in query_cases])
                        for c_idx, (case, out) in enumerate(zip(query_cases, results)):
                            val = out.get("value")
                            if not isinstance(val, list):
                                continue
                            if semantic_observation(json.dumps(val).encode()) != semantic_observation(case["expected_array"].encode()):
                                continue
                            gold_json = json.dumps(val, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
                            prompt = (
                                "Mentally execute the frozen lm.pseudo/1 jq interpreter module on the supplied [filter, inputs] arguments. "
                                "Use the supplied interpreter to determine exact emissions. Return one JSON array only.\n"
                                + guide
                                + "\nFrozen interpreter:\n"
                                + ir_text
                                + "\nGuest arguments:\n"
                                + json.dumps(case["arguments"], ensure_ascii=False, sort_keys=True, separators=(",", ":"))
                            )
                            if len(prompt) > 48000:
                                continue
                            row = {
                                "id": f"flywheel_apply::jq_ir::{task_id}::{tree_sha[:10]}::q{c_idx}",
                                "task_id": task_id,
                                "artifact_id": aid,
                                "artifact_tree_sha256": tree_sha,
                                "source_run": run_tag,
                                "source_file": src_jsonl_name,
                                "artifact_language": lang,
                                "case_origin": "concealed_sealed_query",
                                "track": "onpolicy_encoder_executor_interpreter_apply",
                                "split": "train",
                                "passed": True,
                                "messages": [
                                    {"role": "user", "content": prompt},
                                    {"role": "assistant", "content": gold_json, "trainable": True},
                                ],
                                "verifier": {"kind": "neural_interpreter_apply", "expected_json": gold_json},
                            }
                            checked = _verify_and_package_apply_row(row, gold_json)
                            if checked is not None:
                                rows_out.append(checked)

                    # Fresh native jq cross-verified cases for lm.pseudo/1 jq artifacts too!
                    rung = str(task_row.get("rung") or "")
                    fresh_jq = _fresh_jq_cases_for_rung(rung)
                    if fresh_jq:
                        fresh_args = [[f, inp] for f, inp in fresh_jq]
                        try:
                            f_results = pseudo_apply_arguments(ir, fresh_args)
                        except Exception:
                            f_results = []
                        for f_idx, ((flt, inps), out) in enumerate(zip(fresh_jq, f_results)):
                            val = out.get("value")
                            if not isinstance(val, list):
                                continue
                            nat_val = _run_native_jq(flt, inps, v.get("jq_sha256"))
                            if nat_val is None:
                                continue
                            if semantic_observation(json.dumps(val).encode()) != semantic_observation(json.dumps(nat_val).encode()):
                                continue
                            gold_json = json.dumps(val, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
                            prompt = (
                                "Mentally execute the frozen lm.pseudo/1 jq interpreter module on the supplied [filter, inputs] arguments. "
                                "Use the supplied interpreter to determine exact emissions. Return one JSON array only.\n"
                                + guide
                                + "\nFrozen interpreter:\n"
                                + ir_text
                                + "\nGuest arguments:\n"
                                + json.dumps([flt, inps], ensure_ascii=False, sort_keys=True, separators=(",", ":"))
                            )
                            if len(prompt) > 48000:
                                continue
                            row = {
                                "id": f"flywheel_apply::jq_ir::{task_id}::{tree_sha[:10]}::fresh{f_idx}",
                                "task_id": task_id,
                                "artifact_id": aid,
                                "artifact_tree_sha256": tree_sha,
                                "source_run": run_tag,
                                "source_file": src_jsonl_name,
                                "artifact_language": lang,
                                "case_origin": "fresh_native_jq_cross_verified",
                                "track": "onpolicy_encoder_executor_interpreter_apply",
                                "split": "train",
                                "passed": True,
                                "messages": [
                                    {"role": "user", "content": prompt},
                                    {"role": "assistant", "content": gold_json, "trainable": True},
                                ],
                                "verifier": {"kind": "neural_interpreter_apply", "expected_json": gold_json},
                            }
                            checked = _verify_and_package_apply_row(row, gold_json)
                            if checked is not None:
                                rows_out.append(checked)

            # --- Case 5: host-js jq interpreter -> neural_interpreter_apply ---
            elif lang == "host-js" and exports == ["apply(filter,inputs)"] and task_kind == "probe":
                src_js = (root / entry).read_text(encoding="utf-8")
                v = task_row.get("verifier") or {}
                query_cases = list(v.get("query") or [])
                if query_cases:
                    results = _run_host_js_interpreter(src_js, [c["arguments"] for c in query_cases])
                    if results and len(results) == len(query_cases):
                        for c_idx, (case, out) in enumerate(zip(query_cases, results)):
                            val = out.get("value")
                            if not isinstance(val, list):
                                continue
                            if semantic_observation(json.dumps(val).encode()) != semantic_observation(case["expected_array"].encode()):
                                continue
                            gold_json = json.dumps(val, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
                            prompt = (
                                "Execute the jq filter on the supplied inputs using the given JavaScript interpreter module. "
                                "Return the exact emitted values as one JSON array only.\n"
                                + src_js
                                + "\nGuest arguments [filter, inputs]:\n"
                                + json.dumps(case["arguments"], ensure_ascii=False, sort_keys=True, separators=(",", ":"))
                            )
                            if len(prompt) > 48000:
                                continue
                            row = {
                                "id": f"flywheel_apply::jq_js::{task_id}::{tree_sha[:10]}::q{c_idx}",
                                "task_id": task_id,
                                "artifact_id": aid,
                                "artifact_tree_sha256": tree_sha,
                                "source_run": run_tag,
                                "source_file": src_jsonl_name,
                                "artifact_language": lang,
                                "case_origin": "concealed_sealed_query",
                                "track": "onpolicy_encoder_executor_interpreter_apply",
                                "split": "train",
                                "passed": True,
                                "messages": [
                                    {"role": "user", "content": prompt},
                                    {"role": "assistant", "content": gold_json, "trainable": True},
                                ],
                                "verifier": {"kind": "neural_interpreter_apply", "expected_json": gold_json},
                            }
                            checked = _verify_and_package_apply_row(row, gold_json)
                            if checked is not None:
                                rows_out.append(checked)

                    # Fresh native jq cross-verified cases for lm.pseudo/1 jq artifacts too!
                    rung = str(task_row.get("rung") or "")
                    fresh_jq = _fresh_jq_cases_for_rung(rung)
                    if fresh_jq:
                        fresh_args = [[f, inp] for f, inp in fresh_jq]
                        try:
                            f_results = pseudo_apply_arguments(ir, fresh_args)
                        except Exception:
                            f_results = []
                        for f_idx, ((flt, inps), out) in enumerate(zip(fresh_jq, f_results)):
                            val = out.get("value")
                            if not isinstance(val, list):
                                continue
                            nat_val = _run_native_jq(flt, inps, v.get("jq_sha256"))
                            if nat_val is None:
                                continue
                            if semantic_observation(json.dumps(val).encode()) != semantic_observation(json.dumps(nat_val).encode()):
                                continue
                            gold_json = json.dumps(val, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
                            prompt = (
                                "Mentally execute the frozen lm.pseudo/1 jq interpreter module on the supplied [filter, inputs] arguments. "
                                "Use the supplied interpreter to determine exact emissions. Return one JSON array only.\n"
                                + guide
                                + "\nFrozen interpreter:\n"
                                + ir_text
                                + "\nGuest arguments:\n"
                                + json.dumps([flt, inps], ensure_ascii=False, sort_keys=True, separators=(",", ":"))
                            )
                            if len(prompt) > 48000:
                                continue
                            row = {
                                "id": f"flywheel_apply::jq_ir::{task_id}::{tree_sha[:10]}::fresh{f_idx}",
                                "task_id": task_id,
                                "artifact_id": aid,
                                "artifact_tree_sha256": tree_sha,
                                "source_run": run_tag,
                                "source_file": src_jsonl_name,
                                "artifact_language": lang,
                                "case_origin": "fresh_native_jq_cross_verified",
                                "track": "onpolicy_encoder_executor_interpreter_apply",
                                "split": "train",
                                "passed": True,
                                "messages": [
                                    {"role": "user", "content": prompt},
                                    {"role": "assistant", "content": gold_json, "trainable": True},
                                ],
                                "verifier": {"kind": "neural_interpreter_apply", "expected_json": gold_json},
                            }
                            checked = _verify_and_package_apply_row(row, gold_json)
                            if checked is not None:
                                rows_out.append(checked)

                # Fresh native jq cross-verified cases for host-js artifacts
                rung = str(task_row.get("rung") or "")
                fresh_jq = _fresh_jq_cases_for_rung(rung)
                if fresh_jq:
                    fresh_args = [[f, inp] for f, inp in fresh_jq]
                    results = _run_host_js_interpreter(src_js, fresh_args)
                    if results and len(results) == len(fresh_jq):
                        for f_idx, ((flt, inps), out) in enumerate(zip(fresh_jq, results)):
                            val = out.get("value")
                            if not isinstance(val, list):
                                continue
                            nat_val = _run_native_jq(flt, inps, v.get("jq_sha256"))
                            if nat_val is None:
                                continue
                            if semantic_observation(json.dumps(val).encode()) != semantic_observation(json.dumps(nat_val).encode()):
                                continue
                            gold_json = json.dumps(val, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
                            prompt = (
                                "Execute the jq filter on the supplied inputs using the given JavaScript interpreter module. "
                                "Return the exact emitted values as one JSON array only.\n"
                                + src_js
                                + "\nGuest arguments [filter, inputs]:\n"
                                + json.dumps([flt, inps], ensure_ascii=False, sort_keys=True, separators=(",", ":"))
                            )
                            row = {
                                "id": f"flywheel_apply::jq_js::{task_id}::{tree_sha[:10]}::fresh{f_idx}",
                                "task_id": task_id,
                                "artifact_id": aid,
                                "artifact_tree_sha256": tree_sha,
                                "source_run": run_tag,
                                "source_file": src_jsonl_name,
                                "artifact_language": lang,
                                "case_origin": "fresh_native_jq_cross_verified",
                                "track": "onpolicy_encoder_executor_interpreter_apply",
                                "split": "train",
                                "passed": True,
                                "messages": [
                                    {"role": "user", "content": prompt},
                                    {"role": "assistant", "content": gold_json, "trainable": True},
                                ],
                                "verifier": {"kind": "neural_interpreter_apply", "expected_json": gold_json},
                            }
                            checked = _verify_and_package_apply_row(row, gold_json)
                            if checked is not None:
                                rows_out.append(checked)

                    # Fresh native jq cross-verified cases for lm.pseudo/1 jq artifacts too!
                    rung = str(task_row.get("rung") or "")
                    fresh_jq = _fresh_jq_cases_for_rung(rung)
                    if fresh_jq:
                        fresh_args = [[f, inp] for f, inp in fresh_jq]
                        try:
                            f_results = pseudo_apply_arguments(ir, fresh_args)
                        except Exception:
                            f_results = []
                        for f_idx, ((flt, inps), out) in enumerate(zip(fresh_jq, f_results)):
                            val = out.get("value")
                            if not isinstance(val, list):
                                continue
                            nat_val = _run_native_jq(flt, inps, v.get("jq_sha256"))
                            if nat_val is None:
                                continue
                            if semantic_observation(json.dumps(val).encode()) != semantic_observation(json.dumps(nat_val).encode()):
                                continue
                            gold_json = json.dumps(val, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
                            prompt = (
                                "Mentally execute the frozen lm.pseudo/1 jq interpreter module on the supplied [filter, inputs] arguments. "
                                "Use the supplied interpreter to determine exact emissions. Return one JSON array only.\n"
                                + guide
                                + "\nFrozen interpreter:\n"
                                + ir_text
                                + "\nGuest arguments:\n"
                                + json.dumps([flt, inps], ensure_ascii=False, sort_keys=True, separators=(",", ":"))
                            )
                            if len(prompt) > 48000:
                                continue
                            row = {
                                "id": f"flywheel_apply::jq_ir::{task_id}::{tree_sha[:10]}::fresh{f_idx}",
                                "task_id": task_id,
                                "artifact_id": aid,
                                "artifact_tree_sha256": tree_sha,
                                "source_run": run_tag,
                                "source_file": src_jsonl_name,
                                "artifact_language": lang,
                                "case_origin": "fresh_native_jq_cross_verified",
                                "track": "onpolicy_encoder_executor_interpreter_apply",
                                "split": "train",
                                "passed": True,
                                "messages": [
                                    {"role": "user", "content": prompt},
                                    {"role": "assistant", "content": gold_json, "trainable": True},
                                ],
                                "verifier": {"kind": "neural_interpreter_apply", "expected_json": gold_json},
                            }
                            checked = _verify_and_package_apply_row(row, gold_json)
                            if checked is not None:
                                rows_out.append(checked)
    except Exception:
        return []

    return rows_out


def run_engine2(
    transform_tasks: dict[str, tuple[str, str, dict[str, Any]]],
    probe_tasks: dict[str, tuple[str, dict[str, Any]]],
    blocklist: set[str],
    *,
    workers: int = 8,
    target_max_rows: int = 160,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Harvest model-generated verified artifacts and generate co-trained Apply rows."""
    print("[Engine 2] Discovering model-generated verified lm.pseudo/1 and host-js artifacts...", flush=True)
    # Deduplicate by (language, tree_sha256) so we reuse every distinct model-generated artifact
    unique_artifacts: dict[tuple[str, str], tuple[Any, ...]] = {}

    for run_tag, rdir in STAGE5_RUN_DIRS:
        store = rdir / "repo-artifacts"
        if not store.is_dir():
            continue
        # Prioritize distill_trajectories.jsonl first, then passing rollout_trajectories.jsonl
        for fn in ("distill_trajectories.jsonl", "rollout_trajectories.jsonl"):
            p = rdir / fn
            if not p.is_file():
                continue
            for line in p.open(encoding="utf-8"):
                if not line.strip():
                    continue
                r = json.loads(line)
                if not r.get("passed"):
                    continue
                tid = str(r.get("task_id") or r.get("id") or "")
                if not tid or is_blocked_id(tid, blocklist):
                    continue
                art = r.get("artifact")
                if not isinstance(art, dict):
                    for m in reversed(r.get("messages") or []):
                        if m.get("role") == "tool" and '"artifact"' in str(m.get("content", "")):
                            try:
                                d = json.loads(m["content"])
                                if isinstance(d.get("artifact"), dict) and d.get("passed"):
                                    art = d["artifact"]
                                    break
                            except Exception:
                                pass
                if not isinstance(art, dict):
                    continue
                lang = str(art.get("language") or "")
                if lang not in ("lm.pseudo/1", "host-js"):
                    continue
                aid = str(art.get("artifact_id") or "")
                hexid = aid.removeprefix("sha256:")
                tsha = str(art.get("tree_sha256") or "")
                if not hexid or not tsha or not (store / hexid).is_file():
                    continue
                if tid in transform_tasks:
                    tkind = "transform"
                    trow = transform_tasks[tid][2]
                elif tid in probe_tasks:
                    tkind = "probe"
                    trow = probe_tasks[tid][1]
                else:
                    continue
                key = (lang, tsha)
                if key not in unique_artifacts:
                    unique_artifacts[key] = (aid, run_tag, fn, str(store), tid, art, tkind, trow)

    jobs = list(unique_artifacts.values())
    print(
        f"[Engine 2] Found {len(jobs)} distinct live verified model artifacts "
        f"({dict(collections.Counter(j[5]['language'] for j in jobs))}). Executing natively with {workers} workers...",
        flush=True,
    )

    raw_rows: list[dict[str, Any]] = []
    artifacts_yielding: set[str] = set()
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(_worker_build_encoder_apply, job) for job in jobs]
        for fut in concurrent.futures.as_completed(futs):
            try:
                res_list = fut.result()
            except Exception:
                res_list = []
            for row in res_list:
                raw_rows.append(row)
                artifacts_yielding.add(row["artifact_tree_sha256"])

    # Deduplicate by exact prompt SHA256
    deduped: list[dict[str, Any]] = []
    seen_prompt_sha: set[str] = set()
    for r in sorted(raw_rows, key=lambda x: x["id"]):
        psha = hashlib.sha256(str(r["messages"][0]["content"]).encode("utf-8")).hexdigest()
        if psha in seen_prompt_sha:
            continue
        seen_prompt_sha.add(psha)
        deduped.append(r)

    print(
        f"[Engine 2] Natively verified & deduped {len(deduped)} apply rows from "
        f"{len(artifacts_yielding)}/{len(jobs)} distinct model artifacts "
        f"({dict(collections.Counter(r['verifier']['kind'] for r in deduped))})",
        flush=True,
    )

    # Balance across ALL distinct model artifacts first, then across (track, task_id) buckets!
    if len(deduped) > target_max_rows:
        by_artifact: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
        for r in deduped:
            by_artifact[r["artifact_tree_sha256"]].append(r)
        selected: list[dict[str, Any]] = []
        selected_ids: set[str] = set()
        # Pass 1: guarantee at least 1 row from EVERY single distinct verified artifact!
        for tsha in sorted(by_artifact.keys()):
            if by_artifact[tsha] and len(selected) < target_max_rows:
                first = by_artifact[tsha].pop(0)
                selected.append(first)
                selected_ids.add(first["id"])
        # Pass 2: round-robin remaining rows across (track, task_id, artifact_tree_sha256) buckets,
        # prioritizing neural_package_apply and fresh_native_cross_verified diversity!
        by_bucket: dict[tuple[str, str, str], list[dict[str, Any]]] = collections.defaultdict(list)
        for tsha, rem_list in by_artifact.items():
            for r in rem_list:
                if r["id"] not in selected_ids:
                    by_bucket[(r["track"], r["task_id"], tsha)].append(r)
        # Prioritize fresh_native_cross_verified inside each bucket
        for b in by_bucket.values():
            b.sort(key=lambda r: (0 if "fresh" in r["case_origin"] else 1, r["id"]))
        # Balance between package_apply and interpreter_apply tracks
        pkg_keys = sorted(k for k in by_bucket if k[0] == "onpolicy_encoder_executor_package_apply")
        other_keys = sorted(k for k in by_bucket if k[0] != "onpolicy_encoder_executor_package_apply")
        interleaved_keys: list[tuple[str, str, str]] = []
        pi = oi = 0
        while pi < len(pkg_keys) or oi < len(other_keys):
            if pi < len(pkg_keys):
                interleaved_keys.append(pkg_keys[pi])
                pi += 1
            if oi < len(other_keys):
                interleaved_keys.append(other_keys[oi])
                oi += 1
        while len(selected) < target_max_rows:
            prog = False
            for k in interleaved_keys:
                if by_bucket[k]:
                    selected.append(by_bucket[k].pop(0))
                    prog = True
                    if len(selected) >= target_max_rows:
                        break
            if not prog:
                break
        deduped = selected

    rng = random.Random(seed)
    rng.shuffle(deduped)

    stats = {
        "distinct_live_artifacts_discovered": len(jobs),
        "distinct_artifacts_reused_in_final": len({r["artifact_tree_sha256"] for r in deduped}),
        "distinct_source_tasks_reused": len({r["task_id"] for r in deduped}),
        "total_verified_before_cap": len(seen_prompt_sha),
        "selected_rows": len(deduped),
        "by_verifier_kind": dict(collections.Counter(r["verifier"]["kind"] for r in deduped)),
        "by_track": dict(collections.Counter(r["track"] for r in deduped)),
        "by_artifact_language": dict(collections.Counter(r["artifact_language"] for r in deduped)),
        "by_case_origin": dict(collections.Counter(r["case_origin"] for r in deduped)),
        "by_source_run": dict(collections.Counter(r["source_run"] for r in deduped)),
        "by_source_file": dict(collections.Counter(r["source_file"] for r in deduped)),
    }
    return deduped, stats


# ---------------------------------------------------------------------------
# 5. Renderer, Prefix-Masking, Verifier & Zero-Leakage Audit
# ---------------------------------------------------------------------------


def audit_dataset(
    rows: list[dict[str, Any]],
    *,
    eval_panel_ids: set[str],
    blocklist: set[str],
    model: str,
    check_prefix_masking: bool = False,
    check_unified_verifier: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    from tinker_cookbook import model_info, renderers, tokenizer_utils
    from tinker_cookbook.renderers import TrainOnWhat

    tokenizer = tokenizer_utils.get_tokenizer(model)
    renderer = renderers.get_renderer(model_info.get_recommended_renderer_name(model), tokenizer)

    kept: list[dict[str, Any]] = []
    bad_rows: list[str] = []
    loop_rows: list[str] = []
    verifier_fail_rows: list[str] = []
    mask_fail_rows: list[str] = []
    tok_lens: list[int] = []
    eval_panel_leaks = 0
    blocklist_leaks = 0
    gold_pass_count = 0
    corrupted_reject_count = 0

    for row in rows:
        rid = str(row.get("id") or "")
        tid = str(row.get("task_id") or "")
        if tid in eval_panel_ids or rid in eval_panel_ids:
            eval_panel_leaks += 1
            continue
        if is_blocked_row(row, blocklist):
            blocklist_leaks += 1
            continue

        # 1. String & token loop check on all assistant turns
        if messages_have_loop(row["messages"]):
            loop_rows.append(rid)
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
            loop_rows.append(rid)
            continue

        # 2. Prefix masking contract check for Engine 1
        if check_prefix_masking:
            asst_flags = [m.get("trainable") for m in row["messages"] if m.get("role") == "assistant"]
            if not asst_flags or asst_flags[0] is not False or asst_flags[-1] is not True:
                mask_fail_rows.append(f"{rid}:flags={asst_flags}")
                continue
            # Ensure strictly False* then True+
            seen_true = False
            mono_ok = True
            for fl in asst_flags:
                if fl is True:
                    seen_true = True
                elif fl is False and seen_true:
                    mono_ok = False
                    break
                elif fl not in (True, False):
                    mono_ok = False
                    break
            if not mono_ok:
                mask_fail_rows.append(f"{rid}:non_monotone={asst_flags}")
                continue

        # 3. Unified verifier gold PASS + corrupted REJECT for Engine 2
        if check_unified_verifier:
            gold_text = str(row["messages"][-1]["content"])
            g = dispatch_unified_verifier(row, gold_text)
            c = dispatch_unified_verifier(row, _corrupt_json_value(gold_text))
            if not g.get("passed") or c.get("passed"):
                verifier_fail_rows.append(f"{rid}:gold={g.get('passed')},corrupt={c.get('passed')}")
                continue
            gold_pass_count += 1
            corrupted_reject_count += 1

        # 4. build_multimodal_sft_datums rendering check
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
                bad_rows.append(f"{rid}:len={max_len}")
                continue
            zero_w = False
            for d in datums:
                weights = list(d.loss_fn_inputs["weights"].data)
                if not any(float(w) > 0.0 for w in weights):
                    bad_rows.append(f"{rid}:zero_weights")
                    zero_w = True
                    break
                # Extra check for Engine 1: confirm masked prefix has strictly 0 weights
                if check_prefix_masking:
                    pos_w = sum(1 for w in weights if float(w) > 0.0)
                    zero_w_cnt = sum(1 for w in weights if float(w) == 0.0)
                    if pos_w <= 0 or zero_w_cnt <= 0:
                        mask_fail_rows.append(f"{rid}:pos={pos_w},zero={zero_w_cnt}")
                        zero_w = True
                        break
            if zero_w:
                continue
            tok_lens.append(max_len)
            kept.append(row)
        except Exception as exc:
            bad_rows.append(f"{rid}:{str(exc)[:120]}")

    report = {
        "input_rows": len(rows),
        "kept_rows": len(kept),
        "bad_count": len(bad_rows),
        "bad_sample": bad_rows[:10],
        "loop_count": len(loop_rows),
        "loop_sample": loop_rows[:10],
        "mask_fail_count": len(mask_fail_rows),
        "verifier_fail_count": len(verifier_fail_rows),
        "eval_panel_leaks": eval_panel_leaks,
        "blocklist_leaks": blocklist_leaks,
        "max_tokens": max(tok_lens) if tok_lens else 0,
        "median_tokens": sorted(tok_lens)[len(tok_lens) // 2] if tok_lens else 0,
        "min_tokens": min(tok_lens) if tok_lens else 0,
    }
    if check_unified_verifier:
        report["unified_verifier_gold_passed"] = gold_pass_count
        report["unified_verifier_corrupted_rejected"] = corrupted_reject_count
    return kept, report


# ---------------------------------------------------------------------------
# 6. CLI Entrypoint
# ---------------------------------------------------------------------------


def main() -> int:
    ap = argparse.ArgumentParser(description="Build Stage 5/6 On-Policy Data Flywheel datasets.")
    ap.add_argument("--out-dir", type=Path, default=REPO_ROOT / "runs/stage5-onpolicy-flywheel")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--max-prefix-rows", type=int, default=96)
    ap.add_argument("--max-apply-rows", type=int, default=160)
    ap.add_argument("--model", type=str, default=DEFAULT_MODEL)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    t0 = time.monotonic()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_prefix = args.out_dir / "prefix_repair_sft.jsonl"
    out_apply = args.out_dir / "encoder_executor_apply.jsonl"
    out_report = args.out_dir / "report.json"

    print("[1/5] Building strict zero-leakage eval/dev/heldout blocklist...", flush=True)
    eval_panel_ids, blocklist = build_eval_blocklist()
    print(f"      eval_panel_ids={len(eval_panel_ids)}, full_blocklist={len(blocklist)}", flush=True)

    print("[2/5] Indexing train-split-only Stage 5 tasks & reference target trees...", flush=True)
    transform_tasks, probe_tasks = load_all_train_tasks(blocklist)
    ref_index = UnifiedReferenceIndex(blocklist)
    print(
        f"      transform_tasks={len(transform_tasks)}, probe_tasks={len(probe_tasks)}, "
        f"reference_entries={len(ref_index.by_task_id)}, indexed_blobs={len(ref_index.hash_to_store)}",
        flush=True,
    )

    print("[3/5] Running Engine 1 (On-Policy Student-Prefix Repair Continuations)...", flush=True)
    e1_rows, e1_stats = run_engine1(
        transform_tasks,
        ref_index,
        blocklist,
        workers=args.workers,
        target_max_rows=args.max_prefix_rows,
        seed=args.seed,
    )

    print("[4/5] Running Engine 2 (Alternating Encoder <-> Executor Co-Training)...", flush=True)
    e2_rows, e2_stats = run_engine2(
        transform_tasks,
        probe_tasks,
        blocklist,
        workers=args.workers,
        target_max_rows=args.max_apply_rows,
        seed=args.seed,
    )

    print("[5/5] Auditing both datasets under build_multimodal_sft_datums (max_ctx=65536) & writing outputs...", flush=True)
    e1_kept, e1_audit = audit_dataset(
        e1_rows,
        eval_panel_ids=eval_panel_ids,
        blocklist=blocklist,
        model=args.model,
        check_prefix_masking=True,
        check_unified_verifier=False,
    )
    e2_kept, e2_audit = audit_dataset(
        e2_rows,
        eval_panel_ids=eval_panel_ids,
        blocklist=blocklist,
        model=args.model,
        check_prefix_masking=False,
        check_unified_verifier=True,
    )

    # Write final audited JSONLs
    with out_prefix.open("w", encoding="utf-8") as fh:
        for r in e1_kept:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    with out_apply.open("w", encoding="utf-8") as fh:
        for r in e2_kept:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    # Re-read from disk & re-verify zero bad / zero loops / zero leaks!
    e1_disk = [json.loads(l) for l in out_prefix.open(encoding="utf-8") if l.strip()]
    e2_disk = [json.loads(l) for l in out_apply.open(encoding="utf-8") if l.strip()]
    _, e1_final_audit = audit_dataset(
        e1_disk,
        eval_panel_ids=eval_panel_ids,
        blocklist=blocklist,
        model=args.model,
        check_prefix_masking=True,
        check_unified_verifier=False,
    )
    _, e2_final_audit = audit_dataset(
        e2_disk,
        eval_panel_ids=eval_panel_ids,
        blocklist=blocklist,
        model=args.model,
        check_prefix_masking=False,
        check_unified_verifier=True,
    )

    assert e1_final_audit["bad_count"] == 0, f"Engine 1 bad rows on disk: {e1_final_audit}"
    assert e1_final_audit["loop_count"] == 0, f"Engine 1 loop rows on disk: {e1_final_audit}"
    assert e1_final_audit["mask_fail_count"] == 0, f"Engine 1 mask failure: {e1_final_audit}"
    assert e1_final_audit["eval_panel_leaks"] == 0 and e1_final_audit["blocklist_leaks"] == 0

    assert e2_final_audit["bad_count"] == 0, f"Engine 2 bad rows on disk: {e2_final_audit}"
    assert e2_final_audit["loop_count"] == 0, f"Engine 2 loop rows on disk: {e2_final_audit}"
    assert e2_final_audit["verifier_fail_count"] == 0, f"Engine 2 verifier failure: {e2_final_audit}"
    assert e2_final_audit["eval_panel_leaks"] == 0 and e2_final_audit["blocklist_leaks"] == 0

    # Recompute final kept breakdowns
    e1_final_summary = {
        **e1_stats,
        "final_rows_written": len(e1_disk),
        "final_by_operator": dict(collections.Counter(r["operator"] for r in e1_disk)),
        "final_by_failure_category": dict(collections.Counter(r["failure_category"] for r in e1_disk)),
        "final_by_source_run": dict(collections.Counter(r["source_run"] for r in e1_disk)),
        "final_unique_tasks": len({r["task_id"] for r in e1_disk}),
        "final_used_copy_from": sum(1 for r in e1_disk if r["used_copy_from"]),
        "final_used_json_content": sum(1 for r in e1_disk if r["used_json_content"]),
        "first_pass_audit": e1_audit,
        "disk_reverify_audit": e1_final_audit,
    }
    e2_final_summary = {
        **e2_stats,
        "final_rows_written": len(e2_disk),
        "final_distinct_artifacts_reused": len({r["artifact_tree_sha256"] for r in e2_disk}),
        "final_distinct_source_tasks": len({r["task_id"] for r in e2_disk}),
        "final_by_verifier_kind": dict(collections.Counter(r["verifier"]["kind"] for r in e2_disk)),
        "final_by_track": dict(collections.Counter(r["track"] for r in e2_disk)),
        "final_by_artifact_language": dict(collections.Counter(r["artifact_language"] for r in e2_disk)),
        "final_by_case_origin": dict(collections.Counter(r["case_origin"] for r in e2_disk)),
        "final_by_source_run": dict(collections.Counter(r["source_run"] for r in e2_disk)),
        "first_pass_audit": e2_audit,
        "disk_reverify_audit": e2_final_audit,
    }

    report = {
        "schema": "stage5-onpolicy-flywheel-report/v1",
        "elapsed_seconds": round(time.monotonic() - t0, 2),
        "blocklist": {
            "eval_panel_ids": len(eval_panel_ids),
            "full_blocklist_ids": len(blocklist),
            "total_leaks": (
                e1_final_audit["eval_panel_leaks"]
                + e1_final_audit["blocklist_leaks"]
                + e2_final_audit["eval_panel_leaks"]
                + e2_final_audit["blocklist_leaks"]
            ),
        },
        "outputs": {
            "prefix_repair_sft": str(out_prefix.relative_to(REPO_ROOT)),
            "encoder_executor_apply": str(out_apply.relative_to(REPO_ROOT)),
        },
        "engine1_prefix_repair": e1_final_summary,
        "engine2_encoder_executor_apply": e2_final_summary,
    }
    out_report.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nDONE in {report['elapsed_seconds']}s! Report written to {out_report}", flush=True)
    print(json.dumps({
        "engine1_rows": e1_final_summary["final_rows_written"],
        "engine1_by_op": e1_final_summary["final_by_operator"],
        "engine1_by_cat": e1_final_summary["final_by_failure_category"],
        "engine2_rows": e2_final_summary["final_rows_written"],
        "engine2_by_verifier": e2_final_summary["final_by_verifier_kind"],
        "engine2_artifacts_reused": e2_final_summary["final_distinct_artifacts_reused"],
        "total_leaks": report["blocklist"]["total_leaks"],
    }, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
