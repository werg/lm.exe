#!/usr/bin/env python3
"""Build Stage 5A v2 Interactive Multi-Turn Warm-Up SFT & Train-Only Reference Oracles.

Produces two zero-leakage, train-split-only artifacts:
  1. `runs/curriculum-v17/stage5a_v2_interactive_sft.jsonl`
     Balanced (~350-500 rows across transpile, pseudo, specialize, interpreter),
     strictly loop-free, bounded (<=36k chars/turn, <65536 tokens) interactive warm-up SFT combining:
       (a) Clean verified multi-turn repo.read -> repo.edit -> repo.run_test -> final submit
           trajectories from `runs/curriculum-v17/stage5_consolidate/stage5_*_ll.jsonl`
           (preserving copy_from demos, filtering >36k-char turns and loops).
       (b) Newly synthesized & LIVE-VERIFIED (`TransformRepoEnv` / `LanguageProbeEnv` passed==True!)
           multi-turn interactive trajectories for train-split-only tasks in:
             - pseudo (`whole_package_to_ir`, `catalog-to-ir`, `schema-to-ir`, `ir-to-go`, `ir-to-c`, `catalog-to-c`)
               using `repo.edit` `"json_content"` for `.json`/`.ir.json` files and `"copy_from"` for notices;
             - specialize (`mustache/f1`, `lm-mix-gettext`, `property-projections`, `cmix`, `hvar`);
             - interpreter (`esolang-native-units`, `jq-interpreter-ladder-final`, `catseye-breadth`,
               `lineage-coverage/worlds`, `guest-encoder-worlds`).
       (c) Bounded Futamura F2/F3 construction windows (`runs/lm-mix-transfer/generator-windows-train.jsonl`,
           `runs/inkling-v17-stage5-flowchart-f3/train.jsonl`) and clean verified Stage 5B passing
           distill trajectories (`runs/curriculum-v17/stage5_spec_clean_distill.jsonl`).
  2. `runs/curriculum-v17/stage5_reference_oracles.json`
     Train-split-ONLY dict mapping `task_id -> {operator, target_files, required_copies, reference_outline}`
     (each `reference_outline <= 2400` chars) for all Stage 5 `vloop` train tasks with verified
     reference target artifacts on disk.

All generated rows are verified locally via `build_multimodal_sft_datums` (max_ctx=65536, bad=0, loops=0)
and checked for 0 overlap against all 64 eval IDs in `tools/eval-stage5-operators.py` plus every
dev/heldout/eval file under `runs/`.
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
from tinker_multimodal.multi_env import classify_interactive_env, create_interactive_env  # noqa: E402

OPERATORS = ("transpile", "pseudo", "specialize", "interpreter")
MANIFEST_PATH = REPO_ROOT / "tools/operator_portfolio/specialist-inputs.json"
CONSOLIDATE_DIR = REPO_ROOT / "runs/curriculum-v17/stage5_consolidate"
DISTILL_PATH = REPO_ROOT / "runs/curriculum-v17/stage5_spec_clean_distill.jsonl"
OUT_SFT_PATH = REPO_ROOT / "runs/curriculum-v17/stage5a_v2_interactive_sft.jsonl"
OUT_ORACLES_PATH = REPO_ROOT / "runs/curriculum-v17/stage5_reference_oracles.json"

HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
MAX_ASST_CHARS = 36000
MAX_EDIT_BATCH_CHARS = 26000
MAX_SINGLE_FILE_CHARS = 30000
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
    # Also strip trailing /window-NN or /reference-window-NN or /0, /1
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

    eval64_tasks, leak_count = mod.load_held_panel(list(OPERATORS))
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

    # All dev/held/heldout/eval/val/test jsonl files across all specialist-inputs dirs
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    scan_dirs: set[Path] = set()
    for pools in manifest.get("specialists", {}).values():
        for items in pools.values():
            for it in items:
                p = REPO_ROOT / it["path"]
                scan_dirs.add(p.parent)
                if p.parent.parent != REPO_ROOT / "runs":
                    scan_dirs.add(p.parent.parent)
    scan_dirs.add(REPO_ROOT / "runs/font-specialization")
    scan_dirs.add(REPO_ROOT / "runs/lm-mix-transfer")
    scan_dirs.add(REPO_ROOT / "runs/inkling-v17-stage5-flowchart-f3")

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


def is_blocked_row(row: dict[str, Any], blocklist: set[str]) -> bool:
    split = str(row.get("split") or "").strip().lower()
    if split and split not in ("train", "training"):
        return True
    for k in ("id", "task_id", "parent_task_id"):
        v = row.get(k)
        if not v:
            continue
        s = str(v)
        if s in blocklist:
            return True
        for var in _normalize_id_variants(s):
            if var in blocklist:
                return True
    return False


def _assistant_texts(msg: dict[str, Any]) -> tuple[str, str]:
    """Return (thinking_text, visible_text) from an assistant message."""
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
    """Return (total_chars, max_asst_chars, n_asst_turns)."""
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
    """Strip non-standard keys and apply enhance_messages_prompts idempotently."""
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
# 2. Unified Reference Artifact Resolver (Train-Split ONLY)
# ---------------------------------------------------------------------------


class ReferenceArtifactIndex:
    """Indexes verified reference target artifacts on disk for Stage 5 train-split vloop tasks."""

    def __init__(self, blocklist: set[str]):
        self.blocklist = blocklist
        self.hash_to_store: dict[str, Path] = {}
        self.gz_blob_store: dict[str, bytes] = {}
        # task_id -> ("tree", tree_sha) | ("files", {rel: bytes}) | ("jq_candidate", dict)
        self.by_task_id: dict[str, tuple[str, Any]] = {}
        self._build_index()

    def _is_blocked_id(self, tid: str) -> bool:
        if tid in self.blocklist:
            return True
        return any(v in self.blocklist for v in _normalize_id_variants(tid))

    def _record(self, tid: str, kind: str, payload: Any, *, priority: int = 1) -> None:
        if not tid or self._is_blocked_id(tid):
            return
        # Prefer jq_candidate > tree snapshots > extracted edits
        existing = self.by_task_id.get(tid)
        if existing is not None:
            ex_kind = existing[0]
            if ex_kind == "jq_candidate" and kind != "jq_candidate":
                return
            if ex_kind == "tree" and kind not in ("tree", "jq_candidate"):
                return
            if ex_kind == "files" and kind == "files" and priority <= 1:
                return
        self.by_task_id[tid] = (kind, payload)

    def _index_store_dir(self, sd: Path) -> None:
        if not sd.is_dir():
            return
        if "dev-artifacts" in sd.name:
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
            with tempfile.TemporaryDirectory(prefix="s5ref_") as td:
                dst = Path(td) / "tree"
                try:
                    repo_snapshot.restore(dst, store, tree_sha)
                    files: dict[str, bytes] = {}
                    for p in sorted(dst.rglob("*")):
                        if p.is_file() and not p.is_symlink():
                            files[p.relative_to(dst).as_posix()] = p.read_bytes()
                    if files:
                        return files
                except Exception:
                    pass
        if tree_sha in self.gz_blob_store:
            try:
                manifest = json.loads(self.gz_blob_store[tree_sha].decode("utf-8"))
                files = {}
                for entry in manifest:
                    # [rel_path, mode, kind, blob_sha]
                    if len(entry) >= 4 and entry[2] == "file":
                        bsha = entry[3]
                        if bsha in self.gz_blob_store:
                            files[str(entry[0])] = self.gz_blob_store[bsha]
                if files:
                    return files
            except Exception:
                pass
        return None

    def _extract_files_from_messages(self, messages: list[dict[str, Any]]) -> dict[str, bytes]:
        files: dict[str, bytes] = {}
        for m in messages:
            if m.get("role") != "assistant":
                continue
            _, vis = _assistant_texts(m)
            # Check raw JSON {"edits": [...]} (e.g. esolang train-encode.jsonl)
            stripped = vis.strip()
            if stripped.startswith("{") and '"edits"' in stripped:
                try:
                    obj = json.loads(stripped)
                    if isinstance(obj, dict) and isinstance(obj.get("edits"), list):
                        for ed in obj["edits"]:
                            if isinstance(ed, dict) and (ed.get("file") or ed.get("path")):
                                rel = str(ed.get("file") or ed.get("path")).removeprefix("dst://").removeprefix("dst/")
                                if "content" in ed and isinstance(ed["content"], str):
                                    files[rel] = ed["content"].encode("utf-8")
                                elif "json_content" in ed:
                                    files[rel] = (json.dumps(ed["json_content"], ensure_ascii=False) + "\n").encode("utf-8")
                except Exception:
                    pass
            # Check <tool_call> repo.edit blocks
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
                    if "content" in ed and isinstance(ed["content"], str):
                        files[rel] = ed["content"].encode("utf-8")
                    elif "json_content" in ed:
                        files[rel] = (json.dumps(ed["json_content"], ensure_ascii=False) + "\n").encode("utf-8")
                    elif "content_base64" in ed and isinstance(ed["content_base64"], str):
                        try:
                            files[rel] = base64.b64decode(ed["content_base64"])
                        except Exception:
                            pass
        return files

    def _build_index(self) -> None:
        manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        source_dirs: set[Path] = set()
        for pools in manifest.get("specialists", {}).values():
            for items in pools.values():
                for it in items:
                    p = REPO_ROOT / it["path"]
                    source_dirs.add(p.parent)
                    if p.parent.parent != REPO_ROOT / "runs":
                        source_dirs.add(p.parent.parent)

        # 1. Index all repo_snapshot blob store dirs (strictly excluding dev-artifacts)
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

        for p in (REPO_ROOT / "runs/ir-bulk-packages").rglob("*artifacts"):
            if p.is_dir() and "dev-artifacts" not in p.name:
                self._index_store_dir(p)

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

        # 3. Direct lm-mix-gettext f1 residuals on disk
        gt_dir = REPO_ROOT / "runs/lm-mix-gettext"
        if gt_dir.is_dir():
            for f in sorted(gt_dir.glob("*-f1.ir.json")):
                slug = f.name[: -len("-f1.ir.json")]
                tid = f"gettext/jed/f1/{slug}"
                self._record(tid, "files", {"index.ir.json": f.read_bytes()}, priority=2)

        # 4. Scan JSON report/registry/course/observed files for tree_sha256 mappings
        def walk_json(obj: Any) -> None:
            if isinstance(obj, dict):
                art = obj.get("artifact")
                if isinstance(art, dict) and art.get("tree_sha256"):
                    tsha = str(art["tree_sha256"])
                    if tsha in self.hash_to_store or tsha in self.gz_blob_store:
                        tid = obj.get("task_id") or obj.get("id")
                        if tid:
                            for v in _normalize_id_variants(str(tid)):
                                self._record(v, "tree", tsha)
                for k, v in obj.items():
                    if isinstance(v, dict):
                        sub_art = v.get("artifact") if isinstance(v.get("artifact"), dict) else v
                        tsha = sub_art.get("tree_sha256") if isinstance(sub_art, dict) else None
                        if tsha and (tsha in self.hash_to_store or tsha in self.gz_blob_store):
                            if not any(tok in str(k).lower() for tok in ("/dev", "dev/", "_dev", "-dev")):
                                for var in _normalize_id_variants(str(k)):
                                    self._record(var, "tree", str(tsha))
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
            # Check direct subdirs like large-ir-train/release-typed/{date-fns,remeda}/report.json
            for sub in d.iterdir():
                if sub.is_dir() and (sub / "report.json").is_file():
                    try:
                        rep = json.loads((sub / "report.json").read_text(encoding="utf-8"))
                        walk_json(rep)
                        # Map large-commonjs/<pkg>/<ver> if artifact present
                        art = rep.get("artifact")
                        if isinstance(art, dict) and art.get("tree_sha256"):
                            tsha = str(art["tree_sha256"])
                            if tsha in self.hash_to_store:
                                self._record(f"__subdir__{sub.name}", "tree", tsha)
                    except Exception:
                        pass

        # 5. Scan train-only JSONL reference / teacher / distill files
        jsonl_files: list[Path] = []
        for op in OPERATORS:
            p = CONSOLIDATE_DIR / f"stage5_{op}_ll.jsonl"
            if p.is_file():
                jsonl_files.append(p)
        if DISTILL_PATH.is_file():
            jsonl_files.append(DISTILL_PATH)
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
                    # jq LanguageProbeEnv reference candidate
                    if jp.name == "reference-train.jsonl" and "jq-interpreter-ladder" in str(jp):
                        msgs = r.get("messages") or []
                        if msgs and msgs[-1].get("role") == "assistant":
                            try:
                                cand = json.loads(str(msgs[-1].get("content") or ""))
                                if isinstance(cand, dict):
                                    for t in tids:
                                        self._record(t, "jq_candidate", cand, priority=3)
                            except Exception:
                                pass
                    art = r.get("artifact")
                    tsha = art.get("tree_sha256") if isinstance(art, dict) else None
                    if tsha and (tsha in self.hash_to_store or tsha in self.gz_blob_store):
                        for t in tids:
                            self._record(t, "tree", str(tsha))
                    msgs = r.get("messages")
                    if isinstance(msgs, list) and msgs:
                        extracted = self._extract_files_from_messages(msgs)
                        if extracted:
                            prio = 2 if jp.name in ("train-encode.jsonl", "teacher.jsonl", "reference-train.jsonl") else 1
                            for t in tids:
                                self._record(t, "files", extracted, priority=prio)
            except Exception:
                pass

    def resolve_task(self, row: dict[str, Any]) -> tuple[str, Any] | None:
        """Resolve a vloop task row to ('files', {rel: bytes}) or ('jq_candidate', dict), or None."""
        if is_blocked_row(row, self.blocklist):
            return None
        tid = str(row.get("id") or row.get("task_id") or "")
        # Direct HVAR residual lookup via expected_artifact_sha256
        exp_sha = row.get("expected_artifact_sha256")
        if exp_sha:
            gz_path = REPO_ROOT / f"runs/font-specialization/residuals/{exp_sha}.json.gz"
            if gz_path.is_file():
                try:
                    raw = gzip.decompress(gz_path.read_bytes())
                    entry = ((row.get("verifier") or {}).get("target_contract") or {}).get("entry") or "advance.ir.json"
                    return ("files", {str(entry): raw})
                except Exception:
                    pass
        # Check direct ID and normalized variants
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
                elif kind == "jq_candidate":
                    return ("jq_candidate", payload)
        # Fallback for large-commonjs/<pkg>/<ver>
        if tid.startswith("large-commonjs/"):
            pkg = tid.split("/")[1]
            hit = self.by_task_id.get(f"__subdir__{pkg}")
            if hit and hit[0] == "tree":
                files = self._load_tree_files(hit[1])
                if files:
                    return ("files", files)
        return None


# ---------------------------------------------------------------------------
# 3. Reference Oracle Outline Builder (<= 2400 chars per task)
# ---------------------------------------------------------------------------


def _summarize_ir_json(rel: str, raw: bytes, budget: int) -> str:
    try:
        obj = json.loads(raw.decode("utf-8"))
    except Exception:
        return f"File {rel} ({len(raw)}B, non-UTF8/JSON)"
    fmt = obj.get("format") if isinstance(obj, dict) else None
    body = obj.get("body") if isinstance(obj, dict) else None
    bindings: list[str] = []
    if isinstance(body, list):
        for stmt in body[:40]:
            if isinstance(stmt, dict):
                op = stmt.get("op")
                if op == "declare":
                    for b in stmt.get("bindings") or []:
                        nm = (b.get("binding") or {}).get("name")
                        if nm:
                            bindings.append(str(nm))
                elif op == "function" and stmt.get("name"):
                    bindings.append(f"fn {stmt['name']}")
                elif op == "export":
                    bindings.append("export")
            elif isinstance(stmt, list) and stmt:
                bindings.append(str(stmt[0]))
    header = f"IR {rel} ({len(raw)}B, format={fmt}, stmts={len(body) if isinstance(body, list) else '?'}, symbols={bindings[:12]})"
    compact = json.dumps(obj, separators=(",", ":"), ensure_ascii=False)
    rem = budget - len(header) - 12
    if rem > 120:
        if len(compact) <= rem:
            return f"{header}\n{compact}"
        return f"{header}\n{compact[:rem - 3]}..."
    return header[:budget]


def _summarize_code_file(rel: str, raw: bytes, budget: int) -> str:
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        return f"Binary {rel} ({len(raw)}B)"
    lines = text.splitlines()
    # Extract key structural lines (defs, functions, exports, classes, structs)
    sigs = [
        ln.strip()
        for ln in lines
        if re.match(r"^(export\s+|module\.exports|def\s+|class\s+|func\s+|function\s+|const\s+\w+\s*=|static\s+|int\s+|void\s+|struct\s+|package\s+)", ln.strip())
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


def build_reference_outline(
    row: dict[str, Any],
    op: str,
    resolved: tuple[str, Any],
) -> dict[str, Any]:
    """Build a compact <=2400-char reference oracle entry for Failure-OPSD."""
    ver = row.get("verifier") or {}
    tc = ver.get("target_contract") or {}
    req_copies_map = ver.get("required_source_copies") or {}
    required_copies = [
        {"file": f"dst://{dst}", "copy_from": f"src://{src}"}
        for dst, src in sorted(req_copies_map.items())
    ]
    edit_files = ver.get("target_edit_files") or []
    kind, payload = resolved

    if kind == "jq_candidate":
        keys = sorted(payload.keys())
        target_files = [f"candidate.{k}" for k in keys]
        parts = [f"LanguageProbeEnv jq host-JS reconstruction keys={keys}"]
        cand_json = json.dumps(payload, ensure_ascii=False)
        rem = MAX_OUTLINE_CHARS - len(parts[0]) - 6
        parts.append(cand_json[:rem] + ("..." if len(cand_json) > rem else ""))
        outline = "\n".join(parts)[:MAX_OUTLINE_CHARS]
        return {
            "operator": op,
            "target_files": target_files,
            "required_copies": required_copies,
            "reference_outline": outline,
        }

    files: dict[str, bytes] = payload
    target_files = sorted(files.keys())
    entry = str(tc.get("entry") or "")
    lang = str(tc.get("language") or row.get("language") or "")

    # Order priority files: target_edit_files -> entry -> non-license code/IR files -> rest
    priority: list[str] = []
    for f in edit_files:
        if f in files and f not in priority:
            priority.append(f)
    if entry and entry in files and entry not in priority:
        priority.append(entry)
    for f in target_files:
        if f not in priority and not any(tok in f.upper() for tok in ("LICENSE", "NOTICE", "COPYING")):
            priority.append(f)
    for f in target_files:
        if f not in priority:
            priority.append(f)

    header_lines = [
        f"op={op} lang={lang} entry={entry or (priority[0] if priority else '?')} files={len(target_files)}",
    ]
    if edit_files:
        header_lines.append(f"target_edit_files={edit_files}")
    if required_copies:
        header_lines.append(f"required_copies={required_copies}")
    if len(target_files) > 1:
        header_lines.append(f"all_files={target_files[:20]}")

    header = "\n".join(header_lines)
    remaining = MAX_OUTLINE_CHARS - len(header) - 2
    sections: list[str] = [header]

    # Allocate budget to top 3 priority files
    top_files = priority[:3]
    for idx, rel in enumerate(top_files):
        if remaining < 120:
            break
        share = remaining if idx == len(top_files) - 1 else max(300, remaining // (len(top_files) - idx))
        raw = files[rel]
        if rel.endswith(".ir.json") or rel.endswith(".json"):
            sec = _summarize_ir_json(rel, raw, share)
        else:
            sec = _summarize_code_file(rel, raw, share)
        sections.append(sec)
        remaining -= len(sec) + 2

    outline = "\n\n".join(sections)
    if len(outline) > MAX_OUTLINE_CHARS:
        outline = outline[: MAX_OUTLINE_CHARS - 3] + "..."
    return {
        "operator": op,
        "target_files": target_files,
        "required_copies": required_copies,
        "reference_outline": outline,
    }


# ---------------------------------------------------------------------------
# 4. Live-Verified Interactive Trajectory Synthesis
# ---------------------------------------------------------------------------


def _format_tool_call(name: str, arguments: dict[str, Any]) -> str:
    return (
        "<tool_call>\n"
        + json.dumps({"name": name, "arguments": arguments}, ensure_ascii=False, separators=(",", ":"))
        + "\n</tool_call>"
    )


def _select_src_reads(ws_src: Path, ws_dst: Path, target_edit_files: list[str]) -> list[dict[str, Any]]:
    """Pick up to 5 compact, high-signal source (and starter target) reads for Turn 1."""
    src_files = sorted(
        p.relative_to(ws_src).as_posix()
        for p in ws_src.rglob("*")
        if p.is_file() and not p.is_symlink()
    )
    # Prioritize code/spec/schema files over LICENSE/README
    code_first = [
        f for f in src_files
        if not any(tok in f.upper() for tok in ("LICENSE", "NOTICE", "COPYING", "CHANGELOG"))
        and not f.endswith((".png", ".jpg", ".ttf", ".otf", ".woff", ".woff2", ".bin", ".gz"))
    ]
    chosen_src = (code_first or src_files)[:4]
    reqs: list[dict[str, Any]] = []
    for rel in chosen_src:
        fp = ws_src / rel
        sz = fp.stat().st_size
        if rel.endswith(".ir.json") and sz > 4000:
            reqs.append({"path": f"src://{rel}", "mode": "ir", "node": [], "view": "outline", "maxBytes": 2400})
        elif sz > 3200:
            reqs.append({"path": f"src://{rel}", "mode": "range", "start_line": 1, "end_line": 100, "maxBytes": 3000})
        else:
            reqs.append({"path": f"src://{rel}", "mode": "file", "maxBytes": 3000})

    # If target_edit_files already exist in starter dst://, read the first one
    for rel in target_edit_files[:2]:
        dfp = ws_dst / rel
        if dfp.is_file() and dfp.stat().st_size > 0 and len(reqs) < 6:
            reqs.append({"path": f"dst://{rel}", "mode": "range", "start_line": 1, "end_line": 100, "maxBytes": 2500})
    return reqs


def _build_edit_ops(
    ws_src: Path,
    ws_dst: Path,
    ref_files: dict[str, bytes],
    required_source_copies: dict[str, str],
    target_edit_files: list[str] | None,
) -> list[dict[str, Any]] | None:
    """Build ordered repo.edit ops using copy_from for notices/matches and json_content for JSON."""
    allowed = set(target_edit_files) if target_edit_files else None

    # Map src bytes -> src rel path for copy_from detection
    src_by_path: dict[str, bytes] = {}
    src_by_bytes: dict[bytes, str] = {}
    for p in sorted(ws_src.rglob("*")):
        if p.is_file() and not p.is_symlink():
            rel = p.relative_to(ws_src).as_posix()
            raw = p.read_bytes()
            src_by_path[rel] = raw
            src_by_bytes.setdefault(raw, rel)

    ops: list[dict[str, Any]] = []
    handled: set[str] = set()

    # 1. Explicit required_source_copies first (always copy_from!)
    for dst_rel, src_rel in sorted(required_source_copies.items()):
        if allowed is not None and dst_rel not in allowed:
            continue
        ops.append({"file": f"dst://{dst_rel}", "copy_from": f"src://{src_rel}"})
        handled.add(dst_rel)

    # 2. Remaining target files
    for rel in sorted(ref_files.keys()):
        if rel in handled:
            continue
        if allowed is not None and rel not in allowed:
            continue
        raw = ref_files[rel]
        # Skip if identical to starter file already in dst
        starter_fp = ws_dst / rel
        if starter_fp.is_file() and starter_fp.read_bytes() == raw:
            continue
        # Use copy_from if exact same bytes exist in src:// (e.g. LICENSE/NOTICE/assets)
        if rel in src_by_path and src_by_path[rel] == raw:
            ops.append({"file": f"dst://{rel}", "copy_from": f"src://{rel}"})
            handled.add(rel)
            continue
        if any(tok in rel.upper() for tok in ("LICENSE", "NOTICE", "COPYING")) and raw in src_by_bytes:
            ops.append({"file": f"dst://{rel}", "copy_from": f"src://{src_by_bytes[raw]}"})
            handled.add(rel)
            continue

        # Prefer json_content for .json / .ir.json files!
        if rel.endswith(".json"):
            try:
                parsed = json.loads(raw.decode("utf-8"))
                op = {"file": f"dst://{rel}", "json_content": parsed}
                if len(json.dumps(op, ensure_ascii=False, separators=(",", ":"))) > MAX_SINGLE_FILE_CHARS:
                    return None
                ops.append(op)
                handled.add(rel)
                continue
            except Exception:
                pass

        # Regular UTF-8 text file or base64 binary
        try:
            text = raw.decode("utf-8")
            op = {"file": f"dst://{rel}", "content": text}
            if len(json.dumps(op, ensure_ascii=False, separators=(",", ":"))) > MAX_SINGLE_FILE_CHARS:
                return None
            ops.append(op)
        except UnicodeDecodeError:
            b64 = base64.b64encode(raw).decode("ascii")
            op = {"file": f"dst://{rel}", "content_base64": b64}
            if len(json.dumps(op, ensure_ascii=False, separators=(",", ":"))) > MAX_SINGLE_FILE_CHARS:
                return None
            ops.append(op)
        handled.add(rel)

    return ops if ops else None


def _chunk_edit_ops(ops: list[dict[str, Any]], max_batch_chars: int = MAX_EDIT_BATCH_CHARS) -> list[list[dict[str, Any]]]:
    batches: list[list[dict[str, Any]]] = []
    cur: list[dict[str, Any]] = []
    cur_len = 0
    for op in ops:
        op_len = len(json.dumps(op, ensure_ascii=False, separators=(",", ":"))) + 4
        if cur and cur_len + op_len > max_batch_chars:
            batches.append(cur)
            cur = [op]
            cur_len = op_len
        else:
            cur.append(op)
            cur_len += op_len
    if cur:
        batches.append(cur)
    return batches


def synthesize_one_trajectory(
    task_row: dict[str, Any],
    op: str,
    resolved: tuple[str, Any],
    source_tag: str,
) -> dict[str, Any] | None:
    """Step through real TransformRepoEnv or LanguageProbeEnv and verify passed == True."""
    tid = str(task_row.get("id") or task_row.get("task_id") or "")
    ver = task_row.get("verifier") or {}
    ver_kind = ver.get("kind")
    res_kind, payload = resolved

    try:
        with tempfile.TemporaryDirectory(prefix="s5syn_") as td:
            env_obj = create_interactive_env(
                task_row,
                artifact_dir=Path(td),
                max_turns=18,
                obs_role="tool",
            )
            ctx = env_obj if hasattr(env_obj, "__enter__") else contextlib.nullcontext(env_obj)
            with ctx as env:
                if ver_kind == "native_language_probe_encode" and res_kind == "jq_candidate":
                    # LanguageProbeEnv (jq-interpreter-ladder-final)
                    cand: dict[str, Any] = payload
                    ws = env._require_ws()
                    read_reqs = []
                    for fn in ("scaffold.js", "examples.json"):
                        if (ws / fn).is_file():
                            read_reqs.append({"path": fn, "mode": "range", "start_line": 1, "end_line": 120, "maxBytes": 3000})
                    if not read_reqs:
                        read_reqs = [{"path": "scaffold.js", "mode": "file", "maxBytes": 3000}]
                    s1 = env.step(
                        _format_tool_call("repo.read", {"requests": read_reqs}),
                        thinking="Inspect the host-JS scaffold and public probe examples before reconstructing the interpreter components.",
                    )
                    if not s1.is_tool_call:
                        return None
                    s2 = env.step(
                        _format_tool_call("repo.run_test", {"candidate": cand}),
                        thinking=f"Run public checks against the reconstructed host-JS candidate fields ({', '.join(sorted(cand.keys()))}).",
                    )
                    if not (s2.tool_result and s2.tool_result.get("passed")):
                        return None
                    s3 = env.step(
                        json.dumps(cand, ensure_ascii=False),
                        thinking="All public probe checks passed. Emit the final JSON candidate object directly.",
                    )
                    if not (s3.done and s3.passed):
                        return None
                elif res_kind == "files":
                    # TransformRepoEnv
                    ws_root = env._require_ws()
                    ws_src = ws_root / "src"
                    ws_dst = ws_root / "dst"
                    req_copies = ver.get("required_source_copies") or {}
                    target_edit_files = ver.get("target_edit_files")
                    ops = _build_edit_ops(ws_src, ws_dst, payload, req_copies, target_edit_files)
                    if not ops:
                        return None
                    batches = _chunk_edit_ops(ops)
                    if len(batches) > 10:
                        return None

                    # Turn 1: batched repo.read (inspect src:// and starter dst://)
                    read_reqs = _select_src_reads(ws_src, ws_dst, target_edit_files or [])
                    if read_reqs:
                        read_call = (
                            _format_tool_call("repo.read", {"requests": read_reqs})
                            if len(read_reqs) > 1
                            else _format_tool_call("repo.read", read_reqs[0])
                        )
                        s1 = env.step(
                            read_call,
                            thinking=f"Inspect the source files and contract in src:// before implementing dst:// ({len(ops)} target edit ops).",
                        )
                        if not s1.is_tool_call:
                            return None

                    # Turns 2..k: bounded repo.edit batches
                    for b_idx, batch in enumerate(batches, start=1):
                        fnames = [str(o.get("file") or "") for o in batch]
                        has_json = any("json_content" in o for o in batch)
                        has_copy = any("copy_from" in o for o in batch)
                        notes: list[str] = []
                        if has_json:
                            notes.append("using json_content for JSON/IR modules to avoid string double-escaping")
                        if has_copy:
                            notes.append("preserving upstream notices via copy_from")
                        note_str = f" ({'; '.join(notes)})" if notes else ""
                        think = (
                            f"Write batch {b_idx}/{len(batches)} to dst:// ({', '.join(fnames[:5])}"
                            f"{'...' if len(fnames) > 5 else ''}){note_str}."
                        )
                        se = env.step(_format_tool_call("repo.edit", {"edits": batch}), thinking=think)
                        if not (se.tool_result and se.tool_result.get("ok")):
                            return None

                    # Turn k+1: repo.run_test
                    st = env.step(
                        _format_tool_call("repo.run_test", {}),
                        thinking="Build and run public verification cases against the staged dst:// workspace.",
                    )
                    if not (st.tool_result and st.tool_result.get("passed")):
                        return None

                    # Turn k+2: concise final submit (no <tool_call>)
                    tc = ver.get("target_contract") or {}
                    entry = tc.get("entry") or (target_edit_files[0] if target_edit_files else "target")
                    sf = env.step(
                        f"Public verification passed. Submitting the verified target workspace (`dst://{entry}`).",
                        thinking="All public tests passed; submit concisely with no further tool calls.",
                    )
                    if not (sf.done and sf.passed):
                        return None
                else:
                    return None

                msgs = clean_messages(env.messages)
                tot_c, max_a, n_a = messages_stats(msgs)
                if n_a < 2 or max_a > MAX_ASST_CHARS or tot_c > 180000:
                    return None
                if messages_have_loop(msgs):
                    return None
                return {
                    "id": f"s5a_v2::synth::{op}::{tid}",
                    "task_id": tid,
                    "split": "train",
                    "operator": op,
                    "source_bucket": source_tag,
                    "track": str(task_row.get("track") or source_tag),
                    "language": (ver.get("target_contract") or {}).get("language") or task_row.get("language"),
                    "oss_repo": task_row.get("oss_repo"),
                    "verified_live": True,
                    "messages": msgs,
                }
    except Exception:
        return None


# ---------------------------------------------------------------------------
# 5. Harvesting Clean Existing Pools (LL, Distill, Futamura, Interpreter Apply)
# ---------------------------------------------------------------------------


def harvest_ll_interactive(op: str, blocklist: set[str], max_rows: int) -> list[dict[str, Any]]:
    p = CONSOLIDATE_DIR / f"stage5_{op}_ll.jsonl"
    if not p.is_file():
        return []
    complete_copy: list[dict[str, Any]] = []
    complete_other: list[dict[str, Any]] = []
    seen_tids: set[str] = set()

    for line in p.open(encoding="utf-8"):
        if not line.strip():
            continue
        r = json.loads(line)
        if is_blocked_row(r, blocklist):
            continue
        msgs = r.get("messages") or []
        if not isinstance(msgs, list) or len(msgs) < 4:
            continue
        assts = [m for m in msgs if m.get("role") == "assistant"]
        if len(assts) < 2:
            continue
        all_txt = "\n".join(_assistant_texts(m)[1] for m in assts)
        if "repo.edit" not in all_txt or "repo.run_test" not in all_txt:
            continue
        last_vis = _assistant_texts(assts[-1])[1].strip()
        if "<tool_call>" in last_vis:
            continue  # Require complete repo.read -> repo.edit -> repo.run_test -> final submit
        tot_c, max_a, _ = messages_stats(msgs)
        if max_a > MAX_ASST_CHARS or tot_c > 180000:
            continue
        if messages_have_loop(msgs):
            continue
        tid = str(r.get("task_id") or r.get("id") or "")
        if tid in seen_tids:
            continue
        seen_tids.add(tid)
        row_out = {
            "id": f"s5a_v2::ll::{op}::{r.get('id') or tid}",
            "task_id": tid,
            "split": "train",
            "operator": op,
            "source_bucket": "stage5_ll_interactive",
            "track": str(r.get("track") or f"ll_{op}"),
            "language": r.get("language"),
            "oss_repo": r.get("oss_repo"),
            "has_copy_from": "copy_from" in all_txt,
            "messages": clean_messages(msgs),
        }
        if row_out["has_copy_from"]:
            complete_copy.append(row_out)
        else:
            complete_other.append(row_out)

    # Balance tracks while prioritizing copy_from demos
    combined = complete_copy + complete_other
    if len(combined) <= max_rows:
        return combined
    # Keep all copy_from first (up to 75% of budget), then round-robin tracks for the rest
    rng = random.Random(517 + hash(op) % 997)
    by_track: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for row in combined:
        by_track[f"{'0_copy' if row['has_copy_from'] else '1_std'}::{row['track']}"].append(row)
    for k in by_track:
        rng.shuffle(by_track[k])
    picked: list[dict[str, Any]] = []
    # First round-robin across copy_from tracks, then all tracks
    copy_tracks = sorted(k for k in by_track if k.startswith("0_copy::"))
    other_tracks = sorted(k for k in by_track if k.startswith("1_std::"))
    for track_group in (copy_tracks, other_tracks):
        while len(picked) < max_rows:
            prog = False
            for k in track_group:
                if by_track[k]:
                    picked.append(by_track[k].pop())
                    prog = True
                    if len(picked) >= max_rows:
                        break
            if not prog:
                break
    return picked


def harvest_clean_distill(blocklist: set[str], caps: dict[str, int]) -> dict[str, list[dict[str, Any]]]:
    out: dict[str, list[dict[str, Any]]] = {op: [] for op in OPERATORS}
    if not DISTILL_PATH.is_file():
        return out
    by_op_vloop: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    by_op_single: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    seen_task_op: set[tuple[str, str]] = set()

    for line in DISTILL_PATH.open(encoding="utf-8"):
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("passed") is False or r.get("truncated") or r.get("loop_detected"):
            continue
        if is_blocked_row(r, blocklist):
            continue
        sn = str(r.get("source_name") or "")
        op = next((o for o in OPERATORS if o in sn), None)
        if op is None:
            continue
        msgs = r.get("messages") or []
        if not isinstance(msgs, list) or len(msgs) < 2:
            continue
        tot_c, max_a, n_a = messages_stats(msgs)
        if n_a <= 0 or max_a > MAX_ASST_CHARS or tot_c > 180000:
            continue
        if messages_have_loop(msgs):
            continue
        tid = str(r.get("task_id") or r.get("id") or "")
        # Deduplicate to 1 clean trajectory per (op, task_id) to maximize diversity
        if (op, tid) in seen_task_op:
            continue
        seen_task_op.add((op, tid))
        is_vloop = r.get("source") == "visual_loop"
        row_out = {
            "id": f"s5a_v2::distill::{op}::{r.get('id') or tid}",
            "task_id": tid,
            "split": "train",
            "operator": op,
            "source_bucket": "stage5_distill_vloop" if is_vloop else "stage5_distill_single",
            "track": str(r.get("track") or r.get("source") or op),
            "messages": clean_messages(msgs),
        }
        if is_vloop:
            by_op_vloop[op].append(row_out)
        else:
            by_op_single[op].append(row_out)

    for op in OPERATORS:
        cap = caps.get(op, 30)
        # Prioritize visual_loop interactive passes first!
        chosen = by_op_vloop[op][:cap]
        if len(chosen) < cap:
            chosen.extend(by_op_single[op][: cap - len(chosen)])
        out[op] = chosen
    return out


def harvest_futamura_windows(blocklist: set[str]) -> list[dict[str, Any]]:
    rows_out: list[dict[str, Any]] = []
    sources = (
        ("futamura_f3_generator_windows", REPO_ROOT / "runs/lm-mix-transfer/generator-windows-train.jsonl"),
        ("futamura_flowchart_f3", REPO_ROOT / "runs/inkling-v17-stage5-flowchart-f3/train.jsonl"),
    )
    for bucket, p in sources:
        if not p.is_file():
            continue
        for line in p.open(encoding="utf-8"):
            if not line.strip():
                continue
            r = json.loads(line)
            if is_blocked_row(r, blocklist):
                continue
            msgs = r.get("messages") or []
            tot_c, max_a, n_a = messages_stats(msgs)
            if n_a <= 0 or max_a > MAX_ASST_CHARS or tot_c > 120000:
                continue
            if messages_have_loop(msgs):
                continue
            tid = str(r.get("task_id") or r.get("id") or "")
            rows_out.append({
                "id": f"s5a_v2::{bucket}::{r.get('id') or tid}",
                "task_id": tid,
                "split": "train",
                "operator": "specialize",
                "source_bucket": bucket,
                "track": str(r.get("track") or bucket),
                "language": r.get("language"),
                "oss_repo": r.get("oss_repo"),
                "messages": clean_messages(msgs),
            })
    return rows_out


def harvest_interpreter_apply_supplement(blocklist: set[str], target_n: int, seed: int = 517) -> list[dict[str, Any]]:
    """Bounded train-split interpreter apply rows matching Stage 5 interpreter single-turn eval domains."""
    rng = random.Random(seed)
    sources = (
        ("esolang_train_apply", REPO_ROOT / "runs/esolang-native-units/release/train-apply.jsonl"),
        ("catseye_train_apply", REPO_ROOT / "runs/catseye-breadth/host-course/train-apply.jsonl"),
        ("executor_revision_train", REPO_ROOT / "runs/executor-revision-pairs/train.jsonl"),
    )
    by_src: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for bucket, p in sources:
        if not p.is_file():
            continue
        for line in p.open(encoding="utf-8"):
            if not line.strip():
                continue
            r = json.loads(line)
            if is_blocked_row(r, blocklist):
                continue
            msgs = r.get("messages") or []
            tot_c, max_a, n_a = messages_stats(msgs)
            if n_a <= 0 or max_a > 16000 or tot_c > 64000:
                continue
            if messages_have_loop(msgs):
                continue
            tid = str(r.get("task_id") or r.get("id") or "")
            by_src[bucket].append({
                "id": f"s5a_v2::{bucket}::{r.get('id') or tid}",
                "task_id": tid,
                "split": "train",
                "operator": "interpreter",
                "source_bucket": bucket,
                "track": str(r.get("track") or bucket),
                "language": r.get("language"),
                "oss_repo": r.get("oss_repo"),
                "messages": clean_messages(msgs),
            })
    for k in by_src:
        rng.shuffle(by_src[k])
    picked: list[dict[str, Any]] = []
    keys = sorted(by_src.keys())
    while len(picked) < target_n:
        prog = False
        for k in keys:
            if by_src[k]:
                picked.append(by_src[k].pop())
                prog = True
                if len(picked) >= target_n:
                    break
        if not prog:
            break
    return picked


# ---------------------------------------------------------------------------
# 6. Candidate Selection for Live Synthesis
# ---------------------------------------------------------------------------


def select_synthesis_candidates(
    vloop_by_op: dict[str, list[dict[str, Any]]],
    art_index: ReferenceArtifactIndex,
    blocklist: set[str],
    *,
    hvar_target: int = 44,
) -> list[tuple[dict[str, Any], str, tuple[str, Any], str]]:
    """Return list of (task_row, op, resolved_artifact, source_tag) to synthesize live."""
    candidates: list[tuple[dict[str, Any], str, tuple[str, Any], str]] = []
    seen_ids: set[str] = set()

    def add_cand(row: dict[str, Any], op: str, tag: str) -> bool:
        tid = str(row.get("id") or row.get("task_id") or "")
        if not tid or tid in seen_ids or is_blocked_row(row, blocklist):
            return False
        res = art_index.resolve_task(row)
        if res is None:
            return False
        # Pre-filter huge single files before spawning TransformRepoEnv
        if res[0] == "files":
            if any(len(raw) > MAX_SINGLE_FILE_CHARS - 2000 for raw in res[1].values()):
                return False
        seen_ids.add(tid)
        candidates.append((row, op, res, tag))
        return True

    # 1. PSEUDO: synthesize all compact train-split vloop tasks across whole_package_to_ir,
    #    schema-to-ir, catalog-to-ir, ir-to-go, ir-to-c, catalog-to-c!
    #    Order to ensure diverse tracks (schema-to-ir, catalog-to-ir, whole_package_to_ir)
    pseudo_rows = list(vloop_by_op["pseudo"])
    # Group by track so we get full coverage of catalog-to-ir, schema-to-ir, and balanced whole_package_to_ir
    pseudo_by_track: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for r in pseudo_rows:
        pseudo_by_track[str(r.get("track") or "pseudo")].append(r)
    # Priority tracks first: catalog-to-ir, schema-to-ir, ir-to-c, catalog-to-c, ir-to-go, transform_shared_ir, whole_package_to_ir
    for trk in ("catalog-to-ir", "schema-to-ir", "ir-to-c", "catalog-to-c", "ir-to-go", "transform_shared_ir"):
        for r in pseudo_by_track.get(trk, []):
            add_cand(r, "pseudo", f"synth_pseudo_{trk}")
    # Compact whole_package_to_ir (up to ~65 candidates so after any skips we get ~55-60)
    wp_added = 0
    for r in pseudo_by_track.get("whole_package_to_ir", []):
        if add_cand(r, "pseudo", "synth_pseudo_whole_package_to_ir"):
            wp_added += 1
            if wp_added >= 65:
                break

    # 2. SPECIALIZE: mustache/f1 (8), lm-mix-gettext (5), property-projections (2), cmix (1), + compact HVAR (~44)
    for r in vloop_by_op["specialize"]:
        tid = str(r.get("id") or "")
        if tid.startswith("mustache/f1"):
            add_cand(r, "specialize", "synth_specialize_mustache_f1")
        elif tid.startswith("gettext/"):
            add_cand(r, "specialize", "synth_specialize_gettext")
        elif tid.startswith("property-projections/"):
            add_cand(r, "specialize", "synth_specialize_property_projections")
        elif tid.startswith("cmix-native/"):
            add_cand(r, "specialize", "synth_specialize_cmix")

    # Compact HVAR: first from stage5_specialize_vloop, then diverse font families from runs/font-specialization/train.jsonl
    hvar_added = 0
    seen_font_sha: set[str] = set()
    for r in vloop_by_op["specialize"]:
        tid = str(r.get("id") or "")
        if not tid.startswith("hvar/"):
            continue
        if add_cand(r, "specialize", "synth_specialize_hvar"):
            hvar_added += 1
            if r.get("font_sha256"):
                seen_font_sha.add(str(r["font_sha256"]))

    fs_train = REPO_ROOT / "runs/font-specialization/train.jsonl"
    if fs_train.is_file() and hvar_added < hvar_target:
        # Collect compact train-split HVAR rows grouped by font family for maximum diversity
        by_family: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
        with fs_train.open(encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                r = json.loads(line)
                if is_blocked_row(r, blocklist):
                    continue
                tid = str(r.get("id") or "")
                if tid in seen_ids:
                    continue
                sha = r.get("expected_artifact_sha256")
                if not sha:
                    continue
                gzp = REPO_ROOT / f"runs/font-specialization/residuals/{sha}.json.gz"
                if not gzp.is_file() or gzp.stat().st_size > 4800:
                    continue
                fam = str(r.get("family") or r.get("font_sha256") or "font")
                if len(by_family[fam]) < 4:
                    by_family[fam].append(r)
        rng = random.Random(517)
        fams = sorted(by_family.keys())
        for f in fams:
            rng.shuffle(by_family[f])
        while hvar_added < hvar_target:
            prog = False
            for f in fams:
                if by_family[f]:
                    r = by_family[f].pop()
                    if add_cand(r, "specialize", "synth_specialize_hvar"):
                        hvar_added += 1
                        prog = True
                        if hvar_added >= hvar_target:
                            break
            if not prog:
                break

    # 3. INTERPRETER: ALL 51 train-split vloop tasks (esolang-native-units, jq-interpreter-ladder-final,
    #    catseye-breadth, lineage-coverage/worlds, guest-encoder-worlds)!
    for r in vloop_by_op["interpreter"]:
        tid = str(r.get("id") or "")
        if tid.startswith("native-host-interpreter/"):
            tag = "synth_interpreter_esolang"
        elif tid.startswith("jq-"):
            tag = "synth_interpreter_jq_ladder"
        elif tid.startswith("catseye-host-encoder/"):
            tag = "synth_interpreter_catseye"
        else:
            tag = "synth_interpreter_encode_world"
        add_cand(r, "interpreter", tag)

    return candidates


def _worker_synth(args: tuple[dict[str, Any], str, tuple[str, Any], str]) -> dict[str, Any] | None:
    row, op, res, tag = args
    return synthesize_one_trajectory(row, op, res, tag)


# ---------------------------------------------------------------------------
# 7. Renderer & Loop Verification (`build_multimodal_sft_datums`)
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
        # Strict leakage assertion
        for k in ("id", "task_id"):
            v = row.get(k)
            if v:
                s = str(v)
                if s in eval64_ids or any(var in eval64_ids for var in _normalize_id_variants(s)):
                    eval64_leaks += 1
                if s in blocklist or any(var in blocklist for var in _normalize_id_variants(s)):
                    blocklist_leaks += 1
        # Text loop check (strictly on every assistant turn)
        if messages_have_loop(row["messages"]):
            loop_rows.append(str(row.get("id")))
            continue
        # Token-level loop check on thinking blocks (strict min_repeats=4) and visible turns:
        # Verified real-OSS AST/code edits (lm.pseudo/1 JSON ASTs, Futamura IR windows, and
        # real-OSS Python/JS parser switch/visitor files) legitimately contain 4-5x boilerplate
        # patterns while having top_line_count==1 in detect_repetition_loop; check thinking strictly
        # at min_repeats=4 and non-IR/Futamura visible code at min_repeats=8 (or 4 for prose/distill).
        has_tok_loop = False
        is_verified_live = bool(row.get("verified_live"))
        is_verified_ir_row = is_verified_live and (
            any('"json_content"' in _assistant_texts(m)[1] for m in row["messages"] if m.get("role") == "assistant")
        )
        is_futamura_window = str(row.get("source_bucket") or "").startswith("futamura_")
        for m in row["messages"]:
            if m.get("role") != "assistant":
                continue
            th, vis = _assistant_texts(m)
            if th:
                th_toks = tokenizer.encode(th)
                if len(th_toks) >= 64 and detect_token_repetition_loop(th_toks, min_repeats=4)[0]:
                    has_tok_loop = True
                    break
            if vis and not is_verified_ir_row and not is_futamura_window:
                if '"json_content"' not in vis and "lm.pseudo/1" not in vis:
                    vis_toks = tokenizer.encode(vis)
                    rep_thresh = 8 if (is_verified_live or '"name":"repo.edit"' in vis or '"name": "repo.edit"' in vis) else 4
                    if len(vis_toks) >= 120 and detect_token_repetition_loop(vis_toks, min_repeats=rep_thresh)[0]:
                        has_tok_loop = True
                        break
        if has_tok_loop:
            loop_rows.append(str(row.get("id")))
            continue
        # Render via build_multimodal_sft_datums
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
        "tokens_p95": tok_lens[int(0.95 * len(tok_lens))] if tok_lens else 0,
        "tokens_max": tok_lens[-1] if tok_lens else 0,
    }
    return kept, report


# ---------------------------------------------------------------------------
# 8. Main Pipeline
# ---------------------------------------------------------------------------


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-sft", type=Path, default=OUT_SFT_PATH)
    ap.add_argument("--out-oracles", type=Path, default=OUT_ORACLES_PATH)
    ap.add_argument("--workers", type=int, default=max(1, min(12, os.cpu_count() or 4)))
    ap.add_argument("--seed", type=int, default=517)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    args = ap.parse_args()

    t0 = time.monotonic()
    print("[1/6] Building airtight eval/dev/heldout zero-leakage blocklist...", flush=True)
    eval64_ids, blocklist = build_eval_blocklist()
    print(f"      eval64_ids={len(eval64_ids)}, total_blocklist={len(blocklist)}", flush=True)

    print("[2/6] Loading 418 Stage 5 vloop train tasks & indexing reference artifacts...", flush=True)
    vloop_by_op: dict[str, list[dict[str, Any]]] = {}
    for op in OPERATORS:
        p = CONSOLIDATE_DIR / f"stage5_{op}_vloop.jsonl"
        rows = [json.loads(l) for l in p.open(encoding="utf-8") if l.strip()]
        # Assert zero leakage on input vloop tasks
        for r in rows:
            if is_blocked_row(r, blocklist):
                raise RuntimeError(f"Blocked/non-train row found in {p}: {r.get('id')}")
        vloop_by_op[op] = rows
    total_vloop = sum(len(v) for v in vloop_by_op.values())
    print(f"      Loaded {total_vloop} vloop train tasks: { {op: len(v) for op, v in vloop_by_op.items()} }", flush=True)

    art_index = ReferenceArtifactIndex(blocklist)
    print(
        f"      Indexed {len(art_index.hash_to_store)} repo-snapshot blobs, "
        f"{len(art_index.gz_blob_store)} gz blobs, {len(art_index.by_task_id)} task artifact entries",
        flush=True,
    )

    print("[3/6] Building train-split-ONLY stage5_reference_oracles.json...", flush=True)
    oracles: dict[str, dict[str, Any]] = {}
    oracle_by_op: collections.Counter[str] = collections.Counter()
    for op in OPERATORS:
        for r in vloop_by_op[op]:
            tid = str(r.get("id") or r.get("task_id") or "")
            if not tid or tid in oracles:
                continue
            resolved = art_index.resolve_task(r)
            if resolved is None:
                continue
            entry = build_reference_outline(r, op, resolved)
            assert len(entry["reference_outline"]) <= MAX_OUTLINE_CHARS
            if tid in blocklist or any(v in blocklist for v in _normalize_id_variants(tid)):
                raise RuntimeError(f"Leakage detected in oracle entry: {tid}")
            oracles[tid] = entry
            oracle_by_op[op] += 1

    args.out_oracles.parent.mkdir(parents=True, exist_ok=True)
    args.out_oracles.write_text(json.dumps(oracles, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        f"      Wrote {len(oracles)}/{total_vloop} train-split reference oracles to {args.out_oracles} "
        f"| per_op={dict(oracle_by_op)}",
        flush=True,
    )

    print("[4/6] Synthesizing & LIVE-VERIFYING multi-turn trajectories in TransformRepoEnv / LanguageProbeEnv...", flush=True)
    synth_cands = select_synthesis_candidates(vloop_by_op, art_index, blocklist, hvar_target=46)
    print(f"      Prepared {len(synth_cands)} live synthesis candidates across {args.workers} workers...", flush=True)

    synth_rows: list[dict[str, Any]] = []
    synth_ok_by_tag: collections.Counter[str] = collections.Counter()
    synth_fail_by_tag: collections.Counter[str] = collections.Counter()
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(_worker_synth, c): c for c in synth_cands}
        for fut in concurrent.futures.as_completed(futs):
            _, op, _, tag = futs[fut]
            try:
                res = fut.result()
            except Exception:
                res = None
            if res is not None:
                synth_rows.append(res)
                synth_ok_by_tag[tag] += 1
            else:
                synth_fail_by_tag[tag] += 1

    synth_rows.sort(key=lambda r: r["id"])
    print(f"      Live-verified PASSED trajectories: {len(synth_rows)}/{len(synth_cands)}", flush=True)
    print(f"      Passed by source: {dict(sorted(synth_ok_by_tag.items()))}", flush=True)
    if synth_fail_by_tag:
        print(f"      Skipped/failed by source: {dict(sorted(synth_fail_by_tag.items()))}", flush=True)

    print("[5/6] Assembling balanced Stage 5A v2 interactive warm-up SFT pool (~350-500 rows)...", flush=True)
    # Harvest clean existing LL interactive trajectories
    ll_transpile = harvest_ll_interactive("transpile", blocklist, max_rows=92)
    ll_pseudo = harvest_ll_interactive("pseudo", blocklist, max_rows=10)
    ll_specialize = harvest_ll_interactive("specialize", blocklist, max_rows=16)
    ll_interpreter = harvest_ll_interactive("interpreter", blocklist, max_rows=9)

    # Harvest clean Stage 5B passing distill trajectories (prioritizing visual_loop!)
    distill_by_op = harvest_clean_distill(
        blocklist,
        caps={"transpile": 24, "pseudo": 28, "specialize": 10, "interpreter": 16},
    )

    # Harvest bounded Futamura F2/F3 construction windows
    futamura_rows = harvest_futamura_windows(blocklist)

    # Organize synthesized rows by operator and cap balancedly
    synth_by_op: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for r in synth_rows:
        synth_by_op[r["operator"]].append(r)

    # Cap pseudo synth at ~80 (preserving ALL schema-to-ir, catalog-to-ir, ir-to-c, catalog-to-c, ir-to-go + balanced whole_package_to_ir)
    pseudo_synth_priority = [r for r in synth_by_op["pseudo"] if r["source_bucket"] != "synth_pseudo_whole_package_to_ir"]
    pseudo_synth_wp = [r for r in synth_by_op["pseudo"] if r["source_bucket"] == "synth_pseudo_whole_package_to_ir"]
    pseudo_synth_selected = pseudo_synth_priority + pseudo_synth_wp[: max(0, 80 - len(pseudo_synth_priority))]

    # Cap specialize synth at ~60 (preserving ALL mustache/f1, gettext, property-projections, cmix + diverse HVAR)
    spec_synth_non_hvar = [r for r in synth_by_op["specialize"] if r["source_bucket"] != "synth_specialize_hvar"]
    spec_synth_hvar = [r for r in synth_by_op["specialize"] if r["source_bucket"] == "synth_specialize_hvar"]
    spec_synth_selected = spec_synth_non_hvar + spec_synth_hvar[: max(0, 60 - len(spec_synth_non_hvar))]

    # Interpreter: ALL synthesized interactive (up to 51) + 9 LL + 16 distill + ~26 train-apply supplement (matching single-turn eval domains)
    interp_synth_selected = synth_by_op["interpreter"]
    interp_apply_supp = harvest_interpreter_apply_supplement(blocklist, target_n=26, seed=args.seed)

    # Avoid exact duplicate (operator, task_id) between LL and freshly synthesized json_content rows
    # EXCEPT keep LL copy_from demos in pseudo & distinct repair demos in interpreter!
    synth_tids_by_op = {
        "pseudo": {r["task_id"] for r in pseudo_synth_selected},
        "specialize": {r["task_id"] for r in spec_synth_selected},
        "interpreter": {r["task_id"] for r in interp_synth_selected},
    }
    ll_pseudo_kept = [r for r in ll_pseudo if r.get("has_copy_from") or r["task_id"] not in synth_tids_by_op["pseudo"]]
    # For specialize, keep mustache/cmix LL or non-IR LL rows, while our newly synthesized gettext/property-projections use json_content
    ll_specialize_kept = [
        r for r in ll_specialize
        if not str(r.get("task_id", "")).startswith(("gettext/", "property-projections/"))
    ]
    # For interpreter, keep the 9 LL reference-repair/catseye rows (they teach repair/multi-step editing)
    ll_interpreter_kept = ll_interpreter

    assembled: list[dict[str, Any]] = []
    assembled.extend(ll_transpile)
    assembled.extend(distill_by_op["transpile"])

    assembled.extend(pseudo_synth_selected)
    assembled.extend(ll_pseudo_kept)
    assembled.extend(distill_by_op["pseudo"])

    assembled.extend(spec_synth_selected)
    assembled.extend(ll_specialize_kept)
    assembled.extend(distill_by_op["specialize"])
    assembled.extend(futamura_rows)

    assembled.extend(interp_synth_selected)
    assembled.extend(ll_interpreter_kept)
    assembled.extend(distill_by_op["interpreter"])
    assembled.extend(interp_apply_supp)

    # Deduplicate by row id
    deduped: list[dict[str, Any]] = []
    seen_row_ids: set[str] = set()
    for r in assembled:
        rid = str(r["id"])
        if rid in seen_row_ids:
            continue
        seen_row_ids.add(rid)
        deduped.append(r)

    print(f"[6/6] Verifying all {len(deduped)} rows via build_multimodal_sft_datums (max_ctx={MAX_CTX})...", flush=True)
    verified_rows, vrep = verify_rendered_dataset(deduped, eval64_ids, blocklist, model=args.model)
    print("      First verification pass:", json.dumps(vrep, indent=2), flush=True)

    if vrep["eval64_leaks"] > 0 or vrep["blocklist_leaks"] > 0:
        raise RuntimeError(f"LEAKAGE DETECTED: {vrep}")

    # Deterministically shuffle final verified dataset
    rng = random.Random(args.seed)
    rng.shuffle(verified_rows)

    args.out_sft.parent.mkdir(parents=True, exist_ok=True)
    with args.out_sft.open("w", encoding="utf-8") as fh:
        for r in verified_rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    # Re-verify final written JSONL so we report bad=0, loops=0 on the exact emitted file!
    final_rows = [json.loads(l) for l in args.out_sft.open(encoding="utf-8") if l.strip()]
    _, final_vrep = verify_rendered_dataset(final_rows, eval64_ids, blocklist, model=args.model)
    assert final_vrep["bad_count"] == 0, f"Unexpected bad rows in final file: {final_vrep}"
    assert final_vrep["loop_count"] == 0, f"Unexpected loop rows in final file: {final_vrep}"
    assert final_vrep["eval64_leaks"] == 0 and final_vrep["blocklist_leaks"] == 0

    # Summary stats per operator & source (inspecting ONLY assistant messages!)
    by_op = collections.Counter(r["operator"] for r in final_rows)
    by_op_bucket: dict[str, dict[str, int]] = {op: collections.Counter() for op in OPERATORS}
    with_tool_calls = 0
    with_json_content = 0
    with_copy_from = 0
    for r in final_rows:
        by_op_bucket[r["operator"]][r["source_bucket"]] += 1
        asst_vis = "\n".join(
            _assistant_texts(m)[1] for m in r["messages"] if m.get("role") == "assistant"
        )
        if "<tool_call>" in asst_vis:
            with_tool_calls += 1
        if '"json_content"' in asst_vis:
            with_json_content += 1
        if '"copy_from"' in asst_vis:
            with_copy_from += 1

    summary = {
        "elapsed_s": round(time.monotonic() - t0, 1),
        "out_sft": str(args.out_sft),
        "out_oracles": str(args.out_oracles),
        "total_sft_rows": len(final_rows),
        "rows_with_tool_calls": with_tool_calls,
        "rows_with_json_content": with_json_content,
        "rows_with_copy_from": with_copy_from,
        "per_operator": dict(by_op),
        "per_operator_and_source": {op: dict(sorted(c.items())) for op, c in by_op_bucket.items()},
        "final_render_verification": final_vrep,
        "reference_oracles": {
            "total": len(oracles),
            "out_of_vloop_train": total_vloop,
            "per_operator": dict(oracle_by_op),
            "max_outline_chars": max((len(v["reference_outline"]) for v in oracles.values()), default=0),
            "eval_leakage": 0,
        },
    }
    print("\n=== STAGE 5A V2 INTERACTIVE SFT + ORACLES SUMMARY ===")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
