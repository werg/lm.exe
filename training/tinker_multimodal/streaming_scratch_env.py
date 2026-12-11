"""Out-of-Core Streaming & Hybrid External Scratch Discovery Environment.

Clean modular subclass of ``TransformRepoEnv`` built for stretch-frontier tasks
whose real-OSS data artifacts (200 KB–2 MB under ``src://data/``) cannot fit
into a single context turn.

Key capabilities (100% compatible with ``repo_transform_cli`` rows):
  1. Large real-OSS data artifacts under ``src://data/`` (from ``workspace_tar_gz``,
     ``workspace_files_gz_b64``, ``workspace_files``, or binary ``workspace_files_b64``),
     with bounded single-read / single-slice ceilings that force genuine cursor-based
     streaming instead of loading whole artifacts into context.
  2. Upgraded ``artifact.inspect`` for streaming text/tabular/archive formats
     (CSV/TSV, JSONL/NDJSON, git logs, JSON, tar/zip) alongside native binary
     inspectors (SQLite, ELF, WASM, VCD, MTX, GeoJSON) from ``artifact_handles``.
  3. Cursor-based & parallel-batched ``artifact.slice`` (single slice or
     ``{"requests": [...]}`` prefetch batches) with revision-checked ``nextCursor``.
  4. Unified hybrid external scratch memory:
       - ``scratch://`` persistent untracked files (inherited from ``TransformRepoEnv``)
       - ``scratch.mem`` passive key-value + byte-buffer store (``ScratchMemoryStore``)
     Both persist intact across ``context.handover`` compaction and are excluded from
     ``dst://`` grading.
  5. Exact streaming & scratch telemetry in ``streaming_telemetry()`` and final
     verification metrics (``artifact_inspects``, ``artifact_slices``,
     ``artifact_slice_bytes``, ``scratch_writes``, ``scratch_reads``,
     ``scratch_mem_calls``, ``handover_count``, ``parallel_batch_calls``,
     ``out_of_core_coverage_ratio``), plus optional Bubblewrap streaming constraints.
"""
from __future__ import annotations

import base64
import copy
import csv
import hashlib
import io
import json
import tarfile
import zipfile
from pathlib import Path
from typing import Any

from tinker_js.scratch_memory import SCRATCH_MEM_TOOL_NAME, ScratchMemoryStore

from . import repo_snapshot
from .large_repo_env import (
    ALLOWED_LARGE_REPO_TOOLS,
    LargeRepoStepResult,
    _safe_resolve_path,
    _sha256_file,
    parse_tool_call,
)
from .transform_env import KIND as TRANSFORM_KIND, TransformRepoEnv, workspace_path

KIND = "streaming_scratch_cli"
COMPATIBLE_KINDS = frozenset({TRANSFORM_KIND, KIND})
ALLOWED_STREAMING_TOOLS = tuple(dict.fromkeys((*ALLOWED_LARGE_REPO_TOOLS, SCRATCH_MEM_TOOL_NAME)))

DEFAULT_LARGE_ARTIFACT_THRESHOLD = 64 * 1024  # 64 KiB
DEFAULT_MAX_SLICE_BYTES = 8192
DEFAULT_MAX_SINGLE_READ_BYTES = 8192
DEFAULT_MAX_BATCH_SLICES = 8


def _merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:
    if not intervals:
        return []
    ordered = sorted((int(a), int(b)) for a, b in intervals if int(b) > int(a))
    if not ordered:
        return []
    merged = [ordered[0]]
    for start, end in ordered[1:]:
        prev_s, prev_e = merged[-1]
        if start <= prev_e:
            merged[-1] = (prev_s, max(prev_e, end))
        else:
            merged.append((start, end))
    return merged


def _inspect_streaming_text_or_archive(path: Path, rel: str, kind_override: str = "auto") -> dict[str, Any] | None:
    """Compact bounded inspection for large CSV/TSV, JSONL, git logs, JSON, tar, and zip files.

    Returns ``None`` when the artifact should be delegated to ``artifact_handles.inspect_artifact``.
    """
    ext = path.suffix.lower()
    req_kind = str(kind_override or "auto").lower()
    size = int(path.stat().st_size)
    sha = _sha256_file(path)

    # Archives (tar / tar.gz / tgz / zip)
    if req_kind in ("tar", "zip", "archive") or ext in (".tar", ".tgz", ".zip") or path.name.endswith(".tar.gz"):
        if ext == ".zip" or req_kind == "zip":
            with zipfile.ZipFile(path, "r") as zf:
                infos = zf.infolist()
                sample = [
                    {"name": info.filename, "bytes": info.file_size, "compressed": info.compress_size}
                    for info in infos[:24]
                ]
                return {
                    "kind": "zip",
                    "path": rel,
                    "byte_length": size,
                    "sha256_prefix": sha[:16],
                    "entry_count": len(infos),
                    "total_uncompressed_bytes": sum(i.file_size for i in infos),
                    "entries_sample": sample,
                    "recommended_chunk_bytes": DEFAULT_MAX_SLICE_BYTES,
                }
        try:
            with tarfile.open(path, "r:*") as tf:
                members = tf.getmembers()
                sample = [
                    {"name": m.name, "bytes": m.size, "is_file": m.isfile()}
                    for m in members[:24]
                ]
                return {
                    "kind": "tar",
                    "path": rel,
                    "byte_length": size,
                    "sha256_prefix": sha[:16],
                    "entry_count": len(members),
                    "total_uncompressed_bytes": sum(m.size for m in members if m.isfile()),
                    "entries_sample": sample,
                    "recommended_chunk_bytes": DEFAULT_MAX_SLICE_BYTES,
                }
        except tarfile.TarError:
            return None

    # CSV / TSV
    if req_kind in ("csv", "tsv") or ext in (".csv", ".tsv"):
        delim = "\t" if (req_kind == "tsv" or ext == ".tsv") else ","
        with path.open("rb") as fh:
            head_raw = fh.read(8192)
        head_text = head_raw.decode("utf-8", errors="replace")
        reader = csv.reader(io.StringIO(head_text), delimiter=delim)
        rows = []
        for row in reader:
            rows.append(row)
            if len(rows) >= 4:
                break
        header = rows[0] if rows else []
        line_count = 0
        with path.open("rb") as fh:
            while chunk := fh.read(65536):
                line_count += chunk.count(b"\n")
        return {
            "kind": "tsv" if delim == "\t" else "csv",
            "path": rel,
            "byte_length": size,
            "sha256_prefix": sha[:16],
            "estimated_lines": line_count,
            "columns": header[:40],
            "column_count": len(header),
            "sample_row": rows[1][:20] if len(rows) > 1 else [],
            "recommended_chunk_bytes": DEFAULT_MAX_SLICE_BYTES,
        }

    # JSONL / NDJSON
    if req_kind in ("jsonl", "ndjson") or ext in (".jsonl", ".ndjson"):
        line_count = 0
        first_keys: list[str] = []
        sample_types: dict[str, str] = {}
        with path.open("rb") as fh:
            first_line = fh.readline(8192)
            line_count += 1 if first_line else 0
            while chunk := fh.read(65536):
                line_count += chunk.count(b"\n")
        if first_line:
            try:
                rec = json.loads(first_line.decode("utf-8", errors="replace"))
                if isinstance(rec, dict):
                    first_keys = sorted(str(k) for k in rec.keys())[:40]
                    sample_types = {str(k): type(v).__name__ for k, v in list(rec.items())[:24]}
            except ValueError:
                pass
        return {
            "kind": "jsonl",
            "path": rel,
            "byte_length": size,
            "sha256_prefix": sha[:16],
            "record_lines": line_count,
            "first_record_keys": first_keys,
            "first_record_types": sample_types,
            "recommended_chunk_bytes": DEFAULT_MAX_SLICE_BYTES,
        }

    # Text / git logs / structured logs
    if req_kind in ("log", "gitlog", "text") or ext in (".log", ".gitlog", ".txt", ".diff", ".patch", ".ini", ".cfg"):
        line_count = 0
        with path.open("rb") as fh:
            head_raw = fh.read(2048)
            fh.seek(0)
            while chunk := fh.read(65536):
                line_count += chunk.count(b"\n")
        head_lines = head_raw.decode("utf-8", errors="replace").splitlines()[:6]
        return {
            "kind": "gitlog" if ext == ".gitlog" or req_kind == "gitlog" else "text_log",
            "path": rel,
            "byte_length": size,
            "sha256_prefix": sha[:16],
            "line_count": line_count,
            "head_preview_lines": [ln[:160] for ln in head_lines],
            "recommended_chunk_bytes": DEFAULT_MAX_SLICE_BYTES,
        }

    # Large JSON document (when not GeoJSON, which artifact_handles handles specially)
    if (req_kind == "json" or ext == ".json") and ext != ".geojson":
        with path.open("rb") as fh:
            head_raw = fh.read(2048)
        head_text = head_raw.decode("utf-8", errors="replace").lstrip()
        root_type = "object" if head_text.startswith("{") else ("array" if head_text.startswith("[") else "unknown")
        return {
            "kind": "json",
            "path": rel,
            "byte_length": size,
            "sha256_prefix": sha[:16],
            "root_type": root_type,
            "head_preview": head_text[:400],
            "recommended_chunk_bytes": DEFAULT_MAX_SLICE_BYTES,
        }

    return None


class StreamingScratchEnv(TransformRepoEnv):
    """Out-of-Core Streaming & Scratch Discovery interactive environment.

    Subclass of ``TransformRepoEnv`` that adds:
      - Bounded chunk streaming over large ``src://data/`` artifacts (200 KB–2 MB)
      - Enhanced ``artifact.inspect`` + single/batched cursor ``artifact.slice``
      - First-class passive ``scratch.mem`` alongside ``scratch://`` files
      - Rich streaming & scratch telemetry persisted across ``context.handover``
      - Optional streaming execution constraints during Bubblewrap verification
    """

    def __init__(
        self,
        row: dict[str, Any],
        *,
        repo_store: Path | None = None,
        max_slice_bytes: int | None = None,
        max_single_read_bytes: int | None = None,
        large_artifact_threshold: int | None = None,
        max_batch_slices: int = DEFAULT_MAX_BATCH_SLICES,
        **kwargs: Any,
    ) -> None:
        cfg = (row.get("verifier") or {}).get("streaming_config") or {}
        self.max_slice_bytes = int(
            max_slice_bytes
            if max_slice_bytes is not None
            else cfg.get("max_slice_bytes", DEFAULT_MAX_SLICE_BYTES)
        )
        self.max_single_read_bytes = int(
            max_single_read_bytes
            if max_single_read_bytes is not None
            else cfg.get("max_single_read_bytes", DEFAULT_MAX_SINGLE_READ_BYTES)
        )
        self.large_artifact_threshold = int(
            large_artifact_threshold
            if large_artifact_threshold is not None
            else cfg.get("large_artifact_threshold", DEFAULT_LARGE_ARTIFACT_THRESHOLD)
        )
        self.max_batch_slices = max(1, min(16, int(max_batch_slices)))
        self._scratch_mem = ScratchMemoryStore()
        self._artifact_inspects: int = 0
        self._artifact_slices: int = 0
        self._artifact_slice_items: int = 0
        self._artifact_slice_bytes: int = 0
        self._artifact_unique_offsets: set[tuple[str, int]] = set()
        self._artifact_ranges: dict[str, list[tuple[int, int]]] = {}
        self._parallel_batch_calls: int = 0
        self._large_artifacts: dict[str, dict[str, Any]] = {}
        super().__init__(row, repo_store=repo_store, **kwargs)

    # ------------------------------------------------------------------
    # Workspace Materialization & Large Artifact Discovery
    # ------------------------------------------------------------------

    def _materialize_workspace(self) -> Path:
        root = super()._materialize_workspace()
        src_root = root / "src"
        # Optional binary files map (base64 -> raw bytes) for SQLite DBs, ELF/WASM, archives
        b64_files = (
            self.verifier.get("workspace_files_b64")
            or self.row.get("workspace_files_b64")
        )
        if isinstance(b64_files, dict):
            for rel_raw, encoded in b64_files.items():
                target, _ = _safe_resolve_path(src_root, str(rel_raw))
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(base64.b64decode(str(encoded), validate=True))
        return root

    def _discover_large_artifacts(self) -> dict[str, dict[str, Any]]:
        root = self._require_ws()
        src_root = root / "src"
        found: dict[str, dict[str, Any]] = {}
        if not src_root.is_dir():
            return found
        for p in sorted(src_root.rglob("*")):
            if not p.is_file() or p.is_symlink():
                continue
            size = int(p.stat().st_size)
            rel_src = p.relative_to(src_root).as_posix()
            if size >= self.large_artifact_threshold or rel_src.startswith("data/"):
                found["src/" + rel_src] = {
                    "path": "src://" + rel_src,
                    "workspace_rel": "src/" + rel_src,
                    "bytes": size,
                    "sha256_prefix": _sha256_file(p)[:16],
                }
        return found

    def reset(self) -> list[dict[str, Any]]:
        messages = super().reset()
        self._scratch_mem = ScratchMemoryStore()
        self._artifact_inspects = 0
        self._artifact_slices = 0
        self._artifact_slice_items = 0
        self._artifact_slice_bytes = 0
        self._artifact_unique_offsets = set()
        self._artifact_ranges = {}
        self._parallel_batch_calls = 0
        self._large_artifacts = self._discover_large_artifacts()

        # Append compact Out-of-Core Streaming & Scratch Discovery contract
        contract_lines = [
            "\n[Out-of-Core Streaming & Hybrid Scratch Contract]",
            f"- Single-turn slice/read ceiling on large artifacts: {self.max_slice_bytes} bytes.",
            "- Inspect large artifacts with `artifact.inspect {\"path\":\"src://data/...\"}` and stream chunks with "
            "`artifact.slice {\"path\":\"src://data/...\",\"offset\":0,\"length\":" + str(self.max_slice_bytes) + ",\"encoding\":\"utf8\"}` "
            "(or batch up to " + str(self.max_batch_slices) + " slices via `{\"requests\":[...]}` and chain `nextCursor`).",
            "- Persist running indexes, accumulators, plans, or fuzz harnesses in `scratch://...` (via `repo.edit`, "
            "untracked in `dst://` grading) OR passive key-value/byte storage via `scratch.mem {\"ops\":[...]}`.",
            "- Use `context.handover {\"state\":\"...\"}` to compact your window between streaming/migration phases; "
            "`scratch://` files and `scratch.mem` keys persist intact across handover.",
        ]
        if self._large_artifacts:
            inventory = [
                {"path": v["path"], "bytes": v["bytes"], "sha256": v["sha256_prefix"]}
                for v in list(self._large_artifacts.values())[:16]
            ]
            contract_lines.append("- Large artifacts in src://: " + json.dumps(inventory, ensure_ascii=False))
        constraints = self.verifier.get("streaming_constraints")
        if isinstance(constraints, dict) and constraints:
            contract_lines.append("- Streaming verification constraints: " + json.dumps(constraints, ensure_ascii=False))

        if messages and messages[0].get("role") == "user" and isinstance(messages[0].get("content"), str):
            messages[0]["content"] = messages[0]["content"] + "\n" + "\n".join(contract_lines)
        self._initial_messages = copy.deepcopy(self.messages)
        return self.messages

    # ------------------------------------------------------------------
    # Out-of-Core Guard on repo.read + Enhanced artifact.inspect/slice
    # ------------------------------------------------------------------

    def _record_coverage(self, workspace_rel: str, start: int, end: int) -> None:
        if end <= start:
            return
        self._artifact_ranges.setdefault(workspace_rel, []).append((start, end))
        self._artifact_ranges[workspace_rel] = _merge_intervals(self._artifact_ranges[workspace_rel])

    def _read_one(self, args: dict[str, Any], budget: int) -> dict[str, Any]:
        wpath = workspace_path(args.get("path") or args.get("file"))
        eff_budget = budget
        eff_args = dict(args)
        if isinstance(wpath, str) and wpath in self._large_artifacts:
            cap = self.max_single_read_bytes
            eff_budget = min(int(budget), cap)
            req_mb = eff_args.get("maxBytes")
            if req_mb is None or int(req_mb) > cap:
                eff_args["maxBytes"] = cap
        out = super()._read_one(eff_args, eff_budget)
        if isinstance(wpath, str) and wpath in self._large_artifacts and out.get("ok"):
            text = str(out.get("content") or out.get("text") or "")
            nbytes = len(text.encode("utf-8", errors="replace"))
            # Approximate byte coverage for text range/file reads on large artifacts
            cur_end = self._artifact_ranges.get(wpath, [(0, 0)])[-1][1] if wpath in self._artifact_ranges else 0
            start_off = int(out.get("offset", cur_end) or 0)
            self._record_coverage(wpath, start_off, start_off + nbytes)
        return out

    def _tool_artifact_inspect(self, args: dict[str, Any]) -> dict[str, Any]:
        ws = self._require_ws()
        raw_path = workspace_path(args.get("path") or args.get("file") or "")
        if not raw_path:
            return {"ok": False, "error": "missing_required_arg:path"}
        try:
            resolved, rel = _safe_resolve_path(ws, str(raw_path))
        except ValueError as exc:
            return {"ok": False, "error": str(exc)}
        hidden = self.verifier.get("hidden_files") or {}
        if rel in hidden or not resolved.is_file():
            return {"ok": False, "error": f"access_denied_or_not_found:{rel}"}
        kind = str(args.get("kind") or "auto")
        custom = _inspect_streaming_text_or_archive(resolved, rel, kind_override=kind)
        if custom is not None:
            self._artifact_inspects += 1
            return {"ok": True, "artifact": custom}
        res = super()._tool_artifact_inspect(args)
        if res.get("ok"):
            self._artifact_inspects += 1
        return res

    def _slice_one(self, args: dict[str, Any]) -> dict[str, Any]:
        length = int(args.get("length", min(4096, self.max_slice_bytes)))
        clamped_len = max(1, min(length, self.max_slice_bytes))
        wpath = workspace_path(args.get("path") or args.get("file"))
        res = super()._tool_artifact_slice({**args, "path": wpath, "length": clamped_len})
        if res.get("ok"):
            sl = res["slice"]
            sl_path = str(sl.get("path") or wpath or "")
            sl_off = int(sl.get("offset", 0))
            sl_len = int(sl.get("length", 0))
            self._artifact_slice_items += 1
            self._artifact_slice_bytes += sl_len
            self._artifact_unique_offsets.add((sl_path, sl_off))
            self._record_coverage(sl_path, sl_off, sl_off + sl_len)
        return res

    def _tool_artifact_slice(self, args: dict[str, Any]) -> dict[str, Any]:
        if "requests" not in args:
            res = self._slice_one(args)
            if res.get("ok"):
                self._artifact_slices += 1
            return res
        requests = args["requests"]
        if not isinstance(requests, list) or not requests or not all(isinstance(r, dict) for r in requests):
            return {"ok": False, "error": "requests must be a non-empty list of slice requests"}
        if len(requests) > self.max_batch_slices:
            return {"ok": False, "error": f"too_many_slice_requests:{len(requests)}>{self.max_batch_slices}"}
        results = []
        any_ok = False
        all_ok = True
        for req in requests:
            item = self._slice_one(req)
            if item.get("ok"):
                any_ok = True
            else:
                all_ok = False
            results.append(item)
        if any_ok:
            self._artifact_slices += 1
        return {"ok": all_ok, "results": results, "batch_size": len(results)}

    def _tool_scratch_mem(self, args: dict[str, Any]) -> dict[str, Any]:
        return self._scratch_mem.execute(args)

    # ------------------------------------------------------------------
    # Workspace State, Handover Persistence, Checkpoints & Telemetry
    # ------------------------------------------------------------------

    def streaming_telemetry(self) -> dict[str, Any]:
        total_large = sum(v["bytes"] for v in self._large_artifacts.values())
        covered = 0
        for rel, info in self._large_artifacts.items():
            spans = self._artifact_ranges.get(rel, [])
            covered += min(info["bytes"], sum(e - s for s, e in spans))
        cov_ratio = round(covered / total_large, 4) if total_large > 0 else 0.0
        sm = self._scratch_mem.stats()
        return {
            "artifact_inspects": self._artifact_inspects,
            "artifact_slices": self._artifact_slices,
            "artifact_slice_items": self._artifact_slice_items,
            "artifact_slice_bytes": self._artifact_slice_bytes,
            "artifact_unique_offsets": len(self._artifact_unique_offsets),
            "scratch_writes": int(getattr(self, "_scratch_writes", 0)),
            "scratch_reads": int(getattr(self, "_scratch_reads", 0)),
            "scratch_mem_calls": sm["scratch_calls"],
            "scratch_mem_ops": sm["scratch_ops"],
            "scratch_mem_reads": sm["scratch_read_ops"],
            "scratch_mem_writes": sm["scratch_write_ops"],
            "scratch_mem_keys": sm["scratch_keys"],
            "scratch_mem_peak_bytes": sm["scratch_peak_bytes"],
            "handover_count": int(getattr(self, "_context_resets", 0)),
            "parallel_batch_calls": self._parallel_batch_calls,
            "large_artifact_count": len(self._large_artifacts),
            "large_artifact_bytes": total_large,
            "out_of_core_coverage_ratio": cov_ratio,
        }

    def navigation_metrics(self) -> dict[str, Any]:
        base = super().navigation_metrics()
        base.update(self.streaming_telemetry())
        return base

    def _workspace_state(self) -> dict[str, Any]:
        state = super()._workspace_state()
        manifest = self._scratch_mem.compact_manifest(max_keys=32)
        if manifest:
            state["scratch_mem_manifest"] = manifest
        state["streaming_progress"] = {
            "artifact_inspects": self._artifact_inspects,
            "artifact_slices": self._artifact_slices,
            "artifact_slice_bytes": self._artifact_slice_bytes,
            "handover_count": int(getattr(self, "_context_resets", 0)),
            "parallel_batch_calls": self._parallel_batch_calls,
            "out_of_core_coverage_ratio": self.streaming_telemetry()["out_of_core_coverage_ratio"],
        }
        return state

    def save_checkpoint(self) -> str:
        key = super().save_checkpoint()
        if self.artifact_dir is not None:
            store = self.artifact_dir / "repo-checkpoints"
            # Store sidecar streaming/scratch_mem state keyed by checkpoint hash
            mem_dump: dict[str, Any] = {}
            for k, v in self._scratch_mem._store.items():
                if isinstance(v, (bytes, bytearray)):
                    mem_dump[k] = {"__bytes_b64__": base64.b64encode(bytes(v)).decode("ascii")}
                else:
                    mem_dump[k] = v
            sidecar = {
                "scratch_writes": int(getattr(self, "_scratch_writes", 0)),
                "scratch_reads": int(getattr(self, "_scratch_reads", 0)),
                "artifact_inspects": self._artifact_inspects,
                "artifact_slices": self._artifact_slices,
                "artifact_slice_items": self._artifact_slice_items,
                "artifact_slice_bytes": self._artifact_slice_bytes,
                "artifact_unique_offsets": sorted([p, o] for p, o in self._artifact_unique_offsets),
                "artifact_ranges": {k: [list(iv) for iv in v] for k, v in self._artifact_ranges.items()},
                "parallel_batch_calls": self._parallel_batch_calls,
                "scratch_mem_store": mem_dump,
                "scratch_mem_stats": self._scratch_mem.stats(),
            }
            (store / f"{key}.streaming.json").write_text(json.dumps(sidecar, ensure_ascii=False), encoding="utf-8")
        return key

    def restore_checkpoint(self, key: str) -> list[dict[str, Any]]:
        msgs = super().restore_checkpoint(key)
        if self.artifact_dir is not None:
            sc_path = self.artifact_dir / "repo-checkpoints" / f"{key}.streaming.json"
            if sc_path.is_file():
                sc = json.loads(sc_path.read_text(encoding="utf-8"))
                self._scratch_writes = int(sc.get("scratch_writes", 0))
                self._scratch_reads = int(sc.get("scratch_reads", 0))
                self._artifact_inspects = int(sc.get("artifact_inspects", 0))
                self._artifact_slices = int(sc.get("artifact_slices", 0))
                self._artifact_slice_items = int(sc.get("artifact_slice_items", 0))
                self._artifact_slice_bytes = int(sc.get("artifact_slice_bytes", 0))
                self._artifact_unique_offsets = {(str(p), int(o)) for p, o in sc.get("artifact_unique_offsets", [])}
                self._artifact_ranges = {
                    str(k): [(int(a), int(b)) for a, b in v]
                    for k, v in (sc.get("artifact_ranges") or {}).items()
                }
                self._parallel_batch_calls = int(sc.get("parallel_batch_calls", 0))
                self._scratch_mem = ScratchMemoryStore()
                for k, v in (sc.get("scratch_mem_store") or {}).items():
                    if isinstance(v, dict) and "__bytes_b64__" in v:
                        self._scratch_mem._put(k, bytearray(base64.b64decode(v["__bytes_b64__"])))
                    else:
                        self._scratch_mem._put(k, v)
                st = sc.get("scratch_mem_stats") or {}
                self._scratch_mem.calls = int(st.get("scratch_calls", 0))
                self._scratch_mem.ops_executed = int(st.get("scratch_ops", 0))
                self._scratch_mem.read_ops = int(st.get("scratch_read_ops", 0))
                self._scratch_mem.write_ops = int(st.get("scratch_write_ops", 0))
                self._scratch_mem.peak_bytes = max(
                    self._scratch_mem.peak_bytes,
                    int(st.get("scratch_peak_bytes", 0)),
                )
        return msgs

    # ------------------------------------------------------------------
    # Step Override: Support `scratch.mem` + Track Parallel Batch Calls
    # ------------------------------------------------------------------

    @staticmethod
    def _is_parallel_batch(name: str, args: dict[str, Any]) -> bool:
        if name == "repo.read" and isinstance(args.get("requests"), list) and len(args["requests"]) > 1:
            return True
        if name == "repo.edit" and isinstance(args.get("edits"), list) and len(args["edits"]) > 1:
            return True
        if name == "artifact.slice" and isinstance(args.get("requests"), list) and len(args["requests"]) > 1:
            return True
        if name == SCRATCH_MEM_TOOL_NAME and isinstance(args.get("ops"), list) and len(args["ops"]) > 1:
            return True
        return False

    def step(
        self,
        assistant_text: str,
        *,
        thinking: str | None = None,
        truncated: bool = False,
        loop_detected: bool = False,
    ) -> LargeRepoStepResult:
        if self.done:
            raise RuntimeError("StreamingScratchEnv episode is already done")
        parsed_call: tuple[str, dict[str, Any]] | None = None
        try:
            parsed_call = parse_tool_call(assistant_text)
        except Exception:
            parsed_call = None

        if parsed_call is not None and parsed_call[0] == SCRATCH_MEM_TOOL_NAME:
            name, args = parsed_call
            self.turn += 1
            self._append_assistant(assistant_text, thinking=thinking)
            rem = max(0, self.max_turns - self.turn)
            payload = self._tool_scratch_mem(args)
            if payload.get("ok") and self._is_parallel_batch(name, args):
                self._parallel_batch_calls += 1
            payload["remaining_turns"] = rem
            if loop_detected:
                payload["loop_warning"] = (
                    "Repetition loop detected in your previous reasoning. Stop repeating lines, "
                    "keep thinking under 250 tokens, and execute the next concrete edit, test, or final submission."
                )
            if rem == 1:
                payload["hint"] = (
                    "FINAL TURN NEXT (1 turn left — DO NOT emit `<tool_call>`!): emit a concise final "
                    "text response now so your workspace is verified—ending on a tool call fails."
                )
            elif rem == 2:
                payload["hint"] = (
                    "2 turns remaining: finish edits/testing now and reserve your last turn for a "
                    "final text submission (NO `<tool_call>`)."
                )
            turn_score = self._compute_tool_turn_score(name, payload)
            self.turn_scores.append(turn_score)
            obs = {"role": self.obs_role, "name": name, "content": json.dumps(payload, ensure_ascii=False)}
            self.messages.append(obs)
            self.done = self.turn >= self.max_turns
            res = LargeRepoStepResult(
                turn=self.turn,
                is_tool_call=True,
                done=self.done,
                passed=False,
                reward=0.0,
                tool_name=name,
                tool_result=payload,
                metrics={
                    "passed": False,
                    "final_passed": False,
                    "submitted_final": False,
                    "score": turn_score,
                    "turn_scores": list(self.turn_scores),
                    "tool_ok": bool(payload.get("ok", False)),
                    "remaining_turns": rem,
                },
                observation_message=obs,
            )
            self.history.append(res)
            return res

        res = super().step(assistant_text, thinking=thinking, truncated=truncated, loop_detected=loop_detected)
        if parsed_call is not None and res.is_tool_call and res.tool_result and res.tool_result.get("ok"):
            name, args = parsed_call
            if self._is_parallel_batch(name, args):
                self._parallel_batch_calls += 1
        return res

    # ------------------------------------------------------------------
    # Optional Streaming Constraint Enforcement during Bubblewrap Grade
    # ------------------------------------------------------------------

    def _grade(self, cases, *, public_feedback=False, measure_performance=False):
        result = super()._grade(cases, public_feedback=public_feedback, measure_performance=measure_performance)
        constraints = self.verifier.get("streaming_constraints")
        if not result.get("passed") or not isinstance(constraints, dict):
            return result
        max_case_s = constraints.get("max_case_seconds")
        if max_case_s is not None and result.get("run_seconds"):
            worst = max(float(s) for s in result["run_seconds"])
            if worst > float(max_case_s):
                return {
                    **result,
                    "passed": False,
                    "reason": f"streaming_time_limit_exceeded:{worst:.3f}s>{float(max_case_s):.3f}s",
                }
        return result


def create_streaming_scratch_env(row: dict[str, Any], **kwargs: Any) -> StreamingScratchEnv:
    """Instantiate a ``StreamingScratchEnv`` for any ``repo_transform_cli`` or ``streaming_scratch_cli`` row."""
    kind = str((row.get("verifier") or {}).get("kind") or "")
    if kind not in COMPATIBLE_KINDS:
        raise ValueError(f"Unsupported verifier.kind for StreamingScratchEnv: {kind!r}")
    return StreamingScratchEnv(row, **kwargs)


__all__ = [
    "ALLOWED_STREAMING_TOOLS",
    "COMPATIBLE_KINDS",
    "DEFAULT_LARGE_ARTIFACT_THRESHOLD",
    "DEFAULT_MAX_BATCH_SLICES",
    "DEFAULT_MAX_SINGLE_READ_BYTES",
    "DEFAULT_MAX_SLICE_BYTES",
    "KIND",
    "StreamingScratchEnv",
    "create_streaming_scratch_env",
]
