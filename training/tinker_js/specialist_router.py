#!/usr/bin/env python3
"""Deterministic Task Router & Stacked-LoRA Resolver for Futamura-26B (`lm.exe`).

Routes incoming tasks to the best verified specialist LoRA from `registry.json`
(with clean fallback to the frozen rank-64 Stage 23f generalist when no specialist
matches) and exposes both:
  1. Remote Tinker sampler URI resolution (`resolve_sampler_checkpoint`)
  2. Local residual safetensors resolution (`resolve_residual_files`) for exact
     stacked serving (`W_gen + Σ α_k ΔW_spec_k`) via `tools/merge-lora-adapters.py`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from training.tinker_js.specialist_registry import (
    FROZEN_GENERALIST_SAMPLER,
    load_registry,
)

_EXT_TO_FAMILY: dict[str, str] = {
    ".c": "lang_c",
    ".h": "lang_c",
    ".cc": "lang_cpp",
    ".cpp": "lang_cpp",
    ".cxx": "lang_cpp",
    ".hpp": "lang_cpp",
    ".rs": "lang_rust",
    ".go": "lang_go",
    ".py": "lang_python",
    ".js": "lang_js_ts",
    ".mjs": "lang_js_ts",
    ".cjs": "lang_js_ts",
    ".ts": "lang_js_ts",
    ".tsx": "lang_js_ts",
    ".sh": "lang_bash",
    ".bash": "lang_bash",
    ".awk": "lang_tcl_awk",
    ".tcl": "lang_tcl_awk",
    ".java": "lang_java",
    ".sql": "lang_sql_jq",
    ".jq": "lang_sql_jq",
    ".rb": "lang_ruby_perl",
    ".pl": "lang_ruby_perl",
    ".wat": "lang_wasm_asm",
    ".wasm": "lang_wasm_asm",
    ".hs": "lang_haskell",
    ".lua": "lang_lua",
    ".zig": "lang_zig",
    ".rkt": "lang_racket",
    ".lean": "minif2f",
}

_TRACK_TO_FAMILY: dict[str, str] = {
    "c-messy-io": "lang_c",
    "cpp-messy-io": "lang_cpp",
    "bash-messy-io": "lang_bash",
    "rust-messy-io": "lang_rust",
    "java-messy-io": "lang_java",
    "perl-messy-io": "lang_ruby_perl",
    "awk-messy-io": "lang_tcl_awk",
    "tcl-messy-io": "lang_tcl_awk",
    "sql-oss-schema": "lang_sql_jq",
    "jq-messy-io": "lang_sql_jq",
    "wasm-oss-real": "lang_wasm_asm",
    "haskell-fp-hard": "lang_haskell",
    "lua-messy-io": "lang_lua",
    "zig-messy-io": "lang_zig",
    "racket-fp-hard": "lang_racket",
    "minif2f": "minif2f",
    "formal_loop": "minif2f",
    "tinker_num": "tinker_num",
    "bugres": "bugres",
    "bugres_v2": "bugres",
    "psb": "psb",
    "alien": "alien",
    "alien_polyglot": "alien",
}

_FENCE_RE = re.compile(r"```([a-zA-Z0-9_+#.-]+)")
_FENCE_TO_FAMILY: dict[str, str] = {
    "c": "lang_c",
    "cpp": "lang_cpp",
    "c++": "lang_cpp",
    "cxx": "lang_cpp",
    "rust": "lang_rust",
    "rs": "lang_rust",
    "go": "lang_go",
    "golang": "lang_go",
    "python": "lang_python",
    "py": "lang_python",
    "javascript": "lang_js_ts",
    "js": "lang_js_ts",
    "typescript": "lang_js_ts",
    "ts": "lang_js_ts",
    "bash": "lang_bash",
    "sh": "lang_bash",
    "shell": "lang_bash",
    "awk": "lang_tcl_awk",
    "tcl": "lang_tcl_awk",
    "java": "lang_java",
    "sql": "lang_sql_jq",
    "sqlite": "lang_sql_jq",
    "jq": "lang_sql_jq",
    "ruby": "lang_ruby_perl",
    "perl": "lang_ruby_perl",
    "wat": "lang_wasm_asm",
    "wasm": "lang_wasm_asm",
    "haskell": "lang_haskell",
    "lua": "lang_lua",
    "zig": "lang_zig",
    "racket": "lang_racket",
    "lean": "minif2f",
    "lean4": "minif2f",
}


@dataclass(frozen=True)
class RouteDecision:
    family: str | None
    specialist_id: str | None
    sampler_checkpoint: str
    residual_file: str | None
    confidence: float
    reason: str


class SpecialistRouter:
    """Routes execution tasks to verified specialists registered in `registry.json`."""

    def __init__(
        self,
        registry: Mapping[str, Any],
        *,
        generalist_sampler: str | None = None,
    ) -> None:
        self.registry = dict(registry)
        self.generalist_sampler = (
            generalist_sampler
            or str(self.registry.get("generalist_sampler") or FROZEN_GENERALIST_SAMPLER)
        )
        # Map canonical family -> best available specialist entry (preferring ones with residual/sampler).
        self._by_family: dict[str, dict[str, Any]] = {}
        for sid, rec in sorted(self.registry.get("specialists", {}).items()):
            fam = str(rec.get("family") or "").strip()
            if not fam:
                continue
            # Also alias common naming variants (e.g. lang_awk -> lang_tcl_awk)
            aliases = [fam]
            if fam == "lang_awk":
                aliases.append("lang_tcl_awk")
            elif fam == "tinkernum":
                aliases.append("tinker_num")
            for a in aliases:
                prev = self._by_family.get(a)
                if prev is None or self._rank_record(rec) > self._rank_record(prev):
                    self._by_family[a] = rec

    @classmethod
    def from_root(cls, root: Path) -> SpecialistRouter:
        return cls(load_registry(root))

    @staticmethod
    def _rank_record(rec: Mapping[str, Any]) -> tuple[int, int, float]:
        has_res = 1 if rec.get("residual_file") else 0
        has_sm = 1 if rec.get("sampler_checkpoint") else 0
        score = float((rec.get("eval") or {}).get("score") or 0.0)
        return (has_sm, has_res, score)

    def infer_family(
        self,
        *,
        messages: Sequence[Mapping[str, Any]] | None = None,
        metadata: Mapping[str, Any] | None = None,
        track: str | None = None,
        language: str | None = None,
        file_paths: Sequence[str] | None = None,
    ) -> tuple[str | None, float, str]:
        meta = metadata or {}
        for key in ("family", "specialist_family", "track", "suite"):
            val = str(meta.get(key) or "").strip().lower()
            if val in _TRACK_TO_FAMILY:
                return _TRACK_TO_FAMILY[val], 1.0, f"metadata.{key}={val}"
            if val in self._by_family:
                return val, 1.0, f"metadata.{key}={val}"

        if track:
            t_low = track.strip().lower()
            if t_low in _TRACK_TO_FAMILY:
                return _TRACK_TO_FAMILY[t_low], 1.0, f"track={t_low}"

        if language:
            lang_low = language.strip().lower()
            if lang_low in _FENCE_TO_FAMILY:
                return _FENCE_TO_FAMILY[lang_low], 0.95, f"language={lang_low}"

        if file_paths:
            for fp in file_paths:
                ext = Path(fp).suffix.lower()
                if ext in _EXT_TO_FAMILY:
                    return _EXT_TO_FAMILY[ext], 0.90, f"file_ext={ext}"

        if messages:
            text = "\n".join(str(m.get("content") or "") for m in messages)
            if "theorem " in text and ":= by" in text:
                return "minif2f", 0.92, "lean4_theorem_heuristic"
            for m in _FENCE_RE.finditer(text):
                tag = m.group(1).strip().lower()
                if tag in _FENCE_TO_FAMILY:
                    return _FENCE_TO_FAMILY[tag], 0.80, f"code_fence={tag}"

        return None, 0.0, "no_match_fallback_generalist"

    def route(
        self,
        *,
        messages: Sequence[Mapping[str, Any]] | None = None,
        metadata: Mapping[str, Any] | None = None,
        track: str | None = None,
        language: str | None = None,
        file_paths: Sequence[str] | None = None,
    ) -> RouteDecision:
        fam, conf, reason = self.infer_family(
            messages=messages,
            metadata=metadata,
            track=track,
            language=language,
            file_paths=file_paths,
        )
        if fam and fam in self._by_family:
            rec = self._by_family[fam]
            return RouteDecision(
                family=fam,
                specialist_id=str(rec.get("id")),
                sampler_checkpoint=str(rec.get("sampler_checkpoint") or self.generalist_sampler),
                residual_file=rec.get("residual_file"),
                confidence=conf,
                reason=reason,
            )
        return RouteDecision(
            family=fam,
            specialist_id=None,
            sampler_checkpoint=self.generalist_sampler,
            residual_file=None,
            confidence=0.0,
            reason=f"{reason} (unregistered_family={fam})" if fam else reason,
        )
