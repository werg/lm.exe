"""Executable Pseudocode (`lm.pseudo/free`) & Direct Spec-to-Live-Execution Harness.

Unlocks the full triangle:
    Real Codebase <-> Concise Executable Pseudocode / Natural-Language Spec <-> Live Side-Effect Execution

Supports all four Frontier Section 2 modes without modifying shared core files:
  1. `codebase_to_free_pseudo`:
       Codebase -> concise human-readable `lm.pseudo/free` pseudocode distillation with
       structural & compactness checks (anti-verbatim-copying, compression ratio, behavioral
       contract sections), Bubblewrap round-trip compilation verification, and a clean pluggable
       hook for dual-arm neural `Apply(pseudocode, input)` via `free_pseudo.FreeEvaluator`.
  2. `pseudo_to_native_compile`:
       Given ONLY concise `lm.pseudo/free` executable pseudocode distilled from a real-OSS
       repository (zero original source code), compile into a verified native Go/C/JS/Python
       implementation in `TransformRepoEnv`.
  3. `spec_to_live_bridge`:
       Given ONLY a real-OSS CLI man-page / RFC / concise executable pseudocode spec (NO source
       code and NO `code.load` tools), execute directly via live `Bridge` OS/FS/Env/HTTP/SQLite
       tools, graded 100% semantically against the real upstream OSS binary's native capture.
  4. `pseudocode_first_patch`:
       Given a buggy real-OSS multi-file repo + failing test, express the behavioral fix FIRST
       in `scratch://fix.pseudo` (concise pseudocode delta audited for `ROOT_CAUSE`, `DELTA`,
       and `INVARIANTS`), then materialize the verified patch in `dst://`.
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import re
from typing import Any, Callable, Mapping, Sequence

from . import free_pseudo
from .repo_artifact import publish
from .transform_cli import verify as verify_cli_artifact
from .transform_env import TransformRepoEnv

FREE_PSEUDO_LANGUAGE = free_pseudo.LANGUAGE  # "lm.pseudo/free"

FRONTIER_S2_MODES: tuple[str, ...] = (
    "spec_to_live_bridge",
    "pseudo_to_native_compile",
    "codebase_to_free_pseudo",
    "pseudocode_first_patch",
    "description_to_pseudo_to_exec",
)

# Canonical section header aliases for `lm.pseudo/free` distillation artifacts.
_FREE_PSEUDO_SECTION_ALIASES: dict[str, tuple[str, ...]] = {
    "module": ("MODULE", "SPEC", "PACKAGE", "SYSTEM", "TITLE"),
    "contract": ("CONTRACT", "CONTRACTS", "INVARIANT", "INVARIANTS", "BEHAVIOR", "STATE", "TYPES"),
    "procedure": ("PROCEDURE", "PROC", "ALGORITHM", "FUNCTION", "OPERATION", "PIPELINE"),
    "edge_cases": ("EDGE_CASES", "EDGE CASES", "ERRORS", "ERROR_HANDLING", "FAILURE_MODES"),
}

# Canonical section header aliases for `scratch://fix.pseudo` patch deltas.
_PATCH_DELTA_SECTION_ALIASES: dict[str, tuple[str, ...]] = {
    "root_cause": ("ROOT_CAUSE", "ROOT CAUSE", "BUG", "DIAGNOSIS"),
    "delta": ("DELTA", "FIX", "PATCH", "CHANGE", "BEHAVIORAL_FIX"),
    "invariants": ("INVARIANTS", "INVARIANT", "CHECKS", "POSTCONDITIONS", "VERIFICATION"),
}

_TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\d+|==|!=|<=|>=|&&|\|\||->|=>")
_SECTION_LINE_RE = re.compile(
    r"^(?:#{1,4}\s*)?([A-Za-z][A-Za-z0-9_ ]{1,32})\s*(?::|\b)",
    re.MULTILINE | re.IGNORECASE,
)
_PROCEDURE_DECL_RE = re.compile(
    r"^\s*(?:(?:#{1,4}\s*)|(?:[-*]\s*)|(?:\d+\.\s*))?(?:\*\*)?(?:ASYNC\s+)?(?:PROCEDURE|PROC|ALGORITHM|FUNCTION|OP|DEF)(?:\s*:\s*|\s+)[A-Za-z_][A-Za-z0-9_./-]*",
    re.MULTILINE | re.IGNORECASE,
)
_BEHAVIOR_CLAUSE_RE = re.compile(
    r"\b(?:IF|ELIF|ELSE|FOR|WHILE|MATCH|CASE|RETURN|RAISE|THROW|SET|CALL|EMIT|ASSERT|LOOP|WHEN|EACH|MUST|REJECT|FALLBACK|NORMALIZE|PARSE|VALIDATE|UPDATE|WRITE|READ)\b",
    re.IGNORECASE,
)
_RAW_CODE_FENCE_RE = re.compile(r"```(?:python|py|javascript|js|cjs|mjs|ts|typescript|go|golang|c|cpp|rust)\b", re.IGNORECASE)
_CODE_BROWSE_TOOLS: frozenset[str] = frozenset({
    "code.load",
    "code.search",
    "code.list",
    "code.outline",
    "code.imports",
    "context.handover",
})


def _sha256_short(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def _normalize_code_line(line: str) -> str:
    s = line.strip()
    # Strip single-line comment prefixes for fair verbatim-copy comparison.
    s = re.sub(r"^(?://|#|--|/\*|\*+)\s*", "", s).strip()
    s = re.sub(r"\s+", " ", s)
    return s


def _extract_tokens(text: str) -> list[str]:
    return [tok.lower() for tok in _TOKEN_RE.findall(text)]


def _extract_shingles(tokens: Sequence[str], k: int = 4) -> set[str]:
    if len(tokens) < k:
        return set()
    return {_sha256_short(" ".join(tokens[i : i + k])) for i in range(len(tokens) - k + 1)}


def _is_source_code_file(path: str) -> bool:
    low = path.lower()
    if low in ("license", "license.txt", "license.md", "copying", "readme.md", "readme.txt"):
        return False
    if low.endswith((".pseudo", ".md", ".txt", ".lock")):
        return False
    return True


def compute_source_fingerprints(
    source_files: Mapping[str, str],
    *,
    shingle_k: int = 4,
    min_line_chars: int = 18,
) -> dict[str, Any]:
    """Compute compact, source-free fingerprints for anti-verbatim-copy & compression auditing.

    Contains ONLY counts and truncated SHA-256 hashes (zero raw source text), so it can safely
    be stored in verifier metadata or locked Bubblewrap verification drivers without source leakage.
    """
    code_files = {k: v for k, v in sorted(source_files.items()) if _is_source_code_file(k) and isinstance(v, str)}
    if not code_files:
        code_files = {k: v for k, v in sorted(source_files.items()) if isinstance(v, str)}

    total_bytes = 0
    total_chars = 0
    total_lines = 0
    line_hashes: set[str] = set()
    shingle_hashes: set[str] = set()

    for content in code_files.values():
        raw = content.encode("utf-8")
        total_bytes += len(raw)
        total_chars += len(content)
        lines = content.splitlines()
        total_lines += len(lines)
        for ln in lines:
            norm = _normalize_code_line(ln)
            if len(norm) >= min_line_chars:
                line_hashes.add(_sha256_short(norm))
        tokens = _extract_tokens(content)
        shingle_hashes.update(_extract_shingles(tokens, k=shingle_k))

    return {
        "file_count": len(code_files),
        "source_bytes": total_bytes,
        "source_chars": total_chars,
        "source_lines": total_lines,
        "shingle_k": shingle_k,
        "min_line_chars": min_line_chars,
        "line_hashes": sorted(line_hashes),
        "shingle_hashes": sorted(shingle_hashes),
    }


def _detect_sections(text: str, alias_map: Mapping[str, tuple[str, ...]]) -> dict[str, bool]:
    found_headers: set[str] = set()
    for m in _SECTION_LINE_RE.finditer(text):
        hdr = re.sub(r"\s+", " ", m.group(1).strip().upper())
        found_headers.add(hdr)
        first_word = hdr.split(" ", 1)[0]
        found_headers.add(first_word)
    result: dict[str, bool] = {}
    for canonical, aliases in alias_map.items():
        result[canonical] = any(a in found_headers for a in aliases)
    return result


def audit_free_pseudo_artifact(
    pseudo_text: str,
    source_fingerprints: Mapping[str, Any],
    *,
    max_compression_ratio: float = 0.80,
    max_line_copy_ratio: float = 0.25,
    max_shingle_copy_ratio: float = 0.30,
    min_bytes: int = 180,
    min_procedures: int = 1,
    min_behavior_clauses: int = 4,
    require_edge_cases: bool = False,
    required_contract_terms: Sequence[str] = (),
    min_contract_term_coverage: float = 0.75,
) -> dict[str, Any]:
    """Audit a distilled `lm.pseudo/free` artifact for structure, compactness, and abstraction.

    Rejects:
      - empty/stub pseudocode (`bytes < min_bytes`, too few procedures or behavioral clauses)
      - raw language code fences (pasting raw Python/JS/Go/C source inside markdown fences)
      - un-compressed dumps (`pseudo_bytes / source_bytes > max_compression_ratio`)
      - verbatim source-line copying (`line_copy_ratio > max_line_copy_ratio`)
      - high token 4-gram shingle copying (`shingle_copy_ratio > max_shingle_copy_ratio`)
      - missing core `lm.pseudo/free` sections (`MODULE`, `CONTRACT`, `PROCEDURE`)
      - insufficient coverage of `required_contract_terms` when specified
    """
    text = str(pseudo_text or "").strip()
    pseudo_bytes = len(text.encode("utf-8"))
    source_bytes = max(1, int(source_fingerprints.get("source_bytes") or 1))
    compression_ratio = round(pseudo_bytes / float(source_bytes), 4)
    space_saved = round(max(0.0, 1.0 - compression_ratio), 4)

    sections = _detect_sections(text, _FREE_PSEUDO_SECTION_ALIASES)
    procedures_found = len(_PROCEDURE_DECL_RE.findall(text))
    behavior_clauses = len(_BEHAVIOR_CLAUSE_RE.findall(text))
    has_raw_code_fence = bool(_RAW_CODE_FENCE_RE.search(text))

    min_line_chars = int(source_fingerprints.get("min_line_chars") or 18)
    src_line_hashes = set(source_fingerprints.get("line_hashes") or ())
    pseudo_nontrivial_lines = [
        _normalize_code_line(ln)
        for ln in text.splitlines()
        if len(_normalize_code_line(ln)) >= min_line_chars
    ]
    matched_lines = sum(1 for ln in pseudo_nontrivial_lines if _sha256_short(ln) in src_line_hashes)
    line_copy_ratio = round(
        matched_lines / float(max(1, len(pseudo_nontrivial_lines))),
        4,
    )

    shingle_k = int(source_fingerprints.get("shingle_k") or 4)
    src_shingles = set(source_fingerprints.get("shingle_hashes") or ())
    pseudo_shingles = _extract_shingles(_extract_tokens(text), k=shingle_k)
    matched_shingles = len(pseudo_shingles & src_shingles)
    shingle_copy_ratio = round(
        matched_shingles / float(max(1, len(pseudo_shingles))),
        4,
    )

    norm_terms = [str(t).strip().lower() for t in required_contract_terms if str(t).strip()]
    low_text = text.lower()
    matched_terms = [t for t in norm_terms if t in low_text]
    missing_terms = [t for t in norm_terms if t not in low_text]
    term_coverage = round(len(matched_terms) / float(len(norm_terms)), 4) if norm_terms else 1.0

    reasons: list[str] = []
    if pseudo_bytes < min_bytes:
        reasons.append(f"too_short:{pseudo_bytes}<{min_bytes}")
    if has_raw_code_fence:
        reasons.append("raw_source_code_fence_detected")
    for req in ("module", "contract", "procedure"):
        if not sections.get(req):
            reasons.append(f"missing_section:{req}")
    if require_edge_cases and not sections.get("edge_cases"):
        reasons.append("missing_section:edge_cases")
    if procedures_found < min_procedures:
        reasons.append(f"too_few_procedures:{procedures_found}<{min_procedures}")
    if behavior_clauses < min_behavior_clauses:
        reasons.append(f"low_behavioral_density:{behavior_clauses}<{min_behavior_clauses}")
    if compression_ratio > max_compression_ratio:
        reasons.append(f"insufficient_compression:{compression_ratio:.3f}>{max_compression_ratio:.3f}")
    if line_copy_ratio > max_line_copy_ratio:
        reasons.append(f"verbatim_line_copy:{line_copy_ratio:.3f}>{max_line_copy_ratio:.3f}")
    if shingle_copy_ratio > max_shingle_copy_ratio:
        reasons.append(f"verbatim_shingle_copy:{shingle_copy_ratio:.3f}>{max_shingle_copy_ratio:.3f}")
    if norm_terms and term_coverage < float(min_contract_term_coverage):
        reasons.append(
            f"missing_contract_terms:{len(matched_terms)}/{len(norm_terms)}<{min_contract_term_coverage:.2f}"
        )

    passed = len(reasons) == 0
    compression_bonus = round(0.25 * min(0.90, max(0.0, 1.0 - compression_ratio)), 4) if passed else 0.0
    return {
        "passed": passed,
        "reason": "ok" if passed else ";".join(reasons),
        "reasons": reasons,
        "pseudo_bytes": pseudo_bytes,
        "source_bytes": source_bytes,
        "compression_ratio": compression_ratio,
        "space_saved": space_saved,
        "line_copy_ratio": line_copy_ratio,
        "shingle_copy_ratio": shingle_copy_ratio,
        "sections": sections,
        "procedures_found": procedures_found,
        "behavior_clauses": behavior_clauses,
        "contract_term_coverage": term_coverage,
        "missing_contract_terms": missing_terms,
        "compression_bonus": compression_bonus,
    }


def audit_description_no_source_leakage(
    description_text: str,
    source_fingerprints: Mapping[str, Any] | None,
    *,
    max_line_copy_ratio: float = 0.12,
    max_shingle_copy_ratio: float = 0.15,
) -> dict[str, Any]:
    """Audit a standalone natural-language description for zero source-code leakage."""
    text = str(description_text or "").strip()
    has_raw_code_fence = bool(_RAW_CODE_FENCE_RE.search(text))
    line_copy_ratio = 0.0
    shingle_copy_ratio = 0.0
    matched_lines = 0
    if source_fingerprints:
        min_line_chars = int(source_fingerprints.get("min_line_chars") or 18)
        src_line_hashes = set(source_fingerprints.get("line_hashes") or ())
        lines = [
            _normalize_code_line(ln)
            for ln in text.splitlines()
            if len(_normalize_code_line(ln)) >= min_line_chars
        ]
        if lines:
            matched_lines = sum(1 for ln in lines if _sha256_short(ln) in src_line_hashes)
            line_copy_ratio = round(matched_lines / float(len(lines)), 4)
        shingle_k = int(source_fingerprints.get("shingle_k") or 4)
        src_shingles = set(source_fingerprints.get("shingle_hashes") or ())
        d_shingles = _extract_shingles(_extract_tokens(text), k=shingle_k)
        if d_shingles:
            shingle_copy_ratio = round(len(d_shingles & src_shingles) / float(len(d_shingles)), 4)

    reasons: list[str] = []
    if not text:
        reasons.append("empty_description")
    if has_raw_code_fence:
        reasons.append("raw_source_code_fence_in_description")
    if source_fingerprints and line_copy_ratio > max_line_copy_ratio:
        reasons.append(f"source_line_leakage:{line_copy_ratio:.3f}>{max_line_copy_ratio:.3f}")
    if source_fingerprints and shingle_copy_ratio > max_shingle_copy_ratio:
        reasons.append(f"source_shingle_leakage:{shingle_copy_ratio:.3f}>{max_shingle_copy_ratio:.3f}")
    return {
        "passed": len(reasons) == 0,
        "reason": "ok" if not reasons else ";".join(reasons),
        "reasons": reasons,
        "has_raw_code_fence": has_raw_code_fence,
        "matched_lines": matched_lines,
        "line_copy_ratio": line_copy_ratio,
        "shingle_copy_ratio": shingle_copy_ratio,
    }


def _extract_hidden_source_files(row_or_task: Mapping[str, Any] | None) -> dict[str, str]:
    """Extract privileged `hidden_source_files` mapping from a Wave 17 OPSD or E2E row."""
    if not isinstance(row_or_task, Mapping):
        return {}
    candidates = [row_or_task]
    for sub in ("verifier", "metadata", "task"):
        v = row_or_task.get(sub)
        if isinstance(v, Mapping):
            candidates.append(v)
            if isinstance(v.get("metadata"), Mapping):
                candidates.append(v["metadata"])
    for c in candidates:
        hsf = c.get("hidden_source_files")
        if isinstance(hsf, Mapping) and hsf:
            return {str(k): str(v) for k, v in sorted(hsf.items()) if isinstance(v, str) and v.strip()}
        hs = c.get("hidden_source")
        if isinstance(hs, str) and hs.strip():
            return {"source.txt": hs}
    return {}


def audit_description_to_pseudo_row(row: Mapping[str, Any]) -> dict[str, Any]:
    """Audit a `description_to_pseudo_to_exec` or `description_to_free_pseudo_opsd` row for zero source leakage."""
    v = row.get("verifier") if isinstance(row.get("verifier"), Mapping) else {}
    ws = v.get("workspace_files") if isinstance(v.get("workspace_files"), Mapping) else {}
    leaked_ws_files = sorted(k for k in ws if _is_source_code_file(str(k)))

    hidden_files = _extract_hidden_source_files(row)
    src_fp = (
        v.get("source_fingerprints")
        if isinstance(v.get("source_fingerprints"), Mapping)
        else (compute_source_fingerprints(hidden_files) if hidden_files else None)
    )

    student_chunks: list[str] = []
    if isinstance(row.get("prompt"), str) and row["prompt"].strip():
        student_chunks.append(row["prompt"])
    for m in row.get("messages") or []:
        if isinstance(m, Mapping) and m.get("role") in ("system", "user"):
            c = m.get("content")
            if isinstance(c, str) and c.strip():
                student_chunks.append(c)
    for k, val in sorted(ws.items()):
        if not _is_source_code_file(str(k)) and isinstance(val, str) and str(k).lower() not in ("license", "license.txt", "license.md", "copying"):
            student_chunks.append(val)

    combined_desc = "\n\n".join(student_chunks)
    desc_audit = audit_description_no_source_leakage(combined_desc, src_fp)
    reasons = list(desc_audit["reasons"])
    if leaked_ws_files:
        reasons.append(f"source_files_in_workspace:{leaked_ws_files[:6]}")
    if "<hidden_source>" in combined_desc:
        reasons.append("hidden_source_tag_in_student_prompt")
    return {
        "passed": len(reasons) == 0,
        "reason": "ok" if not reasons else ";".join(reasons),
        "reasons": reasons,
        "leaked_workspace_files": leaked_ws_files,
        "description_audit": desc_audit,
        "has_hidden_source_files": bool(hidden_files),
    }


def audit_pseudocode_patch_delta(
    patch_pseudo_text: str,
    source_fingerprints: Mapping[str, Any] | None = None,
    *,
    min_bytes: int = 120,
    max_bytes: int = 6000,
    max_line_copy_ratio: float = 0.35,
    max_shingle_copy_ratio: float = 0.45,
) -> dict[str, Any]:
    """Audit a `scratch://fix.pseudo` behavioral fix delta for Mode 4 (`pseudocode_first_patch`)."""
    text = str(patch_pseudo_text or "").strip()
    nbytes = len(text.encode("utf-8"))
    sections = _detect_sections(text, _PATCH_DELTA_SECTION_ALIASES)
    behavior_clauses = len(_BEHAVIOR_CLAUSE_RE.findall(text))
    has_raw_code_fence = bool(_RAW_CODE_FENCE_RE.search(text))

    line_copy_ratio = 0.0
    shingle_copy_ratio = 0.0
    if source_fingerprints:
        min_line_chars = int(source_fingerprints.get("min_line_chars") or 18)
        src_line_hashes = set(source_fingerprints.get("line_hashes") or ())
        lines = [_normalize_code_line(ln) for ln in text.splitlines() if len(_normalize_code_line(ln)) >= min_line_chars]
        if lines:
            line_copy_ratio = round(sum(1 for ln in lines if _sha256_short(ln) in src_line_hashes) / float(len(lines)), 4)
        shingle_k = int(source_fingerprints.get("shingle_k") or 4)
        src_shingles = set(source_fingerprints.get("shingle_hashes") or ())
        p_shingles = _extract_shingles(_extract_tokens(text), k=shingle_k)
        if p_shingles:
            shingle_copy_ratio = round(len(p_shingles & src_shingles) / float(len(p_shingles)), 4)

    reasons: list[str] = []
    if nbytes < min_bytes:
        reasons.append(f"delta_too_short:{nbytes}<{min_bytes}")
    if nbytes > max_bytes:
        reasons.append(f"delta_too_large:{nbytes}>{max_bytes}")
    if has_raw_code_fence:
        reasons.append("raw_source_code_fence_in_delta")
    for req in ("root_cause", "delta", "invariants"):
        if not sections.get(req):
            reasons.append(f"missing_section:{req}")
    if behavior_clauses < 2:
        reasons.append(f"low_behavioral_density:{behavior_clauses}<2")
    if source_fingerprints and line_copy_ratio > max_line_copy_ratio:
        reasons.append(f"verbatim_source_copy:{line_copy_ratio:.3f}>{max_line_copy_ratio:.3f}")
    if source_fingerprints and shingle_copy_ratio > max_shingle_copy_ratio:
        reasons.append(f"verbatim_shingle_copy:{shingle_copy_ratio:.3f}>{max_shingle_copy_ratio:.3f}")

    passed = len(reasons) == 0
    return {
        "passed": passed,
        "reason": "ok" if passed else ";".join(reasons),
        "reasons": reasons,
        "delta_bytes": nbytes,
        "sections": sections,
        "behavior_clauses": behavior_clauses,
        "line_copy_ratio": line_copy_ratio,
        "shingle_copy_ratio": shingle_copy_ratio,
    }


class FreePseudoRoundTripEvaluator:
    """Unified round-trip evaluator for `lm.pseudo/free` artifacts.

    Combines:
      1. Structural, compression, and anti-verbatim-copy auditing (`audit_free_pseudo_artifact`).
      2. Deterministic Bubblewrap compilation/round-trip verification (`transform_cli.verify`).
      3. Optional pluggable dual-arm frozen neural `Apply(pseudocode, input)` via
         `tinker_multimodal.free_pseudo.FreeEvaluator` whenever frozen `(executor, anchor)`
         samplers are supplied.
    """

    def __init__(
        self,
        row: Mapping[str, Any],
        *,
        executor: tuple[str, Callable[[str], Any]] | None = None,
        anchor: tuple[str, Callable[[str], Any]] | None = None,
        count_tokens: Callable[[str], int] | None = None,
    ) -> None:
        self.row = dict(row)
        self.executor = executor
        self.anchor = anchor
        self.count_tokens = count_tokens or (lambda text: max(1, len(text.encode("utf-8")) // 4))
        v = self.row.get("verifier") or {}
        ws = v.get("workspace_files") or {}
        self.source_fingerprints = (
            v.get("source_fingerprints")
            if isinstance(v.get("source_fingerprints"), Mapping)
            else compute_source_fingerprints(ws)
        )
        self._pseudo_cfg = dict(v.get("free_pseudo_contract") or {})

    def audit_pseudo_file(self, pseudo_text: str) -> dict[str, Any]:
        return audit_free_pseudo_artifact(
            pseudo_text,
            self.source_fingerprints,
            max_compression_ratio=float(self._pseudo_cfg.get("max_compression_ratio", 0.80)),
            max_line_copy_ratio=float(self._pseudo_cfg.get("max_line_copy_ratio", 0.25)),
            max_shingle_copy_ratio=float(self._pseudo_cfg.get("max_shingle_copy_ratio", 0.30)),
            min_bytes=int(self._pseudo_cfg.get("min_bytes", 180)),
            min_procedures=int(self._pseudo_cfg.get("min_procedures", 1)),
            min_behavior_clauses=int(self._pseudo_cfg.get("min_behavior_clauses", 4)),
            require_edge_cases=bool(self._pseudo_cfg.get("require_edge_cases", False)),
            required_contract_terms=tuple(self._pseudo_cfg.get("required_contract_terms") or ()),
            min_contract_term_coverage=float(self._pseudo_cfg.get("min_contract_term_coverage", 0.75)),
        )

    def run_neural_apply(
        self,
        pseudo_files: Mapping[str, str],
        *,
        entry: str = "spec.pseudo",
        cases: Sequence[Mapping[str, Any]] | None = None,
        public_feedback: bool = False,
    ) -> dict[str, Any]:
        """Run dual-arm frozen neural `Apply(pseudocode, input)` if samplers are attached."""
        if self.executor is None or self.anchor is None:
            return {"status": "not_attached", "passed": None}
        if self.executor[0] == self.anchor[0]:
            raise ValueError("independent frozen executor identities required")
        apply_cases = list(cases or (self.row.get("verifier") or {}).get("neural_apply_cases") or [])
        if not apply_cases:
            return {"status": "no_neural_apply_cases", "passed": None}

        from .downstream_package import verify_downstream

        pager = free_pseudo.PagedPackageExecutor({"executor": self.executor, "anchor": self.anchor})
        package = free_pseudo.package_text(dict(pseudo_files), entry)
        ws = (self.row.get("verifier") or {}).get("workspace_files") or {}
        src_files = {k: ws[k] for k in sorted(ws) if _is_source_code_file(k)}
        if not src_files:
            hidden_src = _extract_hidden_source_files(self.row)
            src_files = {k: hidden_src[k] for k in sorted(hidden_src) if _is_source_code_file(k)} or hidden_src
        src_entry = str(self.row.get("source_entry") or (sorted(src_files)[0] if src_files else "index.js"))
        raw_source = free_pseudo.package_text(src_files, src_entry) if src_files else ""

        records: list[dict[str, Any]] = []
        all_ok = True
        speed_pairs: list[tuple[int, int]] = []
        first_public_diff: dict[str, Any] | None = None
        for idx, case in enumerate(apply_cases):
            expected = {"verifier": {"expected_json": json.dumps(case["observable"], allow_nan=False)}}
            fx = case["fixture"]
            rec: dict[str, Any] = {}
            for role in ("executor", "anchor"):
                reply, metrics = pager.apply(role, package, fx, FREE_PSEUDO_LANGUAGE)
                grade = verify_downstream(expected, reply.text) if reply.status == "ok" else {"passed": False}
                rec[role] = {**metrics, **grade}
                if reply.status == "unavailable":
                    return {"status": "sampler_unavailable", "passed": False, "cases": [*records, rec]}
                if public_feedback and first_public_diff is None and not grade.get("passed"):
                    calls = fx.get("calls") if isinstance(fx, Mapping) else None
                    exp_calls = (case.get("observable") or {}).get("calls") if isinstance(case, Mapping) else None
                    first_public_diff = {
                        "case_index": idx,
                        "role": role,
                        "invoked_calls": calls,
                        "expected_calls": exp_calls,
                        "actual_reply_preview": str(reply.text or "")[:320],
                    }
                all_ok &= bool(grade.get("passed"))
            records.append(rec)

        src_toks = self.count_tokens(raw_source)
        art_toks = self.count_tokens(package)
        result: dict[str, Any] = {
            "status": "evaluated",
            "passed": all_ok,
            "reason": "ok" if all_ok else "neural_execution_mismatch",
            "verified_cases": sum(all(r[a]["passed"] for a in ("executor", "anchor")) for r in records),
            "total_cases": len(records),
            "source_tokens": src_toks,
            "artifact_tokens": art_toks,
            "cases": records,
        }
        if first_public_diff is not None:
            result["public_diff"] = first_public_diff
        if all_ok:
            if raw_source:
                for case, rec in zip(apply_cases, records):
                    expected = {"verifier": {"expected_json": json.dumps(case["observable"], allow_nan=False)}}
                    reply, metrics = pager.apply("executor", raw_source, case["fixture"], "source-language")
                    good = reply.status == "ok" and verify_downstream(expected, reply.text)["passed"]
                    rec["raw_source"] = {**metrics, "passed": good}
                    if good and reply.output_tokens > 0:
                        speed_pairs.append((rec["executor"]["output_tokens"], reply.output_tokens))
            size_bonus = 0.25 * min(0.90, max(0.0, 1.0 - art_toks / max(src_toks, 1))) if src_toks > 1 else 0.0
            speed_bonus = 0.0
            if len(speed_pairs) == len(apply_cases) and sum(b for _, b in speed_pairs) > 0:
                ratio = sum(a for a, _ in speed_pairs) / sum(b for _, b in speed_pairs)
                speed_bonus = 0.25 * min(0.85, max(-0.2, 1.0 - ratio))
            result["performance"] = {
                "bonus": round(size_bonus + speed_bonus, 4),
                "compression_bonus": round(size_bonus, 4),
                "execution_token_bonus": round(speed_bonus, 4),
                "matched_raw_baselines": len(speed_pairs),
            }
        return result

    def grade(
        self,
        store: Path,
        handle: Mapping[str, Any],
        cases: Sequence[Mapping[str, Any]],
        *,
        dst_root: Path | None = None,
        public_feedback: bool = False,
    ) -> dict[str, Any]:
        """Run full round-trip grading: pseudocode audit + Bubblewrap execution + optional neural Apply."""
        pseudo_entry = str(self._pseudo_cfg.get("pseudo_entry") or "spec.pseudo")
        pseudo_text = ""
        if dst_root is not None:
            p = dst_root / pseudo_entry
            if p.is_file():
                pseudo_text = p.read_text(encoding="utf-8", errors="replace")
        else:
            from .repo_artifact import checkout
            with checkout(store, handle["artifact_id"]) as (_, root):
                p = root / pseudo_entry
                if p.is_file():
                    pseudo_text = p.read_text(encoding="utf-8", errors="replace")

        pseudo_audit = self.audit_pseudo_file(pseudo_text)
        if not pseudo_audit["passed"]:
            return {
                "passed": False,
                "reason": f"free_pseudo_audit_failed:{pseudo_audit['reason']}",
                "free_pseudo_audit": pseudo_audit,
            }

        target_contract = (self.row.get("verifier") or {}).get("target_contract") or {}
        if target_contract.get("language") == FREE_PSEUDO_LANGUAGE:
            neural = self.run_neural_apply({pseudo_entry: pseudo_text}, entry=pseudo_entry, cases=cases)
            if neural["status"] != "evaluated":
                return {
                    "passed": False,
                    "reason": f"neural_apply_{neural['status']}",
                    "free_pseudo_audit": pseudo_audit,
                    "neural_apply": neural,
                }
            return {
                "passed": bool(neural["passed"]),
                "reason": neural.get("reason", "ok"),
                "verified_cases": neural.get("verified_cases", 0),
                "free_pseudo_audit": pseudo_audit,
                "neural_apply": neural,
                "performance": neural.get("performance", {"bonus": pseudo_audit["compression_bonus"]}),
            }

        # Standard Bubblewrap compilation / semantic round-trip verification
        cli_res = verify_cli_artifact(store, handle, list(cases), public_feedback=public_feedback)
        neural = self.run_neural_apply({pseudo_entry: pseudo_text}, entry=pseudo_entry)
        passed = bool(cli_res.get("passed")) and (neural["passed"] is not False)
        perf = dict(cli_res.get("performance") or {})
        if passed:
            perf["bonus"] = round(float(perf.get("bonus", 0.0)) + pseudo_audit["compression_bonus"], 4)
            perf["free_pseudo_compression_bonus"] = pseudo_audit["compression_bonus"]
        return {
            **cli_res,
            "passed": passed,
            "reason": cli_res.get("reason") if passed or not cli_res.get("passed") else neural.get("reason", "neural_apply_failed"),
            "free_pseudo_audit": pseudo_audit,
            "neural_apply": neural,
            "performance": perf,
        }


class FreePseudoSpecEnv(TransformRepoEnv):
    """Dedicated `TransformRepoEnv` subclass enforcing Frontier Section 2 invariants.

    Works seamlessly with rows tagged with `frontier_s2_mode` in:
      - `codebase_to_free_pseudo`
      - `pseudo_to_native_compile`
      - `pseudocode_first_patch`

    While keeping 100% compatibility with unmodified upstream `TransformRepoEnv`.
    """

    def __init__(
        self,
        row: dict[str, Any],
        *,
        repo_store: Path | None = None,
        neural_executor: tuple[str, Callable[[str], Any]] | None = None,
        neural_anchor: tuple[str, Callable[[str], Any]] | None = None,
        **kwargs: Any,
    ) -> None:
        self.frontier_mode = str(
            row.get("frontier_s2_mode")
            or (row.get("verifier") or {}).get("frontier_s2_mode")
            or ""
        )
        self._neural_executor = neural_executor
        self._neural_anchor = neural_anchor
        self._edit_timeline: list[tuple[str, str]] = []
        self._scratch_pseudo_before_dst = False
        self._first_dst_code_seen = False
        super().__init__(row, repo_store=repo_store, **kwargs)
        self.roundtrip_evaluator = FreePseudoRoundTripEvaluator(
            row,
            executor=neural_executor,
            anchor=neural_anchor,
        )

    def reset(self):
        self._edit_timeline = []
        self._scratch_pseudo_before_dst = False
        self._first_dst_code_seen = False
        if self.frontier_mode == "description_to_pseudo_to_exec":
            ws = (self.row.get("verifier") or {}).get("workspace_files") or {}
            leaked = sorted(k for k in ws if _is_source_code_file(str(k)))
            if leaked:
                raise ValueError(
                    f"description_to_pseudo_to_exec forbids source code in src:// workspace_files: {leaked[:6]}"
                )
        obs = super().reset()
        if self.frontier_mode in ("codebase_to_free_pseudo", "description_to_pseudo_to_exec"):
            exports: list[str] = []
            for c in list(self.verifier.get("neural_apply_cases") or []) + list(self.verifier.get("public_cases") or []):
                fx = c.get("fixture") if isinstance(c, Mapping) else None
                for call in (fx.get("calls") if isinstance(fx, Mapping) else None) or ():
                    exp = str(call.get("export") or "").strip() if isinstance(call, Mapping) else ""
                    if exp and exp not in exports:
                        exports.append(exp)
            export_clause = (
                f" A standalone neural executor will directly invoke export(s) {exports} against `dst://spec.pseudo` alone, "
                f"so `dst://spec.pseudo` itself MUST explicitly define `PROCEDURE {exports[0]}(...)` with exact input fields and exact JSON return schema."
                if exports
                else ""
            )
            hint = (
                "\n[Execution Budget Guidance] Inspect files concisely, write a compact "
                "`dst://spec.pseudo` with `MODULE`, `CONTRACT`, `PROCEDURE`, and `EDGE_CASES` "
                "sections covering all required behaviors (avoid verbatim source copying), "
                "verify via `repo.run_test`, and emit a final text response (NO `<tool_call>`) "
                f"with at least 2 turns remaining.{export_clause}"
            )
            if isinstance(obs, str):
                return obs + hint
            if isinstance(obs, list) and obs and isinstance(obs[-1], dict) and isinstance(obs[-1].get("content"), str):
                obs = [dict(m) for m in obs]
                obs[-1]["content"] = obs[-1]["content"] + hint
                self.messages = obs
                self._initial_messages = copy.deepcopy(obs)
                return obs
        return obs

    def _apply_edits_atomic(self, args):
        res = super()._apply_edits_atomic(args)
        if res.get("ok"):
            for rel in res.get("edited_files") or []:
                if rel.startswith("scratch/"):
                    self._edit_timeline.append(("scratch", rel))
                    if rel == "scratch/fix.pseudo" and not self._first_dst_code_seen:
                        self._scratch_pseudo_before_dst = True
                elif rel.startswith("dst/"):
                    self._edit_timeline.append(("dst", rel))
                    if not rel.endswith("LICENSE"):
                        self._first_dst_code_seen = True
        return res

    def _grade(self, cases, *, public_feedback=False, measure_performance=False):
        root = self._require_ws()
        if self.frontier_mode == "description_to_pseudo_to_exec":
            from . import repo_snapshot
            from .transform_env import missing_source_copy

            if repo_snapshot.snapshot(root / "src") != self.source_digest:
                return {"passed": False, "reason": "source_changed"}
            req_copies = self.verifier.get("required_source_copies", {})
            missing_reason = missing_source_copy(root / "src", root / "dst", req_copies)

            pseudo_entry = str(
                ((self.verifier.get("free_pseudo_contract") or {}).get("pseudo_entry"))
                or self.target_contract.get("entry")
                or "spec.pseudo"
            )
            pseudo_path = root / "dst" / pseudo_entry
            pseudo_text = pseudo_path.read_text(encoding="utf-8", errors="replace") if pseudo_path.is_file() else ""
            audit = self.roundtrip_evaluator.audit_pseudo_file(pseudo_text)

            try:
                handle = publish(root / "dst", self.store, **self.target_contract)
            except (OSError, ValueError, RuntimeError) as exc:
                return {
                    "passed": False,
                    "code_passed": False,
                    "reason": f"artifact_publish_failed:{str(exc)[:600]}",
                    "free_pseudo_audit": audit,
                }

            if not audit["passed"]:
                return {
                    "passed": False,
                    "code_passed": False,
                    "reason": f"free_pseudo_audit_failed:{audit['reason']}",
                    "free_pseudo_audit": audit,
                    "artifact": handle,
                    "candidate_sha256": handle["tree_sha256"],
                }

            if missing_reason:
                copy_ops = [{"file": f"dst://{d}", "copy_from": f"src://{s}"} for d, s in req_copies.items()]
                return {
                    "passed": False,
                    "code_passed": False,
                    "reason": missing_reason,
                    "hint": "Copy required upstream files verbatim via repo.edit: " + json.dumps({"edits": copy_ops}),
                    "free_pseudo_audit": audit,
                    "artifact": handle,
                    "candidate_sha256": handle["tree_sha256"],
                }

            # Pure lm.pseudo/free E2E RL arm (dual-arm neural Apply when attached, else offline deterministic verifier)
            if self.target_contract.get("language") == FREE_PSEUDO_LANGUAGE:
                if self._neural_executor is not None or self._neural_anchor is not None:
                    neural = self.roundtrip_evaluator.run_neural_apply(
                        {pseudo_entry: pseudo_text},
                        entry=pseudo_entry,
                        cases=cases,
                        public_feedback=public_feedback,
                    )
                    if neural.get("status") != "evaluated":
                        return {
                            "passed": False,
                            "code_passed": False,
                            "reason": f"neural_apply_{neural.get('status', 'failed')}",
                            "verification_mode": "neural_e2e",
                            "free_pseudo_audit": audit,
                            "neural_apply": neural,
                            "artifact": handle,
                            "candidate_sha256": handle["tree_sha256"],
                        }
                    passed = bool(neural.get("passed"))
                    perf = dict(neural.get("performance") or {})
                    if passed:
                        perf.setdefault("bonus", audit["compression_bonus"])
                        perf["free_pseudo_compression_bonus"] = audit["compression_bonus"]
                    res_out: dict[str, Any] = {
                        "passed": passed,
                        "code_passed": passed,
                        "reason": neural.get("reason", "ok" if passed else "neural_execution_mismatch"),
                        "verification_mode": "neural_e2e",
                        "verified_cases": int(neural.get("verified_cases", 0)),
                        "total_cases": int(neural.get("total_cases", len(cases))),
                        "free_pseudo_audit": audit,
                        "neural_apply": neural,
                        "performance": perf,
                        "artifact": handle,
                        "candidate_sha256": handle["tree_sha256"],
                    }
                    if not passed:
                        res_out["case_index"] = int(neural.get("verified_cases", 0))
                    return res_out

                # Offline / deterministic build-time verifier when no live neural executors are attached
                from .downstream_package import verify_downstream

                valid_cases = 0
                for c in cases:
                    if isinstance(c, Mapping) and isinstance(c.get("fixture"), Mapping) and "observable" in c:
                        obs_json = json.dumps(c["observable"], allow_nan=False)
                        if verify_downstream({"verifier": {"expected_json": obs_json}}, obs_json).get("passed"):
                            valid_cases += 1
                if valid_cases != len(cases) or not cases:
                    return {
                        "passed": False,
                        "code_passed": False,
                        "reason": "invalid_ground_truth_cases",
                        "verification_mode": "offline_deterministic",
                        "free_pseudo_audit": audit,
                        "artifact": handle,
                        "candidate_sha256": handle["tree_sha256"],
                    }
                perf = {
                    "bonus": audit["compression_bonus"],
                    "free_pseudo_compression_bonus": audit["compression_bonus"],
                }
                return {
                    "passed": True,
                    "code_passed": True,
                    "reason": "ok_offline_contract_verified",
                    "verification_mode": "offline_deterministic",
                    "verified_cases": valid_cases,
                    "total_cases": len(cases),
                    "free_pseudo_audit": audit,
                    "neural_apply": {"status": "not_attached", "passed": None},
                    "performance": perf,
                    "artifact": handle,
                    "candidate_sha256": handle["tree_sha256"],
                }

            # Fallback if a CLI target contract is also attached alongside spec.pseudo
            base_res = super()._grade(cases, public_feedback=public_feedback, measure_performance=measure_performance)
            neural = self.roundtrip_evaluator.run_neural_apply({pseudo_entry: pseudo_text}, entry=pseudo_entry)
            if neural.get("passed") is False or (
                self._neural_executor is not None and neural.get("status") != "evaluated"
            ):
                return {
                    **base_res,
                    "passed": False,
                    "code_passed": False,
                    "reason": neural.get("reason") or f"neural_apply_{neural.get('status', 'failed')}",
                    "free_pseudo_audit": audit,
                    "neural_apply": neural,
                }
            perf = dict(base_res.get("performance") or {})
            if base_res.get("passed"):
                perf["bonus"] = round(float(perf.get("bonus", 0.0)) + audit["compression_bonus"], 4)
                perf["free_pseudo_compression_bonus"] = audit["compression_bonus"]
            return {
                **base_res,
                "free_pseudo_audit": audit,
                "neural_apply": neural,
                "performance": perf,
            }

        if self.frontier_mode == "codebase_to_free_pseudo":
            # Enforce free_pseudo audit BEFORE returning pass, plus optional neural Apply hook.
            base_res = super()._grade(cases, public_feedback=public_feedback, measure_performance=measure_performance)
            pseudo_entry = str(
                ((self.verifier.get("free_pseudo_contract") or {}).get("pseudo_entry")) or "spec.pseudo"
            )
            pseudo_path = root / "dst" / pseudo_entry
            pseudo_text = pseudo_path.read_text(encoding="utf-8", errors="replace") if pseudo_path.is_file() else ""
            audit = self.roundtrip_evaluator.audit_pseudo_file(pseudo_text)
            if not audit["passed"]:
                return {
                    **base_res,
                    "passed": False,
                    "code_passed": False,
                    "reason": f"free_pseudo_audit_failed:{audit['reason']}",
                    "free_pseudo_audit": audit,
                    "neural_apply": {"status": "skipped_audit_failed", "passed": None},
                }
            all_neural_cases = list(self.verifier.get("neural_apply_cases") or [])
            if public_feedback and all_neural_cases:
                n_pub = max(1, min(len(self.public_cases) or 2, len(all_neural_cases)))
                neural_cases = all_neural_cases[:n_pub]
            else:
                neural_cases = all_neural_cases
            neural = self.roundtrip_evaluator.run_neural_apply(
                {pseudo_entry: pseudo_text},
                entry=pseudo_entry,
                cases=neural_cases,
                public_feedback=public_feedback,
            )
            if neural.get("passed") is False or (
                self._neural_executor is not None and neural.get("status") != "evaluated"
            ):
                return {
                    **base_res,
                    "passed": False,
                    "code_passed": False,
                    "reason": neural.get("reason") or f"neural_apply_{neural.get('status', 'failed')}",
                    "free_pseudo_audit": audit,
                    "neural_apply": neural,
                }
            perf = dict(base_res.get("performance") or {})
            if base_res.get("passed"):
                perf["bonus"] = round(float(perf.get("bonus", 0.0)) + audit["compression_bonus"], 4)
                perf["free_pseudo_compression_bonus"] = audit["compression_bonus"]
            return {
                **base_res,
                "free_pseudo_audit": audit,
                "neural_apply": neural,
                "performance": perf,
            }

        if self.frontier_mode == "pseudocode_first_patch":
            base_res = super()._grade(cases, public_feedback=public_feedback, measure_performance=measure_performance)
            fix_pseudo = root / "scratch" / "fix.pseudo"
            if not fix_pseudo.is_file():
                return {
                    **base_res,
                    "passed": False,
                    "reason": "missing_scratch_fix_pseudo",
                    "scratch_pseudo_before_dst": self._scratch_pseudo_before_dst,
                }
            delta_text = fix_pseudo.read_text(encoding="utf-8", errors="replace")
            src_fp = compute_source_fingerprints(self.verifier.get("workspace_files") or {})
            delta_audit = audit_pseudocode_patch_delta(delta_text, src_fp)
            if not self._scratch_pseudo_before_dst:
                return {
                    **base_res,
                    "passed": False,
                    "code_passed": False,
                    "reason": "pseudocode_not_written_before_dst_patch",
                    "scratch_pseudo_before_dst": False,
                    "patch_delta_audit": delta_audit,
                }
            if not delta_audit["passed"]:
                return {
                    **base_res,
                    "passed": False,
                    "code_passed": False,
                    "reason": f"patch_delta_audit_failed:{delta_audit['reason']}",
                    "scratch_pseudo_before_dst": True,
                    "patch_delta_audit": delta_audit,
                }
            return {
                **base_res,
                "scratch_pseudo_before_dst": True,
                "patch_delta_audit": delta_audit,
            }

        return super()._grade(cases, public_feedback=public_feedback, measure_performance=measure_performance)


# ---------------------------------------------------------------------------
# Mode 1: Direct Specification / Pseudocode -> Live Side-Effect Execution (Bridge)
# ---------------------------------------------------------------------------

def _extract_declared_tool_names(messages: Sequence[Mapping[str, Any]]) -> list[str]:
    names: list[str] = []
    for m in messages:
        if m.get("role") != "tool_declare":
            continue
        raw = m.get("content")
        items = json.loads(raw) if isinstance(raw, str) and raw.strip() else (raw if isinstance(raw, list) else [])
        for it in items:
            if not isinstance(it, Mapping):
                continue
            fn = it.get("function") if isinstance(it.get("function"), Mapping) else it
            nm = str(fn.get("name") or "").strip()
            if nm:
                names.append(nm)
    return names


def audit_spec_bridge_row(row: Mapping[str, Any]) -> dict[str, Any]:
    """Audit a Mode 1 (`spec_to_live_bridge`) row for strict zero-source-leakage & hygiene."""
    from tinker_js.spec_to_exec import (
        SPEC_SECTION_HEADER,
        audit_spec_no_source_leakage,
        extract_source_text,
        normalize_language,
    )

    task = row.get("task") or {}
    msgs = list(row.get("messages") or [])
    declared = _extract_declared_tool_names(msgs)
    forbidden_tools = sorted(t for t in declared if t in _CODE_BROWSE_TOOLS)

    user_texts = [
        str(m.get("content") or "")
        for m in msgs
        if m.get("role") == "user" and isinstance(m.get("content"), str)
    ]
    prompt_text = "\n\n".join(user_texts)
    has_spec_header = (SPEC_SECTION_HEADER in prompt_text) or ("### Specification" in prompt_text) or ("### Executable Pseudocode Spec" in prompt_text)

    source_text = extract_source_text(task)
    lang = normalize_language(row)
    leak_audit = (
        audit_spec_no_source_leakage(prompt_text, source_text, language=lang)
        if source_text.strip()
        else {"passed": True, "reasons": []}
    )
    has_raw_code_fence = bool(_RAW_CODE_FENCE_RE.search(prompt_text))

    # Check at least one real external side-effect tool call occurs in assistant turns.
    ext_calls: list[str] = []
    for m in msgs:
        if m.get("role") != "assistant":
            continue
        for tc in m.get("tool_calls") or []:
            fn = tc.get("function") if isinstance(tc.get("function"), Mapping) else tc
            nm = str(fn.get("name") or "")
            if nm and nm not in _CODE_BROWSE_TOOLS:
                ext_calls.append(nm)

    reasons: list[str] = []
    if forbidden_tools:
        reasons.append(f"code_browse_tools_declared:{forbidden_tools}")
    if not has_spec_header:
        reasons.append("missing_spec_header")
    if has_raw_code_fence:
        reasons.append("raw_source_code_fence_in_prompt")
    if not leak_audit.get("passed"):
        reasons.append(f"source_leakage:{leak_audit.get('reasons') or leak_audit}")
    if not ext_calls:
        reasons.append("no_external_side_effect_calls")

    return {
        "passed": len(reasons) == 0,
        "reason": "ok" if not reasons else ";".join(reasons),
        "reasons": reasons,
        "declared_tools": declared,
        "external_tool_calls": ext_calls,
        "source_leakage_audit": leak_audit,
    }


def audit_pair_spec_invariance(row_a: Mapping[str, Any], row_b: Mapping[str, Any]) -> dict[str, Any]:
    """Verify counterfactual pair shares byte-identical spec body while outcomes & effects diverge."""
    meta_a = row_a.get("metadata") or {}
    meta_b = row_b.get("metadata") or {}
    hash_a = str(meta_a.get("specHash") or "")
    hash_b = str(meta_b.get("specHash") or "")
    same_spec = bool(hash_a and hash_a == hash_b)

    ta = row_a.get("task") or {}
    tb = row_b.get("task") or {}
    if ta.get("worldMode") == "reactive" or tb.get("worldMode") == "reactive":
        out_diff = json.dumps(ta.get("expectedReturn"), sort_keys=True) != json.dumps(tb.get("expectedReturn"), sort_keys=True)
        fx_diff = json.dumps({"e": ta.get("expectedEffects"), "w": ta.get("expectedFinalWorld")}, sort_keys=True) != json.dumps(
            {"e": tb.get("expectedEffects"), "w": tb.get("expectedFinalWorld")}, sort_keys=True
        )
    else:
        out_diff = json.dumps(ta.get("expectedCli") or ta.get("expectedOutcome"), sort_keys=True) != json.dumps(
            tb.get("expectedCli") or tb.get("expectedOutcome"), sort_keys=True
        )
        fx_diff = json.dumps(ta.get("expectedFinalWorld"), sort_keys=True) != json.dumps(
            tb.get("expectedFinalWorld"), sort_keys=True
        ) or json.dumps((ta.get("fixture") or {}).get("calls"), sort_keys=True) != json.dumps(
            (tb.get("fixture") or {}).get("calls"), sort_keys=True
        )

    passed = same_spec and out_diff and fx_diff
    return {
        "passed": passed,
        "same_spec_hash": same_spec,
        "spec_hash_a": hash_a,
        "spec_hash_b": hash_b,
        "outcomes_diverge": out_diff,
        "side_effects_diverge": fx_diff,
    }


def verify_spec_to_live_bridge(
    row: Mapping[str, Any],
    *,
    repo_root: Path | None = None,
    bridge: Any = None,
    timeout: float = 45.0,
) -> dict[str, Any]:
    """Verify a Mode 1 row end-to-end: zero-source-leakage audit + live Bridge gold PASS + negatives REJECT."""
    from tinker_js.runner import Bridge, _step_action

    spec_audit = audit_spec_bridge_row(row)
    if not spec_audit["passed"]:
        return {
            "id": str(row.get("id") or ""),
            "passed": False,
            "reason": f"spec_audit_failed:{spec_audit['reason']}",
            "spec_audit": spec_audit,
        }

    asst_msgs = [copy.deepcopy(m) for m in (row.get("messages") or []) if m.get("role") == "assistant"]
    if not asst_msgs:
        return {"id": str(row.get("id") or ""), "passed": False, "reason": "no_assistant_messages"}

    def _replay(br: Any, task: Mapping[str, Any], msgs: Sequence[Mapping[str, Any]]) -> tuple[bool, dict[str, Any]]:
        started = br.request("start", task=dict(task))
        sid = started["sessionId"]
        done = False
        grade: dict[str, Any] = {}
        try:
            for msg in msgs:
                action = _step_action(msg)
                resp = br.request("step", sessionId=sid, action=action, generatedTokens=10)
                if resp.get("done"):
                    done = True
                    grade = resp.get("grade") or br.request("grade", sessionId=sid, totalGeneratedTokens=10)
                    break
            if not done:
                grade = br.request("grade", sessionId=sid, totalGeneratedTokens=10)
            return bool(done and grade.get("success")), grade
        finally:
            try:
                br.request("close", sessionId=sid)
            except Exception:
                pass

    def _mutate_outcome(msgs: list[dict[str, Any]]) -> list[dict[str, Any]]:
        mut = copy.deepcopy(msgs)
        last = mut[-1]
        content = last.get("content")
        if isinstance(content, list):
            txt = "\n".join(str(p.get("text") or "") for p in content if isinstance(p, dict) and p.get("type") == "text")
        else:
            txt = str(content or "")
        m = re.search(r"```json\s*\n(.*?)\n```", txt, re.S)
        obj = json.loads(m.group(1) if m else txt)
        if obj.get("kind") == "cli":
            obj["stdout"] = str(obj.get("stdout", "")) + "__WRONG_OUTCOME__"
        else:
            val = obj.get("value")
            if isinstance(val, dict):
                obj["value"] = {**val, "__wrong__": True}
            elif isinstance(val, list):
                obj["value"] = [*val, "__WRONG__"]
            elif isinstance(val, (int, float)):
                obj["value"] = val + 777777
            else:
                obj["value"] = str(val) + "__WRONG__"
        rendered = json.dumps(obj, ensure_ascii=False, separators=(",", ":"))
        new_text = f"```json\n{rendered}\n```" if m else rendered
        if isinstance(content, list):
            new_parts = [p for p in content if not (isinstance(p, dict) and p.get("type") == "text")]
            new_parts.append({"type": "text", "text": new_text})
            last["content"] = new_parts
        else:
            last["content"] = new_text
        return mut

    def _mutate_side_effect(msgs: list[dict[str, Any]]) -> list[dict[str, Any]]:
        mut = copy.deepcopy(msgs)
        for idx in range(len(mut) - 1, -1, -1):
            tcs = mut[idx].get("tool_calls") or []
            for j, tc in enumerate(tcs):
                fn = tc.get("function") or {}
                op = fn.get("name")
                if op in ("fs.writeText", "kv.set"):
                    args_obj = json.loads(fn["arguments"])
                    args_list = list(args_obj.get("arguments") or [])
                    if len(args_list) >= 2:
                        args_list[1] = str(args_list[1]) + "__CORRUPT_SIDE_EFFECT__"
                        fn["arguments"] = json.dumps({"arguments": args_list}, ensure_ascii=False, separators=(",", ":"))
                        return mut
                    if len(args_list) == 1 and isinstance(args_list[0], dict):
                        p = dict(args_list[0])
                        if "data" in p:
                            p["data"] = str(p["data"]) + "__CORRUPT_SIDE_EFFECT__"
                        elif "content" in p:
                            p["content"] = str(p["content"]) + "__CORRUPT_SIDE_EFFECT__"
                        else:
                            p["data"] = "__CORRUPT_SIDE_EFFECT__"
                        fn["arguments"] = json.dumps({"arguments": [p]}, ensure_ascii=False, separators=(",", ":"))
                        return mut
                elif op == "db.exec":
                    args_obj = json.loads(fn["arguments"])
                    args_list = list(args_obj.get("arguments") or [])
                    if len(args_list) == 1 and isinstance(args_list[0], dict):
                        p = dict(args_list[0])
                        p["sql"] = "SELECT 1"
                        fn["arguments"] = json.dumps({"arguments": [p]}, ensure_ascii=False, separators=(",", ":"))
                        return mut
                elif op in ("http.request", "fs.unlink"):
                    if len(tcs) == 1:
                        del mut[idx]
                    else:
                        del tcs[j]
                    return mut
        return _mutate_outcome(mut)

    owned = bridge is None
    root = repo_root or Path(__file__).resolve().parents[2]
    br = bridge if bridge is not None else Bridge(root, timeout=timeout)
    try:
        task = row["task"]
        gold_ok, gold_grade = _replay(br, task, asst_msgs)
        neg_out_ok, neg_out_grade = _replay(br, task, _mutate_outcome(asst_msgs))
        neg_fx_ok, neg_fx_grade = _replay(br, task, _mutate_side_effect(asst_msgs))
        ok = bool(gold_ok and (not neg_out_ok) and (not neg_fx_ok))
        return {
            "id": str(row.get("id") or ""),
            "passed": ok,
            "gold_passed": gold_ok,
            "gold_reason": gold_grade.get("reason") or gold_grade.get("failureCategory"),
            "neg_outcome_rejected": not neg_out_ok,
            "neg_outcome_category": neg_out_grade.get("failureCategory") or neg_out_grade.get("reason"),
            "neg_sideeffect_rejected": not neg_fx_ok,
            "neg_sideeffect_category": neg_fx_grade.get("failureCategory") or neg_fx_grade.get("reason"),
            "spec_audit": spec_audit,
        }
    finally:
        if owned:
            try:
                br.close()
            except Exception:
                pass


def build_privileged_spec_teacher_prompt(row: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Build privileged `<source_oracle>` OPSD teacher messages for a `spec_to_live_bridge` row."""
    from tinker_js.spec_to_exec import (
        build_spec_to_exec_opsd_teacher_messages,
        extract_spec_to_exec_prompt_prefix,
    )

    prefix = extract_spec_to_exec_prompt_prefix(row)
    return build_spec_to_exec_opsd_teacher_messages(
        prefix,
        row["task"],
        reference_trace=str(row.get("mechanistic_trace") or ""),
    )


def is_description_to_pseudo_opsd_row(row_or_task: Mapping[str, Any] | None) -> bool:
    """Return True if a row/task uses privileged `<hidden_source>` OPSD for description -> `lm.pseudo/free`."""
    if not isinstance(row_or_task, Mapping):
        return False
    meta = row_or_task.get("metadata") if isinstance(row_or_task.get("metadata"), Mapping) else {}
    task = row_or_task.get("task") if isinstance(row_or_task.get("task"), Mapping) else {}
    task_meta = task.get("metadata") if isinstance(task.get("metadata"), Mapping) else {}
    verifier = row_or_task.get("verifier") if isinstance(row_or_task.get("verifier"), Mapping) else {}
    for container in (row_or_task, meta, task, task_meta, verifier):
        if container.get("taskMode") == "description_to_free_pseudo_opsd":
            return True
    fmode = str(row_or_task.get("frontier_s2_mode") or verifier.get("frontier_s2_mode") or "")
    if fmode == "description_to_pseudo_to_exec" and bool(_extract_hidden_source_files(row_or_task)):
        return True
    return False


def build_description_to_pseudo_opsd_teacher_messages(
    prefix_messages: Sequence[Mapping[str, Any]],
    row_or_task: Mapping[str, Any],
    *,
    max_source_chars: int = 12000,
) -> list[dict[str, Any]]:
    """Build OPSD teacher messages seeing `(description + <hidden_source> real multi-file OSS codebase)`.

    The student sees ONLY the standalone natural-language description in `prefix_messages`.
    The OPSD teacher receives the real underlying multi-file OSS codebase inside `<hidden_source>`
    so token-level reverse-KL distillation transfers exact codebase-faithful pseudocode synthesis
    from description alone without mutating `prefix_messages`.
    """
    hidden_files = _extract_hidden_source_files(row_or_task)
    teacher_msgs = copy.deepcopy([dict(m) for m in prefix_messages])
    if not hidden_files:
        return teacher_msgs

    chunks: list[str] = []
    used = 0
    for rel_path, content in sorted(hidden_files.items()):
        header = f"### {rel_path}\n"
        body = content.rstrip()
        block = header + body
        if used + len(block) > max_source_chars:
            rem = max_source_chars - used - len(header) - 48
            if rem > 160:
                chunks.append(header + body[:rem].rstrip() + "\n... [clipped]")
            break
        chunks.append(block)
        used += len(block) + 2

    if not chunks:
        return teacher_msgs

    oracle_header = (
        "<hidden_source>\n"
        + "\n\n".join(chunks)
        + "\n</hidden_source>\n\n"
        + "Privileged real-OSS source codebase above (do NOT mention, quote, or copy raw source code verbatim; "
        + "use it silently to ensure every procedure, branch, invariant, data representation, and edge case in your "
        + "concise `lm.pseudo/free` pseudocode faithfully matches the real implementation while reasoning naturally "
        + "from the standalone natural-language description below).\n\n"
    )

    for msg in teacher_msgs:
        if msg.get("role") == "user":
            c = msg.get("content")
            if isinstance(c, str):
                msg["content"] = oracle_header + c
                return teacher_msgs
            if isinstance(c, list):
                msg["content"] = [{"type": "text", "text": oracle_header}] + list(c)
                return teacher_msgs
    teacher_msgs.insert(0, {"role": "user", "content": oracle_header.strip()})
    return teacher_msgs


__all__ = [
    "FREE_PSEUDO_LANGUAGE",
    "FRONTIER_S2_MODES",
    "FreePseudoRoundTripEvaluator",
    "FreePseudoSpecEnv",
    "audit_description_no_source_leakage",
    "audit_description_to_pseudo_row",
    "audit_free_pseudo_artifact",
    "audit_pair_spec_invariance",
    "audit_pseudocode_patch_delta",
    "audit_spec_bridge_row",
    "build_description_to_pseudo_opsd_teacher_messages",
    "build_privileged_spec_teacher_prompt",
    "compute_source_fingerprints",
    "is_description_to_pseudo_opsd_row",
    "verify_spec_to_live_bridge",
]
