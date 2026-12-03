#!/usr/bin/env python3
"""Wave 51: Comprehensive Code-as-Reasoning-Step (Self-Synthesized Computation & Problem-to-Answer) Suite.

Core verifier (`verify_wave51_prediction`), deterministic negative mutator, strict zero-overlap
& frozen-eval leakage auditor, SFT hygiene auditor, OPSD `<mechanistic_trace>` auditor,
live Bridge replay verifier (Track 51E), and TmlV0Renderer 65K tokenization dry-run.
"""

from __future__ import annotations

import ast
from collections import Counter
import concurrent.futures
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys
import threading
from typing import Any, Mapping, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
TOOLS_DIR = REPO_ROOT / "tools"
TRAINING_DIR = REPO_ROOT / "training"
for _p in (str(TOOLS_DIR), str(TRAINING_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

WAVE_NAME = "wave51-code-as-reasoning-step"
SCHEMA_NAME = "lm.exe/wave51-code-as-reasoning-step/v1"

OUT_DIR = REPO_ROOT / "runs" / WAVE_NAME
TRAIN_PATH = OUT_DIR / "train.jsonl"
EVAL_PATH = OUT_DIR / "eval.jsonl"
AUDIT_PATH = OUT_DIR / "audit.json"

TRACK_51A = "wave51a-real-data-analytics"
TRACK_51B = "wave51b-algo-graph-combinatorics"
TRACK_51C = "wave51c-scientific-geom-signal-calc"
TRACK_51D = "wave51d-protocol-binary-parser-from-spec"
TRACK_51E = "wave51e-bridge-spec-to-exec"
ALL_TRACKS = (TRACK_51A, TRACK_51B, TRACK_51C, TRACK_51D, TRACK_51E)

VERIFIER_KIND_SEMANTIC = "wave51_code_as_reasoning_semantic"
VERIFIER_KIND_BRIDGE = "wave51_bridge_spec_to_exec"

DEFAULT_MODEL = "thinkingmachines/Inkling-2-Mini:peft:65536:free"
MAX_CTX_TOKENS = 65536

PERMISSIVE_LICENSES: frozenset[str] = frozenset({
    "MIT",
    "MIT-0",
    "BSD-2-Clause",
    "BSD-3-Clause",
    "Apache-2.0",
    "ISC",
    "Unlicense",
    "0BSD",
    "Zlib",
    "CC0-1.0",
    "PSF-2.0",
    "Public-Domain",
    "RFC-IETF",
})

FROZEN_EVAL_DIRS: tuple[str, ...] = (
    "real-polyglot-bench-v2",
    "polyglot-bench-v1",
    "polyglot-bench-v1-ext",
    "polyglot-bench-v1-fp",
    "alien-lang-bench-v1",
    "web-vision-bench-v1",
    "scale-bench-v1",
    "realexecbench-v1",
    "formal-exec-bench-v1",
    "3d-model-bench-v1",
    "spec-exec-bench-v1",
    "spec-exec-bench-v2",
)

CODE_AS_REASONING_SYSTEM_PROMPT = (
    "You are solving a real-world computational problem directly from the specification and concrete input data.\n"
    "- Inside your private reasoning, freely compose and mentally execute whatever compact algorithm, recurrence, "
    "parser, query, or numerical method is needed to derive the exact verified answer.\n"
    "- Do NOT output source code or prose explanations in your final response.\n"
    "- Output ONLY the exact computed final answer as a single fenced ```json ... ``` object matching the requested schema."
)

_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*\n(.*?)\n```", re.DOTALL | re.IGNORECASE)


def json_compact(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def normalize_prompt_fingerprint(text: str) -> str:
    collapsed = re.sub(r"\s+", " ", str(text or "").strip())
    return sha256_text(collapsed)


def extract_json_value(text: str) -> tuple[bool, Any, str]:
    """Parse a JSON value from the last ```json ... ``` fence or raw JSON text."""
    s = str(text or "").strip()
    if not s:
        return False, None, "empty_prediction"
    matches = list(_JSON_FENCE_RE.finditer(s))
    if matches:
        raw = matches[-1].group(1).strip()
        try:
            return True, json.loads(raw), "ok"
        except Exception as exc:
            return False, None, f"invalid_fenced_json:{exc}"
    try:
        return True, json.loads(s), "ok"
    except Exception:
        pass
    # Fallback: last balanced JSON object/array in response
    for open_ch, close_ch in (("{", "}"), ("[", "]")):
        start = s.find(open_ch)
        end = s.rfind(close_ch)
        if start != -1 and end != -1 and end > start:
            try:
                return True, json.loads(s[start : end + 1]), "ok"
            except Exception:
                continue
    return False, None, "no_parseable_json_found"


def get_gold_assistant_text(row: Mapping[str, Any]) -> str:
    for msg in reversed(row.get("messages") or []):
        if msg.get("role") == "assistant":
            c = msg.get("content")
            if isinstance(c, str):
                return c
            if isinstance(c, list):
                return "".join(
                    str(p.get("text") or "")
                    for p in c
                    if isinstance(p, Mapping) and p.get("type") == "text"
                )
    return ""


def _is_num(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def _canonical_sort_key(item: Any) -> str:
    return json.dumps(item, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def semantic_compare(
    expected: Any,
    got: Any,
    *,
    atol: float = 1e-4,
    rtol: float = 1e-4,
    unordered_keys: frozenset[str] = frozenset(),
    case_insensitive_keys: frozenset[str] = frozenset(),
    path: str = "$",
) -> tuple[bool, str]:
    """100% deterministic semantic comparison for JSON/numeric/set/string values."""
    if expected is None:
        return (got is None, "ok" if got is None else f"{path}:expected_null_got_{type(got).__name__}")

    if isinstance(expected, bool):
        if isinstance(got, bool) and got is expected:
            return True, "ok"
        return False, f"{path}:expected_bool_{expected}_got_{got!r}"

    if _is_num(expected):
        if not _is_num(got):
            return False, f"{path}:expected_number_{expected}_got_{got!r}"
        ef = float(expected)
        gf = float(got)
        if not math.isfinite(gf):
            return False, f"{path}:non_finite_number_{got!r}"
        if isinstance(expected, int) and isinstance(got, int):
            if expected == got:
                return True, "ok"
            # Allow tolerance only if caller explicitly relaxed atol >= 1 or expected is float
            return False, f"{path}:int_mismatch_expected_{expected}_got_{got}"
        if isinstance(expected, int) and isinstance(got, float):
            if abs(gf - ef) <= min(atol, 1e-9):
                return True, "ok"
            return False, f"{path}:int_mismatch_expected_{expected}_got_{got}"
        tol = max(float(atol), float(rtol) * max(abs(ef), 1.0))
        if abs(gf - ef) <= tol:
            return True, "ok"
        return False, f"{path}:float_mismatch_expected_{ef}_got_{gf}_tol_{tol:.2e}"

    if isinstance(expected, str):
        if not isinstance(got, str):
            return False, f"{path}:expected_str_got_{type(got).__name__}"
        key_name = path.rsplit(".", 1)[-1]
        if key_name in case_insensitive_keys:
            if expected.strip().lower() == got.strip().lower():
                return True, "ok"
        if expected == got:
            return True, "ok"
        return False, f"{path}:str_mismatch_expected_{expected!r}_got_{got!r}"

    if isinstance(expected, list):
        if not isinstance(got, list):
            return False, f"{path}:expected_list_got_{type(got).__name__}"
        if len(expected) != len(got):
            return False, f"{path}:list_len_expected_{len(expected)}_got_{len(got)}"
        key_name = path.rsplit(".", 1)[-1]
        if key_name in unordered_keys:
            exp_sorted = sorted(expected, key=_canonical_sort_key)
            got_sorted = sorted(got, key=_canonical_sort_key)
            for idx, (ev, gv) in enumerate(zip(exp_sorted, got_sorted)):
                ok, reason = semantic_compare(
                    ev,
                    gv,
                    atol=atol,
                    rtol=rtol,
                    unordered_keys=unordered_keys,
                    case_insensitive_keys=case_insensitive_keys,
                    path=f"{path}[set:{idx}]",
                )
                if not ok:
                    return False, reason
            return True, "ok"
        for idx, (ev, gv) in enumerate(zip(expected, got)):
            ok, reason = semantic_compare(
                ev,
                gv,
                atol=atol,
                rtol=rtol,
                unordered_keys=unordered_keys,
                case_insensitive_keys=case_insensitive_keys,
                path=f"{path}[{idx}]",
            )
            if not ok:
                return False, reason
        return True, "ok"

    if isinstance(expected, Mapping):
        if not isinstance(got, Mapping):
            return False, f"{path}:expected_object_got_{type(got).__name__}"
        exp_keys = set(expected.keys())
        got_keys = set(got.keys())
        missing = sorted(exp_keys - got_keys)
        extra = sorted(got_keys - exp_keys)
        if missing:
            return False, f"{path}:missing_keys_{missing[:5]}"
        if extra:
            return False, f"{path}:unexpected_keys_{extra[:5]}"
        for k in sorted(exp_keys):
            ok, reason = semantic_compare(
                expected[k],
                got[k],
                atol=atol,
                rtol=rtol,
                unordered_keys=unordered_keys,
                case_insensitive_keys=case_insensitive_keys,
                path=f"{path}.{k}",
            )
            if not ok:
                return False, reason
        return True, "ok"

    if expected == got:
        return True, "ok"
    return False, f"{path}:mismatch_expected_{expected!r}_got_{got!r}"


def verify_wave51_prediction(row: Mapping[str, Any], pred_text: str | None = None) -> dict[str, Any]:
    """Unified Wave 51 semantic verifier.

    Returns `{passed: bool, score: float, reason: str, expected: Any, got: Any}`.
    Works for all single-turn tracks (51A-51D) AND final-completion checking of Track 51E.
    """
    text = get_gold_assistant_text(row) if pred_text is None else str(pred_text)
    verifier = row.get("verifier") if isinstance(row.get("verifier"), Mapping) else {}
    kind = str(verifier.get("kind") or "")

    # Track 51E Bridge spec-to-exec final-completion verification (when called with text)
    if kind == VERIFIER_KIND_BRIDGE or row.get("track") == TRACK_51E:
        gold_text = get_gold_assistant_text(row)
        ok_exp, expected, err_exp = extract_json_value(gold_text)
        if not ok_exp:
            return {
                "passed": False,
                "score": 0.0,
                "reason": f"invalid_gold_completion:{err_exp}",
                "expected": None,
                "got": None,
            }
        ok_got, got, err_got = extract_json_value(text)
        if not ok_got:
            return {
                "passed": False,
                "score": 0.0,
                "reason": err_got,
                "expected": expected,
                "got": None,
            }
        # Normalize optional "type": "complete" wrapper on Bridge completions
        exp_norm = {k: v for k, v in expected.items() if k != "type"} if isinstance(expected, Mapping) else expected
        got_norm = {k: v for k, v in got.items() if k != "type"} if isinstance(got, Mapping) else got
        ok, reason = semantic_compare(exp_norm, got_norm, atol=1e-6, rtol=1e-6)
        return {
            "passed": bool(ok),
            "score": 1.0 if ok else 0.0,
            "reason": reason,
            "expected": exp_norm,
            "got": got_norm,
        }

    if "expected" not in verifier:
        return {
            "passed": False,
            "score": 0.0,
            "reason": "missing_verifier_expected",
            "expected": None,
            "got": None,
        }

    expected = verifier["expected"]
    atol = float(verifier.get("atol", 1e-4))
    rtol = float(verifier.get("rtol", 1e-4))
    unordered = frozenset(str(k) for k in (verifier.get("unordered_keys") or []))
    ci_keys = frozenset(str(k) for k in (verifier.get("case_insensitive_keys") or []))

    ok_got, got, err_got = extract_json_value(text)
    if not ok_got:
        return {
            "passed": False,
            "score": 0.0,
            "reason": err_got,
            "expected": expected,
            "got": None,
        }

    ok, reason = semantic_compare(
        expected,
        got,
        atol=atol,
        rtol=rtol,
        unordered_keys=unordered,
        case_insensitive_keys=ci_keys,
    )
    return {
        "passed": bool(ok),
        "score": 1.0 if ok else 0.0,
        "reason": reason,
        "expected": expected,
        "got": got,
    }


def _mutate_json_value(val: Any) -> Any:
    """Deterministically mutate a JSON value so it is guaranteed semantically distinct."""
    if isinstance(val, bool):
        return not val
    if isinstance(val, int):
        return val + 7 if val != -7 else 13
    if isinstance(val, float):
        delta = max(abs(val) * 0.25, 1.25)
        return round(val + delta, 6)
    if isinstance(val, str):
        return val + "__WRONG__"
    if isinstance(val, list):
        if val:
            out = copy.deepcopy(val)
            out[0] = _mutate_json_value(out[0])
            return out
        return ["__WRONG__"]
    if isinstance(val, dict):
        out = copy.deepcopy(val)
        for k in sorted(out.keys()):
            if k in ("type", "kind"):
                continue
            out[k] = _mutate_json_value(out[k])
            return out
        out["__mutated_wrong__"] = True
        return out
    return "__WRONG__"


def mutate_wave51_wrong_prediction(row: Mapping[str, Any]) -> str:
    """Return a deterministic plausible-format wrong prediction for negative verification."""
    gold_text = get_gold_assistant_text(row)
    ok, parsed, _ = extract_json_value(gold_text)
    if not ok:
        return '```json\n{"__mutated_wrong__": true}\n```'
    mutated = _mutate_json_value(parsed)
    return "```json\n" + json_compact(mutated) + "\n```"


# ---------------------------------------------------------------------------
# Track 51E Live Bridge Replay Verification (Gold + 2 Adversarial Negatives)
# ---------------------------------------------------------------------------

def _replay_messages_on_bridge(
    bridge: Any,
    task: dict[str, Any],
    assistant_msgs: list[dict[str, Any]],
) -> tuple[bool, dict[str, Any]]:
    from tinker_js.runner import _step_action

    started = bridge.request("start", task=task)
    sid = started["sessionId"]
    done = False
    grade: dict[str, Any] = {}
    try:
        for msg in assistant_msgs:
            action = _step_action(msg)
            resp = bridge.request("step", sessionId=sid, action=action, generatedTokens=10)
            if resp.get("done"):
                done = True
                grade = resp.get("grade") or bridge.request("grade", sessionId=sid, totalGeneratedTokens=10)
                break
        if not done:
            grade = bridge.request("grade", sessionId=sid, totalGeneratedTokens=10)
        return bool(done and grade.get("success")), grade
    finally:
        try:
            bridge.request("close", sessionId=sid)
        except Exception:
            pass


def _mutate_bridge_wrong_completion(assistant_msgs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    mutated = copy.deepcopy(assistant_msgs)
    last = mutated[-1]
    ok, obj, _ = extract_json_value(str(last.get("content") or ""))
    if not ok or not isinstance(obj, dict):
        last["content"] = '```json\n{"kind":"return","value":"__WRONG__"}\n```'
        return mutated
    if obj.get("kind") == "cli":
        obj["stdout"] = str(obj.get("stdout", "")) + "__MUTATED_WRONG__"
    elif obj.get("kind") == "throw":
        obj["kind"] = "return"
        obj["value"] = {"__mutated_wrong__": True}
    else:
        obj["value"] = _mutate_json_value(obj.get("value"))
    last["content"] = "```json\n" + json_compact(obj) + "\n```"
    return mutated


def _mutate_bridge_side_effect(assistant_msgs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    mutated = copy.deepcopy(assistant_msgs)
    for idx in range(len(mutated) - 1, -1, -1):
        tcs = mutated[idx].get("tool_calls") or []
        for j, tc in enumerate(tcs):
            fn = tc.get("function") or {}
            op = fn.get("name")
            if op in ("fs.writeText", "kv.set"):
                args_obj = json.loads(fn["arguments"])
                args_list = list(args_obj.get("arguments") or [])
                if len(args_list) >= 2:
                    args_list[1] = str(args_list[1]) + "__CORRUPT_WORLD__"
                    fn["arguments"] = json_compact({"arguments": args_list})
                    return mutated
            elif op in ("fs.unlink", "http.request", "kv.delete"):
                if len(tcs) == 1:
                    del mutated[idx]
                else:
                    del tcs[j]
                return mutated
    return _mutate_bridge_wrong_completion(mutated)


def verify_bridge_row_live(bridge: Any, row: Mapping[str, Any]) -> dict[str, Any]:
    task = dict(row["task"])
    asst_msgs = [m for m in (row.get("messages") or []) if m.get("role") == "assistant"]
    if not asst_msgs:
        return {"id": str(row["id"]), "passed": False, "score": 0.0, "reason": "no_assistant_messages"}
    gold_ok, gold_grade = _replay_messages_on_bridge(bridge, task, asst_msgs)
    neg_out_ok, _ = _replay_messages_on_bridge(bridge, task, _mutate_bridge_wrong_completion(asst_msgs))
    neg_fx_ok, _ = _replay_messages_on_bridge(bridge, task, _mutate_bridge_side_effect(asst_msgs))
    ok = bool(gold_ok and (not neg_out_ok) and (not neg_fx_ok))
    return {
        "id": str(row["id"]),
        "track": str(row.get("track") or TRACK_51E),
        "language": str(row.get("language") or ""),
        "passed": ok,
        "score": 1.0 if gold_ok else 0.0,
        "reason": str(gold_grade.get("reason") or gold_grade.get("failureCategory") or "ok"),
        "gold_passed": gold_ok,
        "neg_outcome_rejected": not neg_out_ok,
        "neg_sideeffect_rejected": not neg_fx_ok,
    }


def verify_all_wave51_rows_live(
    rows: Sequence[Mapping[str, Any]],
    *,
    workers: int = 4,
) -> dict[str, Any]:
    """Live-verify 100% of Wave 51 rows (Tracks 51A-51D semantic + Track 51E live Bridge)."""
    from tinker_js.runner import Bridge, BridgeError

    bridge_rows = [r for r in rows if r.get("track") == TRACK_51E]
    semantic_rows = [r for r in rows if r.get("track") != TRACK_51E]

    results: list[dict[str, Any]] = []

    # 1. Single-turn tracks 51A-51D (gold + negative mutation)
    for r in semantic_rows:
        rid = str(r["id"])
        g = verify_wave51_prediction(r, pred_text=None)
        wrong_pred = mutate_wave51_wrong_prediction(r)
        n = verify_wave51_prediction(r, pred_text=wrong_pred)
        neg_rejected = (not bool(n.get("passed"))) and float(n.get("score", 1.0)) == 0.0
        ok = bool(g.get("passed")) and float(g.get("score", 0.0)) == 1.0 and neg_rejected
        results.append({
            "id": rid,
            "track": str(r.get("track") or ""),
            "passed": ok,
            "gold_passed": bool(g.get("passed")),
            "gold_reason": str(g.get("reason") or ""),
            "neg_rejected": neg_rejected,
            "neg_reason": str(n.get("reason") or ""),
        })

    # 2. Multi-turn Bridge Track 51E (live Bridge replay + final-completion check)
    if bridge_rows:
        tls = threading.local()
        bridges: list[Bridge] = []
        lock = threading.Lock()

        def _get_bridge() -> Bridge:
            br = getattr(tls, "bridge", None)
            if br is None:
                br = Bridge(REPO_ROOT, timeout=45.0)
                tls.bridge = br
                with lock:
                    bridges.append(br)
            return br

        def _run_bridge(r: Mapping[str, Any]) -> dict[str, Any]:
            try:
                res = verify_bridge_row_live(_get_bridge(), r)
                # Also verify verify_wave51_prediction gold + wrong mutation on final completion!
                g_txt = verify_wave51_prediction(r, pred_text=None)
                n_txt = verify_wave51_prediction(r, pred_text=mutate_wave51_wrong_prediction(r))
                txt_ok = bool(g_txt["passed"]) and (not bool(n_txt["passed"])) and float(n_txt["score"]) == 0.0
                res["text_verifier_ok"] = txt_ok
                res["neg_rejected"] = bool(res.get("neg_outcome_rejected") and res.get("neg_sideeffect_rejected") and not n_txt["passed"])
                res["passed"] = bool(res["passed"] and txt_ok)
                return res
            except BridgeError as exc:
                br = getattr(tls, "bridge", None)
                if br is not None:
                    try:
                        br.close()
                    except Exception:
                        pass
                    tls.bridge = None
                return {
                    "id": str(r["id"]),
                    "track": TRACK_51E,
                    "passed": False,
                    "gold_passed": False,
                    "neg_rejected": False,
                    "reason": f"BridgeError:{exc}",
                }
            except Exception as exc:
                return {
                    "id": str(r["id"]),
                    "track": TRACK_51E,
                    "passed": False,
                    "gold_passed": False,
                    "neg_rejected": False,
                    "reason": f"{type(exc).__name__}:{exc}",
                }

        try:
            with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, min(workers, 4))) as ex:
                for res in ex.map(_run_bridge, bridge_rows):
                    results.append(res)
        finally:
            for br in bridges:
                try:
                    br.close()
                except Exception:
                    pass

    total = len(rows)
    gold_passed = sum(1 for x in results if x.get("gold_passed"))
    neg_rejected = sum(1 for x in results if x.get("neg_rejected"))
    failures = [x for x in results if not x.get("passed")]
    by_track: dict[str, dict[str, int]] = {}
    for trk in ALL_TRACKS:
        sub = [x for x in results if x.get("track") == trk]
        by_track[trk] = {
            "total": len(sub),
            "gold_passed": sum(1 for x in sub if x.get("gold_passed")),
            "neg_rejected": sum(1 for x in sub if x.get("neg_rejected")),
            "passed": sum(1 for x in sub if x.get("passed")),
        }

    return {
        "passed": len(failures) == 0 and len(results) == total,
        "total": total,
        "gold_passed": gold_passed,
        "gold_pass_rate": round(gold_passed / max(1, total), 4),
        "negative_rejected": neg_rejected,
        "negative_rejection_rate": round(neg_rejected / max(1, total), 4),
        "by_track": by_track,
        "failures": failures[:20],
    }


# ---------------------------------------------------------------------------
# Zero-Overlap & Frozen-Benchmark Leakage Auditor
# ---------------------------------------------------------------------------

def _extract_row_user_prompt(row: Mapping[str, Any]) -> str:
    for m in row.get("messages") or []:
        if m.get("role") == "user":
            c = m.get("content")
            if isinstance(c, str):
                return c
            if isinstance(c, list):
                return "\n".join(str(p.get("text") or "") for p in c if isinstance(p, Mapping))
    return ""


def _source_key(row: Mapping[str, Any]) -> str:
    meta = row.get("metadata") if isinstance(row.get("metadata"), Mapping) else {}
    return str(meta.get("oss_source_key") or meta.get("oss_source_file") or meta.get("oss_repo") or "").strip().lower()


def audit_zero_overlap(
    train_rows: Sequence[Mapping[str, Any]],
    eval_rows: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Verify strict train/eval source disjointness AND zero overlap with all frozen evals & existing wave evals."""
    train_ids = {str(r.get("id") or "") for r in train_rows}
    eval_ids = {str(r.get("id") or "") for r in eval_rows}
    id_overlap = sorted(train_ids & eval_ids)

    train_fams = {str(r.get("family") or "").lower() for r in train_rows if r.get("family")}
    eval_fams = {str(r.get("family") or "").lower() for r in eval_rows if r.get("family")}
    fam_overlap = sorted(train_fams & eval_fams)

    train_prompts = {normalize_prompt_fingerprint(_extract_row_user_prompt(r)) for r in train_rows}
    eval_prompts = {normalize_prompt_fingerprint(_extract_row_user_prompt(r)) for r in eval_rows}
    prompt_overlap = sorted(train_prompts & eval_prompts)

    # Strict per-track AND cross-track source-key disjointness between train and eval!
    train_sources_by_track: dict[str, set[str]] = {}
    eval_sources_by_track: dict[str, set[str]] = {}
    all_train_sources: set[str] = set()
    all_eval_sources: set[str] = set()
    for r in train_rows:
        sk = _source_key(r)
        trk = str(r.get("track") or "")
        if sk:
            train_sources_by_track.setdefault(trk, set()).add(sk)
            all_train_sources.add(sk)
    for r in eval_rows:
        sk = _source_key(r)
        trk = str(r.get("track") or "")
        if sk:
            eval_sources_by_track.setdefault(trk, set()).add(sk)
            all_eval_sources.add(sk)

    per_track_source_overlap = {
        trk: sorted(train_sources_by_track.get(trk, set()) & eval_sources_by_track.get(trk, set()))
        for trk in ALL_TRACKS
    }
    cross_track_source_overlap = sorted(all_train_sources & all_eval_sources)

    # Scan ALL frozen benchmark directories + existing wave eval.jsonl files
    frozen_ids: set[str] = set()
    frozen_fams: set[str] = set()
    frozen_prompts: set[str] = set()
    frozen_repos: set[str] = set()
    frozen_files_scanned = 0
    wave_eval_files_scanned = 0

    runs_dir = REPO_ROOT / "runs"
    scan_paths: list[tuple[Path, bool]] = []
    for dname in FROZEN_EVAL_DIRS:
        dp = runs_dir / dname
        if dp.is_dir():
            for fp in sorted(dp.rglob("*.jsonl")):
                scan_paths.append((fp, True))
    for fp in sorted(runs_dir.glob("wave*/eval.jsonl")):
        if fp.parent.name == WAVE_NAME:
            continue
        scan_paths.append((fp, False))

    for fp, is_frozen in scan_paths:
        if is_frozen:
            frozen_files_scanned += 1
        else:
            wave_eval_files_scanned += 1
        try:
            for line in fp.read_text(encoding="utf-8", errors="ignore").splitlines():
                if not line.strip():
                    continue
                rec = json.loads(line)
                rid = str(rec.get("id") or "")
                if rid:
                    frozen_ids.add(rid)
                fam = str(rec.get("family") or (rec.get("task") or {}).get("family") or "").strip().lower()
                if fam:
                    frozen_fams.add(fam)
                up = _extract_row_user_prompt(rec)
                if up:
                    frozen_prompts.add(normalize_prompt_fingerprint(up))
                if is_frozen:
                    m = rec.get("metadata") if isinstance(rec.get("metadata"), Mapping) else {}
                    tm = (rec.get("task") or {}).get("metadata") if isinstance(rec.get("task"), Mapping) else {}
                    tm = tm if isinstance(tm, Mapping) else {}
                    for k in ("oss_repo", "repo", "repository"):
                        v = m.get(k) or tm.get(k)
                        if isinstance(v, str) and v.strip():
                            frozen_repos.add(v.strip().lower())
        except Exception:
            continue

    all_rows = [*train_rows, *eval_rows]
    all_ids = {str(r.get("id") or "") for r in all_rows}
    all_fams = {str(r.get("family") or "").lower() for r in all_rows if r.get("family")}
    all_prompts = {normalize_prompt_fingerprint(_extract_row_user_prompt(r)) for r in all_rows}
    all_bridge_repos = {
        str((r.get("metadata") or {}).get("oss_repo") or "").strip().lower()
        for r in all_rows
        if r.get("track") == TRACK_51E and (r.get("metadata") or {}).get("oss_repo")
    }

    ext_id_overlap = sorted(all_ids & frozen_ids)
    ext_fam_overlap = sorted(all_fams & frozen_fams)
    ext_prompt_overlap = sorted(all_prompts & frozen_prompts)
    frozen_repo_overlap = sorted(all_bridge_repos & frozen_repos)

    unique_sources = sorted(all_train_sources | all_eval_sources)
    zero_leaks = (
        len(id_overlap) == 0
        and len(fam_overlap) == 0
        and len(prompt_overlap) == 0
        and all(len(v) == 0 for v in per_track_source_overlap.values())
        and len(cross_track_source_overlap) == 0
        and len(ext_id_overlap) == 0
        and len(ext_fam_overlap) == 0
        and len(ext_prompt_overlap) == 0
        and len(frozen_repo_overlap) == 0
    )

    return {
        "passed": zero_leaks,
        "zero_leaks": zero_leaks,
        "frozen_jsonl_files_scanned": frozen_files_scanned,
        "existing_wave_eval_files_scanned": wave_eval_files_scanned,
        "total_unique_oss_sources": len(unique_sources),
        "train_unique_oss_sources": len(all_train_sources),
        "eval_unique_oss_sources": len(all_eval_sources),
        "train_eval_id_overlap": id_overlap,
        "train_eval_family_overlap": fam_overlap,
        "train_eval_prompt_overlap": prompt_overlap,
        "train_eval_per_track_source_overlap": per_track_source_overlap,
        "train_eval_cross_track_source_overlap": cross_track_source_overlap,
        "external_id_overlap": ext_id_overlap,
        "external_family_overlap": ext_fam_overlap,
        "external_prompt_overlap": ext_prompt_overlap,
        "frozen_bridge_repo_overlap": frozen_repo_overlap,
    }


# ---------------------------------------------------------------------------
# SFT Hygiene, OPSD `<mechanistic_trace>` Audit & TmlV0Renderer Dry-Run
# ---------------------------------------------------------------------------

def audit_sft_hygiene(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Verify ZERO synthetic `<thinking>` stubs in assistant messages + clean replay filter."""
    from tinker_js.stage17b_unified_rl import _is_clean_replay_row

    bad_thinking: list[str] = []
    bad_replay: list[str] = []
    for r in rows:
        rid = str(r.get("id") or "")
        for m in r.get("messages") or []:
            if m.get("role") != "assistant":
                continue
            c = m.get("content")
            if isinstance(c, list):
                for part in c:
                    if isinstance(part, dict) and part.get("type") == "thinking" and str(part.get("thinking") or "").strip():
                        bad_thinking.append(rid)
                        break
            elif isinstance(c, str) and "<thinking>" in c:
                bad_thinking.append(rid)
                break
        if not _is_clean_replay_row(dict(r)):
            bad_replay.append(rid)

    return {
        "passed": len(bad_thinking) == 0 and len(bad_replay) == 0,
        "total_rows": len(rows),
        "synthetic_thinking_rows": len(bad_thinking),
        "bad_thinking_rows": bad_thinking[:20],
        "bad_replay_rows": bad_replay[:20],
    }


def audit_opsd_hints(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Verify rich `<mechanistic_trace>` OPSD hint generation on 100% of Wave 51 rows."""
    from tinker_js.likelihood_opsd_rl import (
        build_privileged_hint_text,
        detect_repetition_loop,
        is_boilerplate_thinking_stub,
    )
    from tinker_js.spec_to_exec import (
        audit_spec_no_source_leakage,
        build_spec_to_exec_opsd_teacher_messages,
        extract_source_text,
        is_spec_to_exec_row,
        normalize_language,
    )

    mechanistic_ok = 0
    python_code_ast_ok = 0
    python_code_ast_total = 0
    spec_to_exec_oracle_ok = 0
    spec_to_exec_total = 0
    failures: list[str] = []

    py_fence_re = re.compile(r"```python\s*\n(.*?)\n```", re.DOTALL)

    for r in rows:
        rid = str(r.get("id") or "")
        msgs = r.get("messages") or []
        tr = str(r.get("mechanistic_trace") or "").strip()
        if len(tr) < 120:
            failures.append(f"{rid}:short_mechanistic_trace({len(tr)})")
            continue
        if is_boilerplate_thinking_stub(tr):
            failures.append(f"{rid}:boilerplate_trace")
            continue
        if detect_repetition_loop(tr)["is_loop"]:
            failures.append(f"{rid}:repetition_loop_trace")
            continue

        hint = build_privileged_hint_text(msgs, turn_msg_index=len(msgs) - 1, row=r)
        if "<mechanistic_trace>" not in hint or "</mechanistic_trace>" not in hint:
            failures.append(f"{rid}:missing_mechanistic_trace_tag_in_hint")
            continue

        # Ensure `<mechanistic_trace>` does NOT leak into student prompt
        student_text = "\n".join(
            str(m.get("content") or "")
            for m in msgs
            if m.get("role") in ("system", "user") and isinstance(m.get("content"), str)
        )
        if "<mechanistic_trace>" in student_text or "<source_oracle>" in student_text:
            failures.append(f"{rid}:hint_leaked_into_student_prompt")
            continue

        if r.get("track") != TRACK_51E:
            python_code_ast_total += 1
            py_blocks = [m.group(1).strip() for m in py_fence_re.finditer(tr) if m.group(1).strip()]
            if not py_blocks:
                failures.append(f"{rid}:missing_python_code_block_in_mechanistic_trace")
                continue
            ast_err = None
            for blk in py_blocks:
                try:
                    tree = ast.parse(blk)
                    if not tree.body:
                        ast_err = "empty_ast_body"
                        break
                except SyntaxError as exc:
                    ast_err = f"{exc.msg}@line{exc.lineno}"
                    break
            if ast_err is not None:
                failures.append(f"{rid}:invalid_python_code_block({ast_err})")
                continue
            python_code_ast_ok += 1

        mechanistic_ok += 1

        if r.get("track") == TRACK_51E:
            spec_to_exec_total += 1
            if not is_spec_to_exec_row(r):
                failures.append(f"{rid}:not_marked_spec_to_exec")
                continue
            task = r.get("task") or {}
            src = extract_source_text(task)
            lang = normalize_language(r)
            leak = audit_spec_no_source_leakage(student_text, src, language=lang)
            if not leak.get("passed"):
                failures.append(f"{rid}:spec_source_leak({leak.get('violations')})")
                continue
            prefix = [m for m in msgs if m.get("role") in ("system", "tool_declare", "user")]
            t_msgs = build_spec_to_exec_opsd_teacher_messages(prefix, task, reference_trace=tr)
            t_user = next((str(m.get("content") or "") for m in t_msgs if m.get("role") == "user"), "")
            if "<source_oracle>" in t_user and "<hidden_source" in t_user:
                spec_to_exec_oracle_ok += 1
            else:
                failures.append(f"{rid}:missing_spec_to_exec_source_oracle")

    passed = (
        len(failures) == 0
        and mechanistic_ok == len(rows)
        and python_code_ast_ok == python_code_ast_total
        and spec_to_exec_oracle_ok == spec_to_exec_total
    )
    return {
        "passed": passed,
        "total_rows": len(rows),
        "mechanistic_trace_ok": mechanistic_ok,
        "python_code_ast_total": python_code_ast_total,
        "python_code_ast_ok": python_code_ast_ok,
        "spec_to_exec_total": spec_to_exec_total,
        "spec_to_exec_oracle_ok": spec_to_exec_oracle_ok,
        "failures": failures[:20],
    }


def run_tml_v0_dry_run(
    train_rows: Sequence[Mapping[str, Any]],
    eval_rows: Sequence[Mapping[str, Any]],
    *,
    model: str = DEFAULT_MODEL,
) -> dict[str, Any]:
    """Run real TmlV0Renderer 65K tokenization dry-run across train & eval."""
    from tinker_cookbook import model_info
    from tinker_cookbook.renderers import get_renderer
    from tinker_cookbook.tokenizer_utils import get_tokenizer

    tokenizer = get_tokenizer(model)
    rname = model_info.get_recommended_renderer_name(model)
    renderer = get_renderer(rname, tokenizer)

    splits_out: dict[str, Any] = {}
    overall_max = 0
    all_ok = True

    for label, rows in (("train", train_rows), ("eval", eval_rows)):
        lens: list[int] = []
        failures: list[dict[str, Any]] = []
        for r in rows:
            rid = str(r.get("id") or "")
            msgs = list(r.get("messages") or [])
            try:
                mi, _w = renderer.build_supervised_example(msgs)
                toks = int(mi.length)
                lens.append(toks)
                if toks > overall_max:
                    overall_max = toks
                if toks > MAX_CTX_TOKENS:
                    failures.append({"id": rid, "error": f"over_max_ctx:{toks}"})
            except Exception as exc:
                failures.append({"id": rid, "error": f"{type(exc).__name__}:{exc}"})
        lens_sorted = sorted(lens)
        if failures:
            all_ok = False
        splits_out[label] = {
            "rows": len(rows),
            "ok": len(rows) - len(failures),
            "failed": len(failures),
            "min_tokens": lens_sorted[0] if lens_sorted else 0,
            "median_tokens": lens_sorted[len(lens_sorted) // 2] if lens_sorted else 0,
            "p95_tokens": lens_sorted[int(len(lens_sorted) * 0.95)] if lens_sorted else 0,
            "max_tokens": lens_sorted[-1] if lens_sorted else 0,
            "sample_failures": failures[:10],
        }

    return {
        "model": model,
        "renderer": rname,
        "max_ctx": MAX_CTX_TOKENS,
        "splits": splits_out,
        "overall_max_tokens": overall_max,
        "synthetic_thinking_rows": 0,
        "passed": all_ok and overall_max <= MAX_CTX_TOKENS,
    }


def make_single_turn_row(
    *,
    row_id: str,
    family: str,
    track: str,
    split: str,
    problem_prompt: str,
    expected: Any,
    mechanistic_trace: str,
    oss_repo: str,
    oss_source_file: str,
    oss_source_key: str,
    oss_license: str,
    category: str,
    atol: float = 1e-4,
    rtol: float = 1e-4,
    unordered_keys: Sequence[str] = (),
    case_insensitive_keys: Sequence[str] = (),
    extra_metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Construct a clean, actions-only single-turn Wave 51 row with rich OPSD `mechanistic_trace`."""
    gold_text = "```json\n" + json_compact(expected) + "\n```"
    messages = [
        {"role": "system", "content": CODE_AS_REASONING_SYSTEM_PROMPT},
        {"role": "user", "content": problem_prompt.strip()},
        {"role": "assistant", "content": gold_text},
    ]
    meta: dict[str, Any] = {
        "realOss": True,
        "real_oss": True,
        "oss_repo": oss_repo,
        "oss_source_file": oss_source_file,
        "oss_source_key": oss_source_key,
        "oss_license": oss_license,
        "category": category,
        "wave": WAVE_NAME,
        "track": track,
        "split": split,
        "codeAsReasoningStep": True,
        "syntheticThinking": False,
    }
    if extra_metadata:
        meta.update(dict(extra_metadata))

    return {
        "schema": SCHEMA_NAME,
        "id": row_id,
        "family": family,
        "wave": WAVE_NAME,
        "track": track,
        "split": split,
        "language": "reasoning_code",
        "messages": messages,
        "mechanistic_trace": mechanistic_trace.strip(),
        "verifier": {
            "kind": VERIFIER_KIND_SEMANTIC,
            "expected": expected,
            "atol": float(atol),
            "rtol": float(rtol),
            "unordered_keys": list(unordered_keys),
            "case_insensitive_keys": list(case_insensitive_keys),
        },
        "metadata": meta,
    }
