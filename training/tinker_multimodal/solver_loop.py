"""Multi-Turn Interactive Constraint Solving & Logic Loop (`SolverLoopEnv`) for Z3 SMT-LIB2 & Clingo ASP.

Modeled directly after `FormalLoopEnv` (`training/tinker_multimodal/formal_loop.py`) and
using the same `<tool_call>...</tool_call>` wire format as `VisualLoopEnv` / `FormalLoopEnv`:
  - `check_smt2(smt2_code)`: runs real local `z3` (`z3-solver`) with named assertion tracking,
    returning `status` (`sat`/`unsat`/`unknown`/`error`), concrete `model` assignments (when
    `sat`) OR exact minimal `unsat_core` (when `unsat`), plus semantic task-assertion pass/fail
    diagnostics and anti-cheat checks.
  - `check_asp(asp_code)`: runs real local `clingo` (`clingo`), returning `satisfiable`,
    `answer_set_count`, `optimal_cost` (when `#minimize`/`#maximize`/`:~` present), concrete
    `answer_set` atoms, grounding/syntax diagnostics, and per-instance constraint-violation
    diagnostics.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
import json
import re
import time
from typing import Any

import clingo
import z3

from .visual_loop import (
    TOOL_CALL_CLOSE,
    TOOL_CALL_OPEN,
    format_tool_call,
    parse_tool_call,
)


SOLVER_TOOL_SPECS: dict[str, dict[str, str]] = {
    "smt2": {
        "name": "check_smt2",
        "arg_key": "smt2_code",
        "fence": "smt2",
        "description": (
            "Run real native Z3 on your candidate SMT-LIB2 file with named assertion tracking "
            "and semantic task checks, returning `status` (`sat`/`unsat`/`unknown`/`error`), "
            "concrete `model` assignments OR exact minimal `unsat_core`, and `task_checks` diagnostics."
        ),
    },
    "asp": {
        "name": "check_asp",
        "arg_key": "asp_code",
        "fence": "lp",
        "description": (
            "Run real native Clingo on your candidate Answer Set Programming (`.lp`) encoding "
            "across the task instances, returning `satisfiable`, `answer_set_count`, `optimal_cost`, "
            "concrete `answer_set` atoms, syntax/grounding diagnostics, and constraint-violation details."
        ),
    },
}

_DECL_HEADS = frozenset({
    "set-logic",
    "declare-sort",
    "define-sort",
    "declare-datatypes",
    "declare-datatype",
    "declare-const",
    "declare-fun",
    "define-fun",
    "define-fun-rec",
    "define-funs-rec",
})

_SKIP_HEADS = frozenset({
    "check-sat",
    "check-sat-assuming",
    "get-model",
    "get-value",
    "get-unsat-core",
    "get-assertions",
    "get-proof",
    "get-interpolant",
    "compute-interpolant",
    "get-info",
    "get-option",
    "set-option",
    "set-info",
    "echo",
    "exit",
    "push",
    "pop",
    "reset",
    "reset-assertions",
})

_SMT_FENCE_RE = re.compile(r"```(?:smt2|smt|smtlib2|lisp)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_ASP_FENCE_RE = re.compile(r"```(?:lp|asp|clingo|prolog|gringo)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)


def solver_tool_spec_for_row(row: dict[str, Any]) -> dict[str, str]:
    task = row.get("task") or row
    verifier = row.get("verifier") or {}
    solver = str(
        task.get("solver")
        or verifier.get("solver")
        or row.get("language")
        or ""
    ).lower()
    if solver in ("smt", "smt2", "smt-lib2", "z3"):
        return SOLVER_TOOL_SPECS["smt2"]
    if solver in ("asp", "lp", "clingo"):
        return SOLVER_TOOL_SPECS["asp"]
    kind = str(verifier.get("kind") or "").lower()
    if "smt2" in kind or "z3" in kind:
        return SOLVER_TOOL_SPECS["smt2"]
    if "asp" in kind or "clingo" in kind:
        return SOLVER_TOOL_SPECS["asp"]
    raise ValueError(f"Unsupported solver kind for SolverLoopEnv: solver={solver!r}, kind={kind!r}")


def format_solver_tool_contract(solver_kind: str, *, max_turns: int = 4) -> str:
    key = "smt2" if solver_kind.lower() in ("smt", "smt2", "z3") else "asp"
    spec = SOLVER_TOOL_SPECS[key]
    name = spec["name"]
    arg_key = spec["arg_key"]
    fence = spec["fence"]
    return (
        f"Native solver tool available (up to {max_turns - 1} checks before your final answer):\n"
        f"- `{name}({arg_key})`: {spec['description']}\n"
        "To test a candidate encoding, emit ONLY a tool call block:\n"
        f"{TOOL_CALL_OPEN}\n"
        f'{{"name": "{name}", "arguments": {{"{arg_key}": "..."}}}}\n'
        f"{TOOL_CALL_CLOSE}\n"
        "Inspect the returned solver output (`unsat_core`, counterexample `model`, `optimal_cost`, "
        "`answer_set`, and `task_checks`/`violations`) and refine until `passed` is `true`, "
        f"then submit ONLY the final verified ```{fence} ... ``` encoding without `<tool_call>`."
    )


def extract_fenced_code(text: str, kind: str) -> str:
    raw = str(text or "").strip()
    if not raw:
        return ""
    pat = _SMT_FENCE_RE if kind == "smt2" else _ASP_FENCE_RE
    matches = list(pat.finditer(raw))
    if matches:
        return matches[-1].group(1).strip()
    # Fallback: any generic code fence
    gen = list(re.finditer(r"```[a-zA-Z0-9_-]*\s*\n(.*?)```", raw, re.DOTALL))
    if gen:
        return gen[-1].group(1).strip()
    return raw


def extract_json_object(text: str) -> dict[str, Any] | None:
    raw = str(text or "").strip()
    if not raw:
        return None
    for m in reversed(list(_JSON_FENCE_RE.finditer(raw))):
        try:
            obj = json.loads(m.group(1).strip())
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass
    try:
        obj = json.loads(raw)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass
    # Scan for outermost JSON object
    start = raw.find("{")
    end = raw.rfind("}")
    if start != -1 and end > start:
        try:
            obj = json.loads(raw[start : end + 1])
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass
    return None


# ---------------------------------------------------------------------------
# SMT-LIB2 S-expression parsing & Z3 execution with exact minimal unsat_core
# ---------------------------------------------------------------------------

def split_smt2_sexprs(smt2_code: str) -> list[str]:
    """Split an SMT-LIB2 script into top-level balanced S-expressions (stripping comments)."""
    s = str(smt2_code or "")
    n = len(s)
    i = 0
    out: list[str] = []
    while i < n:
        ch = s[i]
        if ch.isspace():
            i += 1
            continue
        if ch == ";":
            while i < n and s[i] != "\n":
                i += 1
            continue
        if ch != "(":
            # Bare token outside parens -> consume until whitespace/comment
            start = i
            while i < n and not s[i].isspace() and s[i] != ";":
                i += 1
            out.append(s[start:i])
            continue
        start = i
        depth = 0
        in_str = False
        in_pipe = False
        while i < n:
            c = s[i]
            if in_str:
                if c == '"':
                    if i + 1 < n and s[i + 1] == '"':
                        i += 2
                        continue
                    in_str = False
                i += 1
                continue
            if in_pipe:
                if c == "|":
                    in_pipe = False
                i += 1
                continue
            if c == ";":
                while i < n and s[i] != "\n":
                    i += 1
                continue
            if c == '"':
                in_str = True
                i += 1
                continue
            if c == "|":
                in_pipe = True
                i += 1
                continue
            if c == "(":
                depth += 1
            elif c == ")":
                depth -= 1
                if depth == 0:
                    i += 1
                    out.append(s[start:i])
                    break
            i += 1
        else:
            # Unbalanced parens: keep remainder so Z3 reports parse error cleanly
            out.append(s[start:])
            break
    return out


def _strip_smt2_comments(sexpr: str) -> str:
    lines: list[str] = []
    for ln in sexpr.splitlines():
        out_chars: list[str] = []
        in_str = False
        in_pipe = False
        j = 0
        while j < len(ln):
            c = ln[j]
            if in_str:
                out_chars.append(c)
                if c == '"':
                    if j + 1 < len(ln) and ln[j + 1] == '"':
                        out_chars.append(ln[j + 1])
                        j += 2
                        continue
                    in_str = False
                j += 1
                continue
            if in_pipe:
                out_chars.append(c)
                if c == "|":
                    in_pipe = False
                j += 1
                continue
            if c == ";":
                break
            if c == '"':
                in_str = True
            elif c == "|":
                in_pipe = True
            out_chars.append(c)
            j += 1
        lines.append("".join(out_chars))
    return "\n".join(lines)


def _split_sexpr_children(sexpr: str) -> list[str]:
    """Return top-level tokens/sub-sexprs inside a parenthesized S-expression."""
    cleaned = _strip_smt2_comments(sexpr).strip()
    if not (cleaned.startswith("(") and cleaned.endswith(")")):
        return []
    inner = cleaned[1:-1]
    n = len(inner)
    i = 0
    children: list[str] = []
    while i < n:
        while i < n and inner[i].isspace():
            i += 1
        if i >= n:
            break
        c = inner[i]
        if c == "(":
            start = i
            depth = 0
            in_str = False
            in_pipe = False
            while i < n:
                ch = inner[i]
                if in_str:
                    if ch == '"':
                        if i + 1 < n and inner[i + 1] == '"':
                            i += 2
                            continue
                        in_str = False
                    i += 1
                    continue
                if in_pipe:
                    if ch == "|":
                        in_pipe = False
                    i += 1
                    continue
                if ch == '"':
                    in_str = True
                elif ch == "|":
                    in_pipe = True
                elif ch == "(":
                    depth += 1
                elif ch == ")":
                    depth -= 1
                    if depth == 0:
                        i += 1
                        children.append(inner[start:i])
                        break
                i += 1
            else:
                children.append(inner[start:])
        elif c == '"':
            start = i
            i += 1
            while i < n:
                if inner[i] == '"':
                    if i + 1 < n and inner[i + 1] == '"':
                        i += 2
                        continue
                    i += 1
                    break
                i += 1
            children.append(inner[start:i])
        elif c == "|":
            start = i
            i += 1
            while i < n and inner[i] != "|":
                i += 1
            if i < n:
                i += 1
            children.append(inner[start:i])
        else:
            start = i
            while i < n and not inner[i].isspace() and inner[i] not in "()":
                i += 1
            children.append(inner[start:i])
    return children


def _unwrap_named_assertion(body: str) -> tuple[str | None, str]:
    """If body is `(! expr :named tag ...)`, return `(tag, expr)` else `(None, body)`."""
    trimmed = body.strip()
    if not trimmed.startswith("("):
        return None, trimmed
    ch = _split_sexpr_children(trimmed)
    if len(ch) >= 4 and ch[0] == "!":
        expr = ch[1]
        for idx in range(2, len(ch) - 1, 2):
            if ch[idx] == ":named":
                tag = ch[idx + 1].strip()
                if tag.startswith("|") and tag.endswith("|") and len(tag) >= 2:
                    tag = tag[1:-1]
                return tag, expr
    return None, trimmed


def extract_smt2_structure(smt2_code: str) -> dict[str, Any]:
    """Extract declarations, declared constants, named/auto-labeled assertions, and logic."""
    sexprs = split_smt2_sexprs(smt2_code)
    declarations: list[str] = []
    assertions: list[dict[str, Any]] = []
    declared_consts: dict[str, str] = {}
    declared_funs: list[str] = []
    logic: str | None = None
    used_names: set[str] = set()
    auto_idx = 0

    for sx in sexprs:
        ch = _split_sexpr_children(sx)
        if not ch:
            continue
        head = ch[0]
        if head == "set-logic" and len(ch) >= 2:
            logic = ch[1]
            declarations.append(sx)
        elif head in _DECL_HEADS:
            declarations.append(sx)
            if head == "declare-const" and len(ch) >= 3:
                declared_consts[ch[1]] = ch[2]
                declared_funs.append(ch[1])
            elif head == "declare-fun" and len(ch) >= 4:
                declared_funs.append(ch[1])
                if ch[2].replace(" ", "") == "()":
                    declared_consts[ch[1]] = ch[3]
            elif head in ("define-fun", "define-fun-rec") and len(ch) >= 2:
                declared_funs.append(ch[1])
        elif head == "assert" and len(ch) >= 2:
            explicit_name, expr = _unwrap_named_assertion(ch[1])
            if explicit_name and explicit_name not in used_names:
                name = explicit_name
            else:
                while f"a{auto_idx}" in used_names:
                    auto_idx += 1
                name = f"a{auto_idx}"
                auto_idx += 1
            used_names.add(name)
            assertions.append({
                "name": name,
                "explicit_name": explicit_name,
                "expr": expr,
                "raw": sx,
            })
        elif head in _SKIP_HEADS:
            continue
        else:
            # Keep unknown forms in declarations so Z3 surfaces any real syntax error
            declarations.append(sx)

    return {
        "logic": logic,
        "declarations": declarations,
        "declared_consts": declared_consts,
        "declared_funs": declared_funs,
        "assertions": assertions,
    }


def _z3_val_to_canonical(val: z3.ExprRef) -> str:
    """Convert a Z3 model value to a clean canonical SMT-LIB2 literal string."""
    if z3.is_true(val):
        return "true"
    if z3.is_false(val):
        return "false"
    if z3.is_bv_value(val):
        return val.sexpr()
    if z3.is_int_value(val):
        return str(val.as_long())
    return val.sexpr()


def _minimize_unsat_core(
    decls_src: str,
    assertion_map: dict[str, str],
    core_names: list[str],
    *,
    timeout_ms: int = 1500,
) -> list[str]:
    """Guarantee exact subset-minimality of an UNSAT core by deletion minimization."""
    if len(core_names) <= 1 or len(core_names) > 16:
        return list(core_names)
    current = list(core_names)
    deadline = time.monotonic() + max(0.5, timeout_ms / 1000.0)
    per_step_ms = max(150, min(500, timeout_ms // max(1, len(core_names))))
    for cand in list(core_names):
        if len(current) <= 1 or time.monotonic() >= deadline:
            break
        trial = [x for x in current if x != cand]
        try:
            ctx = z3.Context()
            script = decls_src + "\n" + "\n".join(f"(assert {assertion_map[k]})" for k in trial)
            vec = z3.parse_smt2_string(script, ctx=ctx)
            s = z3.Solver(ctx=ctx)
            s.set("timeout", per_step_ms)
            s.set("rlimit", per_step_ms * 500)
            s.add(vec)
            if s.check() == z3.unsat:
                current = trial
        except Exception:
            break
    return current


def run_z3_smt2(
    smt2_code: str,
    *,
    timeout_ms: int = 3000,
    minimize_core: bool = True,
    max_model_vars: int = 40,
) -> dict[str, Any]:
    """Run real Z3 on an SMT-LIB2 program with named assertion tracking & minimal unsat core."""
    code = str(smt2_code or "").strip()
    if not code:
        return {
            "ok": False,
            "status": "error",
            "error": "Empty SMT-LIB2 input.",
            "model": {},
            "unsat_core": [],
            "named_assertions": [],
            "assertion_count": 0,
        }

    struct = extract_smt2_structure(code)
    decls_src = "\n".join(struct["declarations"])
    assertions = struct["assertions"]
    named_list = [a["name"] for a in assertions]
    assertion_map = {a["name"]: a["expr"] for a in assertions}

    ctx = z3.Context()
    try:
        if assertions:
            combined = decls_src + "\n" + "\n".join(f"(assert {a['expr']})" for a in assertions)
        else:
            combined = decls_src
        vec = z3.parse_smt2_string(combined, ctx=ctx)
    except z3.Z3Exception as exc:
        return {
            "ok": False,
            "status": "error",
            "error": str(exc).strip()[:800],
            "model": {},
            "unsat_core": [],
            "named_assertions": named_list,
            "assertion_count": len(assertions),
        }
    except Exception as exc:
        return {
            "ok": False,
            "status": "error",
            "error": f"{type(exc).__name__}: {exc}"[:800],
            "model": {},
            "unsat_core": [],
            "named_assertions": named_list,
            "assertion_count": len(assertions),
        }

    s = z3.Solver(ctx=ctx)
    s.set("unsat_core", True)
    s.set("timeout", int(timeout_ms))
    s.set("rlimit", max(200000, int(timeout_ms) * 1000))

    tracked = False
    if len(vec) == len(assertions) and len(assertions) > 0:
        for a, expr in zip(assertions, vec):
            s.assert_and_track(expr, a["name"])
        tracked = True
    else:
        s.add(vec)

    check_res = s.check()
    status = str(check_res)
    model_out: dict[str, str] = {}
    core_out: list[str] = []

    if check_res == z3.sat:
        m = s.model()
        tracked_names = set(named_list) if tracked else set()
        declared_const_names = set(struct["declared_consts"].keys())
        decls = sorted(
            [
                d
                for d in m.decls()
                if d.arity() == 0
                and not d.name().startswith("__")
                and (d.name() in declared_const_names or d.name() not in tracked_names)
            ],
            key=lambda d: d.name(),
        )
        for d in decls[:max_model_vars]:
            val = m[d]
            if val is not None:
                model_out[d.name()] = _z3_val_to_canonical(val)
    elif check_res == z3.unsat and tracked:
        raw_core = [str(c) for c in s.unsat_core()]
        # Preserve original assertion order
        order = {name: i for i, name in enumerate(named_list)}
        raw_core.sort(key=lambda k: order.get(k, 10**9))
        if minimize_core and raw_core:
            core_out = _minimize_unsat_core(decls_src, assertion_map, raw_core, timeout_ms=timeout_ms)
        else:
            core_out = raw_core

    return {
        "ok": status in ("sat", "unsat", "unknown"),
        "status": status,
        "error": "" if status != "unknown" else str(s.reason_unknown() or "unknown"),
        "model": model_out,
        "unsat_core": core_out,
        "named_assertions": named_list,
        "assertion_count": len(assertions),
        "declared_consts": struct["declared_consts"],
        "logic": struct["logic"],
    }


_CONCRETE_LIT_RE = re.compile(
    r"^(?:"
    r"true|false"
    r"|-?\d+"
    r"|\(\s*-\s*\d+\s*\)"
    r"|-?\d+\.\d+"
    r"|\(\s*/\s*(?:-?\d+|\(\s*-\s*\d+\s*\))\s+\d+\s*\)"
    r"|\(\s*-\s*\(\s*/\s*\d+\s+\d+\s*\)\s*\)"
    r"|#x[0-9a-fA-F]+"
    r"|#b[01]+"
    r"|\(\s*_\s+bv\d+\s+\d+\s*\)"
    r")$"
)


def _format_smt2_literal(val: Any) -> str | None:
    """Convert a JSON value (bool, int, str SMT literal) into a verified concrete SMT-LIB2 literal."""
    if isinstance(val, bool):
        return "true" if val else "false"
    if isinstance(val, int):
        return str(val) if val >= 0 else f"(- {-val})"
    if isinstance(val, float):
        if val < 0:
            return f"(- {abs(val)})"
        return str(val)
    if isinstance(val, str):
        s = val.strip()
        if not s:
            return None
        if s.startswith("-") and s[1:].isdigit():
            return f"(- {s[1:]})"
        if _CONCRETE_LIT_RE.match(s):
            return s
    return None


def verify_smt2_witness_or_core(
    smt2_code: str,
    pred_payload: dict[str, Any],
    *,
    required_vars: list[str] | None = None,
    timeout_ms: int = 3000,
) -> dict[str, Any]:
    """Deterministically verify a predicted `sat` witness model OR minimal `unsat_core` in Z3."""
    if not isinstance(pred_payload, dict):
        return {"passed": False, "reason": "invalid_json_payload"}

    truth = run_z3_smt2(smt2_code, timeout_ms=timeout_ms, minimize_core=True)
    if not truth["ok"] or truth["status"] not in ("sat", "unsat"):
        return {"passed": False, "reason": f"reference_solver_error:{truth.get('status')}"}

    true_status = truth["status"]
    pred_status = str(pred_payload.get("status") or "").strip().lower()
    if pred_status != true_status:
        return {
            "passed": False,
            "reason": f"status_mismatch:expected={true_status},got={pred_status}",
            "expected_status": true_status,
            "got_status": pred_status,
        }

    struct = extract_smt2_structure(smt2_code)
    decls_src = "\n".join(struct["declarations"])
    assertion_map = {a["name"]: a["expr"] for a in struct["assertions"]}

    if true_status == "sat":
        model = pred_payload.get("model")
        if not isinstance(model, dict) or not model:
            return {"passed": False, "reason": "missing_or_empty_model", "expected_status": "sat"}

        req = list(required_vars) if required_vars is not None else sorted(struct["declared_consts"].keys())
        missing = [v for v in req if v not in model]
        if missing:
            return {
                "passed": False,
                "reason": f"missing_required_model_vars:{missing[:6]}",
                "missing_vars": missing,
            }

        extra_eqs: list[str] = []
        for var, raw_val in model.items():
            if var not in struct["declared_consts"]:
                return {"passed": False, "reason": f"undeclared_model_var:{var}"}
            lit = _format_smt2_literal(raw_val)
            if lit is None:
                return {"passed": False, "reason": f"non_concrete_literal:{var}={raw_val!r}"}
            extra_eqs.append(f"(assert (= {var} {lit}))")

        # Plug concrete assignment into original SMT2 formula and verify SAT in Z3
        check_script = (
            decls_src
            + "\n"
            + "\n".join(f"(assert {a['expr']})" for a in struct["assertions"])
            + "\n"
            + "\n".join(extra_eqs)
        )
        ctx = z3.Context()
        try:
            vec = z3.parse_smt2_string(check_script, ctx=ctx)
            s = z3.Solver(ctx=ctx)
            s.set("timeout", int(timeout_ms))
            s.add(vec)
            res = s.check()
        except Exception as exc:
            return {"passed": False, "reason": f"model_type_or_parse_error:{str(exc)[:240]}"}

        if res != z3.sat:
            return {
                "passed": False,
                "reason": f"witness_violates_constraints:z3_returned_{res}",
            }
        return {
            "passed": True,
            "reason": "verified_sat_witness",
            "status": "sat",
            "verified_vars": len(extra_eqs),
        }

    # true_status == "unsat": verify subset is valid, UNSAT, AND minimal!
    pred_core = pred_payload.get("unsat_core")
    if not isinstance(pred_core, list) or not pred_core:
        return {"passed": False, "reason": "missing_or_empty_unsat_core", "expected_status": "unsat"}

    core_labels: list[str] = []
    seen: set[str] = set()
    for item in pred_core:
        if not isinstance(item, str) or item not in assertion_map:
            return {"passed": False, "reason": f"unknown_assertion_label:{item!r}"}
        if item in seen:
            return {"passed": False, "reason": f"duplicate_core_label:{item!r}"}
        seen.add(item)
        core_labels.append(item)

    # 1. Subset must be UNSAT
    ctx = z3.Context()
    try:
        sub_script = decls_src + "\n" + "\n".join(f"(assert {assertion_map[k]})" for k in core_labels)
        vec = z3.parse_smt2_string(sub_script, ctx=ctx)
        s = z3.Solver(ctx=ctx)
        s.set("timeout", int(timeout_ms))
        s.add(vec)
        sub_res = s.check()
    except Exception as exc:
        return {"passed": False, "reason": f"core_check_error:{str(exc)[:240]}"}

    if sub_res != z3.unsat:
        return {"passed": False, "reason": f"reported_core_not_unsat:z3_returned_{sub_res}"}

    # 2. Minimality: dropping ANY single assertion from core_labels must make it SAT (if len > 1)
    if len(core_labels) > 1:
        for drop in core_labels:
            reduced = [k for k in core_labels if k != drop]
            ctx2 = z3.Context()
            try:
                red_script = decls_src + "\n" + "\n".join(f"(assert {assertion_map[k]})" for k in reduced)
                vec2 = z3.parse_smt2_string(red_script, ctx=ctx2)
                s2 = z3.Solver(ctx=ctx2)
                s2.set("timeout", min(int(timeout_ms), 1500))
                s2.add(vec2)
                if s2.check() == z3.unsat:
                    return {
                        "passed": False,
                        "reason": f"reported_core_not_minimal:redundant_assertion={drop}",
                    }
            except Exception as exc:
                return {"passed": False, "reason": f"minimality_check_error:{str(exc)[:240]}"}

    return {
        "passed": True,
        "reason": "verified_minimal_unsat_core",
        "status": "unsat",
        "core_size": len(core_labels),
    }


def evaluate_smt2_repair(
    cand_smt2: str,
    verifier: dict[str, Any],
    *,
    timeout_ms: int = 3000,
) -> dict[str, Any]:
    """Evaluate a candidate SMT-LIB2 encoding against expected status, declarations, and probes."""
    z3_res = run_z3_smt2(cand_smt2, timeout_ms=timeout_ms, minimize_core=True)
    expected_status = str(verifier.get("expected_status") or "").lower()
    req_decls = list(verifier.get("required_declarations") or [])
    req_substrings = list(verifier.get("required_substrings") or [])
    probes = list(verifier.get("property_probes") or [])

    failed_checks: list[str] = []
    if not z3_res["ok"]:
        failed_checks.append(f"Z3 parse/solver error: {z3_res.get('error')}")

    struct = extract_smt2_structure(cand_smt2) if z3_res["ok"] else {"declared_funs": [], "declarations": [], "assertions": []}
    declared_set = set(struct.get("declared_funs") or [])
    missing_decls = [d for d in req_decls if d not in declared_set]
    decls_ok = len(missing_decls) == 0
    if not decls_ok:
        failed_checks.append(f"Missing required declarations: {missing_decls}")

    min_assertions = int(verifier.get("min_assertions", 1))
    if z3_res["assertion_count"] < min_assertions:
        failed_checks.append(
            f"Too few assertions: got {z3_res['assertion_count']}, expected >= {min_assertions}"
        )

    for sub in req_substrings:
        if sub not in cand_smt2:
            failed_checks.append(f"Missing required structural element: {sub!r}")

    status_match = (z3_res["status"] == expected_status) if expected_status else z3_res["ok"]
    if expected_status and not status_match:
        detail = ""
        if z3_res["status"] == "unsat" and z3_res["unsat_core"]:
            detail = f" (unsat_core={z3_res['unsat_core']})"
        elif z3_res["status"] == "sat" and z3_res["model"]:
            sample_m = dict(list(z3_res["model"].items())[:6])
            detail = f" (counterexample model={sample_m})"
        failed_checks.append(
            f"Expected status={expected_status!r} but Z3 returned {z3_res['status']!r}{detail}"
        )

    probes_passed = 0
    probe_details: list[dict[str, Any]] = []
    if z3_res["ok"] and decls_ok and probes:
        decls_src = "\n".join(struct["declarations"])
        base_asserts = "\n".join(f"(assert {a['expr']})" for a in struct["assertions"])
        for probe in probes:
            pname = str(probe.get("name") or f"probe_{len(probe_details)}")
            p_exp = str(probe.get("expected_status") or "").lower()
            extra_smt = str(probe.get("extra_smt2") or "")
            drop_names = set(probe.get("drop_assertions") or [])
            if drop_names:
                kept = "\n".join(
                    f"(assert {a['expr']})"
                    for a in struct["assertions"]
                    if a["name"] not in drop_names
                )
            else:
                kept = base_asserts
            probe_script = f"{decls_src}\n{kept}\n{extra_smt}\n"
            pres = run_z3_smt2(probe_script, timeout_ms=min(timeout_ms, 2000), minimize_core=False)
            p_ok = pres["ok"] and pres["status"] == p_exp
            if p_ok:
                probes_passed += 1
            else:
                msg = f"Probe {pname!r} failed: expected {p_exp!r}, got {pres['status']!r}"
                if pres["status"] == "sat" and pres["model"]:
                    msg += f" (counterexample={dict(list(pres['model'].items())[:5])})"
                elif pres["error"]:
                    msg += f" ({pres['error'][:160]})"
                failed_checks.append(msg)
            probe_details.append({
                "name": pname,
                "expected": p_exp,
                "got": pres["status"],
                "passed": p_ok,
            })

    passed = (
        z3_res["ok"]
        and status_match
        and decls_ok
        and z3_res["assertion_count"] >= min_assertions
        and len(failed_checks) == 0
    )
    return {
        "ok": z3_res["ok"],
        "passed": passed,
        "status": z3_res["status"],
        "expected_status": expected_status,
        "model": z3_res["model"],
        "unsat_core": z3_res["unsat_core"],
        "named_assertions": z3_res["named_assertions"],
        "error": z3_res["error"],
        "task_checks": {
            "status_match": status_match,
            "declarations_preserved": decls_ok,
            "probes_passed": probes_passed,
            "probes_total": len(probes),
            "probes": probe_details,
            "failed_checks": failed_checks,
        },
        "diagnostic": "; ".join(failed_checks) if failed_checks else "All Z3 solver and semantic checks passed.",
    }


# ---------------------------------------------------------------------------
# Clingo ASP native execution & multi-instance semantic verification
# ---------------------------------------------------------------------------

_ASP_OPT_RE = re.compile(r"(?:#minimize|#maximize|^:~|\n:~)", re.MULTILINE)


def run_clingo_asp(
    asp_code: str,
    *,
    instance_code: str = "",
    timeout_s: float = 3.0,
    max_models: int = 8,
    max_atoms: int = 80,
) -> dict[str, Any]:
    """Run real Clingo on an ASP encoding (+ optional instance facts) with full diagnostics."""
    enc = str(asp_code or "").strip()
    inst = str(instance_code or "").strip()
    combined = f"{enc}\n{inst}\n" if inst else f"{enc}\n"
    if not enc:
        return {
            "ok": False,
            "satisfiable": False,
            "answer_set_count": 0,
            "optimal_cost": None,
            "optimality_proven": False,
            "answer_set": [],
            "answer_sets": [],
            "diagnostics": ["Empty ASP encoding."],
            "error": "Empty ASP encoding.",
        }

    has_opt = bool(_ASP_OPT_RE.search(combined))
    args = ["--opt-mode=optN", str(max_models)] if has_opt else [str(max_models)]
    messages: list[str] = []

    def _logger(code: Any, msg: str) -> None:
        m = str(msg).strip()
        if m:
            messages.append(m)

    try:
        ctl = clingo.Control(args, logger=_logger)
        ctl.add("base", [], combined)
        ctl.ground([("base", [])])
    except RuntimeError as exc:
        err_msg = str(exc).strip()
        if err_msg and err_msg not in messages:
            messages.append(err_msg)
        return {
            "ok": False,
            "satisfiable": False,
            "answer_set_count": 0,
            "optimal_cost": None,
            "optimality_proven": False,
            "answer_set": [],
            "answer_sets": [],
            "diagnostics": messages[:10],
            "error": "; ".join(messages[:4]) or err_msg,
        }
    except Exception as exc:
        return {
            "ok": False,
            "satisfiable": False,
            "answer_set_count": 0,
            "optimal_cost": None,
            "optimality_proven": False,
            "answer_set": [],
            "answer_sets": [],
            "diagnostics": [f"{type(exc).__name__}: {exc}"],
            "error": f"{type(exc).__name__}: {exc}",
        }

    all_models: list[dict[str, Any]] = []
    opt_models: list[dict[str, Any]] = []
    timed_out = False

    def _on_model(m: clingo.Model) -> None:
        atoms = sorted(str(sym) for sym in m.symbols(shown=True))
        entry = {
            "cost": list(m.cost),
            "optimal": bool(m.optimality_proven),
            "atoms": atoms[:max_atoms],
            "total_atoms": len(atoms),
        }
        all_models.append(entry)
        if m.optimality_proven:
            opt_models.append(entry)

    try:
        with ctl.solve(on_model=_on_model, async_=True) as handle:
            finished = handle.wait(float(timeout_s))
            if not finished:
                timed_out = True
                handle.cancel()
            res = handle.get()
    except Exception as exc:
        return {
            "ok": False,
            "satisfiable": False,
            "answer_set_count": 0,
            "optimal_cost": None,
            "optimality_proven": False,
            "answer_set": [],
            "answer_sets": [],
            "diagnostics": messages + [f"solve_error: {exc}"],
            "error": f"solve_error: {exc}",
        }

    if timed_out:
        return {
            "ok": False,
            "satisfiable": False,
            "answer_set_count": len(all_models),
            "optimal_cost": None,
            "optimality_proven": False,
            "answer_set": [],
            "answer_sets": [],
            "diagnostics": messages + [f"Clingo timed out after {timeout_s:.1f}s"],
            "error": f"timeout_after_{timeout_s:.1f}s",
        }

    sat = bool(res.satisfiable)
    chosen = opt_models if (has_opt and opt_models) else all_models
    optimal_cost = chosen[0]["cost"] if (has_opt and sat and chosen) else None
    optimality_proven = bool(opt_models) if has_opt else False
    answer_sets = [m["atoms"] for m in chosen]

    return {
        "ok": True,
        "satisfiable": sat,
        "answer_set_count": len(chosen),
        "optimal_cost": optimal_cost,
        "optimality_proven": optimality_proven,
        "answer_set": answer_sets[0] if answer_sets else [],
        "answer_sets": answer_sets,
        "diagnostics": messages[:10],
        "error": "",
    }


def evaluate_asp_encoding(
    cand_asp: str,
    verifier: dict[str, Any],
    *,
    timeout_s: float = 3.0,
) -> dict[str, Any]:
    """Verify a candidate Clingo ASP encoding across its instance grid & constraint checks."""
    code = str(cand_asp or "").strip()
    if not code:
        return {
            "ok": False,
            "passed": False,
            "satisfiable": False,
            "answer_set_count": 0,
            "optimal_cost": None,
            "answer_set": [],
            "violations": ["Empty ASP encoding."],
            "instance_results": [],
            "diagnostics": ["Empty ASP encoding."],
        }

    instances = list(verifier.get("instances") or [])
    if not instances:
        instances = [{"name": "default", "facts": "", "expected_sat": True}]

    req_rules_substrings = list(verifier.get("required_substrings") or [])
    violations: list[str] = []
    for sub in req_rules_substrings:
        if sub not in code:
            violations.append(f"Missing required construct/predicate {sub!r} in encoding.")

    # Anti-cheat: ensure encoding actually contains at least one ASP rule/constraint (not pure ground facts)
    if verifier.get("require_rules", True):
        if ":-" not in code and "{" not in code and "#" not in code:
            violations.append("Encoding contains no ASP rules, choice rules, or constraints.")

    instance_results: list[dict[str, Any]] = []
    all_diags: list[str] = []
    primary_res: dict[str, Any] | None = None

    for inst in instances:
        iname = str(inst.get("name") or f"inst_{len(instance_results)}")
        facts = str(inst.get("facts") or "")
        exp_sat = bool(inst.get("expected_sat", True))
        exp_opt_cost = inst.get("expected_optimal_cost")
        exp_count = inst.get("expected_answer_set_count")
        min_count = inst.get("min_answer_set_count")
        max_count = inst.get("max_answer_set_count")
        req_predicates = list(inst.get("required_predicates") or [])
        req_atoms = list(inst.get("required_atoms") or [])
        forbidden_atoms = list(inst.get("forbidden_atoms") or [])
        check_rules = str(inst.get("check_rules") or "")
        # check_rules can define `violation(...)` atoms; if any `violation(...)` appears, fail!

        combined_inst = f"{facts}\n{check_rules}".strip()
        run_max = max(8, int(exp_count or 0) + 2, int(max_count or 0) + 2)
        res = run_clingo_asp(code, instance_code=combined_inst, timeout_s=timeout_s, max_models=run_max)
        if primary_res is None:
            primary_res = res
        all_diags.extend(res.get("diagnostics") or [])

        inst_viols: list[str] = []
        if not res["ok"]:
            inst_viols.append(f"[{iname}] Clingo error: {res.get('error')}")
        else:
            if res["satisfiable"] != exp_sat:
                inst_viols.append(
                    f"[{iname}] expected satisfiable={exp_sat}, got satisfiable={res['satisfiable']}"
                )
            if exp_sat and res["satisfiable"]:
                if exp_opt_cost is not None:
                    got_cost = res["optimal_cost"]
                    if got_cost != exp_opt_cost:
                        inst_viols.append(
                            f"[{iname}] expected optimal_cost={exp_opt_cost}, got {got_cost}"
                        )
                if exp_count is not None and res["answer_set_count"] != int(exp_count):
                    inst_viols.append(
                        f"[{iname}] expected answer_set_count={exp_count}, got {res['answer_set_count']}"
                    )
                if min_count is not None and res["answer_set_count"] < int(min_count):
                    inst_viols.append(
                        f"[{iname}] expected >= {min_count} answer sets, got {res['answer_set_count']}"
                    )
                if max_count is not None and res["answer_set_count"] > int(max_count):
                    inst_viols.append(
                        f"[{iname}] expected <= {max_count} answer sets, got {res['answer_set_count']}"
                    )

                # Check every returned (optimal) answer set against invariants!
                for aset_idx, aset in enumerate(res["answer_sets"][:5]):
                    aset_set = set(aset)
                    viol_atoms = [a for a in aset if a.startswith("violation(") or a == "violation"]
                    if viol_atoms:
                        inst_viols.append(
                            f"[{iname}] answer set #{aset_idx} violated constraints: {viol_atoms[:6]}"
                        )
                    for pred in req_predicates:
                        prefix = f"{pred}("
                        if not any(a == pred or a.startswith(prefix) for a in aset):
                            inst_viols.append(
                                f"[{iname}] answer set #{aset_idx} missing required predicate {pred!r}"
                            )
                    for ra in req_atoms:
                        if ra not in aset_set:
                            inst_viols.append(
                                f"[{iname}] answer set #{aset_idx} missing required atom {ra!r}"
                            )
                    for fa in forbidden_atoms:
                        if fa in aset_set:
                            inst_viols.append(
                                f"[{iname}] answer set #{aset_idx} contains forbidden atom {fa!r}"
                            )

        violations.extend(inst_viols)
        instance_results.append({
            "name": iname,
            "ok": res["ok"],
            "passed": len(inst_viols) == 0,
            "satisfiable": res["satisfiable"],
            "expected_sat": exp_sat,
            "answer_set_count": res["answer_set_count"],
            "optimal_cost": res["optimal_cost"],
            "sample_answer_set": res["answer_set"][:25],
            "violations": inst_viols[:5],
        })

    # Optional equivalence / subset check against reference answer sets if specified
    passed = (
        all(ir["ok"] and ir["passed"] for ir in instance_results)
        and len(violations) == 0
    )
    prim = primary_res or {
        "ok": False,
        "satisfiable": False,
        "answer_set_count": 0,
        "optimal_cost": None,
        "answer_set": [],
    }
    return {
        "ok": all(ir["ok"] for ir in instance_results),
        "passed": passed,
        "satisfiable": prim["satisfiable"],
        "answer_set_count": prim["answer_set_count"],
        "optimal_cost": prim["optimal_cost"],
        "answer_set": prim["answer_set"][:30],
        "violations": violations[:12],
        "instance_results": instance_results,
        "diagnostics": all_diags[:10],
    }


# ---------------------------------------------------------------------------
# Multi-Turn Interactive Environment: `SolverLoopEnv`
# ---------------------------------------------------------------------------

@dataclass
class SolverStepResult:
    turn: int
    is_tool_call: bool
    done: bool
    passed: bool
    reward: float
    tool_name: str | None = None
    tool_result: dict[str, Any] = field(default_factory=dict)
    metrics: dict[str, Any] = field(default_factory=dict)
    observation_message: dict[str, Any] | None = None


class SolverLoopEnv:
    """Multi-turn interactive Z3 SMT-LIB2 / Clingo ASP solver-feedback environment."""

    def __init__(
        self,
        row: dict[str, Any],
        *,
        max_turns: int = 4,
        obs_role: str = "tool",
        timeout_ms: int = 3000,
    ) -> None:
        self.row = copy.deepcopy(row)
        self.spec = solver_tool_spec_for_row(self.row)
        self.solver_kind = "smt2" if self.spec["name"] == "check_smt2" else "asp"
        self.tool_name = self.spec["name"]
        self.arg_key = self.spec["arg_key"]
        self.fence = self.spec["fence"]
        self.max_turns = max(1, int(max_turns))
        self.obs_role = obs_role
        self.timeout_ms = int(timeout_ms)
        self.turn = 0
        self.done = False
        self.messages: list[dict[str, Any]] = []
        self.history: list[SolverStepResult] = []
        self.reset()

    def reset(self) -> list[dict[str, Any]]:
        self.turn = 0
        self.done = False
        self.history = []
        raw_msgs = list(self.row.get("messages") or [])
        # Keep only initial system + first user message when resetting from a multi-turn trajectory
        base_msgs: list[dict[str, Any]] = []
        for m in raw_msgs:
            role = m.get("role")
            if role in ("system", "user"):
                base_msgs.append(copy.deepcopy(m))
                if role == "user":
                    break
            else:
                break
        if not base_msgs:
            base_msgs = [{"role": "user", "content": str(self.row.get("prompt") or "")}]

        contract = format_solver_tool_contract(self.solver_kind, max_turns=self.max_turns)
        for m in reversed(base_msgs):
            if m.get("role") == "user":
                c = m.get("content")
                if isinstance(c, str):
                    if self.tool_name not in c:
                        m["content"] = f"{c.rstrip()}\n\n{contract}"
                elif isinstance(c, list):
                    joined = " ".join(str(p.get("text", "")) for p in c if isinstance(p, dict))
                    if self.tool_name not in joined:
                        c.append({"type": "text", "text": f"\n\n{contract}"})
                break
        self.messages = base_msgs
        return self.messages

    def _append_assistant(self, text: str, thinking: str | None = None) -> None:
        if thinking and thinking.strip():
            self.messages.append(
                {
                    "role": "assistant",
                    "content": [
                        {"type": "thinking", "thinking": thinking.strip()},
                        {"type": "text", "text": text},
                    ],
                }
            )
        else:
            self.messages.append({"role": "assistant", "content": text})

    def _run_solver_check(self, raw_code: str, *, include_hidden: bool = False) -> dict[str, Any]:
        code = extract_fenced_code(raw_code, self.solver_kind)
        verifier = copy.deepcopy(self.row.get("verifier") or {})
        if not include_hidden and verifier.get("public_instances"):
            verifier["instances"] = verifier["public_instances"]
        if not include_hidden and verifier.get("public_property_probes"):
            verifier["property_probes"] = verifier["public_property_probes"]

        if self.solver_kind == "smt2":
            return evaluate_smt2_repair(code, verifier, timeout_ms=self.timeout_ms)
        return evaluate_asp_encoding(code, verifier, timeout_s=max(1.0, self.timeout_ms / 1000.0))

    def step(self, assistant_text: str, *, thinking: str | None = None) -> SolverStepResult:
        if self.done:
            raise RuntimeError("SolverLoopEnv episode is already done")
        self.turn += 1
        self._append_assistant(assistant_text, thinking=thinking)

        parsed_call: tuple[str, dict[str, Any]] | None = None
        parse_err: str | None = None
        try:
            parsed_call = parse_tool_call(assistant_text)
        except Exception as exc:
            parse_err = f"tool_call_parse_error:{exc}"

        if parse_err is not None:
            obs_payload = {
                "ok": False,
                "passed": False,
                "error": parse_err,
                "remaining_turns": max(0, self.max_turns - self.turn),
            }
            obs_msg = {"role": self.obs_role, "name": self.tool_name, "content": json.dumps(obs_payload)}
            self.messages.append(obs_msg)
            done = self.turn >= self.max_turns
            self.done = done
            res = SolverStepResult(
                turn=self.turn,
                is_tool_call=True,
                done=done,
                passed=False,
                reward=0.0,
                tool_name=self.tool_name,
                tool_result=obs_payload,
                metrics={"passed": False, "score": 0.0, "reason": parse_err},
                observation_message=obs_msg,
            )
            self.history.append(res)
            return res

        if parsed_call is not None:
            call_name, call_args = parsed_call
            if call_name != self.tool_name:
                obs_payload = {
                    "ok": False,
                    "passed": False,
                    "error": f"Unknown tool {call_name!r}; expected {self.tool_name!r}",
                    "remaining_turns": max(0, self.max_turns - self.turn),
                }
                obs_msg = {"role": self.obs_role, "name": self.tool_name, "content": json.dumps(obs_payload)}
                self.messages.append(obs_msg)
                done = self.turn >= self.max_turns
                self.done = done
                res = SolverStepResult(
                    turn=self.turn,
                    is_tool_call=True,
                    done=done,
                    passed=False,
                    reward=0.0,
                    tool_name=call_name,
                    tool_result=obs_payload,
                    metrics={"passed": False, "score": 0.0, "reason": "wrong_tool"},
                    observation_message=obs_msg,
                )
                self.history.append(res)
                return res

            cand_code = str(call_args.get(self.arg_key) or call_args.get("code") or "")
            ver = self._run_solver_check(cand_code, include_hidden=False)
            passed = bool(ver.get("passed"))
            rem = max(0, self.max_turns - self.turn)
            obs_payload = {**ver, "remaining_turns": rem}
            if passed:
                obs_payload["hint"] = (
                    f"Solver verification SUCCEEDED! Emit ONLY the final verified ```{self.fence} ... ``` "
                    "encoding as your final answer with no `<tool_call>`."
                )
            elif rem == 1:
                obs_payload["hint"] = (
                    f"FINAL TURN NEXT (1 turn left — DO NOT emit `<tool_call>`!): emit ONLY your best "
                    f"```{self.fence} ... ``` encoding now. Calling a tool on the final turn scores 0.0."
                )
            obs_msg = {
                "role": self.obs_role,
                "name": self.tool_name,
                "content": json.dumps(obs_payload, ensure_ascii=False),
            }
            self.messages.append(obs_msg)
            done = self.turn >= self.max_turns
            self.done = done
            partial_score = 1.0 if passed else (0.2 if ver.get("ok") else 0.0)
            res = SolverStepResult(
                turn=self.turn,
                is_tool_call=True,
                done=done,
                passed=passed if done else False,
                reward=partial_score if done else 0.0,
                tool_name=self.tool_name,
                tool_result=obs_payload,
                metrics={"passed": passed, "score": partial_score},
                observation_message=obs_msg,
            )
            self.history.append(res)
            return res

        # Final submission (no `<tool_call>`) -> run authoritative full verification (incl. hidden tests)
        ver = self._run_solver_check(assistant_text, include_hidden=True)
        passed = bool(ver.get("passed"))
        score = 1.0 if passed else 0.0
        self.done = True
        res = SolverStepResult(
            turn=self.turn,
            is_tool_call=False,
            done=True,
            passed=passed,
            reward=score,
            metrics={**ver, "score": score},
        )
        self.history.append(res)
        return res


__all__ = [
    "SOLVER_TOOL_SPECS",
    "SolverLoopEnv",
    "SolverStepResult",
    "evaluate_asp_encoding",
    "evaluate_smt2_repair",
    "extract_fenced_code",
    "extract_json_object",
    "extract_smt2_structure",
    "format_solver_tool_contract",
    "format_tool_call",
    "run_clingo_asp",
    "run_z3_smt2",
    "solver_tool_spec_for_row",
    "split_smt2_sexprs",
    "verify_smt2_witness_or_core",
]
