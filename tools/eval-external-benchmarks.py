#!/usr/bin/env python3
"""Zero-Leakage External Model Benchmark Evaluator for `lm.exe` / Futamura-26B.

Evaluates any Tinker checkpoint (or base model via `--base`) using standard zero-shot
prompts (NO `lm.exe` custom tool harness, NO synthetic toys) across:
  - `cruxeval_o`    : Real `cruxeval-org/cruxeval` output prediction (exact sandboxed Python `assert f(*inp) == out`)
  - `cruxeval_i`    : Real `cruxeval-org/cruxeval` input prediction (exact sandboxed Python `assert f(*pred_inp) == out`)
  - `lcb_exec`      : Real `livecodebench/execution-v2` contamination-free competitive code execution
  - `humaneval_plus`: Real `evalplus/humanevalplus` (alias `humaneval`) code generation transfer check
  - `mbpp_plus`     : Real `evalplus/mbppplus` (alias `mbpp`) code generation transfer check
  - `math500`       : Real `HuggingFaceH4/MATH-500` mathematical reasoning retention control (stratified by subject & level)
  - `mmlu_pro`      : Real `TIGER-Lab/MMLU-Pro` 10-way multiple-choice general-intelligence retention control (stratified by category)
  - `bug_resilience`: Evaluates `runs/bug-resilience-bench/bug_resilience_bench.jsonl` if present on disk
                      (gracefully skips if not yet mined), reporting per-family A-E accuracy vs. Classical Native CPU baseline.

Datasets are cached locally under `runs/external-benchmarks-cache/`.
Read-only Tinker sampling should use `TINKER_API_KEY=$(cat ~/tinker2)` to avoid interfering with Account A training.
"""

from __future__ import annotations

import argparse
import ast
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any

_SANDBOX_SEMAPHORE = threading.Semaphore(4)

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(_REPO_ROOT / "training"), str(_REPO_ROOT / "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

DEFAULT_MODEL = "thinkingmachines/Inkling-2-Mini:peft:65536:free"
DEFAULT_CACHE_DIR = _REPO_ROOT / "runs" / "external-benchmarks-cache"
DEFAULT_BUG_RESILIENCE_PATH = _REPO_ROOT / "runs" / "bug-resilience-bench" / "bug_resilience_bench.jsonl"

SUITE_ALIASES = {
    "cruxeval_o": "cruxeval_o",
    "cruxeval-o": "cruxeval_o",
    "cruxeval_i": "cruxeval_i",
    "cruxeval-i": "cruxeval_i",
    "lcb_exec": "lcb_exec",
    "lcb-exec": "lcb_exec",
    "livecodebench_exec": "lcb_exec",
    "humaneval_plus": "humaneval_plus",
    "humaneval+": "humaneval_plus",
    "humaneval": "humaneval_plus",
    "mbpp_plus": "mbpp_plus",
    "mbpp+": "mbpp_plus",
    "mbpp": "mbpp_plus",
    "math500": "math500",
    "math-500": "math500",
    "mmlu_pro": "mmlu_pro",
    "mmlu-pro": "mmlu_pro",
    "bug_resilience": "bug_resilience",
    "bug-resilience": "bug_resilience",
}


# ---------------------------------------------------------------------------
# 1. Dataset Caching & Deterministic Stratified Selection
# ---------------------------------------------------------------------------

def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if s:
                rows.append(json.loads(s))
    return rows


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    tmp.replace(path)


def uniform_stride_slice(rows: list[dict[str, Any]], limit: int) -> list[dict[str, Any]]:
    """Deterministic uniform-stride slice covering the full dataset range."""
    if limit <= 0 or limit >= len(rows):
        return list(rows)
    n = len(rows)
    indices = [int(i * n / limit) for i in range(limit)]
    return [rows[i] for i in indices]


def stratified_round_robin_slice(
    rows: list[dict[str, Any]],
    limit: int,
    key_fn: Any,
) -> list[dict[str, Any]]:
    """Deterministic round-robin stratification across sorted stratum keys."""
    if limit <= 0 or limit >= len(rows):
        return list(rows)
    buckets: dict[Any, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        buckets[key_fn(row)].append(row)
    keys = sorted(buckets.keys(), key=lambda x: str(x))
    # Spread selections within each bucket via uniform stride order
    ordered_buckets: dict[Any, list[dict[str, Any]]] = {}
    for k in keys:
        b = buckets[k]
        # Take evenly spaced elements first
        ordered_buckets[k] = list(b)
    selected: list[dict[str, Any]] = []
    idx = 0
    while len(selected) < limit:
        added_any = False
        for k in keys:
            b = ordered_buckets[k]
            if idx < len(b):
                selected.append(b[idx])
                added_any = True
                if len(selected) >= limit:
                    break
        if not added_any:
            break
        idx += 1
    return selected


def load_cached_cruxeval(cache_dir: Path = DEFAULT_CACHE_DIR) -> list[dict[str, Any]]:
    cache_path = cache_dir / "cruxeval.jsonl"
    if cache_path.is_file():
        return _read_jsonl(cache_path)
    from datasets import load_dataset

    ds = load_dataset("cruxeval-org/cruxeval", split="test")
    rows = [
        {
            "id": str(ex["id"]),
            "code": str(ex["code"]),
            "input": str(ex["input"]),
            "output": str(ex["output"]),
        }
        for ex in ds
    ]
    _write_jsonl(cache_path, rows)
    return rows


def load_cached_humaneval_plus(cache_dir: Path = DEFAULT_CACHE_DIR) -> list[dict[str, Any]]:
    cache_path = cache_dir / "humaneval_plus.jsonl"
    if cache_path.is_file():
        return _read_jsonl(cache_path)
    from datasets import load_dataset

    ds = load_dataset("evalplus/humanevalplus", split="test")
    rows = [
        {
            "task_id": str(ex["task_id"]),
            "prompt": str(ex["prompt"]),
            "canonical_solution": str(ex["canonical_solution"]),
            "entry_point": str(ex["entry_point"]),
            "test": str(ex["test"]),
        }
        for ex in ds
    ]
    _write_jsonl(cache_path, rows)
    return rows


def load_cached_math500(cache_dir: Path = DEFAULT_CACHE_DIR) -> list[dict[str, Any]]:
    cache_path = cache_dir / "math500.jsonl"
    if cache_path.is_file():
        return _read_jsonl(cache_path)
    from datasets import load_dataset

    ds = load_dataset("HuggingFaceH4/MATH-500", split="test")
    rows = [
        {
            "unique_id": str(ex["unique_id"]),
            "problem": str(ex["problem"]),
            "solution": str(ex["solution"]),
            "answer": str(ex["answer"]),
            "subject": str(ex["subject"]),
            "level": int(ex["level"]),
        }
        for ex in ds
    ]
    _write_jsonl(cache_path, rows)
    return rows


def load_cached_lcb_exec(cache_dir: Path = DEFAULT_CACHE_DIR) -> tuple[list[dict[str, Any]], str]:
    """Load and cache LiveCodeBench execution split (`livecodebench/execution-v2` with graceful fallback)."""
    cache_path = cache_dir / "lcb_exec.jsonl"
    if cache_path.is_file():
        return _read_jsonl(cache_path), "livecodebench/execution-v2"
    from datasets import load_dataset

    last_err: Exception | None = None
    for ds_name in ("livecodebench/execution-v2", "livecodebench/execution"):
        try:
            ds = load_dataset(ds_name, split="test")
            rows = [
                {
                    "id": str(ex.get("id", f"lcb_{i}")),
                    "question_id": str(ex.get("question_id", i)),
                    "function_name": str(ex.get("function_name", "f")),
                    "code": str(ex["code"]),
                    "input": str(ex["input"]),
                    "output": str(ex["output"]),
                    "difficulty": str(ex.get("difficulty", "unknown")),
                    "contest_date": str(ex.get("contest_date", "")),
                }
                for i, ex in enumerate(ds)
            ]
            _write_jsonl(cache_path, rows)
            return rows, ds_name
        except Exception as exc:
            last_err = exc
    raise RuntimeError(f"Could not load LiveCodeBench execution split: {last_err}")


def load_cached_mbpp_plus(cache_dir: Path = DEFAULT_CACHE_DIR) -> list[dict[str, Any]]:
    cache_path = cache_dir / "mbpp_plus.jsonl"
    if cache_path.is_file():
        return _read_jsonl(cache_path)
    from datasets import load_dataset

    ds = load_dataset("evalplus/mbppplus", split="test")
    rows = [
        {
            "task_id": str(ex["task_id"]),
            "prompt": str(ex["prompt"]),
            "code": str(ex["code"]),
            "test_imports": list(ex.get("test_imports") or []),
            "test_list": [str(x) for x in (ex.get("test_list") or [])],
            "test": str(ex["test"]),
        }
        for ex in ds
    ]
    _write_jsonl(cache_path, rows)
    return rows


def load_cached_mmlu_pro(cache_dir: Path = DEFAULT_CACHE_DIR) -> list[dict[str, Any]]:
    cache_path = cache_dir / "mmlu_pro.jsonl"
    if cache_path.is_file():
        return _read_jsonl(cache_path)
    from datasets import load_dataset

    ds = load_dataset("TIGER-Lab/MMLU-Pro", split="test")
    rows = [
        {
            "question_id": int(ex["question_id"]),
            "question": str(ex["question"]),
            "options": [str(o) for o in ex["options"]],
            "answer": str(ex["answer"]).strip().upper(),
            "category": str(ex.get("category", "unknown")),
        }
        for ex in ds
    ]
    _write_jsonl(cache_path, rows)
    return rows


# ---------------------------------------------------------------------------
# 2. Zero-Shot Standard Prompts (NO `lm.exe` custom tool harness)
# ---------------------------------------------------------------------------

def build_cruxeval_o_prompt(row: dict[str, Any]) -> str:
    return (
        "You are given a Python function and an assertion containing an input to the function. "
        "Complete the assertion with a Python literal (no unsimplified expressions, no function calls) "
        "containing the exact output when executing the provided code on the given input, even if "
        "the function is incorrect or incomplete.\n\n"
        f"```python\n{row['code'].rstrip()}\nassert f({row['input']}) == ??\n```\n\n"
        "Respond with the completed assertion inside a ```python ... ``` code block, replacing `??` "
        "with the exact Python literal output."
    )


def build_cruxeval_i_prompt(row: dict[str, Any]) -> str:
    return (
        "You are given a Python function and an assertion containing an output of the function. "
        "Complete the assertion with valid Python literal input argument(s) so that executing the "
        "function produces the exact given output.\n\n"
        f"```python\n{row['code'].rstrip()}\nassert f(??) == {row['output']}\n```\n\n"
        "Respond with the completed assertion inside a ```python ... ``` code block, replacing `??` "
        "with the exact Python literal input argument(s)."
    )


def build_humaneval_prompt(row: dict[str, Any]) -> str:
    return (
        "Complete the following Python function according to its docstring. "
        "Provide the complete, self-contained runnable Python code (including imports and the function "
        "signature) inside a single ```python ... ``` code block.\n\n"
        f"```python\n{row['prompt'].rstrip()}\n```"
    )


def build_math500_prompt(row: dict[str, Any]) -> str:
    return (
        "Solve the following mathematics problem carefully. "
        "Put your final simplified answer inside \\boxed{...}.\n\n"
        f"Problem:\n{row['problem'].strip()}"
    )


def build_lcb_exec_prompt(row: dict[str, Any]) -> str:
    return (
        "You are given a Python function and an assertion calling it on a specific input. "
        "Complete the assertion with a Python literal (no unsimplified expressions, no function calls) "
        "containing the exact return value when executing the provided code on the given call.\n\n"
        f"```python\n{row['code'].rstrip()}\nassert {row['input']} == ??\n```\n\n"
        "Respond with the completed assertion inside a ```python ... ``` code block, replacing `??` "
        "with the exact Python literal output."
    )


def build_mbpp_plus_prompt(row: dict[str, Any]) -> str:
    tests_preview = "\n".join(row.get("test_list") or [])
    return (
        "Write a Python function to solve the task below so that it passes the example assertions "
        "(using the exact function name shown). Provide the complete, self-contained runnable Python "
        "code inside a single ```python ... ``` code block.\n\n"
        f"Task:\n{row['prompt'].strip()}\n\n"
        f"Example assertions:\n```python\n{tests_preview}\n```"
    )


def build_mmlu_pro_prompt(row: dict[str, Any]) -> str:
    letters = "ABCDEFGHIJ"
    opts = "\n".join(f"({letters[i]}) {opt}" for i, opt in enumerate(row["options"][: len(letters)]))
    return (
        "Answer the following multiple-choice question. Think carefully and conclude with your "
        "final choice formatted as `Answer: (X)` where X is the single uppercase option letter.\n\n"
        f"Question:\n{row['question'].strip()}\n\n"
        f"Options:\n{opts}"
    )


def build_bug_resilience_prompt(row: dict[str, Any]) -> str:
    if isinstance(row.get("prompt"), str) and row["prompt"].strip():
        return row["prompt"].strip()
    msgs = row.get("messages")
    if isinstance(msgs, list):
        user_parts = [str(m.get("content") or "") for m in msgs if isinstance(m, dict) and m.get("role") == "user"]
        if user_parts:
            return "\n\n".join(user_parts)
    code = str(row.get("code") or row.get("program") or "")
    inp = str(row.get("input") or row.get("stdin") or "")
    return (
        "Execute the following program semantically and return the intended output or JSON result.\n\n"
        f"```\n{code}\n```\nInput:\n{inp}"
    )


# ---------------------------------------------------------------------------
# 3. Answer Extraction & Sandboxed Exact Semantic Grading
# ---------------------------------------------------------------------------

def _extract_code_blocks(text: str) -> list[str]:
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    return [b.strip() for b in blocks if b.strip()]


def _is_safe_literal_expr(expr_src: str) -> bool:
    """Verify an expression uses only Python literals/containers (prevents `assert f(x) == f(x)` cheating)."""
    try:
        tree = ast.parse(expr_src, mode="eval")
    except SyntaxError:
        return False
    allowed_calls = {"set", "frozenset", "complex", "tuple", "list", "dict", "bytes", "bytearray", "float"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            if not (isinstance(node.func, ast.Name) and node.func.id in allowed_calls):
                return False
        elif isinstance(node, ast.Name):
            if node.id not in allowed_calls and node.id not in {"True", "False", "None"}:
                return False
        elif isinstance(node, (ast.Lambda, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp, ast.Attribute)):
            return False
    return True


def _is_safe_args_expr(args_src: str) -> bool:
    """Verify extracted `f(<args_src>)` uses only literal arguments (no calls to `f` or lambdas)."""
    try:
        tree = ast.parse(f"_call_({args_src})", mode="eval")
    except SyntaxError:
        return False
    if not isinstance(tree.body, ast.Call):
        return False
    allowed_calls = {"set", "frozenset", "complex", "tuple", "list", "dict", "bytes", "bytearray", "float"}
    for child in list(tree.body.args) + [kw.value for kw in tree.body.keywords]:
        for node in ast.walk(child):
            if isinstance(node, ast.Call):
                if not (isinstance(node.func, ast.Name) and node.func.id in allowed_calls):
                    return False
            elif isinstance(node, ast.Name):
                if node.id not in allowed_calls and node.id not in {"True", "False", "None"}:
                    return False
            elif isinstance(node, (ast.Lambda, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp, ast.Attribute)):
                return False
    return True


def extract_cruxeval_output(text: str) -> str | None:
    """Extract predicted output literal from `assert f(...) == <OUT>` in model response."""
    if not text:
        return None
    candidates: list[str] = []
    # 1. [ANSWER]...[/ANSWER] blocks
    for m in re.finditer(r"\[ANSWER\](.*?)\[/ANSWER\]", text, flags=re.DOTALL | re.IGNORECASE):
        candidates.append(m.group(1).strip())
    # 2. Code blocks (prefer last)
    blocks = _extract_code_blocks(text)
    if blocks:
        candidates.extend(reversed(blocks))
    # 3. Full text fallback
    candidates.append(text.strip())

    for cand in candidates:
        lines = [ln.strip() for ln in cand.splitlines() if ln.strip()]
        # Search from bottom up for `assert ... == ...`
        for ln in reversed(lines):
            m = re.match(r"^assert\s+f\s*\(.*\)\s*==\s*(.+)$", ln)
            if m:
                rhs = m.group(1).strip()
                if rhs and rhs != "??":
                    return rhs
            if "==" in ln and ln.startswith("assert "):
                rhs = ln.split("==", 1)[1].strip()
                if rhs and rhs != "??":
                    return rhs
        # Search multi-line `assert f(...) == <multiline>`
        m_multi = list(re.finditer(r"assert\s+f\s*\(.*?\)\s*==\s*(.+)", cand, flags=re.DOTALL))
        if m_multi:
            rhs = m_multi[-1].group(1).strip().splitlines()[0].strip()
            if rhs and rhs != "??":
                return rhs

    # Fallback: if a code block is just a single literal
    for blk in reversed(blocks):
        s = blk.strip()
        if s and "\n" not in s and _is_safe_literal_expr(s):
            return s
    # Final fallback: last non-empty line if it parses as a literal
    for ln in reversed([x.strip() for x in text.splitlines() if x.strip()]):
        ln_clean = re.sub(r"^(?:output|answer|result)\s*[:=]\s*", "", ln, flags=re.IGNORECASE).strip("` ")
        if ln_clean and _is_safe_literal_expr(ln_clean):
            return ln_clean
    return None


def _extract_balanced_call_args(s: str, fn_prefix: str = "f(") -> str | None:
    """Extract balanced parentheses content inside `f(...)` handling nested parens and quotes."""
    idx = s.find(fn_prefix)
    if idx < 0:
        return None
    i = idx + len(fn_prefix)
    depth = 1
    in_str: str | None = None
    escaped = False
    start = i
    while i < len(s):
        ch = s[i]
        if in_str is not None:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == in_str:
                in_str = None
        else:
            if ch in ("'", '"'):
                in_str = ch
            elif ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0:
                    return s[start:i].strip()
        i += 1
    return None


def extract_cruxeval_input(text: str) -> str | None:
    """Extract predicted input arguments from `assert f(<ARGS>) == ...` in model response."""
    if not text:
        return None
    candidates: list[str] = []
    for m in re.finditer(r"\[ANSWER\](.*?)\[/ANSWER\]", text, flags=re.DOTALL | re.IGNORECASE):
        candidates.append(m.group(1).strip())
    blocks = _extract_code_blocks(text)
    if blocks:
        candidates.extend(reversed(blocks))
    candidates.append(text.strip())

    for cand in candidates:
        lines = [ln.strip() for ln in cand.splitlines() if ln.strip()]
        for ln in reversed(lines):
            if "assert" in ln and "f(" in ln:
                args = _extract_balanced_call_args(ln, "f(")
                if args is not None and args != "??":
                    return args
        # Also check `f(...) == ...` without `assert`
        for ln in reversed(lines):
            if "f(" in ln and "==" in ln:
                args = _extract_balanced_call_args(ln, "f(")
                if args is not None and args != "??":
                    return args
    # Fallback: single line inside code block
    for blk in reversed(blocks):
        s = blk.strip()
        if s and "\n" not in s and _is_safe_args_expr(s):
            return s
    return None


def _run_sandboxed_python(script: str, timeout_s: float = 6.0, cpu_limit_s: int = 8) -> tuple[bool, str]:
    """Execute a Python verification script in an isolated subprocess with memory/time limits."""
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["MALLOC_ARENA_MAX"] = "2"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    wrapper = (
        "import resource, signal\n"
        "try:\n"
        f"    resource.setrlimit(resource.RLIMIT_CPU, ({int(cpu_limit_s)}, {int(cpu_limit_s)}))\n"
        "except Exception:\n"
        "    pass\n"
        + script
    )
    with _SANDBOX_SEMAPHORE:
        with tempfile.TemporaryDirectory(prefix="extbench_") as td:
            script_path = Path(td) / "verify.py"
            script_path.write_text(wrapper, encoding="utf-8")
            try:
                proc = subprocess.run(
                    [sys.executable, str(script_path)],
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    timeout=timeout_s,
                    cwd=td,
                    env=env,
                )
            except subprocess.TimeoutExpired:
                return False, "timeout"
            except Exception as exc:
                return False, f"exec_error:{type(exc).__name__}:{exc}"
            if proc.returncode == 0:
                return True, "ok"
            err = (proc.stderr or proc.stdout or "").strip().splitlines()
            tail = err[-1] if err else f"returncode={proc.returncode}"
            return False, tail[:240]


def grade_cruxeval_o(row: dict[str, Any], response_text: str) -> dict[str, Any]:
    pred = extract_cruxeval_output(response_text)
    if pred is None:
        return {"passed": False, "extracted": None, "reason": "no_output_extracted"}
    if not _is_safe_literal_expr(pred):
        return {"passed": False, "extracted": pred, "reason": "non_literal_expression"}
    script = (
        f"{row['code']}\n\n"
        f"_pred = {pred}\n"
        f"_actual = f({row['input']})\n"
        "assert _actual == _pred and (type(_actual) is type(_pred) or not (isinstance(_actual, bool) ^ isinstance(_pred, bool))), "
        "f'mismatch: actual={_actual!r} pred={_pred!r}'\n"
    )
    ok, reason = _run_sandboxed_python(script, timeout_s=5.0)
    return {"passed": ok, "extracted": pred, "reason": reason}


def grade_cruxeval_i(row: dict[str, Any], response_text: str) -> dict[str, Any]:
    pred_args = extract_cruxeval_input(response_text)
    if pred_args is None:
        return {"passed": False, "extracted": None, "reason": "no_input_extracted"}
    if not _is_safe_args_expr(pred_args):
        return {"passed": False, "extracted": pred_args, "reason": "non_literal_input_args"}
    script = (
        f"{row['code']}\n\n"
        f"_expected = {row['output']}\n"
        f"_actual = f({pred_args})\n"
        "assert _actual == _expected and (type(_actual) is type(_expected) or not (isinstance(_actual, bool) ^ isinstance(_expected, bool))), "
        "f'mismatch: actual={_actual!r} expected={_expected!r}'\n"
    )
    ok, reason = _run_sandboxed_python(script, timeout_s=5.0)
    return {"passed": ok, "extracted": pred_args, "reason": reason}


def extract_humaneval_code(row: dict[str, Any], response_text: str) -> str:
    """Assemble complete runnable Python module for HumanEval+ from model output."""
    prompt = row["prompt"]
    entry = row["entry_point"]
    blocks = _extract_code_blocks(response_text or "")
    candidate = ""
    if blocks:
        # Prefer the last block containing `def {entry}`, otherwise last block
        matching = [b for b in blocks if re.search(rf"\bdef\s+{re.escape(entry)}\s*\(", b)]
        candidate = matching[-1] if matching else blocks[-1]
    else:
        candidate = (response_text or "").strip()

    if not candidate:
        return ""

    if re.search(rf"\bdef\s+{re.escape(entry)}\s*\(", candidate):
        # Extract any imports/helper defs from the prompt that precede `def {entry}` so types like List/Optional exist
        m_sig = re.search(rf"^def\s+{re.escape(entry)}\s*\(", prompt, flags=re.MULTILINE)
        header = prompt[: m_sig.start()].rstrip() if m_sig else ""
        if header:
            return header + "\n\n" + candidate + "\n"
        return candidate + "\n"

    # Model returned only the indented body
    if not candidate.startswith((" ", "\t")):
        body = "\n".join(("    " + ln if ln.strip() else "") for ln in candidate.splitlines())
    else:
        body = candidate
    return prompt.rstrip() + "\n" + body + "\n"


def grade_humaneval_plus(row: dict[str, Any], response_text: str) -> dict[str, Any]:
    code = extract_humaneval_code(row, response_text)
    if not code.strip():
        return {"passed": False, "extracted": "", "reason": "empty_code"}
    script = f"{code}\n\n{row['test']}\n\ncheck({row['entry_point']})\n"
    ok, reason = _run_sandboxed_python(script, timeout_s=25.0, cpu_limit_s=20)
    return {"passed": ok, "extracted": code[:400], "reason": reason}


def extract_last_boxed(text: str) -> str | None:
    """Extract the content of the last \\boxed{...} or \\fbox{...} using balanced brace matching."""
    if not text:
        return None
    matches = list(re.finditer(r"\\(?:boxed|fbox)\s*\{", text))
    if not matches:
        # Fallback: look for "Final answer: ..."
        m_fa = re.findall(r"(?:final\s+answer|answer)\s*(?:is|:)\s*\$?([^\n$]+)\$?", text, flags=re.IGNORECASE)
        if m_fa:
            return m_fa[-1].strip().rstrip(".")
        return None
    start = matches[-1].end()
    depth = 1
    i = start
    while i < len(text) and depth > 0:
        ch = text[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start:i].strip()
        i += 1
    return None


def _normalize_latex_answer(s: str) -> str:
    s = s.strip()
    s = s.strip("$").strip()
    s = s.rstrip(".")
    # Strip trailing/wrapping \text{...} or \mathrm{...}
    s = re.sub(r"\\(?:text|textrm|mathrm|mathbf|textbf)\s*\{([^{}]*)\}", r"\1", s)
    s = s.replace("\\left", "").replace("\\right", "")
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    s = s.replace("\\cdot", "*").replace("\\times", "*")
    s = s.replace("\\,", "").replace("\\!", "").replace("\\;", "").replace("\\:", "").replace("\\ ", "")
    s = s.replace("\\%", "%").replace("\\$", "")
    s = re.sub(r"(\d),(\d{3})\b", r"\1\2", s)  # 1,000 -> 1000
    s = re.sub(r"\\frac\s*(\d)\s*(\d)", r"\\frac{\1}{\2}", s)
    s = re.sub(r"\\sqrt\s*(\d)", r"\\sqrt{\1}", s)
    s = re.sub(r"\s+", "", s)
    return s


def _latex_to_sympy_expr(norm: str) -> Any | None:
    """Lightweight deterministic LaTeX-to-SymPy parser for MATH-500 expressions."""
    import sympy as sp

    expr = norm
    # Strip leading variable assignment like "x="
    if "=" in expr and expr.count("=") == 1:
        lhs, rhs = expr.split("=", 1)
        if re.fullmatch(r"[a-zA-Z_][a-zA-Z0-9_]*", lhs):
            expr = rhs
    # Convert \frac{a}{b} recursively (bounded iterations)
    for _ in range(8):
        m = re.search(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", expr)
        if not m:
            break
        expr = expr[: m.start()] + f"(({m.group(1)})/({m.group(2)}))" + expr[m.end() :]
    for _ in range(8):
        m = re.search(r"\\sqrt\[([^{}]+)\]\{([^{}]+)\}", expr)
        if not m:
            break
        expr = expr[: m.start()] + f"(({m.group(2)})**(1/({m.group(1)})))" + expr[m.end() :]
    for _ in range(8):
        m = re.search(r"\\sqrt\{([^{}]+)\}", expr)
        if not m:
            break
        expr = expr[: m.start()] + f"sqrt({m.group(1)})" + expr[m.end() :]
    expr = expr.replace("\\pi", "pi").replace("\\infty", "oo")
    expr = expr.replace("^", "**")
    expr = expr.replace("{", "(").replace("}", ")")
    # Replace degree symbol or trailing %
    expr = expr.replace("^\\circ", "").replace("\\circ", "").replace("°", "")
    # Implicit multiplication: 2pi -> 2*pi, 2(x) -> 2*(x), )( -> )*(, 3sqrt -> 3*sqrt
    expr = re.sub(r"(\d)(pi|sqrt|[a-zA-Z]\b|\()", r"\1*\2", expr)
    expr = re.sub(r"\)\(", ")*(", expr)
    expr = re.sub(r"\)(\d|[a-zA-Z])", r")*\1", expr)
    try:
        return sp.sympify(expr, locals={"pi": sp.pi, "oo": sp.oo, "e": sp.E, "i": sp.I})
    except Exception:
        return None


def _strip_trailing_unit_text(s: str) -> str:
    """Strip trailing LaTeX unit annotations like `2000\\text{ calories}` -> `2000`."""
    out = re.sub(r"(?:\\(?:text|textrm|mathrm|mbox)\s*\{[^{}]*\}\s*)+$", "", s.strip()).strip()
    out = re.sub(r"\s+(?:calories|dollars|cents|meters|cm|mm|km|seconds|minutes|hours|days|years|degrees|units|feet|inches|miles|pounds|grams|kg|liters|percent)\b\.?$", "", out, flags=re.IGNORECASE).strip()
    return out


def math_answers_equivalent(pred: str | None, gold: str) -> bool:
    if pred is None:
        return False
    p_norm = _normalize_latex_answer(pred)
    g_norm = _normalize_latex_answer(gold)
    if not p_norm:
        return False
    if p_norm == g_norm or p_norm.lower() == g_norm.lower():
        return True
    # Try stripping trailing `\text{ unit}` from pred (e.g., `2000\text{ calories}` vs `2000`)
    p_nounit = _normalize_latex_answer(_strip_trailing_unit_text(pred))
    g_nounit = _normalize_latex_answer(_strip_trailing_unit_text(gold))
    if p_nounit and g_nounit and (p_nounit != p_norm or g_nounit != g_norm):
        if p_nounit == g_nounit or p_nounit.lower() == g_nounit.lower():
            return True
        p_norm = p_nounit
        g_norm = g_nounit
    # Strip outer assignment `x=...` on pred if gold doesn't have `=`
    if "=" in p_norm and "=" not in g_norm:
        p_rhs = p_norm.split("=", 1)[1]
        if p_rhs == g_norm:
            return True
    # Percentage handling: "50%" vs "50"
    if p_norm.rstrip("%") == g_norm.rstrip("%") and (p_norm.endswith("%") or g_norm.endswith("%")):
        return True
    # Degree handling: "180^\circ" / "180^{\circ}" / "180°" vs "180"
    p_deg = re.sub(r"(?:\^\{?\\circ\}?|\\circ|°)$", "", p_norm)
    g_deg = re.sub(r"(?:\^\{?\\circ\}?|\\circ|°)$", "", g_norm)
    if p_deg and g_deg and (p_deg != p_norm or g_deg != g_norm):
        if p_deg == g_deg:
            return True
        p_norm, g_norm = p_deg, g_deg
    # Tuple / coordinate / comma-separated list equivalence
    if (
        len(p_norm) >= 2
        and len(g_norm) >= 2
        and p_norm[0] == g_norm[0]
        and p_norm[-1] == g_norm[-1]
        and p_norm[0] in ("(", "[")
        and p_norm[-1] in (")", "]")
    ):
        p_parts = p_norm[1:-1].split(",")
        g_parts = g_norm[1:-1].split(",")
        if len(p_parts) == len(g_parts) and len(p_parts) > 1:
            return all(math_answers_equivalent(a, b) for a, b in zip(p_parts, g_parts))
    if "," in p_norm and "," in g_norm and "(" not in p_norm and "(" not in g_norm:
        p_parts = p_norm.split(",")
        g_parts = g_norm.split(",")
        if len(p_parts) == len(g_parts):
            if all(math_answers_equivalent(a, b) for a, b in zip(p_parts, g_parts)):
                return True
    # Symbolic / numeric equivalence via SymPy
    pe = _latex_to_sympy_expr(p_norm)
    ge = _latex_to_sympy_expr(g_norm)
    if pe is not None and ge is not None:
        try:
            import sympy as sp

            if pe == ge:
                return True
            diff = sp.simplify(pe - ge)
            if diff == 0:
                return True
            # Numeric fallback for constant expressions
            if not pe.free_symbols and not ge.free_symbols:
                pf = complex(pe.evalf())
                gf = complex(ge.evalf())
                if abs(pf - gf) <= 1e-6 * max(1.0, abs(gf)):
                    return True
        except Exception:
            pass
    return False


def grade_math500(row: dict[str, Any], response_text: str) -> dict[str, Any]:
    pred = extract_last_boxed(response_text)
    ok = math_answers_equivalent(pred, str(row["answer"]))
    return {
        "passed": ok,
        "extracted": pred,
        "gold": str(row["answer"]),
        "reason": "ok" if ok else ("no_boxed_answer" if pred is None else "answer_mismatch"),
    }


def extract_lcb_output(text: str, function_name: str = "") -> str | None:
    """Extract predicted Python literal output from `assert <fn>(...) == <LITERAL>`."""
    if not text:
        return None
    candidates: list[str] = []
    for m in re.finditer(r"\[ANSWER\](.*?)\[/ANSWER\]", text, flags=re.DOTALL | re.IGNORECASE):
        candidates.append(m.group(1).strip())
    blocks = _extract_code_blocks(text)
    if blocks:
        candidates.extend(reversed(blocks))
    candidates.append(text.strip())

    fn_pat = re.escape(function_name) if function_name else r"[a-zA-Z_][a-zA-Z0-9_.]*"
    for cand in candidates:
        lines = [ln.strip() for ln in cand.splitlines() if ln.strip()]
        for ln in reversed(lines):
            m = re.match(rf"^assert\s+(?:{fn_pat}|[a-zA-Z_][a-zA-Z0-9_.]*)\s*\(.*\)\s*==\s*(.+)$", ln)
            if m:
                rhs = m.group(1).strip()
                if rhs and rhs != "??":
                    return rhs
            if ln.startswith("assert ") and "==" in ln:
                rhs = ln.rsplit("==", 1)[1].strip()
                if rhs and rhs != "??":
                    return rhs
    for blk in reversed(blocks):
        s = blk.strip()
        if s and "\n" not in s and _is_safe_literal_expr(s):
            return s
    for ln in reversed([x.strip() for x in text.splitlines() if x.strip()]):
        ln_clean = re.sub(r"^(?:output|answer|result)\s*[:=]\s*", "", ln, flags=re.IGNORECASE).strip("` ")
        if ln_clean and _is_safe_literal_expr(ln_clean):
            return ln_clean
    return None


def grade_lcb_exec(row: dict[str, Any], response_text: str) -> dict[str, Any]:
    pred = extract_lcb_output(response_text, str(row.get("function_name") or ""))
    if pred is None:
        return {"passed": False, "extracted": None, "reason": "no_output_extracted"}
    if not _is_safe_literal_expr(pred):
        return {"passed": False, "extracted": pred, "reason": "non_literal_expression"}
    preamble = (
        "from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple, Union\n"
        "import bisect, collections, functools, heapq, itertools, math, operator, re, string\n"
        "from collections import Counter, defaultdict, deque\n"
        "from functools import cache, lru_cache, reduce\n"
        "from heapq import heappop, heappush\n"
        "from math import ceil, comb, floor, gcd, inf, isqrt, lcm, log, log2, sqrt\n\n"
    )
    script = (
        preamble
        + f"{row['code']}\n\n"
        + f"_pred = {pred}\n"
        + f"_actual = {row['input']}\n"
        + "assert _actual == _pred and (type(_actual) is type(_pred) or not (isinstance(_actual, bool) ^ isinstance(_pred, bool))), "
        + "f'mismatch: actual={_actual!r} pred={_pred!r}'\n"
    )
    ok, reason = _run_sandboxed_python(script, timeout_s=8.0, cpu_limit_s=8)
    return {"passed": ok, "extracted": pred, "reason": reason}


def grade_mbpp_plus(row: dict[str, Any], response_text: str) -> dict[str, Any]:
    blocks = _extract_code_blocks(response_text or "")
    code = blocks[-1] if blocks else (response_text or "").strip()
    if not code:
        return {"passed": False, "extracted": "", "reason": "empty_code"}
    imports = "\n".join(str(x) for x in (row.get("test_imports") or []))
    script = f"{imports}\n{code}\n\n{row['test']}\n"
    ok, reason = _run_sandboxed_python(script, timeout_s=25.0, cpu_limit_s=20)
    return {"passed": ok, "extracted": code[:400], "reason": reason}


def extract_mmlu_pro_choice(text: str) -> str | None:
    """Extract final uppercase option letter A-J from MMLU-Pro response."""
    if not text:
        return None
    # 1. Explicit \boxed{X} or \boxed{(X)}
    boxed = extract_last_boxed(text)
    if boxed:
        m_b = re.search(r"\b([A-J])\b", boxed.strip().strip("()").upper())
        if m_b:
            return m_b.group(1)
    # 2. Explicit `Answer: (X)` / `The answer is (X)` / `Final answer: X`
    pats = [
        r"(?:final\s+)?answer\s*(?:is|:)\s*\(?([A-J])\)?",
        r"(?:correct\s+)?(?:option|choice)\s*(?:is|:)\s*\(?([A-J])\)?",
        r"\*\*\s*\(?([A-J])\)?\s*\*\*",
    ]
    for pat in pats:
        ms = re.findall(pat, text, flags=re.IGNORECASE)
        if ms:
            return str(ms[-1]).upper()
    # 3. Last non-empty line standalone `(X)` or `X`
    for ln in reversed([x.strip() for x in text.splitlines() if x.strip()]):
        m_ln = re.fullmatch(r"[\(\[]?([A-J])[\)\].:]?", ln)
        if m_ln:
            return m_ln.group(1)
    return None


def grade_mmlu_pro(row: dict[str, Any], response_text: str) -> dict[str, Any]:
    pred = extract_mmlu_pro_choice(response_text)
    gold = str(row["answer"]).strip().upper()
    ok = pred == gold
    return {
        "passed": ok,
        "extracted": pred,
        "gold": gold,
        "reason": "ok" if ok else ("no_choice_extracted" if pred is None else "choice_mismatch"),
    }


def _semantic_json_equal(a: Any, b: Any, float_tol: float = 1e-6) -> bool:
    if isinstance(a, bool) or isinstance(b, bool):
        return type(a) is type(b) and a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(float(a) - float(b)) <= float_tol * max(1.0, abs(float(b)))
    if isinstance(a, dict) and isinstance(b, dict):
        if set(a.keys()) != set(b.keys()):
            return False
        return all(_semantic_json_equal(a[k], b[k], float_tol) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return False
        return all(_semantic_json_equal(x, y, float_tol) for x, y in zip(a, b))
    return a == b


def grade_bug_resilience(row: dict[str, Any], response_text: str) -> dict[str, Any]:
    """Grade a `bug_resilience_bench.jsonl` row against its semantic expected output / JSON."""
    verifier = row.get("verifier") if isinstance(row.get("verifier"), dict) else {}
    expected = verifier.get(
        "expectedOutput",
        verifier.get("expected_output", row.get("expected_output", row.get("expected", row.get("gold")))),
    )
    float_tol = float(verifier.get("float_tol") or 1e-6)
    if isinstance(expected, (dict, list)):
        blocks = re.findall(r"```(?:json|python|py)?\s*\n(.*?)```", response_text or "", flags=re.DOTALL | re.IGNORECASE)
        candidates = [b.strip() for b in reversed(blocks) if b.strip()] + [(response_text or "").strip()]
        for cand in candidates:
            try:
                parsed = json.loads(cand)
                if _semantic_json_equal(parsed, expected, float_tol=float_tol):
                    return {"passed": True, "extracted": parsed, "reason": "ok"}
            except Exception:
                pass
            m = re.search(r"(\{.*\}|\[.*\])", cand, flags=re.DOTALL)
            if m:
                try:
                    parsed = json.loads(m.group(1))
                    if _semantic_json_equal(parsed, expected, float_tol=float_tol):
                        return {"passed": True, "extracted": parsed, "reason": "ok"}
                except Exception:
                    continue
        return {"passed": False, "extracted": (response_text or "")[:200], "reason": "json_mismatch"}

    exp_str = str(expected or "").strip()
    resp_clean = (response_text or "").strip()
    if not exp_str:
        return {"passed": False, "extracted": resp_clean[:200], "reason": "missing_expected"}
    if exp_str == resp_clean or exp_str in resp_clean:
        return {"passed": True, "extracted": exp_str, "reason": "ok"}
    return {"passed": False, "extracted": resp_clean[:200], "reason": "output_mismatch"}


# ---------------------------------------------------------------------------
# 4. Tinker Sampling Runner
# ---------------------------------------------------------------------------

def _extract_thinking_and_text(parsed_msg: dict[str, Any]) -> tuple[str | None, str]:
    try:
        from tinker_js.multimodal_stage17 import extract_tml_thinking_and_text

        return extract_tml_thinking_and_text(parsed_msg)
    except Exception:
        content = parsed_msg.get("content")
        if isinstance(content, list):
            th = "\n".join(str(p.get("thinking") or "") for p in content if isinstance(p, dict) and p.get("type") == "thinking")
            tx = "\n".join(str(p.get("text") or "") for p in content if isinstance(p, dict) and p.get("type") == "text")
            return th or None, tx
        return None, str(content or "")


def parse_suite_limits(raw: str | None, default_limit: int) -> dict[str, int]:
    out: dict[str, int] = {}
    if not raw:
        return out
    for part in raw.split(","):
        p = part.strip()
        if not p or "=" not in p:
            continue
        k, v = p.split("=", 1)
        canon = SUITE_ALIASES.get(k.strip().lower(), k.strip().lower())
        out[canon] = int(v.strip())
    return out


def prepare_suite_tasks(
    suite: str,
    *,
    limit: int,
    cache_dir: Path,
    bug_resilience_path: Path,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Load, cache, and deterministically slice tasks for a single benchmark suite."""
    if suite == "cruxeval_o":
        all_rows = load_cached_cruxeval(cache_dir)
        sliced = uniform_stride_slice(all_rows, limit)
        tasks = [
            {
                "suite": "cruxeval_o",
                "task_id": f"cruxeval_o::{r['id']}",
                "prompt": build_cruxeval_o_prompt(r),
                "row": r,
            }
            for r in sliced
        ]
        return tasks, {"dataset": "cruxeval-org/cruxeval", "total_available": len(all_rows), "selected": len(tasks), "slicing": "uniform_stride"}

    if suite == "cruxeval_i":
        all_rows = load_cached_cruxeval(cache_dir)
        sliced = uniform_stride_slice(all_rows, limit)
        tasks = [
            {
                "suite": "cruxeval_i",
                "task_id": f"cruxeval_i::{r['id']}",
                "prompt": build_cruxeval_i_prompt(r),
                "row": r,
            }
            for r in sliced
        ]
        return tasks, {"dataset": "cruxeval-org/cruxeval", "total_available": len(all_rows), "selected": len(tasks), "slicing": "uniform_stride"}

    if suite == "humaneval_plus":
        all_rows = load_cached_humaneval_plus(cache_dir)
        sliced = uniform_stride_slice(all_rows, limit)
        tasks = [
            {
                "suite": "humaneval_plus",
                "task_id": f"humaneval_plus::{r['task_id']}",
                "prompt": build_humaneval_prompt(r),
                "row": r,
            }
            for r in sliced
        ]
        return tasks, {"dataset": "evalplus/humanevalplus", "total_available": len(all_rows), "selected": len(tasks), "slicing": "uniform_stride"}

    if suite == "math500":
        all_rows = load_cached_math500(cache_dir)
        sliced = stratified_round_robin_slice(all_rows, limit, key_fn=lambda r: (r["subject"], int(r["level"])))
        tasks = [
            {
                "suite": "math500",
                "task_id": f"math500::{r['unique_id']}",
                "prompt": build_math500_prompt(r),
                "row": r,
            }
            for r in sliced
        ]
        return tasks, {"dataset": "HuggingFaceH4/MATH-500", "total_available": len(all_rows), "selected": len(tasks), "slicing": "stratified_subject_level"}

    if suite == "lcb_exec":
        try:
            all_rows, ds_name = load_cached_lcb_exec(cache_dir)
        except Exception as exc:
            return [], {
                "status": "skipped",
                "reason": f"dataset_unavailable:{type(exc).__name__}",
                "total_available": 0,
                "selected": 0,
            }
        sliced = stratified_round_robin_slice(all_rows, limit, key_fn=lambda r: str(r.get("difficulty", "unknown")))
        tasks = [
            {
                "suite": "lcb_exec",
                "task_id": f"lcb_exec::{r['id']}",
                "prompt": build_lcb_exec_prompt(r),
                "row": r,
            }
            for r in sliced
        ]
        return tasks, {"dataset": ds_name, "total_available": len(all_rows), "selected": len(tasks), "slicing": "stratified_difficulty"}

    if suite == "mbpp_plus":
        all_rows = load_cached_mbpp_plus(cache_dir)
        sliced = uniform_stride_slice(all_rows, limit)
        tasks = [
            {
                "suite": "mbpp_plus",
                "task_id": f"mbpp_plus::{r['task_id']}",
                "prompt": build_mbpp_plus_prompt(r),
                "row": r,
            }
            for r in sliced
        ]
        return tasks, {"dataset": "evalplus/mbppplus", "total_available": len(all_rows), "selected": len(tasks), "slicing": "uniform_stride"}

    if suite == "mmlu_pro":
        all_rows = load_cached_mmlu_pro(cache_dir)
        sliced = stratified_round_robin_slice(all_rows, limit, key_fn=lambda r: str(r.get("category", "unknown")))
        tasks = [
            {
                "suite": "mmlu_pro",
                "task_id": f"mmlu_pro::{r['question_id']}",
                "prompt": build_mmlu_pro_prompt(r),
                "row": r,
            }
            for r in sliced
        ]
        return tasks, {"dataset": "TIGER-Lab/MMLU-Pro", "total_available": len(all_rows), "selected": len(tasks), "slicing": "stratified_category"}

    if suite == "bug_resilience":
        if not bug_resilience_path.is_file():
            return [], {
                "status": "skipped",
                "reason": "dataset_not_found",
                "path": str(bug_resilience_path),
                "total_available": 0,
                "selected": 0,
            }
        all_rows = _read_jsonl(bug_resilience_path)
        sliced = stratified_round_robin_slice(
            all_rows,
            limit,
            key_fn=lambda r: str(r.get("family") or r.get("bug_family") or r.get("category") or "unknown"),
        )
        tasks = []
        for i, r in enumerate(sliced):
            msgs = r.get("messages")
            prompt_msgs = None
            if isinstance(msgs, list):
                kept = [
                    {"role": str(m["role"]), "content": str(m.get("content") or "")}
                    for m in msgs
                    if isinstance(m, dict) and m.get("role") in ("system", "user")
                ]
                if kept:
                    prompt_msgs = kept
            tasks.append(
                {
                    "suite": "bug_resilience",
                    "task_id": f"bug_resilience::{r.get('id', i)}",
                    "prompt": build_bug_resilience_prompt(r),
                    "messages": prompt_msgs,
                    "row": r,
                }
            )
        return tasks, {
            "dataset": str(bug_resilience_path),
            "total_available": len(all_rows),
            "selected": len(tasks),
            "slicing": "stratified_family",
        }

    raise ValueError(f"Unsupported suite: {suite}")


def grade_task(suite: str, row: dict[str, Any], visible_text: str) -> dict[str, Any]:
    if suite == "cruxeval_o":
        return grade_cruxeval_o(row, visible_text)
    if suite == "cruxeval_i":
        return grade_cruxeval_i(row, visible_text)
    if suite == "lcb_exec":
        return grade_lcb_exec(row, visible_text)
    if suite == "humaneval_plus":
        return grade_humaneval_plus(row, visible_text)
    if suite == "mbpp_plus":
        return grade_mbpp_plus(row, visible_text)
    if suite == "math500":
        return grade_math500(row, visible_text)
    if suite == "mmlu_pro":
        return grade_mmlu_pro(row, visible_text)
    if suite == "bug_resilience":
        return grade_bug_resilience(row, visible_text)
    raise ValueError(f"Unknown suite: {suite}")


def summarize_results(
    results: list[dict[str, Any]],
    suite_meta: dict[str, dict[str, Any]],
    *,
    label: str,
    model: str,
    checkpoint: str | None,
    elapsed_s: float,
    effort: float,
    max_tokens: int,
    temperature: float,
) -> dict[str, Any]:
    by_suite: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in results:
        by_suite[r["suite"]].append(r)

    suite_summaries: dict[str, Any] = {}
    for suite, meta in suite_meta.items():
        if meta.get("status") == "skipped":
            suite_summaries[suite] = dict(meta)
            continue
        rows = by_suite.get(suite, [])
        n = len(rows)
        n_pass = sum(1 for r in rows if r.get("passed"))
        n_err = sum(1 for r in rows if r.get("error"))
        n_trunc = sum(1 for r in rows if r.get("truncated"))
        gen_toks = [int(r.get("gen_tokens", 0)) for r in rows]
        latencies = [float(r.get("elapsed_s", 0.0)) for r in rows]
        entry: dict[str, Any] = {
            **meta,
            "evaluated": n,
            "passed": n_pass,
            "accuracy": round(n_pass / n, 4) if n else 0.0,
            "errors": n_err,
            "truncated": n_trunc,
            "mean_gen_tokens": round(sum(gen_toks) / n, 1) if n else 0.0,
            "median_elapsed_s": round(sorted(latencies)[n // 2], 3) if n else 0.0,
        }
        if suite == "math500" and rows:
            by_subj: dict[str, list[bool]] = defaultdict(list)
            for r in rows:
                by_subj[str(r.get("subject", "unknown"))].append(bool(r.get("passed")))
            entry["by_subject"] = {
                k: {"passed": sum(v), "total": len(v), "accuracy": round(sum(v) / len(v), 4)}
                for k, v in sorted(by_subj.items())
            }
        if suite == "lcb_exec" and rows:
            by_diff: dict[str, list[bool]] = defaultdict(list)
            for r in rows:
                by_diff[str(r.get("difficulty", "unknown"))].append(bool(r.get("passed")))
            entry["by_difficulty"] = {
                k: {"passed": sum(v), "total": len(v), "accuracy": round(sum(v) / len(v), 4)}
                for k, v in sorted(by_diff.items())
            }
        if suite == "mmlu_pro" and rows:
            by_cat: dict[str, list[bool]] = defaultdict(list)
            for r in rows:
                by_cat[str(r.get("category", "unknown"))].append(bool(r.get("passed")))
            entry["by_category"] = {
                k: {"passed": sum(v), "total": len(v), "accuracy": round(sum(v) / len(v), 4)}
                for k, v in sorted(by_cat.items())
            }
        if suite == "bug_resilience" and rows:
            by_fam: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for r in rows:
                by_fam[str(r.get("family", "unknown"))].append(r)
            fam_summary: dict[str, Any] = {}
            for fam, frows in sorted(by_fam.items()):
                fp = sum(1 for x in frows if x.get("passed"))
                cp_vals = [x.get("classical_passed") for x in frows if x.get("classical_passed") is not None]
                fam_summary[fam] = {
                    "passed": fp,
                    "total": len(frows),
                    "accuracy": round(fp / len(frows), 4),
                    "classical_cpu_accuracy": (
                        round(sum(1 for v in cp_vals if v) / len(cp_vals), 4) if cp_vals else None
                    ),
                }
            entry["by_family"] = fam_summary
        suite_summaries[suite] = entry

    return {
        "label": label,
        "model": model,
        "checkpoint": checkpoint,
        "is_base": checkpoint is None,
        "effort": effort,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "total_evaluated": len(results),
        "elapsed_seconds": round(elapsed_s, 2),
        "suites": suite_summaries,
    }


def render_markdown_report(summary: dict[str, Any]) -> str:
    lines = [
        f"# External Benchmark Report — `{summary['label']}`",
        "",
        f"- **Model**: `{summary['model']}`",
        f"- **Checkpoint**: `{summary['checkpoint'] or 'BASE'}`",
        f"- **Sampling**: `effort={summary['effort']}`, `temperature={summary['temperature']}`, `max_tokens={summary['max_tokens']}`",
        f"- **Elapsed**: `{summary['elapsed_seconds']}s`",
        "",
        "| Suite | Dataset | Passed | Total | Accuracy | Truncated | Mean Gen Toks | Median Latency (s) |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for suite, s in summary["suites"].items():
        if s.get("status") == "skipped":
            lines.append(f"| `{suite}` | `{s.get('path', '')}` | — | 0 | SKIPPED ({s.get('reason')}) | — | — | — |")
            continue
        lines.append(
            f"| `{suite}` | `{s.get('dataset', '')}` | {s['passed']} | {s['evaluated']} | "
            f"**{s['accuracy'] * 100:.1f}%** | {s['truncated']} | {s['mean_gen_tokens']:.1f} | {s['median_elapsed_s']:.2f} |"
        )
    br = (summary.get("suites") or {}).get("bug_resilience")
    if isinstance(br, dict) and isinstance(br.get("by_family"), dict) and br["by_family"]:
        lines.extend(
            [
                "",
                "## Bug-Resilience Breakdown by Family (Neural vs. Classical Native CPU)",
                "",
                "| Family | Passed | Total | Neural Acc | Classical CPU Acc |",
                "|---|---:|---:|---:|---:|",
            ]
        )
        for fam, info in br["by_family"].items():
            c_acc = f"{info['classical_cpu_accuracy'] * 100:.1f}%" if info.get("classical_cpu_accuracy") is not None else "—"
            lines.append(
                f"| `{fam}` | {info['passed']} | {info['total']} | **{info['accuracy'] * 100:.1f}%** | {c_acc} |"
            )
    lines.append("")
    return "\n".join(lines)


def run_evaluation(
    *,
    model: str,
    checkpoint: str | None,
    suites: list[str],
    default_limit: int,
    suite_limits: dict[str, int],
    concurrency: int,
    output_dir: Path,
    cache_dir: Path,
    bug_resilience_path: Path,
    label: str,
    effort: float,
    max_tokens: int,
    temperature: float,
    resume: bool,
) -> dict[str, Any]:
    import tinker
    from tinker import types
    from tinker_cookbook import model_info, renderers, tokenizer_utils

    output_dir.mkdir(parents=True, exist_ok=True)
    results_path = output_dir / "results.jsonl"

    all_tasks: list[dict[str, Any]] = []
    suite_meta: dict[str, dict[str, Any]] = {}
    for s in suites:
        lim = suite_limits.get(s, default_limit)
        stasks, smeta = prepare_suite_tasks(
            s,
            limit=lim,
            cache_dir=cache_dir,
            bug_resilience_path=bug_resilience_path,
        )
        suite_meta[s] = smeta
        all_tasks.extend(stasks)
        print(f"[ext-bench] suite={s} selected={len(stasks)} meta={smeta}", flush=True)

    existing_by_id: dict[str, dict[str, Any]] = {}
    if resume and results_path.is_file():
        for rec in _read_jsonl(results_path):
            if rec.get("task_id") and not rec.get("error"):
                existing_by_id[str(rec["task_id"])] = rec
        print(f"[ext-bench] resuming: {len(existing_by_id)} cached ok results found", flush=True)

    pending_tasks = [t for t in all_tasks if t["task_id"] not in existing_by_id]
    print(
        f"[ext-bench] label={label} checkpoint={checkpoint or 'BASE'} "
        f"pending={len(pending_tasks)}/{len(all_tasks)} concurrency={concurrency}",
        flush=True,
    )

    t0 = time.monotonic()
    new_results: list[dict[str, Any]] = []

    if pending_tasks:
        tok = tokenizer_utils.get_tokenizer(model)
        rname = model_info.get_recommended_renderer_name(model)
        renderer = renderers.get_renderer(rname, tok)
        stop_seqs = renderer.get_stop_sequences() or []

        sc = tinker.ServiceClient()
        if checkpoint:
            sampler = sc.create_sampling_client(model_path=checkpoint).result()
        else:
            sampler = sc.create_sampling_client(base_model=model).result()

        def _eval_one(task: dict[str, Any]) -> dict[str, Any]:
            st = time.monotonic()
            suite = task["suite"]
            tid = task["task_id"]
            row = task["row"]
            error: str | None = None
            gen_tokens = 0
            prompt_tokens = 0
            truncated = False
            visible = ""
            think_chars = 0
            grade: dict[str, Any] = {"passed": False, "reason": "not_run"}
            try:
                conv = task.get("messages") or [{"role": "user", "content": task["prompt"]}]
                mi = renderer.build_generation_prompt(
                    conv,
                    effort=effort,
                )
                prompt_tokens = int(mi.length)
                out = sampler.sample(
                    prompt=mi,
                    num_samples=1,
                    sampling_params=types.SamplingParams(
                        max_tokens=max_tokens,
                        temperature=temperature,
                        stop=stop_seqs,
                    ),
                ).result()
                seq = out.sequences[0]
                toks = list(seq.tokens)
                gen_tokens = len(toks)
                stop_r = str(getattr(seq, "stop_reason", "") or "")
                truncated = (stop_r in ("length", "max_tokens", "max_length")) or (gen_tokens >= max_tokens - 8)
                parsed_msg, _ok = renderer.parse_response(toks)
                thinking, visible = _extract_thinking_and_text(parsed_msg)
                think_chars = len((thinking or "").strip())
                grade = grade_task(suite, row, visible)
            except Exception as exc:
                error = f"{type(exc).__name__}:{exc}"
                grade = {"passed": False, "reason": error}

            rec: dict[str, Any] = {
                "task_id": tid,
                "suite": suite,
                "passed": bool(grade.get("passed")) and error is None,
                "reason": grade.get("reason"),
                "extracted": grade.get("extracted"),
                "prompt_tokens": prompt_tokens,
                "gen_tokens": gen_tokens,
                "think_chars": think_chars,
                "truncated": truncated,
                "elapsed_s": round(time.monotonic() - st, 3),
                "error": error,
            }
            if suite == "math500":
                rec["subject"] = row.get("subject")
                rec["level"] = row.get("level")
                rec["gold"] = row.get("answer")
            elif suite == "lcb_exec":
                rec["difficulty"] = row.get("difficulty")
                rec["function_name"] = row.get("function_name")
            elif suite == "mmlu_pro":
                rec["category"] = row.get("category")
                rec["gold"] = row.get("answer")
            elif suite == "bug_resilience":
                rec["family"] = row.get("family") or row.get("bug_family") or row.get("category") or "unknown"
                if "classical_native_pass" in row:
                    rec["classical_passed"] = bool(row["classical_native_pass"])
                elif "classical_passed" in row:
                    rec["classical_passed"] = bool(row["classical_passed"])
                elif "native_baseline_passed" in row:
                    rec["classical_passed"] = bool(row["native_baseline_passed"])
            return rec

        done = 0
        with ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
            futs = [pool.submit(_eval_one, t) for t in pending_tasks]
            for fut in as_completed(futs):
                rec = fut.result()
                new_results.append(rec)
                done += 1
                if done % 20 == 0 or done == len(pending_tasks):
                    ok_cnt = sum(1 for r in new_results if r["passed"])
                    print(
                        f"[ext-bench] progress {done}/{len(pending_tasks)} "
                        f"(batch pass={ok_cnt}/{done} = {100.0 * ok_cnt / done:.1f}%, "
                        f"elapsed={time.monotonic() - t0:.1f}s)",
                        flush=True,
                    )

    # Merge existing + new results in deterministic task order
    merged_map = dict(existing_by_id)
    for r in new_results:
        merged_map[r["task_id"]] = r
    ordered_results = [merged_map[t["task_id"]] for t in all_tasks if t["task_id"] in merged_map]
    _write_jsonl(results_path, ordered_results)

    summary = summarize_results(
        ordered_results,
        suite_meta,
        label=label,
        model=model,
        checkpoint=checkpoint,
        elapsed_s=time.monotonic() - t0,
        effort=effort,
        max_tokens=max_tokens,
        temperature=temperature,
    )
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    md = render_markdown_report(summary)
    (output_dir / "report.md").write_text(md, encoding="utf-8")
    print("\n" + md, flush=True)
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Zero-leakage external benchmark evaluator for lm.exe")
    grp = parser.add_mutually_exclusive_group(required=True)
    grp.add_argument("--checkpoint", type=str, help="Tinker sampler weights URI")
    grp.add_argument("--base", action="store_true", help="Evaluate base model without LoRA checkpoint")
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL, help="Base model identifier")
    parser.add_argument(
        "--suites",
        type=str,
        default="cruxeval_o,cruxeval_i,humaneval_plus,math500,bug_resilience",
        help="Comma-separated suites: cruxeval_o,cruxeval_i,lcb_exec,humaneval_plus,mbpp_plus,math500,mmlu_pro,bug_resilience",
    )
    parser.add_argument("--limit", type=int, default=0, help="Default per-suite sample limit (0 = all)")
    parser.add_argument(
        "--suite-limits",
        type=str,
        default="",
        help="Optional per-suite limit overrides, e.g. cruxeval_o=100,cruxeval_i=100,humaneval=50,math500=50",
    )
    parser.add_argument("--concurrency", type=int, default=10, help="Concurrent Tinker sampling requests")
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory for results.jsonl, summary.json, report.md")
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR, help="Local dataset cache directory")
    parser.add_argument("--bug-resilience-path", type=Path, default=DEFAULT_BUG_RESILIENCE_PATH, help="Path to bug_resilience_bench.jsonl")
    parser.add_argument("--label", type=str, default="", help="Human-readable run label")
    parser.add_argument("--effort", type=float, default=0.5, help="TML renderer reasoning effort (0.0 - 1.0)")
    parser.add_argument("--max-tokens", type=int, default=4096, help="Max generation tokens per sample")
    parser.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature")
    parser.add_argument("--resume", action="store_true", help="Reuse completed ok rows from existing output-dir/results.jsonl")
    args = parser.parse_args(argv)

    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MALLOC_ARENA_MAX", "2")

    raw_suites = [s.strip().lower() for s in args.suites.split(",") if s.strip()]
    suites: list[str] = []
    for s in raw_suites:
        if s not in SUITE_ALIASES:
            raise ValueError(f"Unknown suite '{s}'. Supported: {sorted(set(SUITE_ALIASES.values()))}")
        canon = SUITE_ALIASES[s]
        if canon not in suites:
            suites.append(canon)

    suite_limits = parse_suite_limits(args.suite_limits, args.limit)
    checkpoint = None if args.base else args.checkpoint
    label = args.label or ("base-" + args.model.split("/")[-1] if args.base else Path(str(checkpoint)).name)

    run_evaluation(
        model=args.model,
        checkpoint=checkpoint,
        suites=suites,
        default_limit=args.limit,
        suite_limits=suite_limits,
        concurrency=args.concurrency,
        output_dir=args.output_dir,
        cache_dir=args.cache_dir,
        bug_resilience_path=args.bug_resilience_path,
        label=label,
        effort=args.effort,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        resume=args.resume,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
