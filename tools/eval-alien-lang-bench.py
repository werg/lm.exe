#!/usr/bin/env python3
"""AlienLangBench v1 Evaluator — Pure Held-Out Zero-Shot Generalization Benchmark.

Evaluates any Tinker model or sampler checkpoint on `runs/alien-lang-bench-v1/benchmark.jsonl`
with strict protocol-locked `--resume`, deterministic `verify_alien_lang_prediction`, and
Markdown + JSON scoreboards breaking down:
  - Overall (`86` tasks)
  - Pillar A (`esoteric_oss`: `uxntal`, `uiua`, `icon`, `rexx`, `snobol4`) vs
    Pillar B (`novel_spec`: `stackflux`, `termrule`, `gridflow`)
  - Per-Language
  - Per-Task-Mode (`execute` vs `repair_or_synth`)
  - Full `Language x Task-Mode` matrix
  - Accuracy, Mean Tokens, and Tokens / Verified Success
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import threading
import time
from typing import Any

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(_REPO_ROOT / "training"), str(_REPO_ROOT / "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)


DEFAULT_MODEL = "thinkingmachines/Inkling-2-Mini:peft:65536:free"
DEFAULT_BENCHMARK = _REPO_ROOT / "runs" / "alien-lang-bench-v1" / "benchmark.jsonl"
PILLAR_ORDER: tuple[str, ...] = ("esoteric_oss", "novel_spec")
LANGUAGE_ORDER: tuple[str, ...] = (
    "uxntal",
    "uiua",
    "icon",
    "rexx",
    "snobol4",
    "stackflux",
    "termrule",
    "gridflow",
)
TASK_MODE_ORDER: tuple[str, ...] = ("execute", "repair_or_synth")

# Concise, task-agnostic language reference manuals for Pillar A (`--with-lang-spec`).
# Covers only core syntax, evaluation order, and I/O primitives — never task-specific hints.
ESOTERIC_LANG_SPECS: dict[str, str] = {
    "uxntal": """### Language Reference: Uxntal (Uxn 16-bit Stack VM + Varvara Devices)
- **Memory & Stacks**: 64KB RAM (`|0100` entry point); 256-byte working stack (`WST`) and return stack (`RST`).
- **Opcode Modifiers**: `2` = short (16-bit), `k` = keep (don't pop inputs), `r` = return stack (e.g. `ADD2`, `LDAk`, `STHr`).
- **Core Opcodes**: `LIT`/`#xx`/`#xxxx` push literal; `POP` `NIP` `SWP` `ROT` `DUP` `OVR` `EQU` `NEQ` `GTH` `LTH`; `ADD` `SUB` `MUL` `DIV` `AND` `ORA` `EOR` `SFT` (shift: high nibble left, low nibble right); `LDA`/`STA` (absolute mem), `LDZ`/`STZ` (zero-page), `DEI`/`DEO` (device read/write); `JMP`/`JCN`/`JSR` + `JMP2r` (return); `BRK` ends vector.
- **Addressing Runes**: `@label` defines label, `&sub` sublabel; `;label` pushes 16-bit abs addr, `,label` relative addr, `.label` zero-page byte; `!label` = `JMI` jump, `?label` = `JCI` conditional jump (jumps if top byte != 0), `label` bare = `JSI` call; `"text` emits raw ASCII bytes (no auto-NUL).
- **Varvara Device Ports**:
  - `|00 @System` (`#0f` `.System/state`: write `#80` to exit cleanly with status 0).
  - `|10 @Console` (`#10` vector, `#12` read byte, `#17` type, `#18` write byte to stdout, `#19` write byte to stderr).
  - `|a0 @File` (`#a2` success 2B, `#a4` stat 2B, `#a6` delete 1B, `#a7` append 1B: `0`=overwrite / `1`=append, `#a8` name 2B NUL-terminated ptr, `#aa` length 2B, `#ac` read 2B dest ptr, `#ae` write 2B src ptr). Second file device at `|b0 @File2`.
  - Writing `.File/name DEO2`, `.File/length DEO2`, then `.File/read DEO2` or `.File/write DEO2` performs I/O and stores bytes transferred in `.File/success DEI2`.""",
    "uiua": r"""### Language Reference: Uiua 0.19 (Stack-Based Tacit Array Language)
- **Execution Order**: Right-to-left on each line; values sit on a stack (top of stack is leftmost argument to a function). Comments start with `#`.
- **Bindings & Modifiers**: `Name ← expr` binds a value or function; `|` separates switch branches; `⟜` (on: keeps first arg below result), `⊙` (dip: hides top arg), `∘` (identity), `⋅` (gap: pops top), `∩` (both: applies to top 2), `Fork`/`⊃` (applies multiple funcs to same args), `⍜` (under: transform, apply, invert).
- **Stack & Array Ops**: `.` dup, `,` over, `:` flip, `;` pop; `[]` array, `{}` box array, `□` box, `⊔` unbox; `△` shape, `⧻` len, `⇡` range `0..n-1`, `⊂` join, `↙` take, `↘` drop, `⊏` select, `⊡` pick, `⇌` reverse, `⍆` sort, `◴` deduplicate, `▽` keep (mask, arr), `⊜` partition (splits by mask/key), `⊕` group, `/` reduce, `\` scan, `≡` rows (map over rows), `⍚` inventory (map over boxes).
- **Math & Comparison**: `+` `-` `×` `÷` `◿` (mod), `ⁿ` pow, `⌊` floor, `⌈` ceil, `⌵` abs, `↥` max, `↧` min, `=` `≠` `<` `≤` `>` `≥`. **Argument order**: for non-commutative dyadic ops (`-`, `÷`, `◿`, `<`, `≤`, `>`, `≥`), `op x y` evaluates **`y op x`** (e.g. `- 2 5` = `3`, `÷ 2 10` = `5`, `> 3 5` = `1`, `< 3 5` = `0`, `◿ 3 10` = `1`).
- **Strings & Side-Effect I/O**: Strings are rank-1 char arrays; `⋕` parse number; `$ ...` format string (`_` interpolates); `&p` print line to stdout, `&pf` print without newline; `&fras` read UTF-8 file to string, `&fwa` write string/bytes to file (`&fwa filename data`), `&var` read env var.""",
    "icon": """### Language Reference: Icon 9.5 (Goal-Directed Evaluation & Generators)
- **Goal-Directed Execution**: Every expression either *succeeds* (producing 1 or more values via backtracking) or *fails* (producing no value, aborting enclosing expression rather than returning null/false).
- **Generators & Control**: `1 to n`, `e1 | e2` (alternation), `!x` (generates elements of list/string/table/file); `every expr do body` exhausts all generated values; `if e then a else b` tests whether `e` succeeds; `while e do body`; `suspend expr` yields a value from a procedure and resumes on backtracking (`return expr` exits immediately with 1 value; `fail` fails).
- **Assignment & Data**: `:=` assign, `:=:` swap, `local x, y`; strings are 1-indexed (`s[1]` first char, `s[i:j]` slice, `*s` length, `||` concat); lists `[a, b]` (`put`/`push`/`pop`/`get`/`sort`), sets `set()`, tables `table(default_val)` (missing key returns `default_val`, e.g. `table(0)`!).
- **String Scanning**: `s ? expr` sets `&subject := s`, `&pos := 1`; `tab(i)` moves `&pos` to `i` returning matched substring, `move(k)` advances `k` chars, `upto(cset)`/`many(cset)`/`find(str)`/`match(str)`/`any(cset)` return positions (`&pos` is 1-based; `&pos` starts at 1, `tab(0)` takes rest of string).
- **File & Stdout I/O**: `write(e1, ...)` prints to stdout (or first arg if file handle `write(f, ...)`), `writes(...)` no newline; `open(path, "r"|"w"|"a")`, `read(f)` reads next line (fails at EOF!), `close(f)`.""",
    "rexx": """### Language Reference: Regina REXX 3.9 (Imperative Scripting & Stem Arrays)
- **Syntax & Variables**: Case-insensitive keywords and variable names (unassigned variable evaluates to its uppercase name!); comments `/* ... */`; string concat via space (`a b`), abutment (`ab`), or `||` (`a || b`).
- **Control Flow**: `IF cond THEN stmt [ELSE stmt]`; `DO ... END`, `DO i = start TO end [BY step] ... END`, `DO WHILE cond ... END`, `DO UNTIL cond ... END`; `SELECT; WHEN c THEN ...; OTHERWISE ...; END`; `CALL proc arg1, arg2` (result in `RESULT`) or `fn(arg1, arg2)`. Subroutines share caller variables UNLESS declared `PROCEDURE` (`PROCEDURE EXPOSE v1 v2 stem.` exposes listed vars/stems).
- **Associative Stems (Compound Variables)**: `stem. = 0` sets default value for all `stem.k`; `stem.key` substitutes the value of variable `key` (not literal `"key"`!).
- **Template Parsing (`PARSE`)**: `PARSE VAR str a b c` splits on whitespace (last var gets remainder); `PARSE VAR str a ',' b ':' c` splits on literal delimiters; `PARSE ARG ...` reads arguments; `PARSE UPPER VAR ...` uppercases first.
- **Built-ins & File I/O**: `LENGTH(s)`, `SUBSTR(s, pos, len)` (1-based), `POS(needle, hay)`, `WORD(s, n)`, `WORDS(s)`, `STRIP(s)`, `TRANSLATE(s)`, `LEFT`/`RIGHT`, `DATATYPE(x, 'N')`; `SAY expr` prints to stdout; `LINES(file)` > 0 while unread lines remain, `LINEIN(file)` reads 1 line, `LINEOUT(file, line)` appends 1 line (calling `LINEOUT(file)` with no 2nd arg closes the file!), `STREAM(file, 'C', 'OPEN WRITE REPLACE')` truncates/opens.""",
    "snobol4": """### Language Reference: CSNOBOL4 2.3 (Pattern-Directed Control Flow)
- **Line Layout**: Column 1: `*` starts a comment, non-blank starts a `LABEL`, blank starts an unlabeled statement; `+` or `.` in column 1 continues previous line; `END` in column 1 terminates program.
- **Statement Form**: `[LABEL] [SUBJECT] [PATTERN] [= REPLACEMENT] [:GOTO]`
  - Goto field `:S(L1)F(L2)` jumps to `L1` on success, `L2` on failure; `:(L)` unconditional jump; `S(L)` or `F(L)` alone falls through on the opposite outcome.
- **Expressions & Operators**: Whitespace is string concatenation (`A B`); arithmetic `+ - * /` requires spaces around binary operators (`N = N + 1`); predicates `EQ` `NE` `LT` `LE` `GT` `GE` (numeric), `IDENT(a, b)` `DIFFER(a, b)` `LGT(a, b)` (string) succeed (returning `""`) or fail!
- **Patterns**: `LEN(n)`, `SPAN(chars)` (longest non-empty run of chars), `BREAK(chars)` (up to char in set), `ANY(chars)`, `NOTANY(chars)`, `ARB` (shortest arbitrary match), `REM` (rest of string), `|` alternation, `P . VAR` conditional assignment on full match, `P $ VAR` immediate assignment. `SUBJ PAT = REPL` replaces first match (loop via `:S(LBL)` for global replace).
- **Tables, Arrays & File I/O**: `T = TABLE()` (`T<k>` defaults to `""`, `CONVERT(T, 'ARRAY')` converts to 2-col array `A<i,1>`, `A<i,2>`); `OUTPUT = expr` writes stdout; `INPUT('VAR', unit, , 'filename')` binds file read to `VAR` (reading `VAR` fails at EOF!), `OUTPUT('OVAR', unit, , 'filename')` binds file write to `OVAR` (`OVAR = line`), `ENDFILE(unit)` closes channel.""",
}


def _load_alien_bench_module() -> Any:
    path = _REPO_ROOT / "tools" / "build-alien-lang-bench.py"
    mod_name = "build_alien_lang_bench"
    if mod_name in sys.modules:
        return sys.modules[mod_name]
    spec = importlib.util.spec_from_file_location(mod_name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _parse_csv_filter(raw: str | None) -> list[str] | None:
    if raw is None:
        return None
    s = raw.strip()
    if not s or s.lower() == "all":
        return None
    return [p.strip() for p in s.split(",") if p.strip()]


def _prompt_messages_for_row(row: dict[str, Any], *, with_lang_spec: bool = False) -> list[dict[str, Any]]:
    """Strip final gold assistant turn so generation starts right after the user prompt.

    When `with_lang_spec=True`, prepends a concise, task-agnostic language reference manual
    to Pillar A (`esoteric_oss`) user prompts (Pillar B already carries its full spec in-context).
    """
    msgs = [dict(m) for m in (row.get("messages") or [])]
    while msgs and msgs[-1].get("role") == "assistant":
        msgs.pop()
    if with_lang_spec and row.get("pillar") == "esoteric_oss":
        spec = ESOTERIC_LANG_SPECS.get(str(row.get("language") or "").lower())
        if spec:
            for m in reversed(msgs):
                if m.get("role") == "user" and isinstance(m.get("content"), str):
                    m["content"] = f"{spec}\n\n{m['content']}"
                    break
    return msgs


def _aggregate_bucket(records: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(records)
    passed = sum(1 for r in records if r.get("passed"))
    errors = sum(1 for r in records if r.get("error"))
    tot_tokens = sum(int(r.get("gen_tokens") or 0) for r in records)
    acc = passed / n if n > 0 else 0.0
    mean_tokens = tot_tokens / n if n > 0 else 0.0
    tpvs = (tot_tokens / passed) if passed > 0 else None
    mean_score = float(np.mean([float(r.get("score") or 0.0) for r in records])) if n > 0 else 0.0
    return {
        "count": n,
        "passed": passed,
        "errors": errors,
        "accuracy": round(acc, 4),
        "mean_score": round(mean_score, 4),
        "total_tokens": tot_tokens,
        "mean_tokens": round(mean_tokens, 1),
        "tokens_per_verified_success": round(tpvs, 1) if tpvs is not None else None,
    }


def _fmt_pct(v: float | None) -> str:
    return f"{v * 100:.1f}%" if v is not None else "N/A"


def _fmt_num(v: float | None, decimals: int = 1) -> str:
    return f"{v:.{decimals}f}" if v is not None else "N/A"


def build_summary_and_markdown(
    *,
    records: list[dict[str, Any]],
    label: str,
    model: str,
    checkpoint: str | None,
    benchmark_path: Path,
    benchmark_sha256: str,
    elapsed_seconds: float,
    protocol: dict[str, Any],
) -> tuple[dict[str, Any], str]:
    overall = _aggregate_bucket(records)

    pillars_present = [p for p in PILLAR_ORDER if any(rec["pillar"] == p for rec in records)]
    for rec in records:
        if rec["pillar"] not in pillars_present:
            pillars_present.append(rec["pillar"])

    langs_present = [l for l in LANGUAGE_ORDER if any(rec["language"] == l for rec in records)]
    for rec in records:
        if rec["language"] not in langs_present:
            langs_present.append(rec["language"])

    modes_present = [m for m in TASK_MODE_ORDER if any(rec["task_mode"] == m for rec in records)]
    for rec in records:
        if rec["task_mode"] not in modes_present:
            modes_present.append(rec["task_mode"])

    by_pillar = {p: _aggregate_bucket([r for r in records if r["pillar"] == p]) for p in pillars_present}
    by_language: dict[str, Any] = {}
    for lang in langs_present:
        sub = [r for r in records if r["language"] == lang]
        agg = _aggregate_bucket(sub)
        agg["pillar"] = sub[0]["pillar"]
        by_language[lang] = agg

    by_task_mode = {m: _aggregate_bucket([r for r in records if r["task_mode"] == m]) for m in modes_present}

    by_lang_mode: dict[str, dict[str, Any]] = {}
    for lang in langs_present:
        by_lang_mode[lang] = {}
        for mode in modes_present:
            sub = [r for r in records if r["language"] == lang and r["task_mode"] == mode]
            if sub:
                by_lang_mode[lang][mode] = _aggregate_bucket(sub)

    summary = {
        "schema": "alien-lang-bench-v1/eval-summary/v1",
        "label": label,
        "model": model,
        "checkpoint": checkpoint,
        "benchmark_path": str(benchmark_path),
        "benchmark_sha256": benchmark_sha256,
        "elapsed_seconds": round(elapsed_seconds, 2),
        "protocol": protocol,
        "overall": overall,
        "by_pillar": by_pillar,
        "by_language": by_language,
        "by_task_mode": by_task_mode,
        "by_language_x_task_mode": by_lang_mode,
    }

    pillar_titles = {
        "esoteric_oss": "Pillar A — Unseen Ultra-Low-Resource OSS (`esoteric_oss`)",
        "novel_spec": "Pillar B — Novel Zero-Contamination Spec (`novel_spec`)",
    }

    lines = [
        f"# AlienLangBench v1 Scoreboard — `{label}`",
        "",
        f"- **Model**: `{model}`",
        f"- **Checkpoint**: `{checkpoint or '(base)'}`",
        f"- **Benchmark**: `{benchmark_path}` (`sha256:{benchmark_sha256[:12]}`)",
        f"- **Overall**: `{overall['passed']}/{overall['count']}` verified (**{_fmt_pct(overall['accuracy'])}**) | "
        f"**Mean Tokens**: `{_fmt_num(overall['mean_tokens'])}` | "
        f"**Tokens / Verified Success**: `{_fmt_num(overall['tokens_per_verified_success'])}`",
        "",
        "## Breakdown by Pillar",
        "",
        "| Pillar | Passed | Accuracy | Mean Tokens | Tokens / Verified Success |",
        "|---|---:|---:|---:|---:|",
    ]
    for p in pillars_present:
        b = by_pillar[p]
        lines.append(
            f"| {pillar_titles.get(p, f'`{p}`')} | {b['passed']}/{b['count']} | "
            f"{_fmt_pct(b['accuracy'])} | {_fmt_num(b['mean_tokens'])} | "
            f"{_fmt_num(b['tokens_per_verified_success'])} |"
        )
    lines.append(
        f"| **OVERALL** | **{overall['passed']}/{overall['count']}** | **{_fmt_pct(overall['accuracy'])}** | "
        f"**{_fmt_num(overall['mean_tokens'])}** | **{_fmt_num(overall['tokens_per_verified_success'])}** |"
    )

    lines.extend(
        [
            "",
            "## Breakdown by Task Mode (`execute` vs `repair_or_synth`)",
            "",
            "| Task Mode | Passed | Accuracy | Mean Tokens | Tokens / Verified Success |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for m in modes_present:
        b = by_task_mode[m]
        lines.append(
            f"| `{m}` | {b['passed']}/{b['count']} | {_fmt_pct(b['accuracy'])} | "
            f"{_fmt_num(b['mean_tokens'])} | {_fmt_num(b['tokens_per_verified_success'])} |"
        )

    lines.extend(
        [
            "",
            "## Breakdown by Language",
            "",
            "| Language | Pillar | Passed | Accuracy | `execute` | `repair_or_synth` | Mean Tokens | Tokens / Verified Success |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for lang in langs_present:
        b = by_language[lang]
        ex_cell = by_lang_mode.get(lang, {}).get("execute")
        rs_cell = by_lang_mode.get(lang, {}).get("repair_or_synth")
        ex_str = f"{ex_cell['passed']}/{ex_cell['count']} ({_fmt_pct(ex_cell['accuracy'])})" if ex_cell else "N/A"
        rs_str = f"{rs_cell['passed']}/{rs_cell['count']} ({_fmt_pct(rs_cell['accuracy'])})" if rs_cell else "N/A"
        lines.append(
            f"| `{lang}` | `{b['pillar']}` | {b['passed']}/{b['count']} | **{_fmt_pct(b['accuracy'])}** | "
            f"{ex_str} | {rs_str} | {_fmt_num(b['mean_tokens'])} | {_fmt_num(b['tokens_per_verified_success'])} |"
        )

    return summary, "\n".join(lines) + "\n"


def evaluate_alien_lang_bench(
    *,
    model: str,
    benchmark_path: Path,
    output_dir: Path,
    checkpoint: str | None = None,
    label: str = "alien-lang-bench",
    effort: float = 0.5,
    temperature: float = 0.0,
    max_tokens: int = 8192,
    max_ctx: int = 65536,
    concurrency: int = 4,
    pillars: list[str] | None = None,
    languages: list[str] | None = None,
    limit: int = 0,
    resume: bool = False,
    gold_smoke: bool = False,
    with_lang_spec: bool = False,
    enhance_prompts: bool = True,
    allow_state_note: bool = False,
) -> dict[str, Any]:
    ab = _load_alien_bench_module()
    verify_fn = ab.verify_alien_lang_prediction
    extract_gold_fn = ab.extract_assistant_text

    all_rows = [json.loads(ln) for ln in benchmark_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    rows = all_rows
    if pillars:
        pset = set(pillars)
        rows = [r for r in rows if r.get("pillar") in pset]
    if languages:
        lset = set(languages)
        rows = [r for r in rows if r.get("language") in lset]
    if limit > 0:
        rows = rows[:limit]

    output_dir.mkdir(parents=True, exist_ok=True)
    results_file = output_dir / "results.jsonl"
    config_file = output_dir / "run_config.json"

    bench_sha = hashlib.sha256(benchmark_path.read_bytes()).hexdigest()
    run_protocol = {
        "model": model,
        "checkpoint": checkpoint,
        "benchmark_sha256": bench_sha,
        "effort": float(effort),
        "temperature": float(temperature),
        "max_tokens": int(max_tokens),
        "max_ctx": int(max_ctx),
        "pillars": sorted(pillars) if pillars else None,
        "languages": sorted(languages) if languages else None,
        "limit": int(limit),
        "gold_smoke": bool(gold_smoke),
        "with_lang_spec": bool(with_lang_spec),
        "enhance_prompts": bool(enhance_prompts),
        "allow_state_note": bool(allow_state_note),
    }

    existing: dict[str, dict[str, Any]] = {}
    if resume and results_file.is_file():
        if not config_file.is_file():
            raise ValueError(
                f"Cannot --resume in {output_dir}: missing run_config.json protocol metadata; run fresh without --resume."
            )
        saved_cfg = json.loads(config_file.read_text(encoding="utf-8"))
        for key, expected_val in run_protocol.items():
            if saved_cfg.get(key) != expected_val:
                raise ValueError(
                    f"Cannot --resume in {output_dir}: protocol mismatch on {key}: "
                    f"saved={saved_cfg.get(key)!r} != requested={expected_val!r}"
                )
        for ln in results_file.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                rec = json.loads(ln)
                if rec.get("id") and not rec.get("error"):
                    existing[str(rec["id"])] = rec
        print(f"[eval-alien-lang-bench] protocol-locked resume: {len(existing)}/{len(rows)} cached tasks", flush=True)
    elif results_file.is_file() and not resume:
        results_file.unlink()

    config_file.write_text(
        json.dumps({**run_protocol, "label": label, "benchmark_path": str(benchmark_path)}, indent=2) + "\n",
        encoding="utf-8",
    )

    t0 = time.monotonic()
    sc = None
    sampler = None
    renderer = None
    stop_seqs: list[Any] = []
    extract_parts = None

    if not gold_smoke:
        import tinker
        from tinker_cookbook import model_info, renderers, tokenizer_utils
        from tinker_js.multimodal_stage17 import extract_tml_thinking_and_text

        extract_parts = extract_tml_thinking_and_text
        tok = tokenizer_utils.get_tokenizer(model)
        rname = model_info.get_recommended_renderer_name(model)
        renderer = renderers.get_renderer(rname, tok)
        stop_seqs = renderer.get_stop_sequences()
        sc = tinker.ServiceClient()
        if checkpoint:
            sampler = sc.create_sampling_client(model_path=checkpoint).result()
        else:
            sampler = sc.create_sampling_client(base_model=model).result()

    write_lock = threading.Lock()

    def _eval_one(row: dict[str, Any]) -> dict[str, Any]:
        tid = str(row["id"])
        if tid in existing:
            return existing[tid]
        st = time.monotonic()
        gen_tokens = 0
        prompt_tokens = 0
        error: str | None = None
        pred_visible = ""
        think_chars: int | None = None
        loop_top_line_cnt = 0
        ver: dict[str, Any] = {"passed": False, "score": 0.0, "reason": "not_run"}

        if gold_smoke:
            pred_visible = extract_gold_fn(row)
            gen_tokens = max(1, len(pred_visible) // 4)
            ver = verify_fn(row, pred_visible)
        else:
            from collections import Counter as _Ctr
            from tinker import types
            from tinker_js.prompt_standards import enhance_messages_prompts
            from tinker_js.state_note import run_state_note_rollout

            truncated = False
            state_note_segments = 1
            state_note_count = 0
            budget_checkpoints = 0
            msgs = _prompt_messages_for_row(row, with_lang_spec=with_lang_spec)
            if enhance_prompts:
                msgs = enhance_messages_prompts(msgs, mode="spec", allow_state_note=allow_state_note)
            if allow_state_note:
                try:
                    sn_res = run_state_note_rollout(
                        sampler,
                        renderer,
                        msgs,
                        effort=effort,
                        max_tokens=max_tokens,
                        temperature=temperature,
                        stop_seqs=stop_seqs,
                        max_segments=3,
                        max_ctx=max_ctx,
                        prompt_mode="spec",
                    )
                    segs = sn_res.get("segments") or []
                    state_note_segments = max(1, len(segs))
                    state_note_count = int(sn_res.get("state_note_count") or 0)
                    budget_checkpoints = int(sn_res.get("budget_checkpoints") or 0)
                    prompt_tokens = int(segs[0]["prompt_mi"].length) if segs else 0
                    gen_tokens = int(sn_res.get("total_gen_tokens") or 0)
                    pred_visible = str(sn_res.get("final_visible") or "")
                    th_s = str(sn_res.get("final_thinking") or "").strip()
                    think_chars = int(sn_res.get("total_think_chars") or len(th_s))
                    truncated = bool(sn_res.get("truncated", False))
                    for _seg in segs:
                        _seg_th = str(_seg.get("thinking") or "").strip()
                        if _seg_th:
                            _lines = [" ".join(ln.split()) for ln in _seg_th.splitlines() if len(ln.strip()) >= 12]
                            if _lines:
                                loop_top_line_cnt = max(loop_top_line_cnt, _Ctr(_lines).most_common(1)[0][1])
                    if loop_top_line_cnt == 0 and th_s:
                        _lines = [" ".join(ln.split()) for ln in th_s.splitlines() if len(ln.strip()) >= 12]
                        if _lines:
                            loop_top_line_cnt = _Ctr(_lines).most_common(1)[0][1]
                    ver = verify_fn(row, pred_visible)
                except Exception as exc:
                    error = f"sample_error:{type(exc).__name__}:{exc}"
                    ver = {"passed": False, "score": 0.0, "reason": error}
            else:
                prompt_mi = renderer.build_generation_prompt(msgs, effort=effort)
                prompt_tokens = int(prompt_mi.length)
                avail = max_ctx - prompt_tokens - 16
                if avail < 256:
                    error = f"context_exhausted:{prompt_tokens}"
                    ver = {"passed": False, "score": 0.0, "reason": error}
                else:
                    step_max_toks = min(max_tokens, avail)
                    try:
                        out = sampler.sample(
                            prompt=prompt_mi,
                            num_samples=1,
                            sampling_params=types.SamplingParams(
                                max_tokens=step_max_toks,
                                temperature=temperature,
                                stop=stop_seqs,
                            ),
                        ).result()
                        seq = out.sequences[0]
                        toks = list(seq.tokens)
                        gen_tokens = len(toks)
                        stop_r = str(getattr(seq, "stop_reason", "") or "")
                        truncated = (stop_r in ("length", "max_tokens", "max_length")) or (gen_tokens >= step_max_toks - 16)
                        parsed_msg, _ok = renderer.parse_response(toks)
                        _thinking, pred_visible = extract_parts(parsed_msg)
                        th_s = (_thinking or "").strip()
                        think_chars = len(th_s)
                        if th_s:
                            _lines = [" ".join(ln.split()) for ln in th_s.splitlines() if len(ln.strip()) >= 12]
                            if _lines:
                                loop_top_line_cnt = _Ctr(_lines).most_common(1)[0][1]
                        ver = verify_fn(row, pred_visible)
                    except Exception as exc:
                        error = f"sample_error:{type(exc).__name__}:{exc}"
                        ver = {"passed": False, "score": 0.0, "reason": error}

        rec = {
            "id": tid,
            "pillar": str(row["pillar"]),
            "language": str(row["language"]),
            "task_mode": str(row["task_mode"]),
            "program_id": str(row["program_id"]),
            "oss_repo": str(row["oss_repo"]),
            "passed": bool(ver.get("passed")),
            "score": round(float(ver.get("score") or 0.0), 4),
            "reason": str(ver.get("reason") or ""),
            "prompt_tokens": prompt_tokens,
            "gen_tokens": gen_tokens,
            "truncated": truncated if not gold_smoke else False,
            "state_note_segments": state_note_segments if not gold_smoke else 1,
            "state_note_count": state_note_count if not gold_smoke else 0,
            "budget_checkpoints": budget_checkpoints if not gold_smoke else 0,
            "think_chars": think_chars,
            "loop_top_line_cnt": loop_top_line_cnt,
            "error": error,
            "elapsed_s": round(time.monotonic() - st, 2),
        }
        with write_lock:
            with results_file.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec) + "\n")
        return rec

    try:
        records: list[dict[str, Any]] = []
        done = 0
        workers = max(1, min(4, concurrency) if gold_smoke else concurrency)
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(_eval_one, r) for r in rows]
            for fut in as_completed(futs):
                rec = fut.result()
                records.append(rec)
                done += 1
                if done % 10 == 0 or done == len(rows) or not rec["passed"]:
                    print(
                        f"[eval-alien-lang-bench] {done:3d}/{len(rows)} {rec['pillar']} {rec['language']:9s} "
                        f"{rec['task_mode']:15s} {rec['program_id']} pass={int(rec['passed'])} toks={rec['gen_tokens']} "
                        f"({rec['elapsed_s']}s) {'' if rec['passed'] else rec['reason']}",
                        flush=True,
                    )

        by_id = {r["id"]: r for r in records}
        ordered = [by_id[str(r["id"])] for r in rows if str(r["id"]) in by_id]
        with results_file.open("w", encoding="utf-8") as fh:
            for r in ordered:
                fh.write(json.dumps(r) + "\n")

        summary, md = build_summary_and_markdown(
            records=ordered,
            label=label,
            model=model,
            checkpoint=checkpoint,
            benchmark_path=benchmark_path,
            benchmark_sha256=bench_sha,
            elapsed_seconds=time.monotonic() - t0,
            protocol=run_protocol,
        )
        (output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        (output_dir / "scoreboard.md").write_text(md, encoding="utf-8")
        print(md, flush=True)
        return summary
    finally:
        if sc is not None:
            try:
                sc.close("success", f"eval-alien-lang-bench-{label}").result()
            except Exception:
                pass


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--checkpoint", default=None, help="Optional Tinker sampler checkpoint URI (tinker://...)")
    ap.add_argument("--benchmark", type=Path, default=DEFAULT_BENCHMARK)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--label", default="alien-lang-bench")
    ap.add_argument("--effort", type=float, default=0.5)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--max-tokens", type=int, default=8192)
    ap.add_argument("--max-ctx", type=int, default=65536)
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--pillars", default="all", help="Comma-separated pillars (`esoteric_oss,novel_spec`) or `all`")
    ap.add_argument("--languages", default="all", help="Comma-separated language names or `all`")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--resume", action="store_true", help="Protocol-locked incremental resume")
    ap.add_argument("--gold-smoke", action="store_true", help="Zero-API-call local smoke verification using gold answers")
    ap.add_argument(
        "--with-lang-spec",
        action="store_true",
        help="Prepend a concise, task-agnostic language reference manual to Pillar A (esoteric_oss) prompts",
    )
    ap.add_argument(
        "--no-enhance-prompts",
        action="store_true",
        help="Disable upgraded execution-discipline system prompt guidance (legacy bare prompt)",
    )
    ap.add_argument(
        "--allow-state-note",
        action="store_true",
        help="Enable optional multi-segment <state_note> self-interrupt reasoning checkpoints (up to 3 segments)",
    )
    args = ap.parse_args(argv)

    evaluate_alien_lang_bench(
        model=args.model,
        benchmark_path=args.benchmark,
        output_dir=args.output_dir,
        checkpoint=args.checkpoint,
        label=args.label,
        effort=args.effort,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        max_ctx=args.max_ctx,
        concurrency=args.concurrency,
        pillars=_parse_csv_filter(args.pillars),
        languages=_parse_csv_filter(args.languages),
        limit=args.limit,
        resume=args.resume,
        gold_smoke=args.gold_smoke,
        with_lang_spec=args.with_lang_spec,
        enhance_prompts=not args.no_enhance_prompts,
        allow_state_note=args.allow_state_note,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
