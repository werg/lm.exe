#!/usr/bin/env python3
"""100% Real-World Zero-Contamination Per-Language OSS Execution Harvester for `lm.exe`.

Mines fresh permissive-licensed GitHub OSS programs in any locally installed language
(`c`, `cpp`, `rust`, `go`, `java`, `bash`, `python`, `js_ts`, `ruby`, `perl`, `sql_sqlite`,
`jq`, `tcl`, `awk`), compiles & executes each real program natively TWICE to prove exact
determinism, verifies every task with `dispatch_unified_verifier` (`wave31_exec_json`,
GOLD PASS + NEG REJECT), and enforces strict 0-contamination / 0-overlap against
`seen_task_ledger_23f_lineage.json` and ALL held-out benchmarks via `Wave30ExclusionAudit`.
"""

from __future__ import annotations

import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MALLOC_ARENA_MAX"] = "2"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["GIT_TERMINAL_PROMPT"] = "0"
os.environ["GIT_ASKPASS"] = "true"

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT / "training"), str(REPO_ROOT / "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from build_wave30_real_oss_6fam import (  # noqa: E402
    DEFAULT_LINEAGE_LEDGER,
    PacedGitHubClient,
    Wave30ExclusionAudit,
    shallow_clone_repo,
)
from tinker_js.multimodal_stage17 import dispatch_unified_verifier  # noqa: E402
from tinker_multimodal.multi_env import classify_interactive_env  # noqa: E402
from wave20_common import write_jsonl  # noqa: E402
from wave23_common import slug_id  # noqa: E402

LINEAGE = "lm_exe_lang_specialist_oss_v1"

LANG_SPECS: dict[str, dict[str, Any]] = {
    "c": {
        "gh_lang": "C",
        "queries": [
            "language:C algorithms OR data-structures OR examples stars:10..5000 archived:false fork:false",
            "language:C c-programming OR exercises OR snippets stars:5..2000 archived:false fork:false",
            "language:C parser OR codec OR hash OR sort stars:5..1500 archived:false fork:false",
        ],
        "exts": (".c",),
        "runtime": "gcc",
        "stdin": "42 7\nhello world\n",
        "max_bytes": 12000,
    },
    "cpp": {
        "gh_lang": "C++",
        "queries": [
            'language:"C++" algorithms OR data-structures OR examples stars:10..5000 archived:false fork:false',
            'language:"C++" competitive OR exercises OR snippets stars:5..2000 archived:false fork:false',
        ],
        "exts": (".cpp", ".cc"),
        "runtime": "g++",
        "stdin": "5\n1 2 3 4 5\n",
        "max_bytes": 14000,
    },
    "rust": {
        "gh_lang": "Rust",
        "queries": [
            "language:Rust algorithms OR examples OR exercises OR rust-by-example stars:10..5000 archived:false fork:false",
            "language:Rust learning OR snippets OR puzzles stars:5..2000 archived:false fork:false",
        ],
        "exts": (".rs",),
        "runtime": "rustc",
        "stdin": "",
        "max_bytes": 14000,
    },
    "go": {
        "gh_lang": "Go",
        "queries": [
            "language:Go algorithms OR examples OR exercises OR gobyexample stars:10..5000 archived:false fork:false",
            "language:Go snippets OR cli OR learning stars:5..2000 archived:false fork:false",
        ],
        "exts": (".go",),
        "runtime": "go",
        "stdin": "",
        "max_bytes": 14000,
    },
    "bash": {
        "gh_lang": "Shell",
        "queries": [
            "language:Shell bash examples OR scripts OR exercises stars:10..5000 archived:false fork:false",
            "language:Shell awk OR sed OR shell-scripting stars:10..2000 archived:false fork:false",
        ],
        "exts": (".sh", ".bash"),
        "runtime": "bash",
        "stdin": "alpha 10\nbeta 20\ngamma 30\n",
        "max_bytes": 10000,
    },
    "python": {
        "gh_lang": "Python",
        "queries": [
            "language:Python algorithms OR data-structures OR exercises stars:20..5000 archived:false fork:false",
            "language:Python pure-python OR examples OR puzzles stars:10..2000 archived:false fork:false",
        ],
        "exts": (".py",),
        "runtime": "python3",
        "stdin": "",
        "max_bytes": 14000,
    },
    "js_ts": {
        "gh_lang": "JavaScript",
        "queries": [
            "language:JavaScript algorithms OR data-structures OR exercises stars:20..5000 archived:false fork:false",
            "language:JavaScript node examples OR snippets stars:10..2000 archived:false fork:false",
        ],
        "exts": (".js", ".mjs"),
        "runtime": "node",
        "stdin": "",
        "max_bytes": 14000,
    },
    "ruby": {
        "gh_lang": "Ruby",
        "queries": [
            "language:Ruby algorithms OR exercises OR examples stars:10..5000 archived:false fork:false",
        ],
        "exts": (".rb",),
        "runtime": "ruby",
        "stdin": "",
        "max_bytes": 12000,
    },
    "perl": {
        "gh_lang": "Perl",
        "queries": [
            "language:Perl algorithms OR exercises OR rosettacode OR examples stars:5..3000 archived:false fork:false",
            "language:Perl learning OR snippets OR puzzles stars:3..2000 archived:false fork:false",
        ],
        "exts": (".pl",),
        "runtime": "perl",
        "stdin": "apple 3\nbanana 5\n",
        "max_bytes": 12000,
    },
    "sql_sqlite": {
        "gh_lang": "SQL",
        "queries": [
            'language:SQL (sqlite OR sqlite3) (examples OR tutorial OR exercises OR queries) -mysql -postgres stars:3..5000 archived:false fork:false',
            'language:SQL sqlite3 schema select stars:3..3000 archived:false fork:false',
        ],
        "exts": (".sql",),
        "runtime": "sqlite3",
        "stdin": "",
        "max_bytes": 12000,
    },
    "jq": {
        "gh_lang": "jq",
        "queries": [
            "language:jq stars:3..5000 archived:false fork:false",
            '"jq" (cookbook OR filters OR json) -jquery -javascript stars:3..3000 archived:false fork:false',
        ],
        "exts": (".jq",),
        "runtime": "jq",
        "stdin": '{"items":[{"id":1,"v":10},{"id":2,"v":25}],"tag":"ok"}\n',
        "max_bytes": 8000,
    },
    "tcl": {
        "gh_lang": "Tcl",
        "queries": [
            "language:Tcl (algorithms OR exercises OR rosettacode OR tclsh OR examples) -fpga -vivado -xilinx -quartus -tk -tkinter -f5 -irule stars:3..3000 archived:false fork:false",
            "language:Tcl (scripts OR snippets OR learning) -fpga -vivado -xilinx -quartus -tk -tkinter stars:3..2000 archived:false fork:false",
        ],
        "exts": (".tcl",),
        "runtime": "tclsh",
        "stdin": "",
        "max_bytes": 10000,
    },
    "awk": {
        "gh_lang": "Awk",
        "queries": [
            "language:Awk stars:3..3000 archived:false fork:false",
            "awk scripts OR examples OR exercises stars:5..3000 archived:false fork:false",
        ],
        "exts": (".awk",),
        "runtime": "awk",
        "stdin": "a 10\nb 20\na 5\nc 30\n",
        "max_bytes": 8000,
    },
}

UNSAFE_TOKENS = (
    "rm -rf", "curl ", "wget ", "http://", "https://", "socket", "subprocess",
    "os.system", "eval(", "exec(", "chmod ", "sudo ", "kill ", "mkfs", "/etc/",
    "time(", "clock(", "gettimeofday", "Date.now", "Math.random", "random.",
    "rand(", "srand(", "urandom", "uuid", "getpid", "os.environ", "getenv(",
)


def _source_looks_deterministic(src: str, lang: str) -> bool:
    low = src.lower()
    if len(src.strip()) < 80:
        return False
    if any(tok.lower() in low for tok in UNSAFE_TOKENS):
        return False
    if lang == "c" and "int main" not in src:
        return False
    if lang == "cpp" and "int main" not in src:
        return False
    if lang == "rust" and "fn main" not in src:
        return False
    if lang == "go" and ("package main" not in src or "func main" not in src):
        return False
    return True


def _run_native_twice(lang: str, src_path: Path, stdin_text: str, tmp_dir: Path) -> tuple[int, str] | None:
    """Compile (if needed) and execute `src_path` twice natively, returning `(exit_code, stdout)` if deterministic."""
    spec = LANG_SPECS[lang]
    rt = shutil.which(spec["runtime"])
    if not rt:
        return None

    run_cmd: list[str]
    if lang == "c":
        bin_path = tmp_dir / "prog_c"
        c = subprocess.run([rt, "-O1", "-std=c11", str(src_path), "-lm", "-o", str(bin_path)],
                           stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=12, stdin=subprocess.DEVNULL)
        if c.returncode != 0:
            return None
        run_cmd = [str(bin_path)]
    elif lang == "cpp":
        bin_path = tmp_dir / "prog_cpp"
        c = subprocess.run([rt, "-O1", "-std=c++17", str(src_path), "-o", str(bin_path)],
                           stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=15, stdin=subprocess.DEVNULL)
        if c.returncode != 0:
            return None
        run_cmd = [str(bin_path)]
    elif lang == "rust":
        bin_path = tmp_dir / "prog_rs"
        c = subprocess.run([rt, "-O", str(src_path), "-o", str(bin_path)],
                           stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=20, stdin=subprocess.DEVNULL)
        if c.returncode != 0:
            return None
        run_cmd = [str(bin_path)]
    elif lang == "go":
        bin_path = tmp_dir / "prog_go"
        c = subprocess.run([rt, "build", "-o", str(bin_path), str(src_path)],
                           cwd=tmp_dir, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=20, stdin=subprocess.DEVNULL)
        if c.returncode != 0:
            return None
        run_cmd = [str(bin_path)]
    elif lang == "bash":
        run_cmd = [rt, str(src_path)]
    elif lang == "python":
        run_cmd = [rt, "-I", str(src_path)]
    elif lang == "js_ts":
        run_cmd = [rt, str(src_path)]
    elif lang == "ruby":
        run_cmd = [rt, str(src_path)]
    elif lang == "perl":
        run_cmd = [rt, str(src_path)]
    elif lang == "sql_sqlite":
        run_cmd = [rt, ":memory:", "-cmd", f".read {src_path}"]
    elif lang == "jq":
        run_cmd = [rt, "-c", "-f", str(src_path)]
    elif lang == "tcl":
        run_cmd = [rt, str(src_path)]
    elif lang == "awk":
        run_cmd = [rt, "-f", str(src_path)]
    else:
        return None

    env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "LC_ALL": "C", "HOME": str(tmp_dir)}
    outs: list[tuple[int, str]] = []
    for _ in range(2):
        try:
            cp = subprocess.run(
                run_cmd,
                cwd=tmp_dir,
                env=env,
                input=stdin_text,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=6,
            )
        except Exception:
            return None
        if cp.returncode != 0:
            return None
        stdout = cp.stdout
        if not stdout.strip() or len(stdout) > 4000:
            return None
        outs.append((int(cp.returncode), stdout))
    if outs[0] != outs[1]:
        return None
    return outs[0]


def harvest_language(
    lang: str,
    *,
    limit: int,
    out_dir: Path,
    work_root: Path,
    gh: PacedGitHubClient,
    ctx: Wave30ExclusionAudit,
) -> list[dict[str, Any]]:
    spec = LANG_SPECS[lang]
    if not shutil.which(spec["runtime"]):
        print(f"[lang-harvest:{lang}] SKIP runtime `{spec['runtime']}` not installed")
        return []

    out_path = out_dir / f"lang_{lang}_single.jsonl"
    rows: list[dict[str, Any]] = []
    seen_repo_files: set[tuple[str, str]] = set()
    seen_slugs: set[str] = set()
    if out_path.is_file():
        for line in out_path.read_text(encoding="utf-8", errors="replace").splitlines():
            s = line.strip()
            if not s:
                continue
            try:
                old = json.loads(s)
            except Exception:
                continue
            rs = str(old.get("repo_slug") or "")
            of = str((old.get("oss_files") or [""])[0])
            key = (rs, of)
            if rs and of and key in seen_repo_files:
                continue
            if rs and of:
                seen_repo_files.add(key)
            rows.append(old)
    if rows:
        print(f"[lang-harvest:{lang}] Loaded {len(rows)} existing rows from {out_path} (append+dedupe mode)", flush=True)
    for q in spec["queries"]:
        if len(rows) >= limit:
            break
        for page in (1, 2, 3):
            if len(rows) >= limit:
                break
            repos = gh.search_repositories(q, per_page=30, page=page)
            if not repos:
                break
            for r in repos:
                if len(rows) >= limit:
                    break
                slug = str(r.get("slug") or r.get("full_name") or "").strip()
                raw_lic = r.get("license")
                lic = str(raw_lic.get("spdx_id") if isinstance(raw_lic, dict) else (raw_lic or "")).strip()
                if not slug or slug in seen_slugs:
                    continue
                if lic not in ("MIT", "MIT-0", "Apache-2.0", "BSD-2-Clause", "BSD-3-Clause", "ISC", "Zlib", "Unlicense", "GPL-2.0", "GPL-3.0", "LGPL-3.0", "MPL-2.0"):
                    continue
                if ctx.repo_forbidden_reason(slug):
                    continue
                seen_slugs.add(slug)
                print(f"[lang-harvest:{lang} {len(rows)+1}/{limit}] Probing {slug} ({lic})...", flush=True)
                try:
                    with shallow_clone_repo(slug, work_root=work_root, depth=1, license_hint=lic, timeout_s=35) as (rdir, sha, verified_lic):
                        cands = [
                            p for p in sorted(rdir.rglob("*"))
                            if p.is_file()
                            and p.suffix.lower() in spec["exts"]
                            and p.stat().st_size <= spec["max_bytes"]
                            and not any(part.startswith(".") or part in ("node_modules", "vendor", "third_party") for part in p.parts)
                        ]
                        repo_kept = 0
                        for sf in cands[:24]:
                            if len(rows) >= limit or repo_kept >= 4:
                                break
                            src_text = sf.read_text(encoding="utf-8", errors="replace")
                            if not _source_looks_deterministic(src_text, lang):
                                continue
                            with tempfile.TemporaryDirectory(prefix=f"lh_{lang}_", dir=work_root) as td:
                                res = _run_native_twice(lang, sf, spec["stdin"], Path(td))
                            if res is None:
                                continue
                            exit_code, stdout = res
                            rel_sf = sf.relative_to(rdir).as_posix()
                            if (slug, rel_sf) in seen_repo_files:
                                continue
                            seen_repo_files.add((slug, rel_sf))
                            expected_obj = {"exit_code": int(exit_code), "stdout": stdout}
                            neg_obj = {"exit_code": int(exit_code), "stdout": stdout + "_WRONG"}
                            idx = len(rows) + 1
                            tid = f"langspec-{lang}-{idx:03d}-{slug_id(slug)[:22]}"
                            stdin_sec = (
                                f"\n### Exact STDIN Input\n```text\n{spec['stdin']}```\n"
                                if spec["stdin"] else "\n### Exact STDIN Input\n(empty stdin)\n"
                            )
                            user_msg = (
                                f"### Real-OSS Native Execution | Language: `{lang}` (`{spec['runtime']}`)\n"
                                f"- Source repository: `{slug}` (license: `{verified_lic}`, commit `{sha[:10]}`)\n"
                                f"- File: `{rel_sf}`\n\n"
                                f"```{lang}\n{src_text.rstrip()}\n```\n"
                                f"{stdin_sec}\n"
                                "Directly execute this program step-by-step according to exact language semantics.\n"
                                'Output ONLY the final deterministic JSON object `{"exit_code": int, "stdout": string}` '
                                "inside a single ```json ... ``` fenced block."
                            )
                            gold_ans = f"```json\n{json.dumps(expected_obj, ensure_ascii=False, sort_keys=True)}\n```"
                            neg_ans = f"```json\n{json.dumps(neg_obj, ensure_ascii=False, sort_keys=True)}\n```"
                            row: dict[str, Any] = {
                                "id": tid,
                                "task_id": tid,
                                "split": "train",
                                "track": f"lang_{lang}_real_oss_single",
                                "language": lang,
                                "runtime": spec["runtime"],
                                "lineage": LINEAGE,
                                "oss_repo": f"https://github.com/{slug}",
                                "repo_url": f"https://github.com/{slug}",
                                "repo_slug": slug,
                                "oss_commit": sha,
                                "commit_sha": sha,
                                "oss_license": verified_lic,
                                "oss_files": [rel_sf],
                                "messages": [
                                    {
                                        "role": "system",
                                        "content": (
                                            "You are Futamura-26B (`lm.exe`), a precise operational-semantics execution engine. "
                                            "Trace the program deterministically and output ONLY the final JSON object "
                                            '{"exit_code": int, "stdout": string} inside a single ```json ... ``` fenced block.'
                                        ),
                                    },
                                    {"role": "user", "content": user_msg},
                                    {"role": "assistant", "content": gold_ans},
                                ],
                                "verifier": {
                                    "kind": "wave31_exec_json",
                                    "language": lang,
                                    "expectedOutput": expected_obj,
                                    "float_tol": 1e-6,
                                },
                                "metadata": {
                                    "pillar": f"lang_specialist_{lang}",
                                    "language": lang,
                                    "runtime": spec["runtime"],
                                    "oss_repo": f"https://github.com/{slug}",
                                    "oss_commit": sha,
                                    "oss_license": verified_lic,
                                    "source_file": rel_sf,
                                },
                            }
                            if classify_interactive_env(row) is not None:
                                continue
                            if ctx.row_forbidden_reason(row):
                                continue
                            if not dispatch_unified_verifier(row, gold_ans).get("passed"):
                                continue
                            if dispatch_unified_verifier(row, neg_ans).get("passed"):
                                continue
                            rows.append(row)
                            repo_kept += 1
                            print(f"[lang-harvest:{lang} {len(rows)}/{limit}] PASS {tid} ({rel_sf}, stdout={len(stdout)}B)", flush=True)
                except Exception:
                    continue

    write_jsonl(out_path, rows)
    print(f"[lang-harvest:{lang}] Wrote {len(rows)} verified zero-contamination rows -> {out_path}", flush=True)
    return rows


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--langs", type=str, required=True, help="Comma-separated languages from LANG_SPECS")
    ap.add_argument("--limit-per-lang", type=int, default=40)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--work-root", type=Path, required=True)
    ap.add_argument("--ledger-path", type=Path, default=DEFAULT_LINEAGE_LEDGER)
    ap.add_argument("--search-interval", type=float, default=5.0)
    args = ap.parse_args(argv)

    langs = [x.strip() for x in args.langs.split(",") if x.strip()]
    for lg in langs:
        if lg not in LANG_SPECS:
            ap.error(f"Unknown language `{lg}`; supported: {sorted(LANG_SPECS)}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.work_root.mkdir(parents=True, exist_ok=True)
    ctx = Wave30ExclusionAudit(lineage_ledger_path=args.ledger_path)
    gh = PacedGitHubClient(search_interval_s=args.search_interval)

    summary: dict[str, int] = {}
    for lg in langs:
        rows = harvest_language(
            lg,
            limit=args.limit_per_lang,
            out_dir=args.out_dir,
            work_root=args.work_root,
            gh=gh,
            ctx=ctx,
        )
        summary[lg] = len(rows)

    manifest = {"lineage": LINEAGE, "langs": langs, "rows_by_lang": summary}
    (args.out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
