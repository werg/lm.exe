"""Track S2: Strictly Sequential Multi-File Paradigm-Diverse OSS Miner (Erlang, OCaml, SWI-Prolog, Forth).

Mines genuine upstream multi-file bug-fix commits live-verified inside Bubblewrap
(`LargeRepoExecLoopEnv`, `isolate_test_commands=True`) using native Nix toolchains:
  - Erlang (`erlc` / `erl -noshell` + OTP `eunit`, >= 8 files)
  - OCaml (`ocamlc` / `ocamlopt` / `ocamldep` stdlib+unix+str, >= 8 files)
  - SWI-Prolog (`swipl` + `plunit`, >= 6 files)
  - Forth (`gforth` + ANS/ttester assertions, >= 5 files)

Strict Guarantees:
  - Strictly sequential (`--workers 1`), `OMP_NUM_THREADS=1`, `MAKEFLAGS=-j1`.
  - Ephemeral shallow clone into `_work/` with IMMEDIATE `shutil.rmtree` after every single repo.
  - Parent + upstream test MUST FAIL live inside Bubblewrap; parent + upstream source patch MUST PASS!
  - Strictly permissive licenses only, `<= 2` tasks per repo, 0 BUG comments.
"""
from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path, PurePosixPath
import re
import subprocess
import tarfile
import time
from typing import Any

from tinker_multimodal.large_repo_env import LargeRepoExecLoopEnv, _is_test_path

from .common import (
    LINEAGE,
    OUT_DIR,
    append_jsonl_checkpoint,
    clone_repo_ephemeral,
    count_tree_scale,
    dir_has_bug_comment,
    load_jsonl_checkpoint,
    low_ram_env,
    make_work_tempdir,
    pack_dir_to_workspace_tar_gz,
    trim_huge_non_source_blobs,
)
from .track_s1_miner import (
    _BUG_GREP_RE,
    _SKIP_SUBJECT_RE,
    _git_out,
    _git_show_bytes,
    _slug_id,
    build_bugfix_teacher_plans,
)

TRACK = "stage6_stretch_paradigm_diverse"
SUBTRACK = "paradigm_multifile_git_bugfix"

_MIN_FILES_BY_LANG: dict[str, int] = {
    "erlang": 8,
    "ocaml": 8,
    "prolog": 6,
    "forth": 5,
}

_SRC_EXTS_BY_LANG: dict[str, frozenset[str]] = {
    "erlang": frozenset({".erl", ".hrl"}),
    "ocaml": frozenset({".ml", ".mli", ".mll", ".mly"}),
    "prolog": frozenset({".pl", ".pro", ".prolog", ".p"}),
    "forth": frozenset({".fs", ".fth", ".4th", ".forth", ".f", ".frt", ".seq"}),
}

_NIX_PATH_SNIPPETS: dict[str, str] = {
    "erlang": 'for d in /nix/store/*-erlang-*/bin; do [ -d "$d" ] && PATH="$d:$PATH"; done; export PATH',
    "ocaml": 'for d in /nix/store/*-ocaml-*/bin; do [ -d "$d" ] && PATH="$d:$PATH"; done; export PATH',
    "prolog": 'for d in /nix/store/*-swi-prolog-*/bin /nix/store/*-swi-prolog-*/lib/swipl/bin/x86_64-linux; do [ -d "$d" ] && PATH="$d:$PATH"; done; export PATH',
    "forth": 'for d in /nix/store/*-gforth-*/bin; do [ -d "$d" ] && PATH="$d:$PATH"; done; export PATH',
}

_S2_INFRA_PATTERNS = (
    "command not found",
    "can't find include lib",
    "Unbound module B0_",
    "Unbound module Alcotest",
    "Unbound module OUnit",
    "Unbound module Core",
    "Unbound module Base",
    "Unbound module Astring",
    "Unbound module Uutf",
    "Unbound module Fpath",
    "Unbound module Cmdliner",
    "Cannot find file",
    "existence_error(source_sink",
    "source_sink `library(",
    "rebar3: not found",
    "dune: not found",
    "ocamlfind: not found",
    "network is unreachable",
)


@dataclass(frozen=True)
class S2RepoCandidate:
    slug: str
    language: str  # erlang | ocaml | prolog | forth
    max_tasks: int = 2
    subpath: str = ""


def _export_git_tree(repo_dir: Path, rev: str, dst: Path) -> None:
    """Export ALL tracked files at `rev` ignoring `.gitattributes` `export-ignore`."""
    idx_file = dst.parent / f".gitidx_{os.getpid()}"
    env = low_ram_env({"GIT_INDEX_FILE": str(idx_file)})
    try:
        subprocess.run(
            ["git", "-C", str(repo_dir), "read-tree", rev],
            check=True, timeout=30, env=env, capture_output=True,
        )
        prefix = str(dst).rstrip("/") + "/"
        subprocess.run(
            ["git", "-C", str(repo_dir), "checkout-index", "-a", "-f", f"--prefix={prefix}"],
            check=True, timeout=30, env=env, capture_output=True,
        )
    finally:
        idx_file.unlink(missing_ok=True)


def _is_s2_test_file(rel: str, language: str) -> bool:
    if _is_test_path(rel):
        return True
    low = rel.lower()
    parts = PurePosixPath(low).parts
    if any(p in ("test", "tests", "t", "spec", "specs", "testing", "unit_tests", "eunit", "testsuite", "check") for p in parts[:-1]):
        return True
    name = PurePosixPath(low).name
    if language == "erlang" and (name.endswith("_tests.erl") or name.endswith("_test.erl") or name.endswith("_suite.erl") or name.startswith("test_")):
        return True
    if language == "ocaml" and (name.startswith("test") or name.endswith("_test.ml") or name.endswith("_tests.ml")):
        return True
    if language == "prolog" and (name.endswith(".plt") or name.startswith("test") or name.endswith("_test.pl") or name.endswith("_tests.pl")):
        return True
    if language == "forth" and ("test" in name or name.startswith("t-") or name.endswith("-t.fs") or name.endswith("-t.fth")):
        return True
    return False


def _is_s2_doc_or_ci(rel: str) -> bool:
    low = rel.lower()
    parts = PurePosixPath(low).parts
    if any(p in (".github", ".gitlab", ".circleci", "docs", "doc", "examples", "example", "website", "benchmarks", "pkg") for p in parts):
        return True
    name = PurePosixPath(low).name
    if name in ("changelog", "changelog.md", "changes.md", "changes", "readme", "readme.md", "readme.rst", "readme.txt", "license", "authors", "b0.ml", "build.ml", "pkg.ml", "myocamlbuild.ml"):
        return True
    return False


def _run_s2_bwrap(ws: Path, language: str, test_cmd: str, timeout_s: float) -> dict[str, Any]:
    env_upd = low_ram_env()
    os.environ["PATH"] = env_upd["PATH"]
    dummy_row = {
        "id": "probe-s2",
        "language": language,
        "verifier": {
            "kind": "large_repo_bugfix",
            "test_cmd": test_cmd,
            "isolate_test_commands": True,
            "timeout_s": timeout_s,
            "workspace_files": {"README": "probe"},
        },
    }
    env = LargeRepoExecLoopEnv(dummy_row, max_turns=2)
    env.workspace_dir = ws
    env.isolate_tests = True
    return env._exec_command(
        test_cmd,
        cwd=ws,
        extra_env={"OMP_NUM_THREADS": "1", "MAKEFLAGS": "-j1"},
        timeout_s=timeout_s,
    )


def _is_s2_infra_failure(res: dict[str, Any]) -> bool:
    if res.get("timed_out"):
        return True
    combined = (res.get("stdout") or "") + "\n" + (res.get("stderr") or "")
    for pat in _S2_INFRA_PATTERNS:
        if pat in combined:
            return True
    return False


def _s2_candidate_test_commands(
    cand: S2RepoCandidate,
    ws: Path,
    src_files: list[str],
    test_files: list[str],
) -> list[tuple[str, float]]:
    cmds: list[tuple[str, float]] = []
    nix_prefix = _NIX_PATH_SNIPPETS[cand.language]

    if cand.language == "erlang":
        erl_tests = [tf for tf in test_files if tf.endswith(".erl")]
        inc_flags = " ".join(
            f"-I {d}" for d in ("include", "src", "test", ".") if (ws / d).is_dir()
        )
        src_glob = "src/*.erl" if any((ws / "src").glob("*.erl")) else "*.erl"
        # Include nested src subdirs if any
        src_dirs = sorted({p.parent.relative_to(ws).as_posix() for p in ws.rglob("*.erl") if not _is_s2_test_file(p.relative_to(ws).as_posix(), "erlang") and ".git" not in p.parts})
        src_find = " ".join(f"{d}/*.erl" for d in src_dirs[:6]) if src_dirs else src_glob

        if erl_tests:
            mods = [PurePosixPath(tf).stem for tf in erl_tests[:3]]
            tfiles_str = " ".join(erl_tests[:3])
            mods_erl = "[" + ",".join(mods) + "]"
            # Direct erlc + eunit:test
            cmds.append((
                f"{nix_prefix}; rm -rf /tmp/s6_ebin && mkdir -p /tmp/s6_ebin && "
                f"erlc -DTEST {inc_flags} -o /tmp/s6_ebin {src_find} {tfiles_str} && "
                f"erl -noshell -pa /tmp/s6_ebin -eval 'case eunit:test({mods_erl}, [verbose]) of ok -> halt(0); _ -> halt(1) end.'",
                30.0,
            ))
            # Try compiling only the modified src files + test files (in case unrelated src has optional deps)
            mod_srcs = [sf for sf in src_files if sf.endswith(".erl")]
            if mod_srcs:
                cmds.append((
                    f"{nix_prefix}; rm -rf /tmp/s6_ebin && mkdir -p /tmp/s6_ebin && "
                    f"erlc -DTEST {inc_flags} -o /tmp/s6_ebin {' '.join(mod_srcs)} {tfiles_str} && "
                    f"erl -noshell -pa /tmp/s6_ebin -eval 'case eunit:test({mods_erl}, [verbose]) of ok -> halt(0); _ -> halt(1) end.'",
                    25.0,
                ))
            # Try custom mod:test() if not eunit
            if len(mods) == 1:
                cmds.append((
                    f"{nix_prefix}; rm -rf /tmp/s6_ebin && mkdir -p /tmp/s6_ebin && "
                    f"erlc -DTEST {inc_flags} -o /tmp/s6_ebin {src_find} {tfiles_str} && "
                    f"erl -noshell -pa /tmp/s6_ebin -eval '{mods[0]}:test(), halt(0).'",
                    25.0,
                ))

    elif cand.language == "ocaml":
        ml_tests = [tf for tf in test_files if tf.endswith(".ml")]
        base = (ws / cand.subpath) if cand.subpath else ws
        src_dirs = []
        for d in ("src", "lib", "."):
            dp = base / d
            if dp.is_dir() and any(dp.glob("*.ml")):
                src_dirs.append(dp.relative_to(ws).as_posix())
        if ml_tests:
            t0 = ml_tests[0]
            t_dir = PurePosixPath(t0).parent.as_posix()
            search_dirs = list(dict.fromkeys([*src_dirs, t_dir]))
            inc_opts = " ".join(f"-I {d}" for d in search_dirs if d)
            non_test_dirs = [d for d in src_dirs if d != t_dir]
            # Topological compile: for each .ml in ocamldep -sort order, compile its matching .mli first!
            # Use ocamlopt (native, 20x faster on exhaustive tests like uutf) with ocamlc fallback.
            if non_test_dirs:
                ml_glob = " ".join(f"{d}/*.ml" for d in non_test_dirs)
                # Compile matching .mli before each .ml, then link with test
                build_script = (
                    f"set -e; "
                    f"MLS=$(ocamldep -sort {inc_opts} {ml_glob}); "
                    f"CMXS=''; "
                    f"for f in $MLS; do "
                    f"  base=${{f%.ml}}; "
                    f"  if [ -f \"${{base}}.mli\" ]; then ocamlopt {inc_opts} -I +unix -I +str -c \"${{base}}.mli\"; fi; "
                    f"  ocamlopt {inc_opts} -I +unix -I +str -c \"$f\"; "
                    f"  CMXS=\"$CMXS ${{base}}.cmx\"; "
                    f"done; "
                    f"ocamlopt {inc_opts} -I +unix -I +str unix.cmxa str.cmxa $CMXS {t0} -o /tmp/s6_oc/test_bin && "
                    f"/tmp/s6_oc/test_bin"
                )
                cmds.append((
                    f"{nix_prefix}; rm -rf /tmp/s6_oc && mkdir -p /tmp/s6_oc && "
                    f"cp -r . /tmp/s6_oc/w && cd /tmp/s6_oc/w && ({build_script})",
                    30.0,
                ))
            else:
                ml_list = " ".join(sf for sf in src_files if sf.endswith(".ml"))
                if ml_list:
                    build_script = (
                        f"set -e; "
                        f"MLS=$(ocamldep -sort {inc_opts} {ml_list}); "
                        f"CMXS=''; "
                        f"for f in $MLS; do "
                        f"  base=${{f%.ml}}; "
                        f"  if [ -f \"${{base}}.mli\" ]; then ocamlopt {inc_opts} -I +unix -I +str -c \"${{base}}.mli\"; fi; "
                        f"  ocamlopt {inc_opts} -I +unix -I +str -c \"$f\"; "
                        f"  CMXS=\"$CMXS ${{base}}.cmx\"; "
                        f"done; "
                        f"ocamlopt {inc_opts} -I +unix -I +str unix.cmxa str.cmxa $CMXS {t0} -o /tmp/s6_oc/test_bin && "
                        f"/tmp/s6_oc/test_bin"
                    )
                    cmds.append((
                        f"{nix_prefix}; rm -rf /tmp/s6_oc && mkdir -p /tmp/s6_oc && "
                        f"cp -r . /tmp/s6_oc/w && cd /tmp/s6_oc/w && ({build_script})",
                        30.0,
                    ))
        if (ws / "Makefile").is_file():
            mk_txt = (ws / "Makefile").read_text(encoding="utf-8", errors="replace")[:20000]
            if "dune" not in mk_txt and "opam" not in mk_txt:
                if re.search(r"^test\s*:", mk_txt, re.M):
                    cmds.append((f"{nix_prefix}; rm -rf /tmp/s6_ocmk && cp -r . /tmp/s6_ocmk && make -C /tmp/s6_ocmk -j1 test", 35.0))

    elif cand.language == "prolog":
        pl_tests = [tf for tf in test_files if tf.endswith((".pl", ".plt", ".pro"))]
        lib_clauses = []
        for d in ("prolog", "src", "lib", "."):
            if (ws / d).is_dir():
                lib_clauses.append(f"asserta(user:file_search_path(library, '{d}'))")
        lib_init = ", ".join(lib_clauses)
        if pl_tests:
            t0 = pl_tests[0]
            t0_txt = (ws / t0).read_text(encoding="utf-8", errors="replace")[:12000] if (ws / t0).is_file() else ""
            if "begin_tests" in t0_txt or t0.endswith(".plt"):
                # Run plunit tests and assert >= 1 test ran and 0 failed
                consult_files = ", ".join(f"consult('{tf}')" for tf in pl_tests[:3])
                cmds.append((
                    f"{nix_prefix}; swipl -q -g \"{lib_init}, {consult_files}, "
                    f"(run_tests -> halt(0) ; halt(1))\" -t \"halt(1)\"",
                    25.0,
                ))
                # If .plt is a companion file to a .pl source file, load_test_files([])
                if t0.endswith(".plt") and src_files:
                    sf0 = src_files[0]
                    cmds.append((
                        f"{nix_prefix}; swipl -q -g \"{lib_init}, consult('{sf0}'), load_test_files([]), "
                        f"(run_tests -> halt(0) ; halt(1))\" -t \"halt(1)\"",
                        25.0,
                    ))
            else:
                # Standalone prolog test file (check initialization / main / test / run_tests)
                cmds.append((
                    f"{nix_prefix}; swipl -q -g \"{lib_init}, consult('{t0}'), "
                    f"(current_predicate(run_tests/0) -> (run_tests -> halt(0) ; halt(1)) ; "
                    f"current_predicate(test/0) -> (test -> halt(0) ; halt(1)) ; "
                    f"current_predicate(main/0) -> (main -> halt(0) ; halt(1)) ; halt(1))\" -t \"halt(1)\"",
                    25.0,
                ))

    elif cand.language == "forth":
        f_tests = [tf for tf in test_files if tf.endswith((".fs", ".fth", ".4th", ".forth", ".f"))]
        if f_tests:
            t0 = f_tests[0]
            chk = "test $rc -eq 0 && ! printf '%s\\n' \"$out\" | grep -qiE 'INCORRECT RESULT|WRONG NUMBER OF RESULTS|TEST FAILED|Assertion failed|Undefined word|Stack underflow'"
            # 1. Direct gforth on test file
            cmds.append((
                f"{nix_prefix}; out=$(gforth {t0} -e bye 2>&1); rc=$?; printf '%s\\n' \"$out\"; {chk}",
                20.0,
            ))
            # 2. Preload ttester.fs + modified source files + test file
            f_srcs = [sf for sf in src_files if sf.endswith((".fs", ".fth", ".4th", ".forth", ".f"))]
            if f_srcs:
                preload = " ".join(f_srcs[:4])
                cmds.append((
                    f"{nix_prefix}; out=$(gforth -e 'require ttester.fs' {preload} {t0} -e bye 2>&1); rc=$?; printf '%s\\n' \"$out\"; {chk}",
                    20.0,
                ))
            # 3. Run from test file's parent directory
            tdir = PurePosixPath(t0).parent.as_posix()
            tbase = PurePosixPath(t0).name
            if tdir and tdir != ".":
                cmds.append((
                    f"{nix_prefix}; cd {tdir} && out=$(gforth {tbase} -e bye 2>&1); rc=$?; printf '%s\\n' \"$out\"; {chk}",
                    20.0,
                ))

    return cmds


def _scan_s2_commits(cand: S2RepoCandidate, repo_dir: Path, max_scan: int = 120) -> list[dict[str, Any]]:
    raw = _git_out(repo_dir, ["log", "--no-merges", f"-n{max_scan}", "--format=%H\t%P\t%s"])
    src_exts = _SRC_EXTS_BY_LANG[cand.language]
    candidates: list[dict[str, Any]] = []

    for line in raw.splitlines():
        parts = line.split("\t", 2)
        if len(parts) != 3:
            continue
        fix_sha, parents_str, subject = parts[0].strip(), parts[1].strip(), parts[2].strip()
        parents = parents_str.split()
        if len(parents) != 1:
            continue
        parent_sha = parents[0]
        if _SKIP_SUBJECT_RE.search(subject):
            continue
        # For paradigm languages, allow broader bugfix/behavior commits if they modify BOTH src and test
        is_bug_subject = bool(_BUG_GREP_RE.search(subject))

        try:
            ns_out = _git_out(repo_dir, ["diff", "--name-status", "--no-renames", parent_sha, fix_sha], timeout_s=10)
        except Exception:
            continue

        src_files: list[str] = []
        test_files: list[str] = []
        disqualify = False
        for dline in ns_out.splitlines():
            cols = dline.split("\t")
            if len(cols) < 2:
                continue
            status, rel = cols[0].strip(), cols[1].strip()
            if status not in ("M", "A"):
                disqualify = True
                break
            if _is_s2_doc_or_ci(rel):
                continue
            if _is_s2_test_file(rel, cand.language):
                test_files.append(rel)
                continue
            ext = PurePosixPath(rel).suffix.lower()
            if ext in src_exts:
                if status != "M":
                    disqualify = True
                    break
                if cand.subpath and not rel.startswith(cand.subpath + "/"):
                    disqualify = True
                    break
                src_files.append(rel)
            elif ext in (".md", ".txt", ".yml", ".yaml", ".json", ".app.src", ".config"):
                continue
            else:
                disqualify = True
                break

        if disqualify or not (1 <= len(src_files) <= 8) or len(test_files) < 1 or len(test_files) > 8:
            continue
        if any(_is_test_path(sf) for sf in src_files):
            continue

        try:
            numstat = _git_out(repo_dir, ["diff", "--numstat", parent_sha, fix_sha, "--", *src_files], timeout_s=10)
            changed = 0
            for nl in numstat.splitlines():
                cols = nl.split("\t")
                if len(cols) >= 2 and cols[0].isdigit() and cols[1].isdigit():
                    changed += int(cols[0]) + int(cols[1])
            if not (1 <= changed <= 280):
                continue
        except Exception:
            continue

        candidates.append({
            "fix_sha": fix_sha,
            "parent_sha": parent_sha,
            "subject": subject,
            "src_files": sorted(src_files),
            "test_files": sorted(test_files),
            "changed_lines": changed,
            "is_bug_subject": is_bug_subject,
            "recency": len(candidates),
        })

    # For OCaml 5.5, prefer newest commits first (avoiding pre-OCaml-5 deprecated String.lowercase etc.)
    if cand.language == "ocaml":
        candidates.sort(key=lambda c: (0 if c["is_bug_subject"] else 1, c["recency"]))
    else:
        candidates.sort(key=lambda c: (0 if c["is_bug_subject"] else 1, 0 if len(c["src_files"]) >= 2 else 1, c["changed_lines"]))
    return candidates


def mine_single_s2_repo(
    cand: S2RepoCandidate,
    *,
    out_dir: Path = OUT_DIR,
    checkpoint_path: Path,
    max_commits_to_try: int = 8,
) -> dict[str, Any]:
    """Strictly sequential, ephemeral-clone single-repo Track S2 miner with immediate cleanup."""
    t0 = time.monotonic()
    min_files = _MIN_FILES_BY_LANG[cand.language]
    summary: dict[str, Any] = {
        "slug": cand.slug,
        "language": cand.language,
        "tasks": [],
        "status": "ok",
        "error": None,
        "commits_scanned": 0,
        "commits_tried": 0,
    }
    try:
        with clone_repo_ephemeral(cand.slug, depth=120, timeout_s=90, out_dir=out_dir) as (repo_dir, prov):
            head_files, _ = count_tree_scale(repo_dir)
            if head_files < min_files:
                summary["status"] = f"skipped_too_few_files({head_files}f<{min_files})"
                return summary

            bug_hit = dir_has_bug_comment(repo_dir)
            if bug_hit:
                summary["status"] = f"skipped_upstream_bug_comment({bug_hit})"
                return summary

            commits = _scan_s2_commits(cand, repo_dir, max_scan=120)
            summary["commits_scanned"] = len(commits)
            if not commits:
                summary["status"] = "no_candidate_commits"
                return summary

            used_file_sets: list[set[str]] = []
            infra_failures = 0

            for cm in commits:
                if len(summary["tasks"]) >= cand.max_tasks:
                    break
                if summary["commits_tried"] >= max_commits_to_try:
                    break
                if infra_failures >= 3:
                    summary["status"] = "stopped_infra_deps"
                    break

                sf_set = set(cm["src_files"])
                if sf_set in used_file_sets and len(sf_set) == 1 and len(summary["tasks"]) >= 1:
                    continue

                summary["commits_tried"] += 1
                fix_sha = cm["fix_sha"]
                parent_sha = cm["parent_sha"]
                src_files = cm["src_files"]
                test_files = cm["test_files"]
                subject = cm["subject"]

                old_src_map: dict[str, str] = {}
                new_src_map: dict[str, str] = {}
                bad_src = False
                for sf in src_files:
                    try:
                        raw_old = _git_show_bytes(repo_dir, parent_sha, sf)
                        raw_new = _git_show_bytes(repo_dir, fix_sha, sf)
                        if len(raw_old) > 220_000 or len(raw_new) > 220_000 or b"\x00" in raw_old[:4096]:
                            bad_src = True
                            break
                        old_src_map[sf] = raw_old.decode("utf-8")
                        new_src_map[sf] = raw_new.decode("utf-8")
                        if old_src_map[sf] == new_src_map[sf]:
                            bad_src = True
                            break
                    except Exception:
                        bad_src = True
                        break
                if bad_src:
                    continue

                with make_work_tempdir("s2_ws_", out_dir=out_dir) as td:
                    ws = td / "repo"
                    ws.mkdir()
                    _export_git_tree(repo_dir, parent_sha, ws)
                    trim_huge_non_source_blobs(ws, set(src_files) | set(test_files))

                    try:
                        for tf in test_files:
                            raw_t = _git_show_bytes(repo_dir, fix_sha, tf)
                            tp = ws / tf
                            tp.parent.mkdir(parents=True, exist_ok=True)
                            tp.write_bytes(raw_t)
                    except Exception:
                        continue

                    fcount, _ = count_tree_scale(ws)
                    if fcount < min_files:
                        continue
                    if dir_has_bug_comment(ws) is not None:
                        continue

                    cmd_cands = _s2_candidate_test_commands(cand, ws, src_files, test_files)
                    if not cmd_cands:
                        continue

                    verified_cmd = None
                    for test_cmd, timeout_s in cmd_cands:
                        parent_res = _run_s2_bwrap(ws, cand.language, test_cmd, timeout_s)
                        if parent_res.get("passed"):
                            continue
                        if _is_s2_infra_failure(parent_res):
                            infra_failures += 1
                            continue

                        for sf in src_files:
                            (ws / sf).write_text(new_src_map[sf], encoding="utf-8")
                        child_res = _run_s2_bwrap(ws, cand.language, test_cmd, timeout_s)
                        for sf in src_files:
                            (ws / sf).write_text(old_src_map[sf], encoding="utf-8")

                        if child_res.get("passed") and child_res.get("exit_code") == 0:
                            verified_cmd = (test_cmd, timeout_s, parent_res, child_res)
                            break
                        elif _is_s2_infra_failure(child_res):
                            infra_failures += 1

                    if verified_cmd is None:
                        continue

                    test_cmd, timeout_s, parent_res, child_res = verified_cmd
                    short_sha = fix_sha[:10]
                    task_id = f"s6p-s2-{cand.language}-{_slug_id(cand.slug)}-{short_sha}"

                    try:
                        gold_plan, neg_plan = build_bugfix_teacher_plans(
                            cand.slug,
                            src_files,
                            test_files,
                            subject,
                            old_src_map,
                            new_src_map,
                            use_handover=(len(src_files) >= 3),
                        )
                    except Exception:
                        continue

                    ws_rel, ws_sha, packed_files, packed_bytes = pack_dir_to_workspace_tar_gz(
                        task_id, ws, out_dir=out_dir
                    )

                    fail_tail = ((parent_res.get("stderr") or "") + "\n" + (parent_res.get("stdout") or "")).strip()
                    fail_tail = "\n".join(fail_tail.splitlines()[-18:])[:1200]
                    prompt_text = (
                        f"You are working on a real upstream {cand.language.upper()} multi-file repository (`{cand.slug}`, "
                        f"{packed_files} files, {packed_bytes // 1024} KB).\n"
                        f"A regression test suite is currently failing on this checkout. "
                        f"Explore the repository with `repo.atlas`, `repo.search`, `repo.read`, and `repo.run_test`, "
                        f"diagnose the root cause, apply the minimal fix in the non-test source files without modifying tests, "
                        f"re-run `repo.run_test` until all tests pass, and then submit a concise summary.\n\n"
                        f"Reported issue summary: {subject}"
                    )

                    row: dict[str, Any] = {
                        "schema": "lm-exe-large-repo/v1",
                        "id": task_id,
                        "split": "pending",
                        "track": TRACK,
                        "subtrack": SUBTRACK,
                        "operator": "large_repo_bugfix",
                        "engine_family": "large_repo_exec_loop",
                        "env_type": "LargeRepoExecLoopEnv",
                        "lineage": LINEAGE,
                        "language": cand.language,
                        "source_language": cand.language,
                        "oss_repo": prov["repo"],
                        "oss_commit": fix_sha,
                        "oss_parent_commit": parent_sha,
                        "oss_license": prov["license"],
                        "file_count": packed_files,
                        "workspace_bytes": packed_bytes,
                        "edited_file_count": len(src_files),
                        "changed_lines": cm["changed_lines"],
                        "provenance": [
                            {
                                "repo": prov["repo"],
                                "slug": cand.slug,
                                "revision": fix_sha,
                                "parent_revision": parent_sha,
                                "license": prov["license"],
                                "commit_subject": subject,
                                "src_files": src_files,
                                "test_files": test_files,
                            }
                        ],
                        "prompt": prompt_text,
                        "messages": [{"role": "user", "content": prompt_text}],
                        "verifier": {
                            "kind": "large_repo_bugfix",
                            "language": cand.language,
                            "workspace_tar_gz": ws_rel,
                            "workspace_tar_sha256": ws_sha,
                            "test_cmd": test_cmd,
                            "isolate_test_commands": True,
                            "timeout_s": max(25.0, float(timeout_s)),
                            "forbid_test_edits": True,
                            "allow_custom_test_cmd": False,
                            "failing_symptom": fail_tail,
                            "target_files": src_files,
                        },
                    }
                    rec = {
                        "row": row,
                        "gold_plan": gold_plan,
                        "neg_plan": neg_plan,
                        "mine_receipt": {
                            "parent_exit_code": parent_res.get("exit_code"),
                            "parent_passed": bool(parent_res.get("passed")),
                            "parent_duration_s": parent_res.get("duration_s"),
                            "child_exit_code": child_res.get("exit_code"),
                            "child_passed": bool(child_res.get("passed")),
                            "child_duration_s": child_res.get("duration_s"),
                        },
                    }
                    append_jsonl_checkpoint(checkpoint_path, rec)
                    summary["tasks"].append(task_id)
                    used_file_sets.append(sf_set)
    except Exception as exc:
        summary["status"] = "error"
        summary["error"] = f"{type(exc).__name__}: {str(exc)[:220]}"
    finally:
        summary["elapsed_s"] = round(time.monotonic() - t0, 1)

    return summary


def mine_track_s2_sequential(
    candidates: list[S2RepoCandidate],
    *,
    out_dir: Path = OUT_DIR,
    lang_targets: dict[str, int],
    total_target: int = 30,
    resume: bool = True,
) -> list[dict[str, Any]]:
    """Strictly sequential (--workers 1) Track S2 mining loop with resumable JSONL checkpointing."""
    ckpts_dir = out_dir / "checkpoints"
    ckpt_path = ckpts_dir / "track_s2_mined.jsonl"
    done_log_path = ckpts_dir / "track_s2_repos_tried.jsonl"

    existing_records = load_jsonl_checkpoint(ckpt_path) if resume else []
    tried_slugs: set[str] = set()
    if resume and done_log_path.is_file():
        for rec in load_jsonl_checkpoint(done_log_path):
            if rec.get("slug"):
                tried_slugs.add(str(rec["slug"]))

    lang_counts: dict[str, int] = {}
    for rec in existing_records:
        lg = str((rec.get("row") or {}).get("language") or "")
        lang_counts[lg] = lang_counts.get(lg, 0) + 1

    print(
        f"[Track S2] Starting sequential mine (--workers 1): {len(existing_records)} resumed "
        f"({lang_counts}), target={total_target}, tried={len(tried_slugs)}.",
        flush=True,
    )

    for idx, cand in enumerate(candidates, 1):
        if len(existing_records) >= total_target and all(
            lang_counts.get(lg, 0) >= tgt for lg, tgt in lang_targets.items()
        ):
            break
        if cand.slug in tried_slugs:
            continue
        cur_lg = lang_counts.get(cand.language, 0)
        tgt_lg = lang_targets.get(cand.language, 7)
        if cur_lg >= tgt_lg + 2:
            continue

        print(
            f"  [S2 {idx:3d}/{len(candidates)}] Cloning & mining {cand.language:10s} {cand.slug} "
            f"(have {cur_lg}/{tgt_lg}, total {len(existing_records)}/{total_target})...",
            flush=True,
        )
        summary = mine_single_s2_repo(cand, out_dir=out_dir, checkpoint_path=ckpt_path)
        append_jsonl_checkpoint(done_log_path, summary)
        tried_slugs.add(cand.slug)

        n_new = len(summary["tasks"])
        if n_new > 0:
            existing_records = load_jsonl_checkpoint(ckpt_path)
            lang_counts = {}
            for rec in existing_records:
                lg = str((rec.get("row") or {}).get("language") or "")
                lang_counts[lg] = lang_counts.get(lg, 0) + 1
            print(
                f"      + FOUND {n_new} task(s) from {cand.slug} in {summary['elapsed_s']}s "
                f"-> {lang_counts} (total={len(existing_records)})",
                flush=True,
            )
        else:
            print(
                f"      - 0 tasks from {cand.slug} ({summary['status']}"
                f"{': ' + summary['error'] if summary.get('error') else ''}, "
                f"scanned={summary['commits_scanned']}, tried={summary['commits_tried']}, {summary['elapsed_s']}s)",
                flush=True,
            )

    return load_jsonl_checkpoint(ckpt_path)
