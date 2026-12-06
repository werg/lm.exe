"""Shared infrastructure for Frontier Section 2 (`runs/frontier-s2-executable-pseudocode/`)."""
from __future__ import annotations

import base64
import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from typing import Any, Mapping, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(REPO_ROOT / "training"), str(REPO_ROOT / "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

_EXTRA_PATHS = [
    str(Path.home() / ".local" / "bin"),
    str(Path.home() / ".local" / "go" / "bin"),
    str(Path.home() / ".nix-profile" / "bin"),
]
_cur_path = os.environ.get("PATH", "")
_path_parts = _cur_path.split(os.pathsep) if _cur_path else []
for _ep in reversed(_EXTRA_PATHS):
    if _ep not in _path_parts and Path(_ep).is_dir():
        _path_parts.insert(0, _ep)
os.environ["PATH"] = os.pathsep.join(_path_parts)
os.environ["OMP_NUM_THREADS"] = "1"

from tinker_js.polyglot_bench import (  # noqa: E402
    audit_five_axis_zero_leakage,
    collect_five_axis_forbidden,
)
from tinker_multimodal.free_pseudo_spec_env import (  # noqa: E402
    FreePseudoSpecEnv,
    audit_free_pseudo_artifact,
    compute_source_fingerprints,
)
from tinker_multimodal.large_repo_env import format_tool_call  # noqa: E402
from tinker_multimodal.multi_env import create_interactive_env  # noqa: E402
from tinker_multimodal.repo_snapshot import snapshot  # noqa: E402
from wave55_common import (  # noqa: E402
    PERMISSIVE_LICENSES,
    _extract_repos_recursive,
    collect_mandatory_reference_paths,
    detect_permissive_license,
    norm_repo,
)

CACHE_DIR = Path(os.environ.get("FRONTIER_S2_CACHE", "/tmp/frontier-s2-cache"))
OUT_DIR = REPO_ROOT / "runs" / "frontier-s2-executable-pseudocode"
MODEL_NAME = "thinkingmachines/Inkling-2-Mini:peft:65536:free"
MAX_CTX = 65536


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    return sha256_bytes(text.encode("utf-8"))


def json_compact(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def b64_bytes(raw: bytes) -> str:
    return base64.b64encode(raw).decode("ascii")


def b64_text(text: str) -> str:
    return b64_bytes(text.encode("utf-8"))


def world_digest(files: Mapping[str, bytes] | None = None) -> str:
    with tempfile.TemporaryDirectory(prefix="fs2_world_") as td:
        root = Path(td)
        for name, raw in (files or {}).items():
            p = root / name
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(raw)
        return snapshot(root)


EMPTY_WORLD_SHA256 = world_digest({})


def ensure_oss_repo(repo: str) -> tuple[Path, dict[str, str]]:
    """Ensure a permissive real-OSS GitHub checkout exists in CACHE_DIR and return (path, provenance)."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    slug = repo.replace("/", "__")
    dest = CACHE_DIR / slug
    git_url = f"https://github.com/{repo}.git"
    if not (dest / ".git").exists():
        subprocess.run(
            ["git", "clone", "--depth", "1", "--quiet", git_url, str(dest)],
            check=True,
            timeout=90,
        )
    commit = subprocess.check_output(
        ["git", "-C", str(dest), "rev-parse", "HEAD"], text=True
    ).strip()
    lic = detect_permissive_license(dest)
    if lic not in PERMISSIVE_LICENSES:
        pkg = dest / "package.json"
        if pkg.is_file():
            try:
                p_lic = json.loads(pkg.read_text(encoding="utf-8")).get("license", "")
                if isinstance(p_lic, str) and p_lic in PERMISSIVE_LICENSES:
                    lic = p_lic
            except Exception:
                pass
    if lic not in PERMISSIVE_LICENSES:
        raise RuntimeError(f"Repository {repo} license {lic!r} is not verified permissive")
    prov = {
        "repo": f"https://github.com/{repo}",
        "oss_repo": repo,
        "revision": commit,
        "license": lic,
    }
    return dest, prov


def find_license_text(repo_dir: Path) -> str:
    """Return upstream LICENSE notice text from a cloned repository."""
    for name in (
        "LICENSE", "LICENSE.txt", "LICENSE.md", "LICENSE-MIT", "LICENSE.MIT",
        "MIT-LICENSE.txt", "COPYING", "LICENCE", "License.txt", "license.txt",
        "license", "license.md", "LICENSE.BSD", "LICENSE.rst", "UNLICENSE",
    ):
        p = repo_dir / name
        if p.is_file():
            return p.read_text(encoding="utf-8", errors="replace")
    for p in sorted(repo_dir.iterdir()):
        if p.is_file() and any(k in p.name.lower() for k in ("license", "licence", "copying", "unlicense")):
            return p.read_text(encoding="utf-8", errors="replace")
    for p in sorted(repo_dir.iterdir()):
        if p.is_file() and "readme" in p.name.lower():
            txt = p.read_text(encoding="utf-8", errors="replace")
            if any(k in txt.lower() for k in ("license", "public domain", "unlicense", "cc0", "mit")):
                return txt[:4000]
    for p in sorted(repo_dir.rglob("*.h"))[:4]:
        txt = p.read_text(encoding="utf-8", errors="replace")
        if any(k in txt.lower() for k in ("license", "mit", "copyright", "bsd")):
            return txt[:2000]
    raise RuntimeError(f"No upstream LICENSE file found in {repo_dir}")


def make_json_cli_case(
    stdin_obj: Any,
    expected_obj: Any,
    *,
    argv: list[str] | None = None,
    files: dict[str, bytes] | None = None,
    exit_code: int = 0,
    stderr_text: str = "",
) -> dict[str, Any]:
    """Build a semantic-JSON CLI verification case for TransformRepoEnv."""
    encoded_files = {k: b64_bytes(v) for k, v in (files or {}).items()}
    w_sha = world_digest(files) if files else EMPTY_WORLD_SHA256
    stdin_str = json.dumps(stdin_obj, ensure_ascii=False) + "\n" if stdin_obj is not None else ""
    stdout_str = json.dumps(expected_obj, separators=(",", ":"), ensure_ascii=False) + "\n"
    case: dict[str, Any] = {
        "argv": argv or [],
        "stdin": b64_text(stdin_str),
        "stdout_codec": "json",
        "expected": {
            "exit": exit_code,
            "stdout": b64_text(stdout_str),
            "stderr": b64_text(stderr_text),
            "world_sha256": w_sha,
        },
    }
    if encoded_files:
        case["files"] = encoded_files
    return case


def run_python_oracle(files: Mapping[str, str], entry: str, payloads: Sequence[Any]) -> list[Any]:
    out: list[Any] = []
    with tempfile.TemporaryDirectory(prefix="fs2_py_oracle_") as td:
        root = Path(td)
        for name, content in files.items():
            p = root / name
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(content, encoding="utf-8")
        for payload in payloads:
            proc = subprocess.run(
                ["/usr/bin/python3", "-BS", str(root / entry)],
                input=json.dumps(payload, ensure_ascii=False) + "\n",
                text=True,
                capture_output=True,
                check=True,
                timeout=15,
            )
            out.append(json.loads(proc.stdout))
    return out


def run_node_oracle(files: Mapping[str, str], entry: str, payloads: Sequence[Any]) -> list[Any]:
    out: list[Any] = []
    with tempfile.TemporaryDirectory(prefix="fs2_js_oracle_") as td:
        root = Path(td)
        for name, content in files.items():
            p = root / name
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(content, encoding="utf-8")
        for payload in payloads:
            proc = subprocess.run(
                ["/usr/bin/node", str(root / entry)],
                input=json.dumps(payload, ensure_ascii=False) + "\n",
                text=True,
                capture_output=True,
                check=True,
                timeout=15,
            )
            out.append(json.loads(proc.stdout))
    return out


def run_go_oracle(files: Mapping[str, str], payloads: Sequence[Any]) -> list[Any]:
    out: list[Any] = []
    with tempfile.TemporaryDirectory(prefix="fs2_go_oracle_") as td:
        root = Path(td)
        for name, content in files.items():
            p = root / name
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(content, encoding="utf-8")
        bin_path = root / "program"
        env = {**os.environ, "CGO_ENABLED": "0", "GO111MODULE": "off"}
        subprocess.run(
            ["go", "build", "-o", str(bin_path), "."],
            cwd=str(root),
            env=env,
            capture_output=True,
            text=True,
            check=True,
            timeout=60,
        )
        for payload in payloads:
            proc = subprocess.run(
                [str(bin_path)],
                input=json.dumps(payload, ensure_ascii=False) + "\n",
                text=True,
                capture_output=True,
                check=True,
                timeout=15,
            )
            out.append(json.loads(proc.stdout))
    return out


def run_c_oracle(files: Mapping[str, str], c_sources: Sequence[str], payloads: Sequence[Any], extra_flags: Sequence[str] = ()) -> list[Any]:
    out: list[Any] = []
    with tempfile.TemporaryDirectory(prefix="fs2_c_oracle_") as td:
        root = Path(td)
        for name, content in files.items():
            p = root / name
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(content, encoding="utf-8")
        bin_path = root / "program"
        subprocess.run(
            ["/usr/bin/cc", "-O2", "-static", *c_sources, *extra_flags, "-o", str(bin_path)],
            cwd=str(root),
            capture_output=True,
            text=True,
            check=True,
            timeout=60,
        )
        for payload in payloads:
            proc = subprocess.run(
                [str(bin_path)],
                input=json.dumps(payload, ensure_ascii=False) + "\n",
                text=True,
                capture_output=True,
                check=True,
                timeout=15,
            )
            out.append(json.loads(proc.stdout))
    return out


def build_free_pseudo_verifier_driver(
    source_fingerprints: Mapping[str, Any],
    *,
    max_compression_ratio: float = 0.80,
    max_line_copy_ratio: float = 0.25,
    max_shingle_copy_ratio: float = 0.30,
    min_bytes: int = 180,
) -> str:
    """Build a locked Bubblewrap Python verifier driver for Mode 3 (`codebase_to_free_pseudo`).

    Enforces BOTH:
      1. `dst://spec.pseudo` structural, compactness, compression, and anti-verbatim-copying checks
         (using ONLY source fingerprint hashes — zero raw source leaked into `/target`!).
      2. Semantic round-trip execution of `roundtrip.py:run_case(payload)` on stdin JSON!
    """
    fp_json = json.dumps(
        {
            "source_bytes": int(source_fingerprints["source_bytes"]),
            "min_line_chars": int(source_fingerprints.get("min_line_chars", 18)),
            "shingle_k": int(source_fingerprints.get("shingle_k", 4)),
            "line_hashes": list(source_fingerprints.get("line_hashes") or []),
            "shingle_hashes": list(source_fingerprints.get("shingle_hashes") or []),
        },
        separators=(",", ":"),
    )
    return f'''"""Locked Bubblewrap round-trip verifier for lm.pseudo/free distillation."""
import hashlib, json, os, re, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

FP = json.loads({fp_json!r})
MAX_COMP = {max_compression_ratio!r}
MAX_LINE_COPY = {max_line_copy_ratio!r}
MAX_SHINGLE_COPY = {max_shingle_copy_ratio!r}
MIN_BYTES = {min_bytes!r}

TOK_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\\d+|==|!=|<=|>=|&&|\\|\\||->|=>")
SEC_RE = re.compile(r"^(?:#{{1,4}}\\s*)?([A-Z][A-Z0-9_ ]{{1,32}})\\s*(?::|\\b)", re.M)
PROC_RE = re.compile(r"^\\s*(?:[-*]\\s*)?(?:ASYNC\\s+)?(?:PROCEDURE|PROC|ALGORITHM|FUNCTION|OP)\\s+[A-Za-z_][A-Za-z0-9_./-]*", re.M)
CLAUSE_RE = re.compile(r"\\b(?:IF|ELIF|ELSE|FOR|WHILE|MATCH|CASE|RETURN|RAISE|THROW|SET|CALL|EMIT|ASSERT|LOOP|WHEN|EACH|MUST|REJECT|FALLBACK|NORMALIZE|PARSE|VALIDATE|UPDATE|WRITE|READ)\\b")
FENCE_RE = re.compile(r"```(?:python|py|javascript|js|cjs|mjs|ts|typescript|go|golang|c|cpp|rust)\\b", re.I)

def _h(s):
    return hashlib.sha256(s.encode("utf-8")).hexdigest()[:16]

def _audit_pseudo():
    p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "spec.pseudo")
    if not os.path.isfile(p):
        sys.stderr.write("missing spec.pseudo\\n")
        sys.exit(2)
    text = open(p, "r", encoding="utf-8").read().strip()
    nb = len(text.encode("utf-8"))
    if nb < MIN_BYTES:
        sys.stderr.write(f"spec.pseudo too short: {{nb}}\\n")
        sys.exit(2)
    if FENCE_RE.search(text):
        sys.stderr.write("raw code fence forbidden in spec.pseudo\\n")
        sys.exit(2)
    hdrs = set()
    for m in SEC_RE.finditer(text):
        w = re.sub(r"\\s+", " ", m.group(1).strip().upper())
        hdrs.add(w)
        hdrs.add(w.split(" ", 1)[0])
    if not (hdrs & {{"MODULE", "SPEC", "PACKAGE", "SYSTEM", "TITLE"}}):
        sys.stderr.write("missing MODULE section\\n")
        sys.exit(2)
    if not (hdrs & {{"CONTRACT", "CONTRACTS", "INVARIANT", "INVARIANTS", "BEHAVIOR", "STATE", "TYPES"}}):
        sys.stderr.write("missing CONTRACT section\\n")
        sys.exit(2)
    if not (hdrs & {{"PROCEDURE", "PROC", "ALGORITHM", "FUNCTION", "OPERATION", "PIPELINE"}}) or not PROC_RE.search(text):
        sys.stderr.write("missing PROCEDURE declaration\\n")
        sys.exit(2)
    if len(CLAUSE_RE.findall(text)) < 4:
        sys.stderr.write("low behavioral density\\n")
        sys.exit(2)
    comp = nb / float(max(1, FP["source_bytes"]))
    if comp > MAX_COMP:
        sys.stderr.write(f"compression ratio {{comp:.3f}} exceeds {{MAX_COMP}}\\n")
        sys.exit(2)
    lh = set(FP["line_hashes"])
    ml = FP["min_line_chars"]
    nlines = []
    for ln in text.splitlines():
        s = re.sub(r"^(?://|#|--|/\\*|\\*+)\\s*", "", ln.strip()).strip()
        s = re.sub(r"\\s+", " ", s)
        if len(s) >= ml:
            nlines.append(s)
    lcopy = sum(1 for s in nlines if _h(s) in lh) / float(max(1, len(nlines)))
    if lcopy > MAX_LINE_COPY:
        sys.stderr.write(f"verbatim line copy ratio {{lcopy:.3f}} exceeds {{MAX_LINE_COPY}}\\n")
        sys.exit(2)
    toks = [t.lower() for t in TOK_RE.findall(text)]
    k = FP["shingle_k"]
    sh = set(FP["shingle_hashes"])
    psh = {{_h(" ".join(toks[i:i+k])) for i in range(max(0, len(toks) - k + 1))}}
    scopy = len(psh & sh) / float(max(1, len(psh)))
    if scopy > MAX_SHINGLE_COPY:
        sys.stderr.write(f"verbatim shingle copy ratio {{scopy:.3f}} exceeds {{MAX_SHINGLE_COPY}}\\n")
        sys.exit(2)

_audit_pseudo()
import roundtrip
payload = json.loads(sys.stdin.read())
result = roundtrip.run_case(payload)
sys.stdout.write(json.dumps(result, separators=(",", ":"), ensure_ascii=False) + "\\n")
'''


def _read_all_sources_batched(env: Any, workspace_files: Mapping[str, str]) -> list[tuple[str, str]]:
    """Read all source files in src:// using batched repo.read calls (zero loops)."""
    thoughts: list[tuple[str, str]] = []
    small: list[tuple[str, str]] = []
    large: list[tuple[str, str]] = []
    for name in sorted(workspace_files):
        if name == "LICENSE":
            continue
        body = workspace_files[name]
        if len(body.encode("utf-8")) <= 4800:
            small.append((name, body))
        else:
            large.append((name, body))

    batch: list[tuple[str, str]] = []
    batch_bytes = 0

    def _flush() -> None:
        nonlocal batch, batch_bytes
        if not batch:
            return
        names = [n for n, _ in batch]
        if len(batch) == 1:
            req = {"path": f"src://{names[0]}", "mode": "file", "maxBytes": 6500}
            tc = format_tool_call("repo.read", req)
            res = env.step(tc).tool_result
            if not res.get("ok"):
                raise RuntimeError(f"repo.read failed on {names[0]}: {res}")
            thoughts.append((f"Read src://{names[0]} to inspect its behavioral contract and implementation.", tc))
        else:
            req = {"requests": [{"path": f"src://{n}", "mode": "file", "maxBytes": 5500} for n in names]}
            tc = format_tool_call("repo.read", req)
            res = env.step(tc).tool_result
            if not res.get("ok"):
                raise RuntimeError(f"repo.read batch failed on {names}: {res}")
            thoughts.append((f"Batch-read {', '.join('src://' + n for n in names)} to inspect the multi-file codebase.", tc))
            retry_from = res.get("retryFrom")
            results = res.get("results") or []
            for idx_item, n in enumerate(names):
                need_retry = (retry_from is not None and idx_item >= retry_from) or (
                    idx_item < len(results) and not results[idx_item].get("ok")
                )
                if need_retry:
                    r2_req = {"path": f"src://{n}", "mode": "file", "maxBytes": 6500}
                    tc2 = format_tool_call("repo.read", r2_req)
                    r2 = env.step(tc2).tool_result
                    if not r2.get("ok"):
                        raise RuntimeError(f"repo.read retry failed on {n}: {r2}")
                    thoughts.append((f"Read remaining file src://{n} directly.", tc2))
        batch, batch_bytes = [], 0

    for name, body in small:
        bl = len(body.encode("utf-8"))
        if batch and (len(batch) >= 6 or batch_bytes + bl > 5000):
            _flush()
        batch.append((name, body))
        batch_bytes += bl
    _flush()

    for name, body in large:
        req: dict[str, Any] = {"path": f"src://{name}", "mode": "file", "maxBytes": 7500}
        page = 0
        for _ in range(30):
            tc = format_tool_call("repo.read", req)
            res = env.step(tc).tool_result
            if not res.get("ok"):
                raise RuntimeError(f"repo.read failed on {name}: {res}")
            page += 1
            think = (
                f"Read src://{name} to inspect its core logic."
                if page == 1
                else f"Continue reading src://{name} (page {page})."
            )
            thoughts.append((think, tc))
            if not res.get("truncated"):
                break
            nxt = res.get("nextCursor")
            if not nxt or nxt == req.get("cursor"):
                raise RuntimeError(f"pagination stalled on {name}")
            req["cursor"] = nxt
    return thoughts


def _build_edit_batches(edit_ops: list[dict[str, Any]], max_batch_bytes: int = 18000) -> list[list[dict[str, Any]]]:
    batches: list[list[dict[str, Any]]] = []
    cur: list[dict[str, Any]] = []
    cur_bytes = 0
    for op in edit_ops:
        op_bytes = len(json.dumps(op, ensure_ascii=False).encode("utf-8"))
        if cur and (cur_bytes + op_bytes > max_batch_bytes or len(cur) >= 6):
            batches.append(cur)
            cur = []
            cur_bytes = 0
        cur.append(op)
        cur_bytes += op_bytes
    if cur:
        batches.append(cur)
    return batches


def run_interactive_episode(
    row: dict[str, Any],
    ref_spec: Mapping[str, Any],
    *,
    store: Path,
    use_free_pseudo_env: bool = True,
    read_sources: bool = True,
    expect_pass: bool = True,
) -> dict[str, Any]:
    """Step an interactive task through live Bubblewrap (`FreePseudoSpecEnv` or `TransformRepoEnv`)."""
    with tempfile.TemporaryDirectory(prefix="fs2_env_") as td:
        if use_free_pseudo_env:
            env_ctx = FreePseudoSpecEnv(
                row,
                artifact_dir=Path(td),
                repo_store=store,
                max_turns=45,
                obs_role="tool",
            )
        else:
            env_ctx = create_interactive_env(
                row,
                artifact_dir=Path(td),
                repo_store=store,
                max_turns=45,
                obs_role="tool",
            )
        with env_ctx as env:
            turn_thoughts: list[str] = []
            if read_sources:
                read_meta = _read_all_sources_batched(env, row["verifier"]["workspace_files"])
                turn_thoughts.extend(t for t, _ in read_meta)

            # Mode 4 (pseudocode_first_patch): write scratch://fix.pseudo FIRST, then read it back!
            scratch_edits = list(ref_spec.get("scratch_edits") or [])
            if scratch_edits:
                s_ops = [{"file": f"scratch://{name}", "content": str(body)} for name, body in scratch_edits]
                s_tc = format_tool_call("repo.edit", {"edits": s_ops})
                s_res = env.step(s_tc).tool_result
                if not s_res.get("ok"):
                    raise RuntimeError(f"{row['id']}: scratch repo.edit failed: {s_res}")
                turn_thoughts.append(
                    ref_spec.get(
                        "scratch_thinking",
                        "Express the root cause, behavioral fix delta, and invariants first in scratch://fix.pseudo.",
                    )
                )
                first_scratch = scratch_edits[0][0]
                sr_tc = format_tool_call("repo.read", {"path": f"scratch://{first_scratch}", "mode": "file", "maxBytes": 4000})
                sr_res = env.step(sr_tc).tool_result
                if not sr_res.get("ok"):
                    raise RuntimeError(f"{row['id']}: scratch repo.read failed: {sr_res}")
                turn_thoughts.append(f"Read back scratch://{first_scratch} to confirm the behavioral delta before editing dst://.")

            edit_ops: list[dict[str, Any]] = []
            req_copies = row["verifier"].get("required_source_copies", {})
            for dst_name, src_name in sorted(req_copies.items()):
                edit_ops.append({"file": f"dst://{dst_name}", "copy_from": f"src://{src_name}"})

            for dst_name, payload in ref_spec["edits"]:
                if isinstance(payload, dict) and "__json__" in payload:
                    edit_ops.append({"file": f"dst://{dst_name}", "json_content": payload["__json__"]})
                elif isinstance(payload, dict) and "__copy_from__" in payload:
                    edit_ops.append({"file": f"dst://{dst_name}", "copy_from": f"src://{payload['__copy_from__']}"})
                elif isinstance(payload, dict) and "__replace__" in payload:
                    rep = payload["__replace__"]
                    edit_ops.append({"file": f"dst://{dst_name}", "old": rep["old"], "new": rep["new"]})
                else:
                    edit_ops.append({"file": f"dst://{dst_name}", "content": str(payload)})

            batches = _build_edit_batches(edit_ops)
            edit_thinking = str(ref_spec.get("edit_thinking") or "Materialize the target files and preserve src://LICENSE via copy_from.")
            for bi, batch in enumerate(batches, 1):
                tc = format_tool_call("repo.edit", {"edits": batch})
                edit_res = env.step(tc).tool_result
                if not edit_res.get("ok"):
                    raise RuntimeError(f"{row['id']}: repo.edit batch {bi} failed: {edit_res}")
                if len(batches) == 1:
                    turn_thoughts.append(edit_thinking)
                else:
                    edited_names = [e["file"] for e in batch]
                    turn_thoughts.append(f"{edit_thinking} (Batch {bi}/{len(batches)}: {', '.join(edited_names)}.)")

            test_tc = format_tool_call("repo.run_test", {})
            test_res = env.step(test_tc).tool_result
            turn_thoughts.append("Run public Bubblewrap verification via repo.run_test to check build, contracts, and semantic outputs.")

            submit_text = str(ref_spec.get("submit_text") or "Submit the verified target artifact.")
            final_res = env.step(submit_text)
            turn_thoughts.append("Public verification passed cleanly; submit the verified artifact for private grading.")

            passed = bool(final_res.passed)
            if expect_pass and not (test_res.get("passed") and passed):
                raise RuntimeError(
                    f"{row['id']}: expected PASS but got test={test_res.get('passed')} "
                    f"({test_res.get('reason')}, diff={test_res.get('public_diff')}) "
                    f"final={passed} ({final_res.metrics.get('reason')})"
                )
            if not expect_pass and passed:
                raise RuntimeError(f"{row['id']}: negative control unexpectedly PASSED!")

            messages = copy.deepcopy(env.messages)
            a_idx = 0
            for m in messages:
                if m.get("role") == "assistant":
                    thought = turn_thoughts[a_idx] if a_idx < len(turn_thoughts) else "Proceed to the next verified step."
                    text_body = str(m["content"])
                    m["content"] = [
                        {"type": "thinking", "thinking": thought},
                        {"type": "text", "text": text_body},
                    ]
                    a_idx += 1

            return {
                "passed": passed,
                "public_passed": bool(test_res.get("passed")),
                "public_reason": test_res.get("reason"),
                "final_reason": final_res.metrics.get("reason"),
                "score": float(final_res.reward),
                "verified_cases": final_res.metrics.get("verified_cases"),
                "artifact": final_res.metrics.get("artifact"),
                "free_pseudo_audit": final_res.metrics.get("free_pseudo_audit"),
                "patch_delta_audit": final_res.metrics.get("patch_delta_audit"),
                "scratch_writes": int(final_res.metrics.get("scratch_writes", 0) or 0),
                "scratch_reads": int(final_res.metrics.get("scratch_reads", 0) or 0),
                "scratch_pseudo_before_dst": final_res.metrics.get("scratch_pseudo_before_dst"),
                "messages": messages,
                "loops": int(final_res.metrics.get("loops", 0) or 0),
                "used_copy_from": any("copy_from" in op for op in edit_ops),
            }


def write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode("utf-8")
    path.write_bytes(raw)
    return sha256_bytes(raw)


def _load_stage5_and_specialist_ids() -> tuple[set[str], set[str], set[str], set[str]]:
    # 1. eval-stage5-operators.py
    spec = importlib.util.spec_from_file_location("eval_s5_fs2", REPO_ROOT / "tools/eval-stage5-operators.py")
    mod = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(mod)
    eval_tasks, _ = mod.load_held_panel(["transpile", "pseudo", "interpreter", "specialize", "futamura_f23", "stage6_frontier"])
    eval_ids: set[str] = set()
    for t in eval_tasks:
        for k in ("id", "task_id", "_eval_id"):
            if t.get(k):
                eval_ids.add(str(t[k]))

    # 2. specialist-inputs.json
    specialist_ids: set[str] = set()
    manifest_p = REPO_ROOT / "tools/operator_portfolio/specialist-inputs.json"
    if manifest_p.is_file():
        manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
        for pools in manifest.get("specialists", {}).values():
            for items in pools.values():
                for it in items:
                    p = REPO_ROOT / it["path"]
                    if not p.is_file():
                        continue
                    for line in p.open(encoding="utf-8"):
                        if not line.strip():
                            continue
                        r = json.loads(line)
                        for k in ("id", "task_id"):
                            if r.get(k):
                                specialist_ids.add(str(r[k]))

    # 3. stage6-frontier-higher-order
    s6_ids: set[str] = set()
    s6_dir = REPO_ROOT / "runs/stage6-frontier-higher-order"
    for fn in ("train.jsonl", "dev.jsonl", "teacher.jsonl"):
        p = s6_dir / fn
        if not p.is_file():
            continue
        for line in p.open(encoding="utf-8"):
            if line.strip():
                r = json.loads(line)
                for k in ("id", "task_id"):
                    if r.get(k):
                        s6_ids.add(str(r[k]))

    # 4. wave55
    w55_ids: set[str] = set()
    w55_dir = REPO_ROOT / "runs/wave55-stateful-concurrent-cbw"
    for fn in ("train.jsonl", "eval.jsonl"):
        p = w55_dir / fn
        if not p.is_file():
            continue
        for line in p.open(encoding="utf-8"):
            if line.strip():
                r = json.loads(line)
                for k in ("id", "task_id"):
                    if r.get(k):
                        w55_ids.add(str(r[k]))

    return eval_ids, specialist_ids, s6_ids, w55_ids


def run_full_zero_leakage_audit(
    train_interactive: Sequence[dict[str, Any]],
    dev_interactive: Sequence[dict[str, Any]],
    train_bridge: Sequence[dict[str, Any]],
    dev_bridge: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Run strict zero-leakage audit across ALL frozen benchmarks, waves, Stage 5/6 evals, and train/dev splits."""
    ref_paths = collect_mandatory_reference_paths()
    extra_refs = [
        REPO_ROOT / "runs/wave55-stateful-concurrent-cbw/train.jsonl",
        REPO_ROOT / "runs/wave55-stateful-concurrent-cbw/eval.jsonl",
        REPO_ROOT / "runs/stage6-frontier-higher-order/train.jsonl",
        REPO_ROOT / "runs/stage6-frontier-higher-order/dev.jsonl",
        REPO_ROOT / "runs/stage5-futamura-f23-interactive/train.jsonl",
        REPO_ROOT / "runs/stage5-futamura-f23-interactive/dev.jsonl",
    ]
    for p in extra_refs:
        if p.is_file() and p not in ref_paths:
            ref_paths.append(p)

    # 5-axis audit on Bridge rows (and ID/repo audit on ALL rows)
    forbidden_ext, ext_meta = collect_five_axis_forbidden(ref_paths)
    all_bridge = [*train_bridge, *dev_bridge]
    bridge_ext_five_axis = audit_five_axis_zero_leakage(all_bridge, forbidden_ext, raise_on_leak=False)
    forbidden_train_bridge, _ = collect_five_axis_forbidden(list(train_bridge))
    bridge_internal_five_axis = audit_five_axis_zero_leakage(list(dev_bridge), forbidden_train_bridge, raise_on_leak=False)

    # Collect ALL external reference repos
    ref_repos: set[str] = set()
    for p in ref_paths:
        with p.open("r", encoding="utf-8", errors="ignore") as fh:
            for line in fh:
                s = line.strip()
                if s:
                    try:
                        _extract_repos_recursive(json.loads(s), ref_repos)
                    except Exception:
                        continue

    def _row_repos(rows: Sequence[Mapping[str, Any]]) -> set[str]:
        out: set[str] = set()
        for r in rows:
            _extract_repos_recursive(r, out)
        return out

    train_all = [*train_interactive, *train_bridge]
    dev_all = [*dev_interactive, *dev_bridge]
    all_rows = [*train_all, *dev_all]

    train_ids = {str(r["id"]) for r in train_all}
    dev_ids = {str(r["id"]) for r in dev_all}
    all_ids = train_ids | dev_ids

    eval_ids, specialist_ids, s6_ids, w55_ids = _load_stage5_and_specialist_ids()

    train_repos = _row_repos(train_all)
    dev_repos = _row_repos(dev_all)
    all_repos = train_repos | dev_repos

    id_overlap_train_dev = sorted(train_ids & dev_ids)
    id_overlap_eval = sorted(all_ids & eval_ids)
    id_overlap_specialist = sorted(all_ids & specialist_ids)
    id_overlap_s6 = sorted(all_ids & s6_ids)
    id_overlap_w55 = sorted(all_ids & w55_ids)
    repo_overlap_train_dev = sorted(train_repos & dev_repos)
    repo_overlap_ref = sorted(all_repos & ref_repos)

    passed = bool(
        bridge_ext_five_axis["passed"]
        and bridge_internal_five_axis["passed"]
        and len(all_ids) == len(all_rows)
        and not id_overlap_train_dev
        and not id_overlap_eval
        and not id_overlap_specialist
        and not id_overlap_s6
        and not id_overlap_w55
        and not repo_overlap_train_dev
        and not repo_overlap_ref
    )
    return {
        "passed": passed,
        "zero_leaks": passed,
        "reference_files_audited": [str(p.relative_to(REPO_ROOT)) for p in ref_paths],
        "reference_total_rows": ext_meta["total_reference_rows"],
        "checked_stage5_eval_ids": len(eval_ids),
        "checked_specialist_inputs_ids": len(specialist_ids),
        "checked_stage6_frontier_ids": len(s6_ids),
        "checked_wave55_ids": len(w55_ids),
        "id_overlap_train_dev": id_overlap_train_dev,
        "id_overlap_stage5_eval": id_overlap_eval,
        "id_overlap_specialist": id_overlap_specialist,
        "id_overlap_stage6": id_overlap_s6,
        "id_overlap_wave55": id_overlap_w55,
        "train_unique_repos": sorted(train_repos),
        "dev_unique_repos": sorted(dev_repos),
        "total_unique_repos": len(all_repos),
        "repo_overlap_train_dev": repo_overlap_train_dev,
        "repo_overlap_vs_references": repo_overlap_ref,
        "bridge_external_five_axis_audit": bridge_ext_five_axis,
        "bridge_internal_train_vs_dev_five_axis_audit": bridge_internal_five_axis,
    }
