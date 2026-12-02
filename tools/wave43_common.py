#!/usr/bin/env python3
"""Shared utilities, constants, overlap scanner, and SFT/TmlV0Renderer auditor for Wave 43."""

from __future__ import annotations

import base64
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
TOOLS_DIR = REPO_ROOT / "tools"
TRAINING_DIR = REPO_ROOT / "training"
for _p in (str(TOOLS_DIR), str(TRAINING_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def bootstrap_toolchain_path() -> None:
    extra = [
        str(Path.home() / ".local" / "bin"),
        str(Path.home() / ".local" / "go" / "bin"),
        str(Path.home() / ".nix-profile" / "bin"),
        str(Path.home() / ".cargo" / "bin"),
        str(REPO_ROOT / ".venv-tinker" / "bin"),
    ]
    cur = os.environ.get("PATH", "").split(os.pathsep) if os.environ.get("PATH") else []
    merged: list[str] = []
    for p in extra + cur:
        if p and p not in merged:
            merged.append(p)
    os.environ["PATH"] = os.pathsep.join(merged)
    os.environ.setdefault("OMP_NUM_THREADS", "1")


bootstrap_toolchain_path()

WAVE_NAME = "wave43-systems-resilience-cross-interface"
SCHEMA_NAME = "lm.exe/wave43-systems-resilience-cross-interface/v1"

CLONE_ROOT = Path("/tmp/wave43_clones")
OUT_DIR = REPO_ROOT / "runs" / WAVE_NAME
TRAIN_PATH = OUT_DIR / "train.jsonl"
EVAL_PATH = OUT_DIR / "eval.jsonl"
AUDIT_PATH = OUT_DIR / "audit.json"
SCREENSHOTS_DIR = OUT_DIR / "screenshots"

TRACK_43A = "wave43a-restic-resilience"
TRACK_43B = "wave43b-ninja-incremental-builds"
TRACK_43C = "wave43c-fossil-cross-interface-sync"
TRACK_43D = "wave43d-sqlite-crash-wal-ioerr"
ALL_TRACKS = (TRACK_43A, TRACK_43B, TRACK_43C, TRACK_43D)

DEFAULT_MODEL = "thinkingmachines/Inkling-2-Mini:peft:65536:free"
MAX_CTX_TOKENS = 65536
MAX_PROMPT_TOKENS = 16000

BANNED_ALIEN_LANGS = (
    "uxntal",
    "uiua",
    "icon",
    "rexx",
    "snobol4",
    "stackflux",
    "termrule",
    "gridflow",
)

FROZEN_EVAL_DIRS = (
    "real-polyglot-bench-v2",
    "polyglot-bench-v1",
    "polyglot-bench-v1-ext",
    "polyglot-bench-v1-fp",
    "realexecbench-v1",
    "alien-lang-bench-v1",
    "scale-bench-v1",
)

_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*\n(.*?)\n```", re.DOTALL | re.IGNORECASE)


def venv_python() -> str:
    cand = REPO_ROOT / ".venv-tinker" / "bin" / "python"
    return str(cand) if cand.is_file() else sys.executable


def base_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    bootstrap_toolchain_path()
    env = dict(os.environ)
    env["OMP_NUM_THREADS"] = "1"
    if extra:
        env.update(extra)
    return env


def ensure_repo_cloned(
    slug: str,
    *,
    sparse_paths: tuple[str, ...] | None = None,
) -> tuple[Path, str]:
    """Ensure a public GitHub OSS repository is shallow-cloned under `/tmp/wave43_clones`."""
    CLONE_ROOT.mkdir(parents=True, exist_ok=True)
    dst = CLONE_ROOT / slug.replace("/", "__")
    if not (dst.exists() and (dst / ".git").exists()):
        if dst.exists():
            shutil.rmtree(dst, ignore_errors=True)
        url = f"https://github.com/{slug}.git"
        cmd = ["git", "clone", "--depth", "1", "--filter=blob:none"]
        if sparse_paths:
            cmd.append("--no-checkout")
        cmd.extend([url, str(dst)])
        res = subprocess.run(cmd, env=base_env(), capture_output=True, text=True, timeout=90)
        if res.returncode != 0:
            raise RuntimeError(f"git clone {slug} failed: {res.stderr.strip()[:240]}")
        if sparse_paths:
            subprocess.run(
                ["git", "-C", str(dst), "sparse-checkout", "set", *sparse_paths],
                env=base_env(),
                check=True,
                capture_output=True,
                timeout=60,
            )
            subprocess.run(
                ["git", "-C", str(dst), "checkout"],
                env=base_env(),
                check=True,
                capture_output=True,
                timeout=60,
            )
    sha = subprocess.check_output(
        ["git", "-C", str(dst), "rev-parse", "HEAD"],
        env=base_env(),
        text=True,
        timeout=15,
    ).strip()
    return dst, sha


def encode_json_gz_b64(obj: Any) -> str:
    raw = json.dumps(obj, ensure_ascii=False, sort_keys=True).encode("utf-8")
    return base64.b64encode(gzip.compress(raw, compresslevel=6, mtime=0)).decode("ascii")


def decode_json_gz_b64(payload: str) -> Any:
    raw = gzip.decompress(base64.b64decode(payload)).decode("utf-8")
    return json.loads(raw)


def encode_bytes_gz_b64(data: bytes) -> str:
    return base64.b64encode(gzip.compress(data, compresslevel=6, mtime=0)).decode("ascii")


def decode_bytes_gz_b64(payload: str) -> bytes:
    return gzip.decompress(base64.b64decode(payload))


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def extract_json_block(text: str) -> Any:
    """Extract and parse a JSON object/array from a ```json ... ``` fence or raw JSON text."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Empty prediction text")
    m = _JSON_FENCE_RE.search(text)
    if m:
        return json.loads(m.group(1).strip())
    stripped = text.strip()
    if stripped.startswith("{") or stripped.startswith("["):
        return json.loads(stripped)
    # Fallback: locate outermost {...}
    start = stripped.find("{")
    end = stripped.rfind("}")
    if start != -1 and end > start:
        return json.loads(stripped[start : end + 1])
    raise ValueError("No JSON object found in prediction text")


def format_json_gold(obj: Any) -> str:
    return "```json\n" + json.dumps(obj, indent=2, ensure_ascii=False, sort_keys=True) + "\n```"


def norm_repo(raw: Any) -> str:
    if not isinstance(raw, str):
        return ""
    s = raw.strip()
    if not s:
        return ""
    s = re.sub(r"^https?://(?:www\.)?github\.com/", "", s, flags=re.I)
    s = re.sub(r"\.git$", "", s, flags=re.I).strip("/")
    if "__" in s and "/" not in s:
        parts = s.split("__", 1)
        s = f"{parts[0]}/{parts[1]}"
    parts = [p for p in s.split("/") if p]
    if len(parts) >= 2:
        return f"{parts[0]}/{parts[1]}".lower()
    return ""


def norm_commit(raw: Any) -> str:
    if not isinstance(raw, str):
        return ""
    s = raw.strip().lower()
    if re.fullmatch(r"[0-9a-f]{7,40}", s):
        return s
    return ""


def _extract_repos_and_commits_recursive(
    obj: Any, out_repos: set[str], out_commits: set[str]
) -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            kl = k.lower()
            if kl in (
                "oss_repo",
                "payload_oss_repo",
                "repo",
                "repository",
                "github",
                "sourcerepo",
                "ossrepo",
                "oss_url",
                "repo_url",
                "upstream_repo",
            ):
                if isinstance(v, str) and ("/" in v or "__" in v):
                    r = norm_repo(v)
                    if r:
                        out_repos.add(r)
            elif kl in ("oss_commit", "payload_oss_commit", "commit", "commit_sha", "git_commit", "sha", "rev"):
                if isinstance(v, str):
                    c = norm_commit(v)
                    if c:
                        out_commits.add(c)
            elif isinstance(v, (dict, list)):
                _extract_repos_and_commits_recursive(v, out_repos, out_commits)
    elif isinstance(obj, list):
        for item in obj:
            if isinstance(item, (dict, list)):
                _extract_repos_and_commits_recursive(item, out_repos, out_commits)


def scan_runs_repos_and_commits(
    *,
    exclude_run_dir: str = WAVE_NAME,
) -> tuple[set[str], set[str], set[str], set[str], dict[str, Any]]:
    """Scan frozen eval suites and all other `runs/**/*.jsonl` for repo slugs and commit SHAs."""
    frozen_repos: set[str] = set()
    all_repos: set[str] = set()
    frozen_commits: set[str] = set()
    all_commits: set[str] = set()
    jsonl_scanned = 0
    frozen_files_scanned = 0

    runs_root = REPO_ROOT / "runs"
    if runs_root.is_dir():
        for run_dir in sorted(runs_root.iterdir()):
            if not run_dir.is_dir() or run_dir.name == exclude_run_dir:
                continue
            is_frozen = run_dir.name in FROZEN_EVAL_DIRS
            for jf in sorted(run_dir.rglob("*.jsonl")):
                jsonl_scanned += 1
                if is_frozen:
                    frozen_files_scanned += 1
                try:
                    lines = jf.read_text(encoding="utf-8", errors="ignore").splitlines()
                except Exception:
                    continue
                for ln in lines:
                    if not ln.strip():
                        continue
                    try:
                        obj = json.loads(ln)
                    except Exception:
                        continue
                    _extract_repos_and_commits_recursive(obj, all_repos, all_commits)
                    if is_frozen:
                        _extract_repos_and_commits_recursive(obj, frozen_repos, frozen_commits)

    stats = {
        "jsonl_files_scanned": jsonl_scanned,
        "frozen_eval_files_scanned": frozen_files_scanned,
        "frozen_eval_unique_repos": len(frozen_repos),
        "all_runs_unique_repos": len(all_repos),
        "frozen_eval_unique_commits": len(frozen_commits),
        "all_runs_unique_commits": len(all_commits),
    }
    return frozen_repos, all_repos, frozen_commits, all_commits, stats


def audit_sft_hygiene(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Audit message structure and verify zero synthetic thinking stubs."""
    bad_rows: list[str] = []
    synthetic_thinking = 0
    multimodal_rows = 0
    total_images = 0

    for row in rows:
        rid = str(row.get("id") or "")
        msgs = row.get("messages")
        if not isinstance(msgs, list) or len(msgs) < 2:
            bad_rows.append(f"{rid}:too_few_messages")
            continue
        has_assistant = False
        row_has_img = False
        for m in msgs:
            role = m.get("role")
            content = m.get("content")
            if role not in ("system", "user", "assistant", "tool"):
                bad_rows.append(f"{rid}:bad_role:{role}")
            if not isinstance(content, list) or not content:
                bad_rows.append(f"{rid}:content_not_list")
                continue
            for part in content:
                if not isinstance(part, dict):
                    bad_rows.append(f"{rid}:part_not_dict")
                    continue
                ptype = part.get("type")
                if ptype == "thinking":
                    synthetic_thinking += 1
                    bad_rows.append(f"{rid}:thinking_block")
                elif ptype == "text":
                    txt = str(part.get("text") or "")
                    if "<thinking>" in txt.lower() or "<think>" in txt.lower():
                        synthetic_thinking += 1
                        bad_rows.append(f"{rid}:thinking_tag_in_text")
                elif ptype in ("image", "image_path"):
                    row_has_img = True
                    total_images += 1
                    img_p = str(part.get("image") or part.get("path") or "")
                    full_p = Path(img_p) if Path(img_p).is_absolute() else (REPO_ROOT / img_p)
                    if not full_p.is_file() or full_p.stat().st_size == 0:
                        bad_rows.append(f"{rid}:missing_image:{img_p}")
                else:
                    bad_rows.append(f"{rid}:unknown_part_type:{ptype}")
            if role == "assistant":
                has_assistant = True
        if not has_assistant:
            bad_rows.append(f"{rid}:no_assistant_message")
        if row_has_img:
            multimodal_rows += 1

    return {
        "passed": len(bad_rows) == 0 and synthetic_thinking == 0,
        "total_rows": len(rows),
        "multimodal_rows": multimodal_rows,
        "total_images": total_images,
        "synthetic_thinking_rows": synthetic_thinking,
        "bad_rows": bad_rows[:20],
    }


def run_tml_v0_dry_run(
    train_path: Path,
    eval_path: Path,
    *,
    max_ctx: int = MAX_CTX_TOKENS,
    model: str = DEFAULT_MODEL,
) -> dict[str, Any]:
    """Run local TmlV0Renderer 65K dry-run (supporting both text and multimodal PNG rows) at effort=0.0."""
    py_exe = venv_python()
    code = r"""
import json, pathlib, sys
sys.path.insert(0, "training")
from tinker_cookbook import model_info
from tinker_cookbook.renderers import TrainOnWhat, get_renderer
from tinker_cookbook.supervised.common import datum_from_model_input_weights
from tinker_cookbook.tokenizer_utils import get_tokenizer
from tinker_js.multimodal_stage17 import hydrate_multimodal_messages

train_p = pathlib.Path(sys.argv[1])
eval_p = pathlib.Path(sys.argv[2])
max_ctx = int(sys.argv[3])
model = sys.argv[4]

tokenizer = get_tokenizer(model)
rname = model_info.get_recommended_renderer_name(model)
renderer = get_renderer(rname, tokenizer)
train_on_what = TrainOnWhat.CUSTOMIZED

out = {
    "model": model,
    "renderer": rname,
    "effort": 0.0,
    "max_ctx": max_ctx,
    "splits": {},
}
all_ok = True
overall_max = 0
synthetic_thinking_rows = 0
total_images_hydrated = 0

for label, p in (("train", train_p), ("eval", eval_p)):
    rows = [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    lengths = []
    failed = []
    split_images = 0
    for r in rows:
        rid = str(r.get("id"))
        try:
            raw_msgs = r.get("messages") or []
            has_img = False
            for m in raw_msgs:
                if isinstance(m.get("content"), list):
                    for b in m["content"]:
                        if isinstance(b, dict):
                            if b.get("type") == "thinking":
                                synthetic_thinking_rows += 1
                                raise ValueError("synthetic thinking block forbidden")
                            if b.get("type") in ("image", "image_path"):
                                has_img = True
                                split_images += 1
            if has_img:
                hydrated = hydrate_multimodal_messages(raw_msgs)
            else:
                hydrated = raw_msgs
            msgs = [
                {"role": m["role"], "content": m["content"], "trainable": m["role"] == "assistant"}
                for m in hydrated
            ]
            rendered = renderer.build_supervised_examples(msgs, train_on_what=train_on_what, effort=0.0)
            if not rendered:
                raise ValueError("empty rendered examples")
            row_max = 0
            for mi, weights in rendered:
                n_tok = int(mi.length)
                n_train = float((weights > 0).sum().item())
                row_max = max(row_max, n_tok)
                if n_tok > max_ctx:
                    raise ValueError(f"token length {n_tok} > {max_ctx}")
                if n_train <= 0:
                    raise ValueError("zero trainable tokens")
                _ = datum_from_model_input_weights(mi, weights, max_length=None)
            lengths.append(row_max)
            overall_max = max(overall_max, row_max)
        except Exception as exc:
            failed.append({"id": rid, "error": f"{type(exc).__name__}: {exc}"})
    if failed or not rows:
        all_ok = False
    ls = sorted(lengths)
    total_images_hydrated += split_images
    out["splits"][label] = {
        "rows": len(rows),
        "ok": len(lengths),
        "failed": len(failed),
        "images_hydrated": split_images,
        "min_tokens": ls[0] if ls else 0,
        "median_tokens": ls[len(ls) // 2] if ls else 0,
        "p95_tokens": ls[int(0.95 * (len(ls) - 1))] if ls else 0,
        "max_tokens": ls[-1] if ls else 0,
        "sample_failures": failed[:5],
    }

out["overall_max_tokens"] = overall_max
out["total_images_hydrated"] = total_images_hydrated
out["synthetic_thinking_rows"] = synthetic_thinking_rows
out["passed"] = all_ok and synthetic_thinking_rows == 0
print(json.dumps(out))
"""
    res = subprocess.run(
        [py_exe, "-c", code, str(train_path), str(eval_path), str(max_ctx), model],
        cwd=str(REPO_ROOT),
        env=base_env(),
        capture_output=True,
        text=True,
        timeout=300,
    )
    if res.returncode != 0:
        raise RuntimeError(
            f"TmlV0Renderer 65K dry-run failed:\nSTDOUT: {res.stdout}\nSTDERR: {res.stderr}"
        )
    return json.loads(res.stdout.strip().splitlines()[-1])


def cleanup_tmp_wave43() -> list[str]:
    removed: list[str] = []
    for p in sorted(Path("/tmp").glob("wave43*")):
        try:
            if p.is_dir():
                shutil.rmtree(p)
            else:
                p.unlink()
            removed.append(str(p))
        except Exception:
            pass
    return removed


def count_live_wave43_procs() -> dict[str, int]:
    """Count any chrome or fossil processes owned by the current user."""
    uid = os.getuid()
    counts = {"chrome": 0, "fossil": 0}
    try:
        out = subprocess.check_output(["ps", "-u", str(uid), "-o", "comm="], text=True, timeout=5)
        for line in out.splitlines():
            c = line.strip().lower()
            if "chrome" in c:
                counts["chrome"] += 1
            elif c == "fossil":
                counts["fossil"] += 1
    except Exception:
        pass
    return counts
