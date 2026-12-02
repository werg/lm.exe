#!/usr/bin/env python3
"""Shared utilities, constants, overlap scanner, family-holdout audit, process hygiene, and TmlV0Renderer dry-run for Wave 45."""

from __future__ import annotations

import base64
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import socket
import subprocess
import sys
import tempfile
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
    os.environ["OMP_NUM_THREADS"] = "1"


bootstrap_toolchain_path()

WAVE_NAME = "wave45-hardware-instruments-control"
SCHEMA_NAME = "lm.exe/wave45-hardware-instruments-control/v1"

OUT_DIR = REPO_ROOT / "runs" / WAVE_NAME
TRAIN_PATH = OUT_DIR / "train.jsonl"
EVAL_PATH = OUT_DIR / "eval.jsonl"
AUDIT_PATH = OUT_DIR / "audit.json"
ARTIFACTS_DIR = OUT_DIR / "artifacts"

TRACK_45A = "wave45a-scpi-visa-lab-bench"
TRACK_45B = "wave45b-epics-caproto-daq"
TRACK_45C = "wave45c-modbus-can-dbc"
TRACK_45D = "wave45d-rtl-verilog-vcd"
TRACK_45E = "wave45e-ngspice-rf-vna"
TRACK_45F = "wave45f-mujoco-control-loop"

ALL_TRACKS = (
    TRACK_45A,
    TRACK_45B,
    TRACK_45C,
    TRACK_45D,
    TRACK_45E,
    TRACK_45F,
)

DEFAULT_MODEL = "thinkingmachines/Inkling-2-Mini:peft:65536:free"
MAX_CTX_TOKENS = 65536
MAX_WORKSPACE_BYTES = 30 * 1024 * 1024  # 30 MB budget for runs/wave45-hardware-instruments-control/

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


def free_loopback_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def make_run_tmpdir() -> Path:
    """Create an invocation-scoped temporary directory (NEVER globally delete /tmp/wave45*)."""
    return Path(tempfile.mkdtemp(prefix="wave45_run_"))


def ensure_repo_cloned_in(
    base_dir: Path,
    slug: str,
    *,
    sparse_paths: tuple[str, ...] | None = None,
    git_url: str | None = None,
    timeout: int = 120,
) -> tuple[Path, str]:
    """Shallow-clone a public OSS repo inside the invocation-scoped `base_dir`."""
    clones_dir = base_dir / "clones"
    clones_dir.mkdir(parents=True, exist_ok=True)
    safe_name = re.sub(r"[^a-zA-Z0-9._-]+", "__", slug)
    dst = clones_dir / safe_name
    if not (dst.exists() and (dst / ".git").exists()):
        if dst.exists():
            shutil.rmtree(dst, ignore_errors=True)
        url = git_url or f"https://github.com/{slug}.git"
        cmd = ["git", "clone", "--depth", "1"]
        if url.startswith("https://github.com/"):
            cmd.append("--filter=blob:none")
        if sparse_paths:
            cmd.append("--no-checkout")
        cmd.extend([url, str(dst)])
        res = subprocess.run(cmd, env=base_env(), capture_output=True, text=True, timeout=timeout)
        if res.returncode != 0:
            raise RuntimeError(f"git clone {url} failed: {res.stderr.strip()[:260]}")
        if sparse_paths:
            subprocess.run(
                ["git", "-C", str(dst), "sparse-checkout", "set", "--no-cone", *sparse_paths],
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
                timeout=90,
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
    start = stripped.find("{")
    end = stripped.rfind("}")
    if start != -1 and end > start:
        return json.loads(stripped[start : end + 1])
    raise ValueError("No JSON object found in prediction text")


def format_json_gold(obj: Any) -> str:
    return "```json\n" + json.dumps(obj, indent=2, ensure_ascii=False, sort_keys=True) + "\n```"


def get_gold_text(row: dict[str, Any]) -> str:
    for m in reversed(row.get("messages") or []):
        if m.get("role") == "assistant":
            parts = m.get("content") or []
            return "\n".join(str(p.get("text") or "") for p in parts if isinstance(p, dict) and p.get("type") == "text")
    raise ValueError(f"Row {row.get('id')} missing assistant message")


def norm_repo(raw: Any) -> str:
    if not isinstance(raw, str):
        return ""
    s = raw.strip()
    if not s:
        return ""
    s = re.sub(r"^https?://(?:www\.)?github\.com/", "", s, flags=re.I)
    s = re.sub(r"^git://", "", s, flags=re.I)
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
            if not run_dir.is_dir() or run_dir.name == exclude_run_dir or run_dir.name.startswith(".staging"):
                continue
            is_frozen = run_dir.name in FROZEN_EVAL_DIRS
            for jf in sorted(run_dir.rglob("*.jsonl")):
                jsonl_scanned += 1
                if is_frozen:
                    frozen_files_scanned += 1
                try:
                    with jf.open("r", encoding="utf-8", errors="ignore") as fh:
                        for ln in fh:
                            if not ln.strip():
                                continue
                            try:
                                obj = json.loads(ln)
                            except Exception:
                                continue
                            _extract_repos_and_commits_recursive(obj, all_repos, all_commits)
                            if is_frozen:
                                _extract_repos_and_commits_recursive(obj, frozen_repos, frozen_commits)
                except Exception:
                    continue

    stats = {
        "jsonl_files_scanned": jsonl_scanned,
        "frozen_eval_files_scanned": frozen_files_scanned,
        "frozen_eval_unique_repos": len(frozen_repos),
        "all_runs_unique_repos": len(all_repos),
        "frozen_eval_unique_commits": len(frozen_commits),
        "all_runs_unique_commits": len(all_commits),
    }
    return frozen_repos, all_repos, frozen_commits, all_commits, stats


def audit_family_holdouts(
    train_rows: list[dict[str, Any]],
    eval_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    """Verify strict family-level holdouts (no family shared between train and eval)."""
    tr_fams = {str(r.get("family") or "") for r in train_rows} - {""}
    ev_fams = {str(r.get("family") or "") for r in eval_rows} - {""}
    global_overlap = sorted(tr_fams & ev_fams)

    by_track: dict[str, dict[str, Any]] = {}
    any_track_overlap = False
    for trk in ALL_TRACKS:
        tf = {str(r.get("family") or "") for r in train_rows if r.get("track") == trk} - {""}
        ef = {str(r.get("family") or "") for r in eval_rows if r.get("track") == trk} - {""}
        ov = sorted(tf & ef)
        if ov:
            any_track_overlap = True
        by_track[trk] = {
            "train_families": sorted(tf),
            "eval_families": sorted(ef),
            "overlap": ov,
        }

    # Also verify subpath holdout within same OSS repo when a repo contributes to both splits
    tr_sub = {
        (norm_repo((r.get("metadata") or {}).get("oss_repo")), str((r.get("metadata") or {}).get("oss_subpath") or ""))
        for r in train_rows
    }
    ev_sub = {
        (norm_repo((r.get("metadata") or {}).get("oss_repo")), str((r.get("metadata") or {}).get("oss_subpath") or ""))
        for r in eval_rows
    }
    subpath_overlap = sorted(
        f"{repo}:{sp}" for repo, sp in (tr_sub & ev_sub) if repo and sp
    )

    return {
        "passed": len(global_overlap) == 0 and not any_track_overlap and len(subpath_overlap) == 0,
        "train_family_count": len(tr_fams),
        "eval_family_count": len(ev_fams),
        "global_family_overlap": global_overlap,
        "repo_subpath_overlap": subpath_overlap,
        "by_track": by_track,
    }


def audit_sft_hygiene(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Audit message structure and verify zero synthetic thinking stubs."""
    bad_rows: list[str] = []
    synthetic_thinking = 0

    for row in rows:
        rid = str(row.get("id") or "")
        msgs = row.get("messages")
        if not isinstance(msgs, list) or len(msgs) < 2:
            bad_rows.append(f"{rid}:too_few_messages")
            continue
        has_assistant = False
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
                else:
                    bad_rows.append(f"{rid}:unknown_part_type:{ptype}")
            if role == "assistant":
                has_assistant = True
        if not has_assistant:
            bad_rows.append(f"{rid}:no_assistant_message")

    return {
        "passed": len(bad_rows) == 0 and synthetic_thinking == 0,
        "total_rows": len(rows),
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
    """Run local TmlV0Renderer 65K dry-run at effort=0.0."""
    py_exe = venv_python()
    code = r"""
import json, pathlib, sys
sys.path.insert(0, "training")
from tinker_cookbook import model_info
from tinker_cookbook.renderers import TrainOnWhat, get_renderer
from tinker_cookbook.supervised.common import datum_from_model_input_weights
from tinker_cookbook.tokenizer_utils import get_tokenizer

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

for label, p in (("train", train_p), ("eval", eval_p)):
    rows = [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    lengths = []
    failed = []
    for r in rows:
        rid = str(r.get("id"))
        try:
            raw_msgs = r.get("messages") or []
            for m in raw_msgs:
                if isinstance(m.get("content"), list):
                    for b in m["content"]:
                        if isinstance(b, dict) and b.get("type") == "thinking":
                            synthetic_thinking_rows += 1
                            raise ValueError("synthetic thinking block forbidden")
            msgs = [
                {"role": m["role"], "content": m["content"], "trainable": m["role"] == "assistant"}
                for m in raw_msgs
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
    out["splits"][label] = {
        "rows": len(rows),
        "ok": len(lengths),
        "failed": len(failed),
        "min_tokens": ls[0] if ls else 0,
        "median_tokens": ls[len(ls) // 2] if ls else 0,
        "p95_tokens": ls[int(0.95 * (len(ls) - 1))] if ls else 0,
        "max_tokens": ls[-1] if ls else 0,
        "sample_failures": failed[:5],
    }

out["overall_max_tokens"] = overall_max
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


def count_live_wave45_procs() -> dict[str, int]:
    """Count any leaked hardware/simulator/IOC processes owned by the current user."""
    uid = os.getuid()
    counts = {
        "caproto_ioc": 0,
        "socat": 0,
        "ngspice": 0,
        "vvp": 0,
        "iverilog": 0,
        "pymodbus_srv": 0,
    }
    try:
        out = subprocess.check_output(
            ["ps", "-u", str(uid), "-o", "pid=,comm=,args="], text=True, timeout=5
        )
        for line in out.splitlines():
            low = line.strip().lower()
            if not low:
                continue
            parts = low.split(None, 2)
            if len(parts) < 2:
                continue
            comm = parts[1]
            args = parts[2] if len(parts) > 2 else ""
            if comm == "socat":
                counts["socat"] += 1
            elif comm == "ngspice":
                counts["ngspice"] += 1
            elif comm == "vvp":
                counts["vvp"] += 1
            elif comm == "iverilog":
                counts["iverilog"] += 1
            elif "caproto" in args and ("ioc" in args or "wave45_epics" in args):
                counts["caproto_ioc"] += 1
            elif "wave45_modbus_srv" in args:
                counts["pymodbus_srv"] += 1
    except Exception:
        pass
    return counts


def dir_total_bytes(path: Path) -> int:
    total = 0
    if not path.exists():
        return 0
    for p in path.rglob("*"):
        if p.is_file():
            try:
                total += p.stat().st_size
            except OSError:
                pass
    return total


def atomic_publish_staging(stage_dir: Path, out_dir: Path) -> None:
    """Atomically swap validated files from `stage_dir` into `out_dir`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    staged_art = stage_dir / "artifacts"
    target_art = out_dir / "artifacts"
    if staged_art.is_dir():
        old_art = out_dir / f".old_artifacts_{os.getpid()}"
        if old_art.exists():
            shutil.rmtree(old_art, ignore_errors=True)
        if target_art.exists():
            os.replace(str(target_art), str(old_art))
        os.replace(str(staged_art), str(target_art))
        if old_art.exists():
            shutil.rmtree(old_art, ignore_errors=True)

    for fname in ("train.jsonl", "eval.jsonl", "audit.json"):
        src = stage_dir / fname
        if src.is_file():
            os.replace(str(src), str(out_dir / fname))

    shutil.rmtree(stage_dir, ignore_errors=True)


def make_base_row(
    *,
    task_id: str,
    split: str,
    track: str,
    family: str,
    language: str,
    system_prompt: str,
    user_prompt: str,
    gold_obj: Any,
    verifier: dict[str, Any],
    metadata: dict[str, Any],
) -> dict[str, Any]:
    meta = dict(metadata)
    meta["family"] = family
    meta["split"] = split
    return {
        "id": task_id,
        "schema": SCHEMA_NAME,
        "wave": WAVE_NAME,
        "track": track,
        "family": family,
        "split": split,
        "language": language,
        "messages": [
            {"role": "system", "content": [{"type": "text", "text": system_prompt}]},
            {"role": "user", "content": [{"type": "text", "text": user_prompt}]},
            {"role": "assistant", "content": [{"type": "text", "text": format_json_gold(gold_obj)}]},
        ],
        "verifier": verifier,
        "metadata": meta,
    }
