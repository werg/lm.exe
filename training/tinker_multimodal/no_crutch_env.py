"""No-Crutch Self-Verification Interactive Environment (`NoCrutchTransformEnv`).

Clean, modular subclass of ``TransformRepoEnv`` that removes public-case crutches:
  1. **Zero public examples in prompt**: ``public_cases`` are strictly withheld from
     the initial prompt and ``public://`` is never materialized. The agent receives
     ONLY the high-level behavioral specification / target contract and the read-only
     ``src://`` workspace (source reference repo OR opaque stripped binary).
  2. **Sandboxed self-test runner (``repo.run_self_test`` & ``repo.run_test``)**:
     Replaces the magic public-case test oracle with a Bubblewrap-isolated runner
     that executes a model-authored differential/property/fuzz script at
     ``scratch://self_test.py`` or ``scratch://self_test.sh`` (or any ``scratch://``
     script) with read-only mounts for ``/workspace/src``, ``/workspace/dst``, and
     ``/workspace/scratch``, plus writable ``/tmp``.
  3. **Strict hidden final verification**: Final submission grades strictly against
     hidden upstream ``private_cases`` (plus any non-empty ``public_cases``) inside
     Bubblewrap, rewarding genuine self-verification without crutches.
  4. **Rich self-verification telemetry** persisted across ``context.handover`` and
     checkpoints (``self_test_runs``, ``self_test_passed_runs``,
     ``self_test_failed_runs``, ``self_test_scripts_used``, ``self_test_before_final``).
"""
from __future__ import annotations

import base64
import copy
import json
import os
from pathlib import Path
import selectors
import shutil
import signal
import subprocess
import tempfile
import time
from typing import Any

from . import repo_snapshot
from .large_repo_env import (
    ALLOWED_LARGE_REPO_TOOLS,
    LargeRepoStepResult,
    _clip_text,
    _safe_resolve_path,
    build_compact_repo_tree,
    parse_tool_call,
)
from .transform_cli import OUTPUT_LIMIT, native_process_limit
from .transform_env import (
    KIND as TRANSFORM_KIND,
    STRUCTURAL_GUIDE,
    TransformRepoEnv,
    workspace_path,
)

KIND = "no_crutch_transform_cli"
COMPATIBLE_KINDS = frozenset({KIND, TRANSFORM_KIND})
SELF_TEST_TOOL_NAME = "repo.run_self_test"
ALLOWED_NO_CRUTCH_TOOLS = tuple(dict.fromkeys((*ALLOWED_LARGE_REPO_TOOLS, SELF_TEST_TOOL_NAME)))

DEFAULT_SELF_TEST_CANDIDATES: tuple[str, ...] = (
    "scratch://self_test.py",
    "scratch://self_test.sh",
    "scratch://self_test.mjs",
    "scratch://self_test.js",
)
DEFAULT_SELF_TEST_TIMEOUT_S = 15.0
MAX_SELF_TEST_TIMEOUT_S = 30.0
MAX_SELF_TEST_STDIN_BYTES = 64 * 1024
MAX_SELF_TEST_ARGS = 32


class NoCrutchTransformEnv(TransformRepoEnv):
    """Whole-repository transformation environment without public-case crutches.

    The agent must derive edge cases, author its own differential/property/fuzz
    test script under ``scratch://`` (e.g. ``scratch://self_test.py`` or
    ``scratch://self_test.sh``), run it via ``repo.run_self_test`` (or
    ``repo.run_test``) inside Bubblewrap with read-only ``src://`` and ``dst://``,
    and submit a final response graded strictly against hidden private cases.
    """

    def __init__(
        self,
        row: dict[str, Any],
        *,
        repo_store: Path | None = None,
        self_test_timeout_s: float = DEFAULT_SELF_TEST_TIMEOUT_S,
        self_test_memory_mb: int = 2048,
        **kwargs: Any,
    ) -> None:
        self.self_test_timeout_s = max(1.0, min(MAX_SELF_TEST_TIMEOUT_S, float(self_test_timeout_s)))
        self.self_test_memory_mb = max(256, int(self_test_memory_mb))
        self._self_test_runs: int = 0
        self._self_test_passed_runs: int = 0
        self._self_test_failed_runs: int = 0
        self._self_test_scripts_used: list[str] = []
        self._last_self_test: dict[str, Any] | None = None
        super().__init__(row, repo_store=repo_store, **kwargs)

    # ------------------------------------------------------------------
    # Workspace Materialization (NO public://, optional binary b64 files)
    # ------------------------------------------------------------------

    def _materialize_workspace(self) -> Path:
        # Temporarily suppress expose_public_cli_worlds so public:// is NEVER materialized.
        orig_expose = self.verifier.get("expose_public_cli_worlds")
        if orig_expose:
            self.verifier = {**self.verifier, "expose_public_cli_worlds": False}
        root = super()._materialize_workspace()
        src_root = root / "src"
        b64_files = (
            self.verifier.get("workspace_files_b64")
            or self.row.get("workspace_files_b64")
        )
        if isinstance(b64_files, dict):
            for rel_raw, encoded in b64_files.items():
                target, _ = _safe_resolve_path(src_root, str(rel_raw))
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(base64.b64decode(str(encoded), validate=True))
        return root

    # ------------------------------------------------------------------
    # Reset: Strictly Withhold public_cases from Prompt
    # ------------------------------------------------------------------

    def reset(self) -> list[dict[str, Any]]:
        # Call LargeRepoExecLoopEnv.reset() directly (skipping TransformRepoEnv.reset()
        # which embeds public_cases into the prompt and forbids empty public_cases).
        super(TransformRepoEnv, self).reset()
        self._scratch_writes = 0
        self._scratch_reads = 0
        self._self_test_runs = 0
        self._self_test_passed_runs = 0
        self._self_test_failed_runs = 0
        self._self_test_scripts_used = []
        self._last_self_test = None

        root = self._require_ws()
        (root / "scratch").mkdir(exist_ok=True)

        # Auto-stage required upstream notice copies into dst:// (still enforced in _grade).
        if req_copies := self.verifier.get("required_source_copies"):
            for dst_rel, src_rel in req_copies.items():
                src_p = root / "src" / src_rel
                dst_p = root / "dst" / dst_rel
                if src_p.is_file() and not src_p.is_symlink() and not dst_p.exists():
                    dst_p.parent.mkdir(parents=True, exist_ok=True)
                    dst_p.write_bytes(src_p.read_bytes())
                    dst_p.chmod(src_p.stat().st_mode & 0o777)

        self.source_digest = repo_snapshot.snapshot(root / "src")
        self.target_contract = self.verifier["target_contract"]
        self.store = self.repo_store or (self.artifact_dir or root.parent) / "repo-artifacts"
        # public_cases may be empty; private_cases are strictly required and NEVER exposed.
        self.public_cases = list(self.verifier.get("public_cases") or [])
        self.private_cases = list(self.verifier.get("private_cases") or [])
        if not self.private_cases:
            raise ValueError("NoCrutchTransformEnv requires non-empty private_cases")

        tree, _ = build_compact_repo_tree(root / "src", max_files=80, max_chars=3600)
        entry = self.target_contract["entry"]
        prompt = (
            self.row["prompt"]
            + "\nSource tree, relative to src://\n"
            + tree
            + "\nTarget contract "
            + json.dumps(self.target_contract, ensure_ascii=False)
            + "\n[No-Crutch Self-Verification Protocol]"
            + "\n- NO public test cases are provided. Final grading runs strictly against hidden private tests."
            + "\n- Use <tool_call> on its own line, then a JSON object with name and arguments, then </tool_call>."
            + '\n- Explore src:// with repo.atlas {"tree":"src"}, repo.list, repo.search, repo.read (batch up to 12 views in {"requests":[...]}), artifact.inspect, and artifact.slice.'
            + f'\n- Write target files with zero JSON escaping using <write_file path="dst://{entry}">\n...raw file contents...\n</write_file> (or repo.edit).'
            + '\n- Author your OWN differential, property-based, or edge-case self-test script under scratch:// (e.g., <write_file path="scratch://self_test.py">...</write_file> or scratch://self_test.sh).'
            + '\n- Execute your self-test inside an isolated Bubblewrap sandbox using repo.run_self_test {"script":"scratch://self_test.py"} (or repo.run_test {}).'
            + "\n  Inside the sandbox: /workspace/src ($SRC_DIR), /workspace/dst ($DST_DIR), and /workspace/scratch ($SCRATCH_DIR) are READ-ONLY; /tmp ($TMPDIR) is writable."
            + "\n- Use context.handover {\"state\":\"...\"} to compact long sessions while keeping dst:// and scratch:// intact."
            + "\n- Submit a concise final text response (NO <tool_call>) when verified to trigger hidden private grading."
        )
        if self.verifier.get("structural_edits"):
            prompt += STRUCTURAL_GUIDE
        if self.verifier.get("target_starter_files") or self.verifier.get("target_starter_tar_gz"):
            dst_tree, _ = build_compact_repo_tree(root / "dst", max_files=80, max_chars=3600)
            prompt += "\nSupplied target files, relative to dst://\n" + dst_tree
        if self.verifier.get("target_edit_files"):
            prompt += "\nImplement these target files: " + json.dumps(self.verifier["target_edit_files"])
        if req_copies := self.verifier.get("required_source_copies"):
            staged = [f"dst://{dst} (from src://{src})" for dst, src in req_copies.items()]
            prompt += (
                "\nPre-staged upstream notice copies (already copied into dst:// — keep unmodified): "
                + ", ".join(staged)
            )
        self.messages = [{"role": "user", "content": prompt}]
        self._initial_messages = copy.deepcopy(self.messages)
        return self.messages

    # ------------------------------------------------------------------
    # Sandboxed Self-Test Execution (Bubblewrap, read-only src/ & dst/)
    # ------------------------------------------------------------------

    def _resolve_self_test_script(self, raw_script: Any) -> tuple[Path, str]:
        root = self._require_ws()
        scratch_root = root / "scratch"
        scratch_root.mkdir(exist_ok=True)
        chosen = raw_script
        if not chosen:
            for cand in DEFAULT_SELF_TEST_CANDIDATES:
                rel_s = cand.removeprefix("scratch://")
                if (scratch_root / rel_s).is_file():
                    chosen = cand
                    break
        if not chosen or not isinstance(chosen, str):
            raise ValueError(
                "missing_self_test_script: write scratch://self_test.py or scratch://self_test.sh first "
                "(or pass {\"script\":\"scratch://...\"})"
            )
        wpath = workspace_path(chosen.strip())
        if not isinstance(wpath, str) or not wpath.startswith("scratch/"):
            raise ValueError(f"self_test_must_be_in_scratch:{chosen!r}")
        rel_in_scratch = wpath.removeprefix("scratch/")
        resolved, norm_rel = _safe_resolve_path(scratch_root, rel_in_scratch)
        if not resolved.is_file() or resolved.is_symlink():
            raise ValueError(f"self_test_script_not_found:scratch://{norm_rel}")
        return resolved, norm_rel

    def _build_self_test_bwrap_cmd(
        self,
        script_rel_in_scratch: str,
        script_args: list[str],
        *,
        timeout_s: float,
    ) -> list[str]:
        root = self._require_ws()
        runner = shutil.which("bwrap")
        if not runner:
            raise FileNotFoundError("bubblewrap (bwrap) is required for NoCrutchTransformEnv self-test sandbox")

        guest_script = f"/workspace/scratch/{script_rel_in_scratch}"
        ext = Path(script_rel_in_scratch).suffix.lower()
        if ext == ".py":
            inner_argv = ["/usr/bin/python3", "-I", guest_script, *script_args]
        elif ext in (".sh", ".bash"):
            shell_bin = "/bin/bash" if Path("/bin/bash").exists() else "/bin/sh"
            inner_argv = [shell_bin, guest_script, *script_args]
        elif ext in (".js", ".mjs", ".cjs"):
            node_bin = shutil.which("node") or "/usr/bin/node"
            inner_argv = [node_bin, guest_script, *script_args]
        else:
            raise ValueError(f"unsupported_self_test_extension:{ext!r} (use .py, .sh, .js, or .mjs)")

        limit = native_process_limit()
        cpu_secs = max(2, int(timeout_s) + 2)
        cmd: list[str] = [
            "prlimit",
            f"--cpu={cpu_secs}",
            f"--as={self.self_test_memory_mb * 1024 * 1024}",
            "--fsize=67108864",
            "--nofile=256",
            f"--nproc={limit}",
            "--",
            runner,
            "--unshare-all",
            "--die-with-parent",
            "--new-session",
            "--cap-drop",
            "ALL",
            "--ro-bind",
            "/usr",
            "/usr",
            "--dev",
            "/dev",
            "--proc",
            "/proc",
            "--tmpfs",
            "/tmp",
        ]
        for name in ("bin", "sbin", "lib", "lib64"):
            p = Path("/") / name
            if p.is_symlink():
                cmd.extend(["--symlink", os.readlink(p), str(p)])
            elif p.exists():
                cmd.extend(["--ro-bind", str(p), str(p)])
        for extra_ro in ("/etc/alternatives", "/etc/ld.so.cache", "/nix/store"):
            if Path(extra_ro).exists():
                cmd.extend(["--ro-bind", extra_ro, extra_ro])

        bins = ["/usr/bin", "/bin"]
        go_seed = None
        for tool in ("go", "node", "rustc", "cargo"):
            exe = shutil.which(tool)
            if not exe:
                continue
            binary = Path(exe).resolve()
            if binary.is_relative_to("/nix/store"):
                bins.insert(0, str(binary.parent))
            elif tool == "go" and (binary.parent.parent / "src/runtime").is_dir():
                goroot = str(binary.parent.parent)
                cmd.extend(["--ro-bind", goroot, goroot])
                bins.insert(0, str(binary.parent))
                try:
                    go_seed = self._go_test_cache(binary)
                except Exception:
                    go_seed = None

        # Mount src/, dst/, and scratch/ STRICTLY READ-ONLY inside /workspace
        cmd.extend([
            "--dir", "/workspace",
            "--ro-bind", str(root / "src"), "/workspace/src",
            "--ro-bind", str(root / "dst"), "/workspace/dst",
            "--ro-bind", str(root / "scratch"), "/workspace/scratch",
            "--chdir", "/workspace",
            "--clearenv",
        ])
        if go_seed:
            cmd.extend(["--overlay-src", str(go_seed), "--tmp-overlay", "/tmp/go-build"])

        env = {
            "PATH": ":".join(dict.fromkeys(bins)),
            "HOME": "/tmp",
            "TMPDIR": "/tmp",
            "LANG": "C",
            "LC_ALL": "C.UTF-8",
            "TZ": "UTC",
            "OMP_NUM_THREADS": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
            "SRC_DIR": "/workspace/src",
            "DST_DIR": "/workspace/dst",
            "SCRATCH_DIR": "/workspace/scratch",
            "WORKSPACE_DIR": "/workspace",
            "GOPROXY": "off",
            "GOSUMDB": "off",
            "GOENV": "off",
            "GOTOOLCHAIN": "local",
            "GOCACHE": "/tmp/go-build" if go_seed else "/tmp/go-cache",
        }
        for key, value in env.items():
            cmd.extend(["--setenv", key, value])
        cmd.append("--")
        cmd.extend(inner_argv)
        return cmd

    def _run_bwrap_self_test(
        self,
        cmd: list[str],
        *,
        stdin_bytes: bytes = b"",
        timeout_s: float = DEFAULT_SELF_TEST_TIMEOUT_S,
    ) -> dict[str, Any]:
        t0 = time.monotonic()
        timed_out = False
        output_truncated = False
        buffers = [bytearray(), bytearray()]
        with tempfile.TemporaryFile() as input_file:
            input_file.write(stdin_bytes)
            input_file.seek(0)
            with subprocess.Popen(
                cmd,
                stdin=input_file,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                start_new_session=True,
                env={"PATH": "/usr/bin:/bin"},
            ) as process, selectors.DefaultSelector() as streams:
                try:
                    for idx, stream in enumerate((process.stdout, process.stderr)):
                        streams.register(stream, selectors.EVENT_READ, idx)
                    while streams.get_map():
                        remaining = timeout_s - (time.monotonic() - t0)
                        if remaining <= 0:
                            timed_out = True
                            break
                        for key, _ in streams.select(remaining):
                            chunk = os.read(key.fd, 65536)
                            if chunk:
                                if len(buffers[key.data]) < OUTPUT_LIMIT:
                                    room = OUTPUT_LIMIT - len(buffers[key.data])
                                    buffers[key.data].extend(chunk[:room])
                                    if len(chunk) > room:
                                        output_truncated = True
                                else:
                                    output_truncated = True
                            else:
                                streams.unregister(key.fileobj)
                    if not timed_out:
                        rem = max(0.05, timeout_s - (time.monotonic() - t0))
                        try:
                            exit_code = int(process.wait(timeout=rem))
                        except subprocess.TimeoutExpired:
                            timed_out = True
                            exit_code = -9
                    else:
                        exit_code = -9
                finally:
                    if process.poll() is None:
                        try:
                            os.killpg(process.pid, signal.SIGKILL)
                        except OSError:
                            process.kill()
                        process.wait()

        duration_s = round(time.monotonic() - t0, 3)
        stdout = bytes(buffers[0]).decode("utf-8", errors="replace")
        stderr = bytes(buffers[1]).decode("utf-8", errors="replace")
        return {
            "ok": not timed_out,
            "self_test_passed": (not timed_out) and exit_code == 0,
            "exit_code": exit_code,
            "timed_out": timed_out,
            "output_truncated": output_truncated,
            "duration_s": duration_s,
            "stdout": _clip_text(stdout, max_chars=self.max_output_chars),
            "stderr": _clip_text(stderr, max_chars=self.max_output_chars),
        }

    def _tool_run_self_test(self, args: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(args, dict):
            return {"ok": False, "error": "self_test_args_must_be_object"}
        try:
            _resolved, norm_rel = self._resolve_self_test_script(args.get("script") or args.get("path"))
        except ValueError as exc:
            return {"ok": False, "error": str(exc)}

        raw_args = args.get("args") or []
        if not isinstance(raw_args, list) or len(raw_args) > MAX_SELF_TEST_ARGS:
            return {"ok": False, "error": f"invalid_args:must be a list of at most {MAX_SELF_TEST_ARGS} strings"}
        script_args = [str(a)[:1024] for a in raw_args]

        req_timeout = args.get("timeout_s")
        if req_timeout is not None:
            try:
                timeout_s = max(1.0, min(MAX_SELF_TEST_TIMEOUT_S, float(req_timeout)))
            except (TypeError, ValueError):
                return {"ok": False, "error": "invalid_timeout_s"}
        else:
            timeout_s = self.self_test_timeout_s

        stdin_raw = args.get("stdin", "")
        if not isinstance(stdin_raw, str):
            return {"ok": False, "error": "stdin_must_be_string"}
        stdin_bytes = stdin_raw.encode("utf-8")
        if len(stdin_bytes) > MAX_SELF_TEST_STDIN_BYTES:
            return {"ok": False, "error": f"stdin_too_large:>{MAX_SELF_TEST_STDIN_BYTES}B"}

        try:
            cmd = self._build_self_test_bwrap_cmd(norm_rel, script_args, timeout_s=timeout_s)
        except (ValueError, FileNotFoundError) as exc:
            return {"ok": False, "error": str(exc)}

        res = self._run_bwrap_self_test(cmd, stdin_bytes=stdin_bytes, timeout_s=timeout_s)
        script_uri = f"scratch://{norm_rel}"
        self._self_test_runs += 1
        if res["self_test_passed"]:
            self._self_test_passed_runs += 1
        else:
            self._self_test_failed_runs += 1
        if script_uri not in self._self_test_scripts_used:
            self._self_test_scripts_used.append(script_uri)

        target_rev = repo_snapshot.snapshot(self._require_ws() / "dst")
        self._last_self_test = {
            "script": script_uri,
            "self_test_passed": res["self_test_passed"],
            "exit_code": res["exit_code"],
            "target_revision": target_rev,
        }
        return {
            **res,
            "script": script_uri,
            "target_revision": target_rev,
            "self_test_runs": self._self_test_runs,
        }

    def _tool_run_test(self, args: dict[str, Any]) -> dict[str, Any]:
        """Override TransformRepoEnv's public-case oracle with the sandboxed self-test runner."""
        return self._tool_run_self_test(args or {})

    # ------------------------------------------------------------------
    # Telemetry, Handover State & Checkpoints
    # ------------------------------------------------------------------

    def self_verify_telemetry(self) -> dict[str, Any]:
        return {
            "self_test_runs": self._self_test_runs,
            "self_test_passed_runs": self._self_test_passed_runs,
            "self_test_failed_runs": self._self_test_failed_runs,
            "self_test_scripts_used": list(self._self_test_scripts_used),
            "self_test_before_final": self._self_test_runs > 0,
            "scratch_writes": int(getattr(self, "_scratch_writes", 0)),
            "scratch_reads": int(getattr(self, "_scratch_reads", 0)),
            "handover_count": int(getattr(self, "_context_resets", 0)),
        }

    def navigation_metrics(self) -> dict[str, Any]:
        base = super().navigation_metrics()
        base.update(self.self_verify_telemetry())
        return base

    def _workspace_state(self) -> dict[str, Any]:
        state = super()._workspace_state()
        state["self_verify_progress"] = self.self_verify_telemetry()
        if self._last_self_test is not None:
            state["last_self_test"] = dict(self._last_self_test)
        return state

    def save_checkpoint(self) -> str:
        key = super().save_checkpoint()
        if self.artifact_dir is not None:
            store = self.artifact_dir / "repo-checkpoints"
            sidecar = {
                "scratch_writes": int(getattr(self, "_scratch_writes", 0)),
                "scratch_reads": int(getattr(self, "_scratch_reads", 0)),
                "self_test_runs": self._self_test_runs,
                "self_test_passed_runs": self._self_test_passed_runs,
                "self_test_failed_runs": self._self_test_failed_runs,
                "self_test_scripts_used": list(self._self_test_scripts_used),
                "last_self_test": self._last_self_test,
            }
            (store / f"{key}.nocrutch.json").write_text(json.dumps(sidecar, ensure_ascii=False), encoding="utf-8")
        return key

    def restore_checkpoint(self, key: str) -> list[dict[str, Any]]:
        msgs = super().restore_checkpoint(key)
        if self.artifact_dir is not None:
            sc_path = self.artifact_dir / "repo-checkpoints" / f"{key}.nocrutch.json"
            if sc_path.is_file():
                sc = json.loads(sc_path.read_text(encoding="utf-8"))
                self._scratch_writes = int(sc.get("scratch_writes", 0))
                self._scratch_reads = int(sc.get("scratch_reads", 0))
                self._self_test_runs = int(sc.get("self_test_runs", 0))
                self._self_test_passed_runs = int(sc.get("self_test_passed_runs", 0))
                self._self_test_failed_runs = int(sc.get("self_test_failed_runs", 0))
                self._self_test_scripts_used = [str(x) for x in (sc.get("self_test_scripts_used") or [])]
                self._last_self_test = sc.get("last_self_test")
        return msgs

    # ------------------------------------------------------------------
    # Step Override: Handle `repo.run_self_test` and `repo.run_test` cleanly
    # ------------------------------------------------------------------

    def step(
        self,
        assistant_text: str,
        *,
        thinking: str | None = None,
        truncated: bool = False,
        loop_detected: bool = False,
    ) -> LargeRepoStepResult:
        if self.done:
            raise RuntimeError("NoCrutchTransformEnv episode is already done")
        parsed_call: tuple[str, dict[str, Any]] | None = None
        try:
            parsed_call = parse_tool_call(assistant_text)
        except Exception:
            parsed_call = None

        if parsed_call is not None and parsed_call[0] in (SELF_TEST_TOOL_NAME, "repo.run_test"):
            name, args = parsed_call
            self.turn += 1
            self._append_assistant(assistant_text, thinking=thinking)
            rem = max(0, self.max_turns - self.turn)
            payload = self._tool_run_self_test(args)
            payload["remaining_turns"] = rem
            if loop_detected:
                payload["loop_warning"] = (
                    "Repetition loop detected in your previous reasoning. Stop repeating lines, "
                    "keep thinking under 250 tokens, and execute the next concrete edit, test, or final submission."
                )
            if payload.get("self_test_passed"):
                payload["hint"] = (
                    "Self-test script exited 0. Confirm all edge cases are covered, or submit a concise "
                    "final text response (NO `<tool_call>`) to trigger hidden private verification."
                )
            elif rem == 1:
                payload["hint"] = (
                    "FINAL TURN NEXT (1 turn left — DO NOT emit `<tool_call>`!): emit a concise final "
                    "text response now so your workspace is verified—ending on a tool call fails."
                )
            elif rem == 2:
                payload["hint"] = (
                    "2 turns remaining: finish edits/self-testing now and reserve your last turn for a "
                    "final text submission (NO `<tool_call>`)."
                )
            turn_score = 0.20 if payload.get("self_test_passed") else (0.10 if self._applied_valid_edit else 0.05)
            self.turn_scores.append(turn_score)
            obs = {"role": self.obs_role, "name": name, "content": json.dumps(payload, ensure_ascii=False)}
            self.messages.append(obs)
            self.done = self.turn >= self.max_turns

            if (
                self.done
                and bool(getattr(self, "AUTO_GRADE_ON_TURN_LIMIT", False))
                and bool(getattr(self, "_applied_valid_edit", False))
            ):
                self.submitted_final = True
                verdict = self._run_final_verification("")
                final_passed = bool(verdict.get("passed", False))
                final_score = float(verdict.get("score", 1.0 if final_passed else 0.0))
                self.final_passed = final_passed
                self.turn_scores[-1] = final_score
                metrics = {
                    **verdict,
                    "passed": final_passed,
                    "final_passed": final_passed,
                    "submitted_final": True,
                    "auto_graded_on_turn_limit": True,
                    "score": final_score,
                    "turn_scores": list(self.turn_scores),
                    "tool_ok": bool(payload.get("ok", False)),
                    "remaining_turns": 0,
                }
                res = LargeRepoStepResult(
                    turn=self.turn,
                    is_tool_call=True,
                    done=True,
                    passed=final_passed,
                    reward=final_score,
                    tool_name=name,
                    tool_result=payload,
                    metrics=metrics,
                    observation_message=obs,
                )
                self.history.append(res)
                return res

            res = LargeRepoStepResult(
                turn=self.turn,
                is_tool_call=True,
                done=self.done,
                passed=False,
                reward=0.0,
                tool_name=name,
                tool_result=payload,
                metrics={
                    "passed": False,
                    "final_passed": False,
                    "submitted_final": False,
                    "score": turn_score,
                    "turn_scores": list(self.turn_scores),
                    "tool_ok": bool(payload.get("ok", False)),
                    "self_test_passed": bool(payload.get("self_test_passed", False)),
                    "remaining_turns": rem,
                },
                observation_message=obs,
            )
            self.history.append(res)
            return res

        return super().step(assistant_text, thinking=thinking, truncated=truncated, loop_detected=loop_detected)

    # ------------------------------------------------------------------
    # Authoritative Final Verification (strictly hidden private_cases)
    # ------------------------------------------------------------------

    def _run_final_verification(self, assistant_text: str) -> dict[str, Any]:
        result = super()._run_final_verification(assistant_text)
        result.update(self.self_verify_telemetry())
        return result


def create_no_crutch_env(row: dict[str, Any], **kwargs: Any) -> NoCrutchTransformEnv:
    """Instantiate ``NoCrutchTransformEnv`` for ``no_crutch_transform_cli`` or ``repo_transform_cli`` rows."""
    kind = str((row.get("verifier") or {}).get("kind") or "")
    if kind not in COMPATIBLE_KINDS:
        raise ValueError(f"Unsupported verifier.kind for NoCrutchTransformEnv: {kind!r}")
    return NoCrutchTransformEnv(row, **kwargs)


__all__ = [
    "ALLOWED_NO_CRUTCH_TOOLS",
    "COMPATIBLE_KINDS",
    "DEFAULT_SELF_TEST_CANDIDATES",
    "KIND",
    "NoCrutchTransformEnv",
    "SELF_TEST_TOOL_NAME",
    "create_no_crutch_env",
]
