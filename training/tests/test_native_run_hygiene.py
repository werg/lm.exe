"""Native program runs: timeouts kill the whole process group, and host secrets stay out."""
from __future__ import annotations

import os
from pathlib import Path
import shutil
import sys
import tempfile
import time
import unittest
from unittest import mock

from tinker_multilang.execution import (
    _HostRpcBroker,
    _native_host_env,
    _run_binary_clean_env,
    _run_binary_with_rpc,
)

# A script whose background job keeps stdout open long after the timeout.
_HANG_WITH_BACKGROUND_JOB = "sleep 30 & echo $! > bg.pid; sleep 30"


def _pid_running(pid: int) -> bool:
    """True if ``pid`` exists and is not a zombie (zombies may linger under a non-reaping PID 1)."""
    try:
        with open(f"/proc/{pid}/stat", encoding="utf-8") as fh:
            return fh.read().rsplit(")", 1)[1].split()[0] != "Z"
    except FileNotFoundError:
        return False


def _broker() -> _HostRpcBroker:
    return _HostRpcBroker(world_mode="scripted", initial_world=None, fixture_calls=[], trace_file=None)


@unittest.skipUnless(sys.platform.startswith("linux") and shutil.which("bash"), "needs Linux /proc and bash")
class TimeoutKillsProcessGroup(unittest.TestCase):
    def _assert_prompt_group_kill(self, run) -> None:
        with tempfile.TemporaryDirectory() as td:
            started = time.monotonic()
            with self.assertRaisesRegex(RuntimeError, "timed out after 0.5s"):
                run(Path(td))
            self.assertLess(time.monotonic() - started, 5.0, "timeout waited for the background job")
            bg_pid = int((Path(td) / "bg.pid").read_text())
            deadline = time.monotonic() + 2.0
            while _pid_running(bg_pid) and time.monotonic() < deadline:
                time.sleep(0.05)
            self.assertFalse(_pid_running(bg_pid), "background job survived the timeout")

    def test_clean_env_run(self) -> None:
        self._assert_prompt_group_kill(
            lambda cwd: _run_binary_clean_env(
                ["bash", "-c", _HANG_WITH_BACKGROUND_JOB],
                cwd=cwd,
                stdin_text="",
                timeout_s=0.5,
                env={"PATH": os.environ.get("PATH", "/usr/bin:/bin")},
            )
        )

    def test_host_rpc_run(self) -> None:
        self._assert_prompt_group_kill(
            lambda cwd: _run_binary_with_rpc(
                ["bash", "-c", _HANG_WITH_BACKGROUND_JOB],
                cwd=cwd,
                stdin_text="",
                timeout_s=0.5,
                extra_env={},
                broker=_broker(),
            )
        )


class HostEnvironmentStaysOut(unittest.TestCase):
    HOST = {
        "PATH": "/usr/bin:/bin",
        "JAVA_HOME": "/opt/jdk",
        "TINKER_API_KEY": "sk-host",
        "GITHUB_TOKEN": "ghp-host",
        "AWS_PROFILE": "prod",
        "DB_PASSWORD": "hunter2",
        "JAVA_TOOL_OPTIONS": "-Dfoo=bar",
    }

    def test_native_host_env_drops_credentials_and_jvm_hooks(self) -> None:
        with mock.patch.dict(os.environ, self.HOST, clear=True):
            env = _native_host_env({"TINKER_TRACE_FILE": "/t", "APP_TOKEN": "task-owned"})
        self.assertEqual(
            env,
            {"PATH": "/usr/bin:/bin", "JAVA_HOME": "/opt/jdk", "TINKER_TRACE_FILE": "/t", "APP_TOKEN": "task-owned"},
        )

    @unittest.skipUnless(shutil.which("env"), "needs env(1)")
    def test_host_rpc_run_env(self) -> None:
        with mock.patch.dict(os.environ, self.HOST, clear=True), tempfile.TemporaryDirectory() as td:
            inherited = _run_binary_with_rpc(
                ["/usr/bin/env"], cwd=Path(td), stdin_text="", timeout_s=10, extra_env={"X": "1"}, broker=_broker()
            )
            isolated = _run_binary_with_rpc(
                ["/usr/bin/env"],
                cwd=Path(td),
                stdin_text="",
                timeout_s=10,
                extra_env={"X": "1"},
                broker=_broker(),
                inherit_host_env=False,
            )
        inherited_names = {line.split("=", 1)[0] for line in inherited.stdout.splitlines()}
        isolated_names = {line.split("=", 1)[0] for line in isolated.stdout.splitlines()}
        self.assertIn("JAVA_HOME", inherited_names)
        self.assertTrue(inherited_names.isdisjoint({"TINKER_API_KEY", "GITHUB_TOKEN", "AWS_PROFILE", "DB_PASSWORD"}))
        self.assertEqual(isolated_names, {"X", "TINKER_HOST_REQ_FD", "TINKER_HOST_RESP_FD"})

    def test_large_repo_sandbox_env_strips_host_secrets_and_jvm_hooks(self) -> None:
        from tinker_multimodal.large_repo_env import _build_sandbox_env

        with mock.patch.dict(os.environ, self.HOST, clear=True):
            env = _build_sandbox_env({"TASK_TOKEN": "task-owned"})
        self.assertNotIn("TINKER_API_KEY", env)
        self.assertNotIn("GITHUB_TOKEN", env)
        self.assertNotIn("JAVA_TOOL_OPTIONS", env)
        self.assertEqual(env.get("JAVA_HOME"), "/opt/jdk")
        self.assertEqual(env.get("TASK_TOKEN"), "task-owned")
        self.assertEqual(env.get("OMP_NUM_THREADS"), "1")


@unittest.skipUnless(sys.platform.startswith("linux") and shutil.which("bash"), "needs Linux /proc and bash")
class InterruptAndProcExecCleanup(unittest.TestCase):
    def test_keyboard_interrupt_kills_process_group(self) -> None:
        import signal

        with tempfile.TemporaryDirectory() as td:
            old_handler = signal.getsignal(signal.SIGALRM)

            def _raise_kb(_signum, _frame):
                raise KeyboardInterrupt("simulated ctrl-c")

            signal.signal(signal.SIGALRM, _raise_kb)
            signal.setitimer(signal.ITIMER_REAL, 0.4)
            try:
                with self.assertRaises(KeyboardInterrupt):
                    _run_binary_clean_env(
                        ["bash", "-c", _HANG_WITH_BACKGROUND_JOB],
                        cwd=Path(td),
                        stdin_text="",
                        timeout_s=10.0,
                        env={"PATH": os.environ.get("PATH", "/usr/bin:/bin")},
                    )
            finally:
                signal.setitimer(signal.ITIMER_REAL, 0.0)
                signal.signal(signal.SIGALRM, old_handler)

            bg_pid = int((Path(td) / "bg.pid").read_text())
            deadline = time.monotonic() + 2.0
            while _pid_running(bg_pid) and time.monotonic() < deadline:
                time.sleep(0.05)
            self.assertFalse(_pid_running(bg_pid), "background job survived KeyboardInterrupt")

    def test_proc_exec_timeout_kills_process_group(self) -> None:
        from tinker_multilang.effects_v2 import ProcExecHost

        with tempfile.TemporaryDirectory() as td:
            host = ProcExecHost(workspace_dir=Path(td), timeout_s=0.5)
            started = time.monotonic()
            res = host.exec({"cmd": "bash", "argv": ["-c", _HANG_WITH_BACKGROUND_JOB], "timeoutSec": 0.5})
            self.assertEqual(res["exitCode"], 124)
            self.assertLess(time.monotonic() - started, 5.0, "proc.exec timeout waited for background job")
            bg_pid = int((Path(td) / "bg.pid").read_text())
            deadline = time.monotonic() + 2.0
            while _pid_running(bg_pid) and time.monotonic() < deadline:
                time.sleep(0.05)
            self.assertFalse(_pid_running(bg_pid), "proc.exec background job survived timeout")


if __name__ == "__main__":
    unittest.main()
