# `lm.exe` Capture & Environment Overhaul v2 — Complete Specification

This document specifies the complete zero-modification OS effect capture, recursive subprocess-as-subagent execution, Causal-DAG async grading, chaos counterfactual generation, always-on native runtime tracing, and large-repository active exploration architecture for `lm.exe`.

---

## 1. Design Principles

1. **Real unmodified OSS repositories only**: never write synthetic toy programs or require source-code `Host.*` wrapper rewrites. Capture real stdlib/OS effects via `strace -f`, `LD_PRELOAD` deterministic interposition, loopback HTTP/TCP/MQ proxies, and real SQLite/DOM runtimes.
2. **100% semantic verification**: grade flat semantic return values, semantic JSON HTTP bodies, case-insensitive/transport-default headers, binary SHA-256/base64 payloads, canonical SQLite table snapshots, and Causal-DAG effect partial orders — never pointer ceremony or brittle linear ordering of commutative async I/O.
3. **Every task is born with a genuine, non-leaky `<mechanistic_trace>`**: native runtime tracers (29 languages) run directly inside the capture harness at harvest time so Privileged-Hint OPSD always sees real intermediate execution state (never template stubs or raw answer leaks).
4. **Happy-path + Chaos counterfactual pairing**: every captured side-effect repo is automatically re-executed under deterministic `FaultInjector` worlds (`HTTP 429/503` retry, `ENOENT`/`EACCES`, DB constraint rollback, non-zero `proc.exec`, `SIGTERM`, duplicate `mq.recv`, TLS/DNS errors) so error recovery and cleanup are first-class training signals.
5. **Scale to real 50–500-file OSS codebases**: move beyond small turn-1 repo dumps to compact file-tree + on-demand `repo.list` / `repo.search` / `repo.read` / `repo.edit` / `repo.run_test` exploration backed by `.tar.gz` workspace archives.

---

## 2. Complete Host Effect Surface (12 Effect Families)

| # | Family | Host Primitives | Runtime / Capture Mechanism | Module |
|---|---|---|---|---|
| 1 | **Text & Binary FS** | `fs.readText`, `fs.writeText`, `fs.exists`, `fs.unlink`, `fs.list`, `fs.mkdir`, `fs.readBytes`, `fs.writeBytes` | `strace -f` + `BinaryFsHost` (base64 + SHA-256) | `execution.py`, `effects_v2.py` |
| 2 | **POSIX Extended FS** | `fs.stat`, `fs.chmod`, `fs.symlink`, `fs.rename`, `fs.lock`, `fs.unlock` | `strace -f` (`newfstatat`, `renameat2`, `symlinkat`, `fchmodat`, `flock`) + `PosixFsExtHost` | `effects_v2_ext.py` |
| 3 | **Environment** | `env.get` | Scoped workspace env map | `execution.py` |
| 4 | **HTTP, DNS & TLS** | `http.request`, `http.requestExt`, `net.resolve` | Loopback HTTP proxy + `NetHttpExtHost` (redirects, cookie jars, `NXDOMAIN`, SSRF IPs, TLS cert faults) | `execution.py`, `effects_v2_ext.py` |
| 5 | **Raw TCP Sockets** | `net.connect`, `net.write`, `net.read`, `net.close` | `LoopbackTcpProxy` (line/RESP/SMTP & binary wire protocols) | `effects_v2.py` |
| 6 | **Streaming / SSE / WS** | `stream.open`, `stream.readChunk`, `stream.writeChunk`, `stream.close` | `StreamingIoHost` (chunked files/NDJSON, SSE `event:/data:/id:`, WebSocket frames) | `effects_v2_ext.py` |
| 7 | **Stateful SQLite DB** | `db.query`, `db.exec` | `SqliteDbHost` (transactions, rollbacks, constraint errors, canonical table-snapshot grader) | `effects_v2.py` |
| 8 | **Subprocesses & Recursive Subagents** | `proc.exec` | `strace -f` (`execve`/`wait4`) + `ProcExecHost` (`host` mode OR **`subagent` recursive child-context dispatch**) | `effects_v2.py` |
| 9 | **Deterministic Time & RNG** | `time.now`, `time.sleep`, `rand.bytes` | `DeterministicClockRngHost` + `LD_PRELOAD` `tinker_det_shim.so` (`clock_gettime`/`gettimeofday`/`time`/`getrandom`) | `effects_v2.py`, `shims/tinker_det_shim.c` |
| 10 | **Signals & Deadlines** | `proc.onSignal`, `proc.pollSignal`, `ctx.deadline`, `ctx.check` | `SignalDeadlineHost` (deterministic `SIGTERM`/`SIGINT` & deadline injection) | `effects_v2_ext.py` |
| 11 | **Message Queues / Pub-Sub** | `mq.publish`, `mq.recv`, `mq.ack`, `mq.nack` | `MessageQueueHost` (at-least-once delivery, duplicate delivery, `maxAttempts` → DLQ, semantic snapshot) | `effects_v2_ext.py` |
| 12 | **Full-Stack DOM + Storage** | `dom.query/getText/setText/setAttribute/click`, `storage.localGet/Set/Remove` + `http` + `db` | `FullStackSessionHost` (joint click → fetch → DB mutation → DOM + storage semantic check) | `effects_v2_ext.py` |

---

## 3. Recursive Subprocess-as-Subagent Execution (`proc.exec`)

When a parent program invokes `proc.exec({cmd, argv, stdin?, env?, cwd?})`:

1. **External system binaries** (e.g., `git`, `tar`, `gzip`, `sort`): handled in `host` mode via fixture or sandboxed execution, returning `{exitCode, stdout, stderr, handledBy: "host"}`.
2. **In-repo child programs / scripts** (e.g., Bash orchestrator spawning `./worker.py`, Go CLI invoking `./transform.lua`, Rust binary spawning a helper script in the workspace):
   - `ProcExecHost` detects that the resolved target lives inside `workspace_root` (or `in_repo_programs`).
   - It constructs a self-contained child task spec (`{entryFile, language, argv, stdin, env, workspaceSnapshot}`) and invokes the `subagent_runner` callback — launching a **fresh, isolated `lm.exe` child-context rollout**!
   - The child rollout executes the child program (with its own host effects!) and returns `{exitCode, stdout, stderr, worldDelta, handledBy: "subagent"}`.
   - `ProcExecHost` merges `worldDelta` (created/modified/deleted files, DB mutations) back into the parent world state before returning the tool observation to the parent!
   - During training, both the parent trajectory and the child trajectory are independently verifiable and trainable via per-turn Likelihood RL + OPSD!

---

## 4. Causal-DAG Async-Aware Effect Grading (`causal_dag.py`)

Strict linear sequence comparison causes false negatives on concurrent Go (`goroutines`), Erlang (`spawn`/actors), Rust (`tokio`), and JS (`Promise.all`) programs. `grade_causal_effect_trace` models the expected trace as a partial-order DAG:

- **Commutative (no edge)**:
  - Independent reads (`fs.readText`, `fs.readBytes`, `fs.stat`, `fs.exists`, `env.get`, `code.load`, `db.query`, `net.resolve`, `GET http.request`).
  - Independent writes on **disjoint resources** (`fs.writeText("a")` vs `fs.writeText("b")`, `db.exec` on disjoint tables, `http.post` to disjoint URLs, `mq.publish` to disjoint topics).
- **Strict causal edges (`u -> v`)**:
  - Same-resource RAW / WAR / WAW (`fs.write(p) -> fs.read(p)`, `fs.write(p) -> fs.rename(p, q)`, `fs.write(p) -> fs.unlink(p)`, `fs.lock(p) -> fs.unlock(p)`).
  - Same-table DB mutations/queries (`db.exec(T) -> db.query(T)`).
  - Resource-handle lifecycles (`net.connect(h) -> net.write(h) -> net.read(h) -> net.close(h)`, `stream.open(s) -> read/write -> close`).
  - Timeline & RNG stream edges (`time.sleep -> time.now`, sequential `rand.bytes` draws).
  - Process barriers (`proc.exec` acts as a barrier over workspace files it reads/writes).
- An actual trace passes iff it is a **valid topological extension** of the expected DAG with exact semantic argument matching (JSON equivalence, case-insensitive HTTP headers, normalized paths).

---

## 5. Unified Zero-Modification Capture Pipeline (`capture_v2.py`)

`training/tinker_multilang/capture_v2.py` orchestrates end-to-end harvesting for any unmodified OSS repository:

```
Real OSS Repo (permissive license, commit-pinned, zero benchmark overlap)
   │
   ├─► 1. Sandbox Materialization (workspace dir + initialWorld + initialDb + fixtures)
   ├─► 2. Zero-Mod Instrumented Run #1 & Run #2 (2x determinism verification):
   │        • strace -f (FS text/binary, POSIX stat/rename/symlink/chmod/flock, execve/wait4)
   │        • LD_PRELOAD=tinker_det_shim.so (clock_gettime/gettimeofday/time/getrandom log)
   │        • Loopback HTTP/TCP/MQ proxies + SQLite snapshot diff
   │        • Always-on Native Tracer (29-language tracers -> non-leaky <mechanistic_trace>)
   ├─► 3. Automatic Chaos Counterfactual Pass (FaultInjector):
   │        • Re-run exact repo under HTTP 503/429 retry, ENOENT, DB constraint,
   │          non-zero proc.exec, SIGTERM, or duplicate mq.recv
   │        • Emit paired (happy_row, chaos_row) linked by `pair_id`
   └─► 4. Causal-DAG + Semantic Verification & Emission:
            • Verify 100% gold replay pass & 100% negative rejection
            • Emit Bridge v2 / Single-Turn / LargeRepoExecLoopEnv (`.tar.gz`) rows
```

---

## 6. Large-Repository Active Exploration (`LargeRepoExecLoopEnv`)

For **50–500-file real OSS repositories** (`training/tinker_multimodal/large_repo_env.py`, 12th interactive environment):
- **Workspace storage**: `.tar.gz` archive (or `workspace_files` dict) unpacked into an ephemeral sandboxed temp dir.
- **Turn-1 prompt**: compact file tree (paths + line counts + byte sizes) + task objective / failing test output — never dumping 100 files into context.
- **Interactive `<tool_call>` tools**:
  - `repo.list(glob, max_results)`
  - `repo.search(pattern, glob, max_matches)`
  - `repo.read(path, start_line, end_line)` (windowed slice reader, `<= 250` lines)
  - `repo.edit(edits)` (multi-file surgical JSON edits with test-file anti-cheat guard & path-escape containment)
  - `repo.run_test(cmd?)` (native compiler/test execution with bounded stdout/stderr)
- **Strict final-submission rule + dense per-turn lift**: ending on `<tool_call>` never passes; dense turn scores feed Dual-Granularity GRPO cleanly.

---

## 7. Interactive Browser & Desktop UI Stack + Effect Recording (`ui_interaction_env.py`, `ui_capture.py`)

Unifies live visual interaction (native `ImageChunk` screenshots) with OS/network/storage/DB effect capture across both Browser and Desktop settings:

1. **`BrowserUiLoopEnv` (13th Interactive Env — Headless Chrome CDP)**:
   - Drives real unmodified OSS web apps (TodoMVC, Kanban, ARIA widget libraries, editors, full-stack HTTP+SQLite web apps) via Chrome DevTools Protocol (`Page.captureScreenshot`, `Input.dispatchMouseEvent/KeyEvent`, `Runtime.evaluate`, `Accessibility.getFullAXTree`).
   - Tools: `ui.click`, `ui.type`, `ui.press`, `ui.select`, `ui.scroll`, `ui.eval_a11y`, plus `repo.edit` + `ui.reload` for visual-functional debugging.
   - **Joint Effect Recording**: every recorded step captures `(screenshot_before, screenshot_after, dom_aria_delta, network_fetch_events, localStorage_delta, backend_db_delta)` + JS runtime trace!
2. **`DesktopUiLoopEnv` (14th Interactive Env — `Xvfb` + `xdotool` + `ffmpeg -f x11grab`)**:
   - Runs real unmodified OSS desktop GUI apps (Python `tkinter`/`ttk`, Tcl/Tk `wish`, X11/GTK/SDL/TUI-in-xterm) inside isolated per-rollout `Xvfb :N` virtual displays.
   - Tools: `ui.click`, `ui.double_click`, `ui.drag`, `ui.type`, `ui.key`, `ui.wait`, plus `repo.edit` + `ui.relaunch` for desktop visual debugging.
   - **Joint Effect Recording**: every recorded step captures `(x11grab_screenshot_before, x11grab_screenshot_after, window_geometry, strace_fs_db_effects, stdout_stderr)`!
3. **Real Permissive OSS UI Data Harvesting**:
   - Three verified task modes per real OSS app: **(a) Visual-Interactive Driving**, **(b) UI Execution / State Prediction**, and **(c) Visual-Functional Bugfix** (injected UI/layout/handler/API bugs proven to fail the recorded interaction on buggy and pass on gold).

---

## 8. Rollout Sequence

1. **Core Modules & Unit Tests** (`effects_v2.py`, `causal_dag.py`, `effects_v2_ext.py`, `large_repo_env.py`, `ui_interaction_env.py`, `shims/tinker_det_shim.c`) — *implementing now*.
2. **Unified Zero-Mod Capture Engine (`capture_v2.py` + `ui_capture.py`) + Bridge & `multi_env.py` Wiring** — *immediately following Step 1*.
3. **Targeted Real-OSS Harvesting Waves (All with Always-On Native Traces + Chaos Counterfactuals)**:
   - **Wave 40**: Hard bottlenecks (`Prolog/Forth/OCaml/Erlang/RTL/jq/long-horizon`) + all 12 v2 host effects + chaos counterfactuals + recursive `proc.exec` subagents.
   - **Wave 41**: Large **50–300-file real OSS repos** in `LargeRepoExecLoopEnv`.
   - **Wave 42**: Real-OSS **Browser & Desktop UI Interaction + Visual-Functional Repair** in `BrowserUiLoopEnv` & `DesktopUiLoopEnv` with recorded UI + OS/DB/network effects.
