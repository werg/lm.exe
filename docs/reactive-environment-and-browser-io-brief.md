# Engineering & Data-Collection Brief: Comprehensive Reactive Environment I/O, Outside-Process Inputs & Inverted-Playwright Browser Execution

> **Handoff Target**: Codex implementation & local-CPU data-collection session in `/home/werg/lm.exe`.  
> **Non-Negotiable Standards** (`AGENTS.md`): **Real OSS programs & web applications only** (zero synthetic toys), **100% semantic verification** (never brittle `$ref`/UUID/timestamp matching), **adversarial hard-negative verifier tests** on every new surface, **strict repo/commit/lineage disjointness** against all frozen benchmarks (`RealPolyglotBench v2`, `AlienLangBench v1`, Waves 1–51 evals, SWE-bench), **fault-tolerant resumable harvesters**, and **zero leaked background processes** (Chrome, servers, child procs).

---

## 1. Empirical Motivation: The Exact Environment-Interaction Gap

An audit of all `3,356` Bridge training rows (`runs/wave*/train.jsonl` + `runs/curriculum-v17/tier*.jsonl`) and all interactive environments reveals a stark asymmetry between what `lm.exe` can *read passively* vs. how real programs *interact with living outside processes*:

| Interaction Surface | Runtime Status Today | Actual Training Rows / Calls Today | Gap |
|---|---|---:|---|
| **Static pull + outbound HTTP** (`fs.readText/writeText/unlink`, `env.get`, `kv.*`, outbound `http.request`) | Implemented in Bridge | `1,147` fs rows, `1,125` env, `876` outbound HTTP | Well covered |
| **`effects_v2` native host ops** (`proc.exec`, `db.query/exec`, `net.connect/read/write/close`, `fs.readBytes/writeBytes`, `time.now/sleep`, `rand.bytes`, `PosixFsExtHost` `chmod`/`symlink`/`rename`/`flock`) | **ALREADY implemented** in [effects_v2.py](../training/tinker_multilang/effects_v2.py) & [effects_v2_ext.py](../training/tinker_multilang/effects_v2_ext.py) | **`0` live Bridge calls** (`db.scan_table`: 6 calls; Waves 30–47 graded DB/OS mostly single-turn!) | **Severe underutilization** |
| **Interactive streaming `stdin`/`stdout` & bidirectional child pipes** (`io.readLine`/`io.write`, `proc.spawn` pipes) | Missing (`stdin` passed statically upfront) | **`0`** | **Missing** |
| **Reactive push / daemon / server loops & OS signals** (`event.recv`/`event.reply` for inbound HTTP, WebSocket, SSE, MQ, `fs.watch`, `SIGINT`/`SIGTERM`/`SIGHUP`/`SIGPIPE`) | Missing | **`0`** | **Missing** |
| **Concurrent outside-process mutations between turns** (external peer mutates file/lock/ETag/SQLite row mid-episode) | FaultInjector exists; peer mutations missing | **`0`** | **Missing** |
| **Inverted-Playwright Browser Execution** (model *executes* real OSS web-app codebase as Playwright interactions arrive, graded on DOM/Storage/Workers/Network/History/Downloads) | Chrome CDP capture exists in [ui_capture.py](../training/tinker_multimodal/ui_capture.py) (driver-side only!) | **`0`** model-as-browser rows | **Major new frontier** |
| **Closed-loop UI driving & hardware/control sensors** (`browser_ui_*`, `desktop_ui_*`, SCPI, EPICS, MuJoCo) | Implemented (`ui_interaction_env.py`, Wave 45) | **`95` rows total** (`23` browser drive, `18` desktop drive, `18` SCPI, `18` EPICS, `18` MuJoCo) | **Tiny volume** |

**Core Objective**: Close every single row of that table with (1) comprehensive interaction-surface tracking, (2) clean reactive outside-process + browser runtime primitives built directly onto `effects_v2.py` & `causal_dag.py`, and (3) **2,900–5,100+ new live-verified real-OSS training & held-out episodes** across `effects_v2` Bridge, reactive OS/daemon/pipe/signal programs, and **Inverted-Playwright real-OSS web applications**.

---

## 2. Deliverable 1 — Comprehensive Interaction-Surface Tracking (`tools/audit-interaction-surface.py`)

Build a first-class, deterministic auditing & telemetry module that tracks interaction coverage across **all datasets (`runs/**`), training metrics (`metrics.jsonl`), and Canary Gate reports (`tools/eval-canary-gate.py`)**.

### 2.1 The 7-Class Interaction-Surface Taxonomy

**Strict rule**: Single-turn static JSON simulation of a server, DB, browser, or signal **MUST NEVER** be counted as live multi-turn environment interaction; log `interaction_mode: "single_turn_static" | "live_bridge_pull" | "live_reactive_push" | "live_closed_loop_env"` separately!

1. **`static_pull`**: `fs.readText`, `fs.writeText`, `fs.unlink`, `fs.exists`, `fs.readdir`, `fs.stat`, `env.get`, `kv.get/set/delete`.
2. **`outbound_v2_effects`**: `proc.exec`, `db.query`, `db.exec`, `net.connect/write/read/close`, `fs.readBytes/writeBytes`, `fs.chmod/symlink/rename/lock/unlock`, `time.now/sleep`, `rand.bytes`, `http.request` (with fault/retry/header/body tags).
3. **`interactive_streams_and_pipes`**: `io.readLine`, `io.read`, `io.write`, `proc.spawn`, `proc.write`, `proc.read`, `proc.wait`.
4. **`reactive_push_and_signals`**: `event.recv`, `event.reply` carrying `http_req`, `ws_frame`, `sse_event`, `mq_msg`, `rpc_req`, `signal` (`SIGINT`/`SIGTERM`/`SIGHUP`/`SIGPIPE`), `fs_change`, `timer_tick`, `eof`.
5. **`concurrent_external_mutations`**: episodes with verified mid-episode external-process world perturbations (shared file write/rename/lock contention, stale HTTP ETag/`412`, concurrent SQLite write/WAL conflict, secret/config rotation, connection drop).
6. **`browser_inverted_execution`**: Playwright-injected browser events (`click`, `fill`, `press`, `select`, `upload`, `drag`, `scroll`, `navigate`, `popstate`, `offline`/`online`, `resize`, `visibility`, `worker_msg`, `sw_fetch`, `broadcast_msg`, `ws_frame`, `sse_event`, `timer`) graded on **all 6 browser side-effect surfaces** (DOM/ARIA, Storage, Workers, Network, Navigation/History, Downloads/Clipboard/Timers/Console).
7. **`closed_loop_ui_and_physical`**: agent driving live Browser/Desktop UI (`browser_ui_*`, `desktop_ui_*`) and hardware/control loops (SCPI, EPICS, MuJoCo).

### 2.2 Required Outputs of `tools/audit-interaction-surface.py`
- Scans any configured set of training/eval JSONLs and outputs `interaction_surface_ledger.json` + Markdown scoreboard containing:
  - Per-class & per-operation: `total_calls`, `distinct_rows`, `distinct_oss_repos`, `distinct_languages`, `fault_injected_rows`, `multi_turn_push_events`, `train_vs_eval_disjoint_ok`.
  - Per-browser-surface breakdown (for Class 6): `dom_mutations`, `shadow_dom`, `aria_focus`, `local_storage`, `session_storage`, `indexeddb`, `cookies`, `cache_api`, `web_worker`, `shared_worker`, `service_worker`, `broadcast_channel`, `post_message`, `fetch_xhr`, `websocket`, `sse`, `send_beacon`, `history_nav`, `downloads_blob`, `clipboard`, `timers_raf`, `console_errors`.
- Wire a compact summary block into `tools/eval-canary-gate.py` and `runs/*/audit.json` so every training stage visibly tracks environment-interaction depth and detects regressions per interaction class.

---

## 3. Deliverable 2 — Runtime & Causal-DAG Extensions (Built on `effects_v2.py` + `causal_dag.py`)

Keep the existing `<tool_call>` / `tool` wire protocol 100% uniform so the model uses one consistent computational interface across CLI, OS, server, and browser workloads.

### 3.1 Activate Existing `effects_v2.py` / `effects_v2_ext.py` Ops in Live Bridge Sessions
- Expose all already-implemented hosts in [effects_v2.py](../training/tinker_multilang/effects_v2.py) (`ProcExecHost`, `SqliteDbHost`, `DeterministicClockRngHost`, `BinaryFsHost`, `LoopbackTcpProxy`, `FaultInjector`) and [effects_v2_ext.py](../training/tinker_multilang/effects_v2_ext.py) (`PosixFsExtHost`) cleanly in `training/tinker_multilang/execution.py` and `training/tinker_js/runner.py` so Bridge RL & eval rollouts can call them natively.

### 3.2 Add Four Compact Reactive Outside-Process Primitives
1. **Interactive Streaming Stdin/Stdout**:
   - `io.readLine({"maxBytes": 65536})` / `io.read({"maxBytes": 65536})` → `{"data": "...", "eof": false}` (dynamically driven by a host peer script / recorded interactive oracle reacting to prior `io.write` flushes!).
   - `io.write({"stream": "stdout"|"stderr", "data": "..."})` → `{"bytes": N}` (can return `EPIPE` on closed downstream pipe!).
2. **Universal Push / Daemon / Signal Event Loop**:
   - `event.recv({"timeoutMs": 5000})` → returns the next outside-process event from the deterministic recorded or live peer queue:
     - `{"eventId": "e1", "kind": "http_req", "method": "POST", "path": "/orders", "headers": {...}, "body": "..."}`
     - `{"eventId": "e2", "kind": "ws_frame" | "sse_event" | "mq_msg" | "rpc_req", ...}`
     - `{"eventId": "e3", "kind": "signal", "signal": "SIGHUP" | "SIGTERM" | "SIGINT" | "SIGPIPE"}`
     - `{"eventId": "e4", "kind": "fs_change", "path": "config.yaml", "change": "modified"}`
     - `{"eventId": "e5", "kind": "timer_tick", "timerId": "t1", "nowMs": ...}`
     - `{"eventId": "e6", "kind": "playwright_action", ...}` *(see §3.3 below!)*
     - `{"eventId": "e_end", "kind": "eof"}`
   - `event.reply({"eventId": "e1", "status": 200, "headers": {...}, "body": "...", "ack": true})`
3. **Bidirectional Child-Process Pipes**:
   - `proc.spawn({"cmd": [...], "cwd": "...", "env": {...}})` → `{"pid": 1}`
   - `proc.write({"pid": 1, "data": "...", "closeStdin": false})`
   - `proc.read({"pid": 1, "stream": "stdout"|"stderr", "maxBytes": 65536})` → `{"data": "...", "eof": false}`
   - `proc.wait({"pid": 1, "timeoutMs": 10000})` → `{"exitCode": 0}`
4. **Mid-Episode External World Perturbation Hooks**:
   - Allow task specs to attach deterministic **peer-process mutations** triggered after turn $k$ or after a specific host call (e.g. external writer updates `state.json` or commits a SQLite row between `db.query` and `db.exec`, or triggers a `412 Precondition Failed` / `SQLITE_BUSY` / lock contention). Verify the model observes the changed state via subsequent host calls and recovers cleanly!

### 3.3 Full Browser Execution Host Surface (For Inverted-Playwright Model-as-Browser Execution)

When `lm.exe` executes a real OSS web application codebase (`src://` containing HTML, CSS, JS/TS modules, Web/Service Workers, manifest, assets — loaded on demand via `code.load` / `Repo Atlas v2`), outside-process Playwright interactions arrive via `event.recv` (`kind: "playwright_action" | "network_response" | "ws_inbound" | "sse_inbound" | "worker_inbound" | "storage_event" | "timer_tick" | "eof"`), and the running web app emits typed browser side effects across **ALL SIX browser effect domains**:

1. **DOM, Shadow DOM, Forms, Focus & Accessibility (`dom.*`)**:
   - `dom.commit` (canonical semantic post-event DOM/ARIA/form/focus/selection state or structured mutation batch: element text/attributes/classes/visibility/ARIA roles & states, `<input>`/`<textarea>`/`<select>` live values & checked state, `document.activeElement`, Shadow DOM subtrees, Custom Elements, `<dialog>` open state, optional Canvas2D/SVG command digest or rendered visual check when appearance is contractual).
2. **Browser Storage (`storage.*`)**:
   - `storage.localSet/Remove/Clear`, `storage.sessionSet/Remove/Clear`
   - `storage.idbOpen/Upgrade/Tx` (**IndexedDB**: DB name/version, object store & index schemas, atomic `put`/`add`/`delete`/`clear`/`get`/`cursor` transactions, abort/rollback!)
   - `storage.cookieSet` (`document.cookie` with semantic key/value/path/SameSite/Max-Age/deletion semantics)
   - `storage.cachePut/Delete/Match` (**Cache API** for PWAs/Service Workers)
   - `storage.opfsWrite/Delete` (Origin Private File System where used)
3. **Workers & Cross-Context Messaging (`worker.*`)**:
   - `worker.spawn` / `worker.postMessage` / `worker.terminate` (`Web Worker`, `SharedWorker`, `Transferable` buffer semantics)
   - `sw.register` / `sw.respondWith` / `sw.skipWaiting` / `sw.clientsClaim` (**Service Worker** lifecycle + `fetch` interception + cache-first/network-first/offline fallback!)
   - `channel.broadcast` (`BroadcastChannel` cross-tab sync), `channel.portPost` (`MessageChannel` / `window.postMessage` iframe messaging)
4. **Browser Network (`net.*` / `http.*`)**:
   - `http.request` (`fetch` / `XMLHttpRequest` with method, URL, case-insensitive headers, semantic JSON/form/binary body, credentials, `AbortController` cancel, redirect, retry/offline queue)
   - `ws.connect` / `ws.send` / `ws.close` (**WebSocket** frames, reconnect, close codes)
   - `sse.connect` / `sse.close` (**EventSource**)
   - `net.sendBeacon` (`navigator.sendBeacon` on unload/visibilitychange)
5. **Navigation, History, Viewport & Environment (`nav.*`)**:
   - `nav.pushState` / `nav.replaceState` / `nav.assign` (URL, query params, hash, history stack, `document.title`)
   - Handling `popstate`, `hashchange`, `online`/`offline` (`navigator.onLine`), `resize`/`matchMedia`, `visibilitychange`
6. **Downloads, Blobs, Clipboard, Timers, Dialogs & Console/Errors (`browser.*`)**:
   - `browser.download` (`<a download>` / `Blob` URL exact filename, MIME type, semantic content / SHA-256!)
   - `browser.clipboardWrite` / `browser.clipboardRead`
   - `browser.timerSchedule` / `browser.timerCancel` (`setTimeout`/`setInterval`/`rAF` causal firing order)
   - `browser.dialog` (`alert`/`confirm`/`prompt` handling)
   - `browser.console` (`console.log/warn/error`) & uncaught `error` / `unhandledrejection`

### 3.4 Extend `causal_dag.py` for Reactive & Browser Equivalence (`causal_dag_v3`)
- Extend [causal_dag.py](../training/tinker_multilang/causal_dag.py) cleanly so:
  - **Strict causal ordering** is preserved across: `event.recv(e_k) → effects triggered by e_k → event.reply/dom.commit(e_k) → event.recv(e_{k+1})`; same-storage-key / same-IDB-store / same-cookie / same-Cache-key RAW/WAR/WAW; same-WebSocket / same-Worker-port / same-pipe message ordering; `io.write` before dependent `io.readLine`; transaction commit/rollback boundaries; signal arrival barriers.
  - **Commutative / fuzzy equivalence** is admitted for: independent reads (`storage.*Get`, `fs.read*`, `GET` asset fetches), writes to disjoint storage keys / disjoint IDB stores / disjoint files, case-insensitive HTTP headers & transport defaults, semantic JSON bodies, canonicalized HTML/DOM attribute ordering & insignificant whitespace, and normalized Blob/file content!
  - **Adversarial unit tests** verify that: equivalent reorderings PASS, while dropped network requests, wrong IDB transaction rollbacks, missing Worker/SW messages, wrong DOM form values/ARIA states, stale ETag overwrites, or ignored `SIGTERM` FAIL 100%!

---

## 4. Deliverable 3 — The Inverted-Playwright Browser Execution Harvester (`tools/harvest-playwright-browser-exec.py`)

### 4.1 Local Machine Toolchain Note
Already installed locally:
- `/usr/bin/google-chrome`, `/usr/bin/chromium-browser`, `/snap/bin/chromium`, `node`, `npx`
- Existing Chrome CDP harness: [training/tinker_multimodal/ui_capture.py](../training/tinker_multimodal/ui_capture.py) & [ui_interaction_env.py](../training/tinker_multimodal/ui_interaction_env.py).
- Install Python `playwright` (`uv pip install playwright` into `.venv-tinker`, using `executable_path="/usr/bin/google-chrome"` — **no need to download Chromium binaries!**) or `playwright-core` via Node. Always run headless with strict temp-profile cleanup and guaranteed process-group teardown (`os.killpg`) so zero zombie Chrome processes ever survive!

### 4.2 Zero-Modification Playwright + CDP Recording Pipeline
For every harvested real OSS web application (pinned upstream commit + verified license):

1. **Serve the Real App Locally** (static HTTP/HTTPS-localhost server or Vite/Node/Python backend bound to ephemeral `127.0.0.1:0` with a deterministic **Loopback API/WebSocket/SSE Fixture Server** recording every network request/response and supporting scripted fault injection like `500`, `429`, offline disconnect, or server-pushed WS/SSE frames!).
2. **Inject Deterministic Init-Script (`page.addInitScript`) + CDP Listeners** BEFORE page load:
   - Seed `Date.now` / `performance.now` / `Math.random` / `crypto.randomUUID` deterministically.
   - Hook `localStorage`, `sessionStorage`, `IndexedDB` (`IDBFactory.open`, `IDBObjectStore.put/add/delete/clear`, transaction commit/abort), `document.cookie`, `caches` (Cache API), `Worker` / `SharedWorker` / `navigator.serviceWorker` / `BroadcastChannel` / `MessagePort` / `window.postMessage`, `fetch` / `XMLHttpRequest` / `WebSocket` / `EventSource` / `navigator.sendBeacon`, `history.pushState/replaceState`, `navigator.clipboard`, `URL.createObjectURL`, `<a download>`, timers, `console.*`, `error` / `unhandledrejection`.
   - Attach CDP `Network.*`, `Page.downloadWillBegin`, `Target.*` (for real Service Worker & Web Worker script capture + network interception!), `Runtime.consoleAPICalled`, and `Accessibility.getFullAXTree`!
3. **Capture the Complete Page Codebase (`src://`)**:
   - Collect the exact initial HTML document + **every loaded JS/TS/CSS/Worker/ServiceWorker/JSON/WASM source file** from the upstream repo (using unminified source or source-mapped original repo files wherever available, plus keeping real built assets for faithful replay!).
   - Mount `src://` with our bounded paged `code.load` / `Repo Atlas v2` manifest so even 30–150 file SPAs fit cleanly inside 65K context!
4. **Drive Real Multi-Step Playwright Interaction Journeys**:
   - Execute realistic, multi-step Playwright scenarios (`4–15` interactions per episode):
     - `page.click`, `page.fill`, `page.type`, `page.press`, `page.selectOption`, `page.check`, `page.setInputFiles`, `page.dragAndDrop`, `page.mouse.wheel`, `page.goBack`/`goForward`, `context.setOffline(true/false)`, `page.setViewportSize(...)`, `page.evaluate` triggering real multi-tab `BroadcastChannel`/`storage` events from a **second real Playwright `Page`** in the same `BrowserContext`, server-pushed WebSocket/SSE frames, and explicit timer advances!
   - After **every single Playwright interaction `E_k`**, settle microtasks/idle and record:
     - All causally triggered browser side effects (network, storage, IDB, cookies, CacheAPI, Worker/SW/BroadcastChannel messages, history, downloads, clipboard, console/errors),
     - Post-action **canonical semantic DOM + ARIA + focus + form-value + Shadow DOM snapshot** (compact diff from previous step + full final snapshot!).
5. **Invert the Verified Recording into `lm.exe` Training & Eval Rows**:
   - **Row Type A (`browser_exec_reactive` — Model IS the Web App!)**:
     - Prompt supplies the `src://` web app codebase (via `code.load` / `Repo Atlas v2`) + initial browser world (`url`, `viewport`, `localStorage`, `IndexedDB`, `cookies`, `online`, `fixtures`).
     - Turn-by-turn, the host injects each real Playwright interaction via `event.recv` (`kind: "playwright_action"`, plus real network/WS/SSE/Worker replies as they arrive!).
     - The model executes the page's real JS/HTML/CSS/Worker logic via `code.load` + browser side-effect tool calls (`http.request`, `ws.send`, `storage.*`, `worker.postMessage`, `sw.respondWith`, `nav.pushState`, `browser.download`, `dom.commit`) and is graded via **`causal_dag_v3`** + **final DOM/ARIA/Storage/IDB/Worker/Network/Download ground truth** captured from real Chromium!
   - **Row Type B (`browser_counterfactual_pair` — Anti-Shortcut Pairs!)**:
     - Generate **paired episodes** for the same web app: (a) two distinct Playwright interaction sequences / edge-case inputs, (b) `online` vs `offline` Service Worker / retry path, (c) API `200` vs `500`/`429` error path, or (d) subtle 1-line JS handler mutation!
   - **Row Type C (`browser_ui_drive` & `browser_ui_debug` — Expanding Wave 42)**:
     - Reuse the exact same harvested real-OSS web apps (with disjoint eval repos!) to expand Wave 42's closed-loop visual/DOM driving (`23 → 150+` rows) and live bug-repair (`11 → 100+` rows)!

### 4.3 Real OSS Web Application Catalog (Target: 150–300+ Upstream Repos → 1,500–3,000+ Episodes)

All repos pinned by commit SHA, verified permissive license, **zero overlap** with Wave 23/23B/23C/26B/42 eval splits:

| Browser Capability Category | Representative Real-OSS Web App Targets | Key Side-Effect Surfaces Verified |
|---|---|---|
| **1. Stateful SPAs & Forms** | Real Vanilla, Preact, React, Vue, Svelte, Solid, Alpine, HTMX OSS apps (task managers, kanban, expense trackers, calendars, calculators, quiz/form builders, markdown/rich editors) | DOM/ARIA diffs, form values, focus/keyboard nav, `localStorage`/`sessionStorage`, `history.pushState`/`popstate` |
| **2. Offline-First PWAs & Service Workers** | Real OSS PWAs with `sw.js` / Workbox / custom fetch interceptors & Cache API + offline queues | `sw.register/respondWith`, `Cache API`, `online`↔`offline` transitions, background sync/retry queue |
| **3. IndexedDB & Transactional Client DBs** | Real OSS apps using raw `IndexedDB`, `idb`, `Dexie`, `LocalForage`, SQLite-WASM (`sql.js`/`wa-sqlite`) | Multi-store `IDB` schemas, version upgrades, transactional rollback, reload persistence |
| **4. Web Workers, SharedWorkers & WASM-in-Worker** | Real OSS browser tools offloading parsing, crypto, compression, search indexing, image/audio processing, or syntax highlighting to Workers | `worker.spawn`, `postMessage`/`onmessage`, Transferable `ArrayBuffer`, async UI progress updates |
| **5. Multi-Tab Sync (`BroadcastChannel` & `storage` Events)** | Real OSS multi-tab auth/cart/theme/note-sync apps driven with **two real Playwright tabs** in one `BrowserContext` | `BroadcastChannel` messages, cross-tab `storage` events, leader election, conflict resolution |
| **6. Real-Time WebSockets & Server-Sent Events (SSE)** | Real OSS chat, live log viewer, collaborative board, ticker/dashboard apps paired with local loopback WS/SSE fixture server | `ws.connect/send/close`, inbound `ws_frame` / `sse_event`, reconnect backoff, optimistic UI + reconciliation |
| **7. Auth, Cookies, Routing & API Fault Recovery** | Real OSS frontend clients with CSRF/cookie auth, pagination, optimistic mutations, `AbortController` search debounce, retry on `429`/`500` | `document.cookie`, `fetch`/`XHR` headers+JSON bodies, `AbortSignal` cancellation, error banners |
| **8. File Upload, Blob Downloads & Clipboard** | Real OSS client-side CSV/JSON/SVG/Markdown/YAML converters, diff viewers, archive/export tools | `setInputFiles`, `browser.download` (exact Blob bytes & filename!), `navigator.clipboard` |
| **9. Shadow DOM, Web Components & Custom Elements** | Real OSS Lit / Shoelace / native Web Component widgets & apps | Shadow root encapsulation, slots, custom events (`composed: true`), ARIA delegatesFocus |
| **10. Canvas / SVG Interactive Apps & WPT Probes** | Real OSS SVG diagram editors, charts, tiny canvas tools + targeted [Web Platform Tests](https://github.com/web-platform-tests/wpt) event/storage/worker/fetch probes | SVG DOM / Canvas draw digest / visual diff + spec-exact edge cases (`event` bubbling, microtask/timer order) |

---

## 5. Deliverable 4 — Non-Browser `effects_v2` & Reactive Outside-Process Real-OSS Waves

Harvest in parallel on local CPUs alongside the Playwright Browser Harvester:

| Wave | Scope & Real-OSS Workloads | Host Ops Exercised | Target Volume |
|---|---|---|---|
| **Wave 52A — Live `effects_v2` Bridge Activation** | Real OSS CLI pipelines, SQLite/WAL apps, TCP/Redis/HTTP protocol clients, binary file processors, and POSIX permission/symlink/lock utilities across Python, JS/TS, Go, Rust, C, Bash, Ruby, PHP, Java — executed as **live multi-turn Bridge rollouts** (not single-turn static!) | `proc.exec`, `db.query`, `db.exec`, `net.connect/write/read/close`, `fs.readBytes/writeBytes`, `fs.chmod/symlink/rename/lock/unlock`, `time.now/sleep`, `rand.bytes`, `FaultInjector` | **500–800** train + **80–120** held-out eval |
| **Wave 52B — Reactive Outside-Process I/O (Streams, Daemons, Signals, Pipes & Concurrent Peers)** | 1. Interactive line-oriented CLIs/REPLs/protocols (`jq`, `bc`, `awk`, `sqlite3`, JSON-RPC/LSP, Redis RESP, SMTP)<br>2. Inbound HTTP/WS/webhook/queue servers & daemons (multi-client requests, duplicate delivery, retries, `SIGHUP` config reload, `SIGTERM` graceful drain, `SIGPIPE`)<br>3. Bidirectional `proc.spawn` child-process drivers (`git`, `sqlite3`, `ffmpeg`, compilers)<br>4. Concurrent external-process world perturbations (lock contention, SQLite concurrent writers, stale HTTP ETags, mid-run file changes) | `io.readLine/read/write`, `event.recv/reply`, `proc.spawn/write/read/wait`, OS signals (`SIGINT`/`SIGTERM`/`SIGHUP`/`SIGPIPE`), `fs.watch`, mid-episode peer mutations | **600–1,000** train + **100–150** held-out eval |
| **Wave 52C — Inverted-Playwright Browser Execution + Expanded UI/Hardware** | 1. **Model-as-Browser (`browser_exec_reactive`)** across all 10 categories in §4.3 (with counterfactual pairs!)<br>2. **Expanded Wave 42 (`browser_ui_drive`/`debug`, `desktop_ui_drive`/`debug`)** + **Expanded Wave 45 (`scpi`, `epics`, `mujoco`)** reactive closed-loop control | Full §3.3 Browser Surface (`dom.*`, `storage.*` incl. IDB/Cookies/CacheAPI, `worker.*`/`sw.*`/`BroadcastChannel`, `fetch`/WS/SSE/Beacon, `nav.*`, `browser.download`/clipboard/timers) + live CDP/Xvfb/MuJoCo | **1,500–3,000** Browser Exec + **300+** UI/Hardware (plus **150–250** held-out eval) |

---

## 6. Verification, Contamination Hygiene & Implementation Sequence for Codex

### 6.1 Mandatory Acceptance Tests (Must All Pass Before Promotion)
1. **Runtime & Causal-DAG Tests (`training/tests/test_reactive_io_and_browser_exec.py`)**:
   - Gold replay passes 100% across `io.*`, `event.recv/reply`, `proc.spawn`, signals, mid-episode peer mutations, and all 6 browser surfaces (DOM/ARIA, localStorage/sessionStorage/IDB/cookies/CacheAPI, WebWorker/ServiceWorker/BroadcastChannel, fetch/WS/SSE, history, downloads).
   - Equivalent reorderings (e.g., two disjoint `localStorage` writes or two independent `GET` fetches swapped) **PASS**; every adversarial hard negative (missing `fetch`, wrong IDB rollback, dropped Worker/SW message, wrong DOM form value, ignored `SIGTERM`, stale-ETag clobber, skipped `io.write` flush) **FAILS 100%**!
2. **Playwright Harvester Determinism & Cleanup Test**:
   - Re-running the recorder twice on the same pinned OSS web app + Playwright script yields identical semantic event/effect/DOM digests, zero leaked Chrome/server PIDs (`pgrep` verified), and exact `src://` round-trip through `code.load`.
3. **Contamination & Disjointness Audit (`tools/audit-interaction-surface.py`)**:
   - Zero repo/commit/file-hash/ID overlap between train and eval splits AND zero overlap with ALL frozen benchmarks (`RealPolyglotBench v2`, `AlienLangBench v1`, Waves 1–51 evals, SWE-bench).
4. **Trainer Integration Smoke Test**:
   - Verify `stage17b_unified_rl.py` and `multimodal_stage17.py` load and hydrate Wave 52A/52B/52C rows cleanly (`--dry-run` + `load_weighted_sft_pool` + `build_privileged_hint_text` OPSD compatibility + `eval-canary-gate.py` interaction-surface summary).

### 6.2 Recommended Codex Execution Order
1. **Step 1 — Tracking First**: Implement `tools/audit-interaction-surface.py`, generate the baseline ledger across Waves 1–51, and wire summary tracking into `eval-canary-gate.py`.
2. **Step 2 — Runtime & `causal_dag_v3`**: Wire existing `effects_v2` hosts into live Bridge execution, add `io.*` / `event.recv` / `event.reply` / `proc.spawn` / peer perturbations + the §3.3 Browser Host surface and `causal_dag_v3` equivalence rules, and pass `test_reactive_io_and_browser_exec.py`.
3. **Step 3 — Wave 52A (`effects_v2` Live Bridge)**: Harvest & live-verify `500–800` multi-turn Bridge rows activating `proc.exec`, `db.*`, `net.*`, `fs.*Bytes`, `time.*`, `rand.*`, `PosixFsExtHost`, and `FaultInjector`.
4. **Step 4 — Inverted-Playwright Browser Harvester & Wave 52C**: Build `tools/harvest-playwright-browser-exec.py` on `/usr/bin/google-chrome`, qualify the first 30–50 OSS web apps across all 10 categories (verifying DOM, IDB, Cookies, CacheAPI, Workers, Service Workers, BroadcastChannel, WS/SSE, Downloads, Counterfactuals), then scale cleanly to 150–300+ OSS web apps (`1,500–3,000+` episodes) + expanded Wave 42/45 closed-loop episodes.
5. **Step 5 — Wave 52B (Reactive OS/Streams/Daemons/Signals/Pipes)**: Harvest & live-verify `600–1,000` interactive `stdin`, `proc.spawn`, inbound server/MQ, signal-handling, and concurrent peer-mutation episodes.
6. **Step 6 — Wire into Curriculum & Training**: Cross-link all verified datasets into `docs/program-transformation-curriculum.md` and `training/configs/` so Stage 4B/Stage 5 specialists and unified consolidation train across all 7 interaction classes (and `lm.pseudo` inherits every reactive & browser host effect automatically!).
