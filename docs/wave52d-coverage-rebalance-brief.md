# Wave 52D — Reactive & Browser Coverage Rebalance Brief (Codex Collector Handoff)

## 1. Why Wave 52D Exists (Exact Audit Findings on Wave 52A–52C)

Wave 52A–52C (`8161278`) proved the reactive Bridge runtime, Chromium Inverted-Playwright recorder, native harvesters, replay verifier, and trainer integration end-to-end (`3,908` episodes, `0` lineage collisions).

However, splitting the official `tools/audit-interaction-surface.py` ledger into **Train vs. Held-Out Eval** reveals three structural gaps that will severely limit model learning unless fixed before full RL/consolidation:

1. **15 of 24 browser surfaces (and 26 settled operations) have literally `0` calls in `train`** — they landed exclusively in `eval.jsonl` because `runs/wave52c-browser-frontier/catalog.jsonl` put `29/32` rows (from `mdn/dom-examples`, `mdn/serviceworker-cookbook`, `mdn/web-components-examples`, `GoogleChrome/samples`, `osano/cookieconsent`, `oThiagoBraziellas/ChatRooms`) into `split=eval`:
   - **`0` calls in `train`**: `service_worker` (`sw.*`), `indexeddb` (`storage.idb*`), `cache_api` (`storage.cache*`), `opfs` (`storage.opfs*`), `web_worker` (`worker.*`), `shared_worker`, `websocket` (`ws.*`), `sse` (`sse.*`), `broadcast_channel` (`channel.broadcast`), `shadow_dom`, `clipboard` (`browser.clipboard*`), `downloads_blob` (`browser.download`), `history_nav` (`nav.pushState`/`replaceState`), `cookies` (`storage.cookieSet`), `session_storage` (`storage.sessionSet`), and `epics.get`/`epics.put`.
   - **`1–5` calls in `train` (from 1–2 repos)**: `http.request` (`5` calls / `3` rows), `browser.dialog` (`2` calls), `net.sendBeacon` (`1` call), `proc.spawn/read/write/wait/exec` (`1–5` calls), `net.connect/read/write/close` (`2–4` calls), `peer.db.lock/unlock` (`1` call each), `peer.fs.lock/unlock/writeText` (`1–5` calls), `fs.lock/unlock/chmod/rename/symlink` (`2–4` calls), `db.query` (`1` call), `time.now/sleep` (`1–2` calls), `rand.bytes` (`1` call), `ui.relaunch` (`1` call), `wave42-desktop-ui-*` (`2` rows total).
2. **Eval-side blind spots (`0` calls in `eval`)**: `event.reply`, `proc.*`, `net.*`, `fs.chmod/lock/rename/symlink`, `peer.fs.*`, `time.*`, `rand.*`, `browser.dialog`, `net.sendBeacon`, `ui.*` (Browser & Desktop closed-loop UI), `scpi.*`, and `mujoco.*` currently have **`0` held-out eval rows**.
3. **Extreme training-mix skew (~91% four repetitive families)**:
   - Wave 52A train (`569`): `500` `protobuf_descriptor` (`googleapis/googleapis`) + `59` `sqlite_migration` = `98.2%`; only `10` rows for all other 7 tracks.
   - Wave 52B train (`628`): `609` `kconfig_oldconfig` (`buildroot`/`zephyr`) = `97.0%`; only `8` rows for daemons/signals/locks/watches/WebDAV.
   - Wave 52C Browser `sft.jsonl` (`1,558`): `1,328` Calculators (`85.2%`) + `114` Tic-Tac-Toe (`7.3%`) + `92` Todo lists (`5.9%`).
   - Wave 52C UI (`264`): `262` Calculator UIs + `2` Tk desktop UIs.
   - Wave 52C Control (`324`): `246` SCPI + `78` MuJoCo (`0` EPICS in train, `1` in eval).

---

## 2. Hard Rules & Non-Negotiable Constraints

1. **NEVER move existing held-out `eval` repos into `train`.** The following repos are **RESERVED HELD-OUT EVAL REPOS — DO NOT USE FOR WAVE 52D TRAINING**:
   - `mdn/dom-examples`, `mdn/serviceworker-cookbook`, `mdn/web-components-examples`, `GoogleChrome/samples`, `osano/cookieconsent`, `oThiagoBraziellas/ChatRooms`, plus all existing repos in `runs/wave52{a-reactive,b-reactive,c-browser-assembled,c-control}/eval.jsonl` and all 73 frozen inputs.
2. **Real OSS repositories only** (pinned commit SHA, permissive license, zero fabricated synthetic toys).
3. **Strict Train/Eval repo-lineage disjointness & zero frozen-eval collisions** verified by `tools/audit-interaction-surface.py --require-disjoint --frozen-runs runs`.
4. **100% Bridge replay verification** (`tools/verify-reactive-wave.py`), **`<= 65,536` Inkling renderer token budget** on every browser/native `sft.jsonl` row, and **1-worker low-memory default** (`<= 250 MiB` RSS per collection pass).
5. **Do NOT harvest any more Protobuf, Kconfig, Calculator, Tic-Tac-Toe, or SCPI rows.**

---

## 3. Target Collection Plan (Wave 52D — Disjoint Real OSS Repos Only)

### Pillar A — Inverted-Playwright Browser APIs (`runs/wave52d-browser-rich/`)
Harvest **disjoint real-OSS browser applications** exercising every missing/rare browser surface with **both `train` and `eval` splits** (putting `>= 75%` of newly harvested repos into `train` and `~25%` into `eval` for surfaces that currently have `0` eval rows like `dialogs` and `send_beacon`):

| Surface / Operations | Current Train Calls | Wave 52D Target (Train Rows / Repos) | Example Disjoint Real-OSS Candidate Families |
|---|---:|---:|---|
| **Service Worker + Cache API** (`sw.register`, `sw.skipWaiting`, `sw.clientsClaim`, `sw.respondWith`, `storage.cachePut`, `storage.cacheMatch`) | `0` | `>= 24` rows / `>= 8` repos | Real offline-first PWAs & Workbox/SW OSS apps (e.g., `GoogleChromeLabs/airhorner`, `GoogleChromeLabs/sw-precache` demos, `TalAter/UpUp`, `jakearchibald/offline-wikipedia` / `svgomg`, `nicolas-delfino/offline-pwa`, real static PWAs with checked-in `sw.js`) |
| **IndexedDB** (`storage.idbOpen`, `storage.idbUpgrade`, `storage.idbTx`) | `0` | `>= 24` rows / `>= 8` repos | `jakearchibald/idb` demos, `dexie/Dexie.js` samples, `localForage/localForage` examples, `nolanlawson/pouchdb` browser notes/todo apps, `tastejs/todomvc` IndexedDB/vanilla apps |
| **Web Workers & Shared Workers** (`worker.spawn`, `worker.postMessage`, `channel.portPost`) | `0` | `>= 24` rows / `>= 8` repos | `GoogleChromeLabs/comlink` examples, `developit/workerize` / `greenlet` demos, real browser raytracers/mandlebrot/CSV/compression/markdown worker web apps |
| **WebSocket & SSE** (`ws.connect`, `ws.send`, `sse.connect`, `sse.close`) | `0` | `>= 24` rows / `>= 8` repos | Real OSS browser WS/SSE clients (`websockets/ws` browser examples, `centrifugal/centrifuge-js`, `dunglas/mercure` browser client, `Yaffle/EventSource` demos, real static OSS chat/live-ticker/log-viewer web UIs driven against local loopback server) |
| **Fetch / XHR + SendBeacon** (`http.request`, `net.sendBeacon`) | `2` / `1` | `>= 30` rows / `>= 10` repos | Real OSS SPA / HTMX / Alpine / vanilla JS apps calling real local JSON REST endpoints (`bigskysoftware/htmx` demos, `alpinejs/alpine` examples, `tastejs/todomvc`, real OSS GitHub/weather/dictionary/Kanban static web apps backed by local replay/mock HTTP fixtures) |
| **OPFS + Downloads/Blob + File Upload** (`storage.opfsWrite`, `storage.opfsDelete`, `browser.download`) | `0` | `>= 18` rows / `>= 6` repos | `eligrey/FileSaver.js` demos, `jimmywarting/StreamSaver.js`, `tomayac/opfs-explorer`, real OSS client-side CSV/JSON/SVG/image editors & exporters using Blob URLs / OPFS |
| **Shadow DOM & Custom Elements** (`shadow_dom`) | `0` | `>= 18` rows / `>= 6` repos | `lit/lit` examples, `shoelace-style/shoelace` static demos, `github/web-components` (`time-elements`, `tab-container-element`, `clipboard-copy-element`, `details-dialog-element`) |
| **BroadcastChannel + Multi-Tab Sync** (`channel.broadcast`, `channel.portPost`) | `0` | `>= 18` rows / `>= 6` repos | `pubkey/broadcast-channel` demos, real OSS multi-tab state-sync / auth-logout / cart-sync / shared-counter web apps |
| **History Navigation, Cookies, SessionStorage, Clipboard & Dialogs** (`nav.pushState`, `nav.replaceState`, `storage.cookieSet`, `storage.sessionSet`, `browser.clipboardRead/Write`, `browser.dialog`) | `0–2` | `>= 30` rows / `>= 10` repos | `visionmedia/page.js`, `krasimir/navigo`, `js-cookie/js-cookie`, `zenorocha/clipboard.js`, `sweetalert2`/`dialog-polyfill` & real OSS SPA routers/form wizards/password managers |
| **Rich Multi-Screen Non-Calculator Browser Apps** | `~23` non-calc/ttt/todo | `>= 60` rows / `>= 20` repos | Kanban boards, spreadsheets, JSON/regex/cron playgrounds, rich markdown/code editors, audio/synth pads, chart/map explorers, calendar/pomodoro apps with `localStorage`/`IndexedDB` persistence |

### Pillar B — Concurrent External Mutations, Daemons, Pipes, Sockets & Signals (`runs/wave52d-native-reactive/`)
Target **both `train` (`>= 75%`) and `eval` (`~25%`)** across disjoint real OSS repos so **zero** native operations remain at `0` in eval or `< 15` in train:

1. **Concurrent External Mutations (`peer.*` + `fs.lock/unlock/rename`) — target `60+` train / `15+` eval rows (`>= 12` repos)**:
   - SQLite WAL / `SQLITE_BUSY` competing-writer migrations & queries (`db.query` + `db.exec` + `peer.db.lock/unlock`) across real OSS Python/Go/Rust/JS SQLite tools (`goose`, `sqlx`, `alembic`, `yoyo`, `sqlite-utils`, `datasette`, `litestream`-style WAL tools).
   - Advisory file locking & atomic-rename contention (`fs.lock`, `fs.unlock`, `fs.rename`, `peer.fs.lock/unlock`, `peer.fs.writeText`) across real OSS lockfile/cache/queue/VCS tools (`flufl.lock`, `filelock`, `fasteners`, `diskcache`, `git` `.git/index.lock`, `cargo`/npm lockfile readers).
   - Stale HTTP `ETag` / `If-Match` / `412 Precondition Failed` & CAS races across real OSS HTTP/WebDAV/KV clients, plus live config/file-watch hot reload (`fs.watch` / `SIGHUP` / external file replacement in real OSS C/Go/Rust/Python/Node servers).
2. **Subprocess Pipelines, PTYs & Signals (`proc.spawn/read/write/wait/exec`, `io.readLine/write`, `event.recv/reply`) — target `60+` train / `15+` eval rows (`>= 12` repos)**:
   - Real OSS tools spawning and piping interactive child processes (`git` plumbing pipes, `jq`/`awk`/`sed`/`openssl`/`tar`/`gzip`/`sqlite3` CLI wrappers, build tools, test runners, linters, pagers) including partial reads, `SIGPIPE` broken-pipe handling, `SIGTERM`/`SIGINT` graceful shutdown, and `SIGHUP` reload.
3. **Live Loopback TCP/UDP/HTTP Wire Protocols (`net.connect/read/write/close`, `http.request`, `time.now/sleep`, `rand.bytes`) — target `60+` train / `15+` eval rows (`>= 12` repos)**:
   - Real OSS wire-protocol clients & tiny servers (Redis RESP, Memcached ASCII/binary, HTTP/1.1 chunked/keep-alive/redirects/429 retry-after, SMTP/DNS/IRC/PostgreSQL/NATS wire framing, retry-with-backoff exercising `time.sleep`/`time.now`, nonce/ULID/UUID/token generation exercising `rand.bytes`, POSIX `fs.chmod`/`fs.symlink`/`fs.readText`).

### Pillar C — Closed-Loop Desktop UI, Diverse Browser UI & EPICS Control (`runs/wave52d-ui-control/`)
1. **Desktop UI (`wave42-desktop-ui-drive` & `wave42-desktop-ui-debug`) — target `40+` train / `10+` eval rows (`>= 10` repos)**:
   - Real OSS Tkinter / PyQt / PySide / GTK / FLTK desktop utilities under Xvfb (note apps, CSV/JSON viewers, unit converters, form validators, timers, text editors, hex/color pickers) — both drive-to-goal and visual-bug-repair journeys.
2. **Non-Calculator Closed-Loop Browser UI (`wave42-browser-ui-drive` & `debug`) — target `40+` train / `15+` eval rows (`>= 15` repos)**:
   - Harvest UI drive + visual-repair journeys from the new Pillar A non-calculator apps (Kanban, Markdown editor, Todo with filter/persistence, Modal/Dialog, SPA tabs, Chart/Canvas) — **including `15+` held-out `eval` UI rows** (currently `0` in eval!).
3. **EPICS Soft IOCs & Control Eval (`epics.get/put`, `scpi.*`, `mujoco.*`) — target `30+` train / `15+` eval rows**:
   - Real OSS EPICS IOCs (`caproto` IOC examples, `epics-modules/*`, beamline/motor/interlock/PID soft IOCs) in **`train` (`>= 30` rows)** and **`eval` (`>= 5` rows)**, plus `>= 5` held-out `eval` rows each for `scpi` and `mujoco` (currently `0` in eval!).

---

## 4. Required Auditor & Trainer Updates

1. **Upgrade `tools/audit-interaction-surface.py` scoreboard**:
   - Emit **explicit `Train Calls` / `Train Rows` / `Train Repos` vs. `Eval Calls` / `Eval Rows` / `Eval Repos`** columns for all 7 interaction classes, all 24 browser surfaces, and all settled operations.
   - Add a `--require-train-coverage` check (default floor `>= 10` train calls & `>= 2` distinct train repos per browser surface and per interaction class, and `>= 1` eval row per interaction class) so split-skew regressions can never hide behind combined totals again.
2. **Integrate Wave 52D into our balanced curriculum**:
   - Update `tools/build-balanced-wave52-train.py` (or emit `runs/wave52d-assembled/{train,sft,eval}.jsonl` + merged `runs/curriculum-v17/wave52_balanced_{bridge,vloop}_train.jsonl`) so no single repo family (`protobuf`, `kconfig`, `calculator`, `tic_tac_toe`, `scpi`) exceeds `15%` of the assembled training mix.
3. **Verification gates (all required before hand-back)**:
   - `pytest -q training/tests/test_reactive_io_and_browser_exec.py training/tests/test_pinned_browser_harvester.py`
   - `tools/audit-interaction-surface.py ... --require-disjoint --require-train-coverage --frozen-runs runs` → `0` train/eval collisions, `0` frozen collisions, `0` surfaces with `0` train calls!
   - `tools/verify-reactive-wave.py` → 100% Bridge replay pass + UI receipts present.
   - Both trainer `--dry-run` checks (`stage17b_unified_rl` + `multimodal_stage17`) and `eval-canary-gate.py --dry-run` pass cleanly.
