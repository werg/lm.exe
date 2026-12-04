# Wave 52 reactive collection

The [brief](reactive-environment-and-browser-io-brief.md) defines the acceptance criteria. The [baseline ledger](../runs/interaction-surface-baseline/interaction_surface_ledger.json) records the historical inputs. The [Wave 52 scoreboard](../runs/wave52-interaction-audit/interaction_surface_scoreboard.md) counts settled tool exchanges in assembled rows and records the frozen-input comparison. Model rollout metrics use the messages actually sampled during a training step.

## Collected episodes

| Collection | Train | Held out | Examples of native evidence |
|---|---:|---:|---|
| 52A | 569 | 97 | Protobuf descriptors, SQLite migrations with a competing WAL writer, Memcached replies, ULID clock and entropy, Java file digests, Ruby and PHP symlinks, Rust sleep |
| 52B | 628 | 102 | Kconfig terminals, Git child pipes, darkhttpd file rotation and shutdown, NATS request/reply and SIGHUP reload, filesystem watches, SIGPIPE, WebDAV stale If-Match |
| 52C browser execution | 1,633 | 290 | 244 pinned repositories, including real two-tab messages, IndexedDB, offline service-worker caches, WebSocket and SSE, OPFS, upload, download, clipboard, dialogs and unload beacon delivery |
| 52C closed-loop UI | 264 | 0 | 156 browser drive, 106 browser repair, one Tk desktop drive and one Tk desktop repair |
| 52C control | 324 | 1 | SCPI instrument readbacks, MuJoCo dynamics and a held-out EPICS soft IOC |
| **Total** | **3,418** | **490** | **3,908 episodes** |

All seven interaction classes and all browser surfaces in the scoreboard have observed calls. The held-out Atuin migration exercises a competing SQLite writer. The frozen audit checked 73 local inputs and found zero intersecting lineage keys. Four earlier Wave 52B training candidates shared file content with the held-out split and were quarantined. The historical baseline covers 99 inputs and reports 141 intersecting lineage keys.

Coverage is uneven. Protobuf accounts for 500 of the 569 Wave 52A training examples, and Kconfig accounts for 609 of the 628 Wave 52B training examples. Desktop and EPICS have few examples. Browser captures span multiple recorder revisions. Assembly replays their saved effects and observations through the current Bridge. The harvester serves checked-in static or built assets. Framework repositories that require a build need those assets prepared before collection. The pinned Chromium integration test independently records its worker journey twice with the current recorder, verifies mounted source bytes, and checks that its browser children and server threads have exited.

Of the 1,633 browser training rows, 1,558 whole trajectories fit the 65,536-token Inkling renderer budget. Both training configurations use that subset. The specialist allows 96 Bridge turns, as does the reactive portion of the joint stage. The [replay report](../runs/wave52-interaction-audit/replay.json) gives per-shard checksums, saved Bridge action replay counts, and UI receipt counts. The [trainer checks](../runs/wave52-interaction-audit/verification.json) record local hydration and canary dry runs. Model accuracy requires a sampled model evaluation.

## Reproduce the local datasets

Run these commands from the repository root with the training environment active. Native collection uses Linux, Git, a C compiler, strace, Kconfiglib, pexpect, grpcio-tools, gitdb, Go, Ruby, PHP, Node, a JDK, and uutils coreutils 0.10.0. The WebDAV collector imports the pinned upstream tree and uses requests, defusedxml, Jinja2, json5 and PyYAML. The NATS collector accepts a clean binary built from the catalog revision or compiles that revision with a single Go worker. Browser collection uses Playwright, aiohttp and Google Chrome at `/usr/bin/google-chrome`. UI replay uses the Wave 42 desktop dependencies including Tk, Xvfb, xdotool and the source Wave 42 data. The control backends use pyvisa-sim, MuJoCo, epicscorelibs and caproto.

Collectors default to one worker. On the recorded native collection passes, peak resident memory was about 42 and 45 MiB. The measured browser frontier pass reached 172 MiB. Model renderer and trainer checks run separately and use more memory.

```bash
python tools/fetch-reactive-sources.py catalog/wave52{a,b}-{programs,native}.jsonl catalog/wave52c-control.jsonl --out runs/wave52-sources
for wave in a b; do
  for collector in programs native; do
    python tools/harvest-reactive-"$collector".py catalog/wave52"$wave"-"$collector".jsonl \
      --sources runs/wave52-sources --out runs/wave52"$wave"-reactive
  done
done
python tools/harvest-reactive-control.py catalog/wave52c-control.jsonl --sources runs/wave52-sources --out runs/wave52c-control
python tools/harvest-playwright-browser-exec.py catalog/browser-exec-journeys.jsonl --out runs/wave52c-recordings
python tools/assemble-reactive-browser-wave.py runs/wave52c-recordings --out runs/wave52c-browser-assembled
python tools/harvest-browser-ui-journeys.py --browser runs/wave52c-browser-assembled --out runs/wave52c-ui
python tools/harvest-reactive-desktop.py --out runs/wave52c-ui
python tools/prepare-reactive-browser-sft.py runs/wave52c-browser-assembled
```

The WebDAV and ULID collectors record native opaque values such as ETags or entropy. A fresh acquisition can change those bytes. Replay uses the observations stored with each episode.

The daemon collector builds `emikulic/darkhttpd` from pinned Git objects and drives it with real loopback clients, an external file replacement and POSIX signals. Fetch that repository into `runs/wave52-sources/darkhttpd` at commit `71dd1e983d6b18b0d4cd6f80d07b7bb1e24c5df1`, then run `python tools/harvest-reactive-daemon.py --repo runs/wave52-sources/darkhttpd --out runs/wave52b-reactive`.

The browser catalog contains the entry file, directory, pinned Git revision, interactions, and any terminal assertions for each accepted journey. Browser captures require two equal native recordings followed by a successful Bridge replay. Assembly deduplicates IDs, reserves held-out lineage first, and logs individual rejections. Context preparation records the Inkling renderer length for every browser training trajectory and writes the eligible whole trajectories to `sft.jsonl`. UI images and captured JSONLs live under `runs/`. The Git repository carries the collection inputs, programs and aggregate evidence.

## Validate

```bash
export PYTHONPATH=training
python -m pytest -q training/tests/test_reactive_io_and_browser_exec.py training/tests/test_pinned_browser_harvester.py
python tools/audit-interaction-surface.py \
  runs/wave52{a-reactive,b-reactive,c-browser-assembled,c-control}/{train,eval}.jsonl \
  runs/wave52c-ui/train.jsonl --require-disjoint --frozen-runs runs \
  --update-stage-audits --out runs/wave52-interaction-audit
python tools/verify-reactive-wave.py \
  runs/wave52{a-reactive,b-reactive,c-browser-assembled,c-control}/{train,eval}.jsonl \
  runs/wave52c-ui/train.jsonl --out runs/wave52-interaction-audit/replay.json
python -m tinker_js.stage17b_unified_rl --config training/configs/inkling-wave52-reactive.json --dry-run
python -m tinker_js.multimodal_stage17 --config training/configs/inkling-wave52-reactive.json --dry-run
python tools/eval-canary-gate.py --output-dir runs/wave52-canary-smoke --dry-run \
  --interaction-input runs/wave52a-reactive/eval.jsonl --interaction-input runs/wave52b-reactive/eval.jsonl \
  --interaction-input runs/wave52c-browser-assembled/eval.jsonl --interaction-input runs/wave52c-control/eval.jsonl
```

The frozen comparison requires the historical Wave eval JSONLs, AlienLangBench v1 and RealPolyglotBench v2 locally. The SWE-bench test projection contains the instance ID, upstream repository and base commit for each of the 2,294 instances. The ledger lists the exact suite files checked. Historical ledgers describe the inputs and code available at collection time.
