# Wave 52E targeted interaction collection

Wave 52E adds 38 training episodes and 14 held-out episodes from pinned open-source repositories. It preserves all Wave 52D trainer and evaluation files byte-for-byte. The updated Wave 52 reactive and Stage 4 consolidation recipes load both waves, for 904 Wave 52 training rows and 583 held-out rows. [Selection receipt](../runs/wave52e-assembled/selection.json) · [Artifact checksums](../runs/wave52e-assembled/curriculum_package.json)

## Coverage

Wave 52D missed the coverage floor on 11 browser surfaces. The combined pool meets it on all 24 browser surfaces and all seven interaction classes. The strict audit found zero train/eval collisions and zero collisions against the 73 frozen inputs. [Split scoreboard](../runs/wave52e-interaction-audit/interaction_surface_scoreboard.md) · [Strict audit exit status](../runs/wave52e-verification/strict_coverage.exit)

| Browser surface | Train calls before | Train calls after | Train repos before | Train repos after |
|---|---:|---:|---:|---:|
| BroadcastChannel | 3 | 17 | 1 | 2 |
| Cache API | 14 | 20 | 1 | 2 |
| Downloads | 1 | 16 | 1 | 3 |
| History navigation | 15 | 27 | 1 | 2 |
| OPFS | 12 | 28 | 1 | 2 |
| SendBeacon | 1 | 13 | 1 | 2 |
| Service workers | 8 | 16 | 1 | 2 |
| Session storage | 25 | 34 | 1 | 2 |
| Shadow DOM | 15 | 20 | 1 | 2 |
| Shared workers | 5 | 11 | 2 | 3 |
| WebSockets | 2 | 14 | 1 | 2 |

The additions include 32 browser Bridge episodes, four native Go lock-contention episodes, and a browser drive and repair pair. The browser cases exercise real downloads with byte and filename checks, a second tab running the published messaging app, and actual service-worker lifecycle and Cache API behavior. The Go runner measured the pinned library’s lock acquisition results while an independent process held or released the file lock. [Browser catalog](../catalog/wave52e-browser-journeys.jsonl) · [Native catalog](../catalog/wave52e-native.jsonl) · [UI catalog](../catalog/wave52e-ui-journeys.jsonl)

The 14 new held-out episodes cover six Invoke pipe dialogues, four native entropy workloads, and four Watchdog workloads with atomic replacement, callback verification, and final file checks. All three groups add previously missing held-out operations. Browser UI training reaches 41 episodes. Desktop UI training remains at 22 against the earlier target of 40, and the broader native volume targets remain open. [Settled operations](../runs/wave52e-interaction-audit/interaction_surface_scoreboard.md)

The selection excludes three Sockette recordings because their repository and commit are in frozen evaluation. The lineage auditor skips the file hash for zero-byte placeholders. WPT’s original `empty.js` remains in the replay payload. Repository, commit, pair, source, ID, and nonempty file checks continue to apply. [Selection receipt](../runs/wave52e-assembled/selection.json) · [Lineage regression test](../training/tests/test_wave52e_assembly.py)

## Verification and resource use

All 50 new Bridge rows passed replay. Both UI receipts and all referenced screenshots checked out. The largest new Inkling example is 64,045 tokens. Both trainer dry runs, the combined canary dry run, and all 17 focused regression tests passed. [Replay receipt](../runs/wave52e-verification/replay.json) · [Inkling qualification](../runs/wave52e-assembled/renderer_qualification.json) · [RL dry run](../runs/wave52e-verification/stage17b_unified_rl.log) · [SFT dry run](../runs/wave52e-verification/multimodal_stage17.log) · [Canary dry run](../runs/wave52e-verification/canary.log) · [Tests](../runs/wave52e-verification/pytest.log)

The collectors ran with one worker per pass. The highest recorded RSS was 187 MiB for a browser pass, 181 MiB for the native Go pass, and 168 MiB for the UI pass. The UI pass was stopped after repeated browser startup timeouts and its first verified drive and repair pair were retained. [Collector measurements](../runs/wave52e-verification/collector_rss_kib.json)

## Restore the trainer inputs

Extract Wave 52D and the additive archive from the repository root. Wave 52E contains its two trainer inputs, its held-out JSONL, and the screenshots referenced by its rows. [Wave 52D archive](../runs/wave52d-assembled/curriculum.tar.zst) · [Wave 52E archive](../runs/wave52e-assembled/additions.tar.zst)

```bash
tar --zstd -xf runs/wave52d-assembled/curriculum.tar.zst
tar --zstd -xf runs/wave52e-assembled/additions.tar.zst
```
