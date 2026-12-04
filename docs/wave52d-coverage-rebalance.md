# Wave 52D coverage rebalance

The Wave 52 reactive recipe and the Stage 4 consolidation recipe load the pruned Bridge and visual-loop pools. The resulting curriculum has 286 training rows and 563 held-out rows. The release preserves all 490 earlier Wave 52 held-out rows and adds 73 qualified held-out rows. [Selection receipt](../runs/wave52d-assembled/selection.json)

| Trainer pool | Earlier Wave 52 rows | Published rows | Repositories | Longest Inkling example |
|---|---:|---:|---:|---:|
| Bridge | 3,079 | 233 | 63 | 56,058 tokens |
| Visual loop | 264 | 53 | 13 | 19,838 tokens |

The selector ranks rows by the rarity of their settled operations and browser surfaces, deduplicates IDs, and caps each repository. It removed all 262 calculator UI rows. It kept at most 12 rows each for Protobuf, Kconfig, and SCPI and at most eight each for calculators and Tic-Tac-Toe. The largest of those families accounts for 4.2% of the published mix. Three worker journeys exceeded the context limit, leaving 286 rows from the 289 selected before rendering. [Renderer qualification](../runs/wave52d-assembled/renderer_qualification.json)

## Coverage and remaining gaps

| Track | Train rows | Held-out rows |
|---|---:|---:|
| Non-calculator browser UI | 31 | 16 |
| Desktop UI | 22 | 15 |
| EPICS | 30 | 17 |
| MuJoCo | 12 | 10 |

Browser UI evaluation exercises eight drive journeys and eight repairs. The repairs passed after the pinned application was restored and failed with the injected control fault. Desktop rows include native Xvfb drive and repair journeys. Native additions cover child pipes, Memcached loopback exchanges, advisory lock contention, SQLite competing writers, and retry timing. [Pinned browser journeys](../catalog/wave52d-browser-journeys.jsonl) · [Native sources](../catalog/wave52d-native.jsonl) · [Desktop sources](../catalog/wave52d-desktop.jsonl) · [Control sources](../catalog/wave52d-control.jsonl)

All seven interaction classes meet the split floor. All 24 browser surfaces have training calls. Thirteen browser surfaces still miss the required call count or independent repository count, so the strict coverage gate exits with status 1. Browser and desktop UI training volume, native collection volume, and repository breadth remain below the brief's targets. The requested SCPI held-out quota remains open because the brief prohibits further SCPI collection. The audit found zero train/eval collisions and zero collisions against the 73 frozen inputs. [Split scoreboard](../runs/wave52d-interaction-audit/interaction_surface_scoreboard.md)

Collection ran one worker per pass. The final desktop and browser UI collectors peaked at 98 MiB and 179 MiB RSS, respectively. The EPICS retry pass peaked at 79 MiB. Two early pilots exceeded the 250 MiB collector target, one during UI startup and one during a broad conformance checkout. The UI capture path now loads independently of the model renderer. A live proportional-memory reading for the full Chromium process tree was about 280 MiB.

## Restore the published files

Extract the archive from the repository root. It includes both trainer JSONL files, the held-out JSONL, and the screenshots referenced by those rows. [Dataset archive](../runs/wave52d-assembled/curriculum.tar.zst) · [Checksums](../runs/wave52d-assembled/curriculum_package.json)

```bash
tar --zstd -xf runs/wave52d-assembled/curriculum.tar.zst
```

With the original and new capture inputs present under `runs/`, rebuild and render the selection with the pinned Python environment.

```bash
python=.venv-tinker/bin/python
"$python" tools/build-balanced-wave52-train.py
"$python" tools/prepare-reactive-browser-sft.py runs/wave52d-assembled \
  --input bridge_train.jsonl --output bridge_sft.jsonl
"$python" tools/prepare-reactive-browser-sft.py runs/wave52d-assembled \
  --input vloop_train.jsonl --output vloop_sft.jsonl
cat runs/wave52d-assembled/{bridge_sft,vloop_sft}.jsonl > runs/wave52d-assembled/sft.jsonl
install -D runs/wave52d-assembled/bridge_sft.jsonl runs/curriculum-v17/wave52_balanced_bridge_train.jsonl
install -D runs/wave52d-assembled/vloop_sft.jsonl runs/curriculum-v17/wave52_balanced_vloop_train.jsonl
```

## Verification

Bridge replay passed for all 765 Bridge rows. The verifier checked all 84 native UI receipts and their screenshot files. Both trainer dry runs and the evaluation canary dry run passed on the published inputs. The reactive, pinned-browser, and split-audit regression suites passed 15 tests. The archive was extracted separately and its three JSONL checksums and 692 screenshot references matched. [Replay receipt](../runs/wave52d-final-verification/replay.json) · [RL dry run](../runs/wave52d-final-verification/stage17b_unified_rl.log) · [SFT dry run](../runs/wave52d-final-verification/multimodal_stage17.log) · [Canary dry run](../runs/wave52d-final-verification/canary.log) · [Test output](../runs/wave52d-final-verification/pytest.log)
