# Wave55–57 native program collection

The first durable increment has **3,652 verified source-and-input pairs over 19 guest languages**. Counts distinguish programs, upstream source files, fixtures and observed answers.

| Lane | Verified pairs | Source files | Distinct observations | Source lineage |
| --- | ---: | ---: | ---: | --- |
| PHP PHPT | 3,613 | 3,613 | 2,681 | php-src 8.5.13 |
| PLE breadth | 31 | 30 | 6 | MIT-licensed Programming Language Explorations |
| PHP held-out | 8 | 8 | See package receipts | PEAR Archive_Tar and Console_Getopt |

The PHP train set has 3,611 distinct PHP bodies. The official PHP 8.5.13 PHPT harness independently checked each selected file in two isolated worlds. Only literal upstream expected outputs qualify. The harness's own CRLF and outer ASCII whitespace normalization defines the output contract. Selected rows carry the original source directory and companion-file requirement. The PHP sweep is ongoing. The first release attempted 4,096 of 13,539 eligible source-and-input pairs from the 22,500-file upstream suite.

The breadth lane verified 18 named guests from pinned native Nix closures. Its non-greeting workloads include clock-hand arithmetic, word counts, anagrams, permutations, and a real WNBA scoring table. The runner compares exact output against the original shared test fixtures in two fresh worlds. Reused workload fixtures contribute to runtime breadth without increasing the count of distinct outputs. Four hardware CPUs are selected from the current affinity mask. Packages that fail acquisition, compilation or exact semantic comparison are excluded and recorded. TIO installation smoke tests did not qualify because their reference tests only print greetings.

The held-out lane uses separate pinned PEAR projects under permissive licenses. Six archive programs exercise real tar creation, compression, file permission or archive-format semantics. Two Console_Getopt programs exercise actual short or long flag parsing. Both native runs matched the original upstream output assertions and agreed on the final file changes. Held-out prompts contain no answers, and the oracle file stays local.

```sh
.venv-tinker/bin/python tools/polyglot_farm/bulk/acquire_toolchains.py
.venv-tinker/bin/python tools/polyglot_farm/bulk/phpt.py
.venv-tinker/bin/python tools/polyglot_farm/bulk/ple.py
.venv-tinker/bin/python tools/polyglot_farm/bulk/pear.py
.venv-tinker/bin/python tools/polyglot_farm/bulk/snapshot.py runs/polyglot-bulk/releases/wave55-first
```

PHPT status receipts persist after each batch. A restart reuses completed statuses and retries missing entries in smaller chunks. The snapshot command publishes a new immutable local directory after checking native receipt counts and dataset hashes. Release names must be distinct. The 3,652-pair increment is staged under `runs/polyglot-bulk/releases/wave55-first/`. No training job was started or release registry updated.

[Release manifest](evidence/wave55-first.json) · [Native breadth observations](evidence/report.json) · [Verified breadth programs and inputs](evidence/programs.jsonl) · [Independent held-out PHP prompts](evidence/dev.jsonl) · [PEAR native receipt](evidence/pear-report.json)

## Self-contained PHP course shard

The portable collector additionally checks cases in bare native worlds containing only the selected original PHPT files and upstream harness. It excludes cases with declared ambient dependencies, harness-expanded inputs or path-dependent diagnostics. All 512 selected cases passed both replays without the php-src companion tree. The Stage17 renderer accepted all 512 rows, with a maximum length of 2,311 tokens. The existing strict JSON verifier accepted each native answer and rejected a changed string.

Use `runs/polyglot-bulk/releases/wave55-portable-512/train.jsonl` for the self-contained train-only task source. It is a verified subset of the earlier PHP shard. Its cases are included in the earlier counts.

```sh
.venv-tinker/bin/python tools/polyglot_farm/bulk/portable_php.py --limit 512
```

[Portable native receipt](evidence/wave55-portable-512.json) · [Stage17 renderer receipt](evidence/wave55-portable-renderer.json)
