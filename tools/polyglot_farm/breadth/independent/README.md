# Independent native runtime campaign

The initial tranche adds Elvish, Teal and PARI/GP to the witnessed labels.
Across three upstream fixture projects it verified 201 native programs,
including 76 authored negative cases or transcripts. The Stage17 export
contains 124 deduplicated positive rows. Replays ran in fresh network-isolated
worlds and retained exact stdout, process results and final directory and
file state. Omitted workloads retain their failure details. [Run receipt](observed.json)

| Guest | Qualified native scope |
| --- | --- |
| Elvish | Authored interactive examples for typed streams, flow, shell errors and filesystem operations. Seven verified cases changed the world, including a failed nonempty directory removal whose file still existed. |
| Teal | CLI fixtures run with the pinned compiler API and Lua runtime. Positive examples exercise native typed-source compilation before execution. Negative fixtures distinguish syntax or type failures. Nix's cyan entry supplied the ecosystem lead. |
| PARI/GP | Upstream arithmetic and algebra regression suites with the authored test-mode output. The collector removes the timing footer and retains semantic diagnostics in the authored error-transcript controls. |

`pins.json` binds source archives and upstream notices. The PARI/GP
archive is the published 2.17.3 source distribution with the tag's resolved
Git commit recorded in the source manifest. Scala, Swift and GAP remain
separate candidate adapters for future qualification.

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  nice -n 19 ionice -c3 .venv-tinker/bin/python \
  tools/polyglot_farm/breadth/independent/collect.py --workers 1 --limit 240
```

Per-case checkpoint hashes bind source, compiler/runtime, harness and guest
arguments. Each project publishes its own shard as soon as its sweep ends.
`runs/independent-native-runtimes/train.jsonl` is the combined train-only
export. Native errors and omissions remain in the native receipts.
[Integration metadata](source-manifest.json)

## GAP transcript tranche

GAP verified eleven complete interactive transcripts from its upstream test
suite, including two with authored errors. The nine training rows expose
only the session commands. GAP's native `Test` verifies every authored
observation, then the collector reads the actual transcript text and
records the final working tree. Fixtures involving cyclotomic polynomials,
groups, rings and list operations make the outputs distinguishable.
[GAP receipt](gap-observed.json)

Use the source manifest's GAP entry for the separate shard. The receipt pins
the four prebuilt Ubuntu GAP packages. Extract their contents into a single
directory and supply it with `--gap-root`; `--cache` can reuse the archive
cache while the new `--out` keeps the initial tranche intact.

## Scala toolchain probe

The serial offline Scala probe compiled and replayed the upstream
`given-triangle.scala` fixture twice. Its three remaining cases hit the
host's namespace resource limit. This witness remains outside the
qualified source manifest pending a wider positive and negative panel.
[Scala probe receipt](scala-probe.json)
