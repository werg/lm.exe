# HyperPolyglot-50 prospective family holdout

This registry currently reserves five evidenced languages in five families.
The full target is 50 languages. Each reservation names its implementation
repository, exact Git revision, source notice and upstream guest digests.
Aliases identify source-language attribution, including compatible descendants
such as Max and Pd variants. Family membership follows the guest languages'
lineage, independent of the host implementation language or broad programming
paradigm. Each family belongs to one prospective partition.

| Reservation | Proposed partition | Public native qualification |
|---|---|---|
| gnuplot | Development | Upstream loop fixture with observable break, continue and nested call behavior |
| Promela | Promotion | SPIN's authored sieve and buffered-channel iteration |
| Csound / MUSIC-N | Promotion | Two unmodified authored scores rendered to exact nonzero PCM |
| Pure Data / Max | Sealed | The authored `bng` help patch emits the documented initialization event |
| Faust DSP | Sealed | An upstream delay test compiles to C and processes a native impulse |

The seven public qualification programs ran in two fresh, isolated worlds,
with strict output checks. Csound's command-line options select offline
rendering and leave the score intact. The small C driver for Faust supplies
an impulse to the upstream test and checks the expected seven-sample delay.
These public fixtures establish runtime support and will stay outside scored
sealed panels. No scored cases have been frozen.

The Stage 5 audit found 5 selectable languages, 5 acquired with pinned source
and notices, 5 with native behavior, and 5 prospective families with no
recorded overlap in the 32,634 current training rows. All rows have repository
pins. Of those, 313 lack an explicit language field and are checked by their
other declared attribution. This evidence establishes zero historically unseen
families. It cannot certify unknown training data, undeclared source
provenance, or exposure before this reservation.

The package holdout retains the original 19 shared-vocabulary roots and one
attributed dependency, derived from the exact hashed held case file. It also
reserves Ramda for the independent whole-package development panel. Existing
AlienLangBench and release-change project exclusions remain in effect. Stage 5
archives and consolidation use the same attribution checks. The archives bind
the hashes of both policy registries. The promotion plan still requires 50
distinct canonical guest languages, with disjoint declared family partitions.

## Reproduce

From the repository root, clone the repositories and check out the revisions in
[registry.json](registry.json), using each declaration's `checkout` name under
`runs/hyperpolyglot/sources`. The collector retrieves each fixture and notice
from the pinned Git object. Download the Ubuntu Resolute packages at the
recorded versions from a signed archive index. Keep the packages under
`runs/hyperpolyglot/debs` and extract them to `runs/hyperpolyglot/runtime`
with `dpkg-deb -x`. The [native receipt](native-observed.json) records the exact
archive and executable digests. The replay uses the repository's existing
bounded, network-isolated worker with the host compiler and system libraries
available read-only.

```sh
PYTHONPATH=training .venv-tinker/bin/python tools/operator_portfolio/hyperpolyglot/native.py
cmp runs/hyperpolyglot/native-observed.json tools/operator_portfolio/hyperpolyglot/native-observed.json
PYTHONPATH=training .venv-tinker/bin/python tools/operator_portfolio/hyperpolyglot/audit.py \
  --check-held-cases runs/shared-vocabulary-holdout/cases.private.jsonl
```

The held-cases check reads only provenance and verifies the private manifest in
place. The published [audit](audited.json) reports counts, training-source
digests and attribution exclusions without distributing held case payloads.
