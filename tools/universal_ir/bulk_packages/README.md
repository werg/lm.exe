# Bulk whole-package IR collection

The collector screens installed CommonJS npm packages, resolves reachable
literal imports, and checks every closure file against the SHA-512-verified npm
release. Each release must declare its upstream Git commit and license. Every
dependency must satisfy its importer’s published version range. Source bytes
and license notices are preserved. Bare dependencies with root-level custom
main files are placed at the resolver’s `index.js` alias and tracked back to
their original source path.

Portable assertions are extracted from published tests or tests in the pinned
GitHub commit. The collector does not run npm scripts or execute upstream test
files. For each admitted assertion it executes the selected call twice with
the untouched JavaScript and once with shared IR inside the package sandbox,
checks the upstream expectation, then verifies published compact IR through
the standard package verifier. It preserves native calls, errors, subprocess
status, and world snapshots as enforced by that verifier. This batch's
extraction accepts strict literal values and known test-local setup. It skips
cases requiring general test-harness execution.

A package must have at least two distinct input observations and two distinct
output observations. Dropping every reachable module must cause a mismatch or
an explicit missing-module error on the admitted panel. Qualification records
are atomic and resumable. Exports deduplicate root repositories and normalized
IR closure hashes. Any packages sharing a repository in the dependency graph
stay in the same split, and repositories from earlier package cohorts are
excluded. Single-module packages have separate exports and are whole publicly
exported CommonJS entry closures.

```bash
.venv-tinker/bin/python tools/universal_ir/bulk_packages/collect.py
python3 tools/universal_ir/bulk_packages/catalog.py freeze --depth 125 --workers 2
python3 tools/universal_ir/bulk_packages/catalog.py populate --workers 6
.venv-tinker/bin/python tools/universal_ir/bulk_packages/collect.py \
  --installed /usr/share/nodejs --installed runs/ir-bulk-packages/npm-sources
```

The optional catalog freezes npm search results as exact package/version pairs,
records failed pages, and extracts bounded source trees without installing
or executing them. Collection reports distinguish discovery, lowering,
qualification, and deduplication. The native assertions are verified execution
observations inside repository tasks, with one repository row per admitted
project. They are distinct from optimizer-ready model trajectories.

Use the merger to hand off a stable union of frozen collection snapshots.
List the original split assignment first. The merger preserves the split of
already admitted repositories and excludes a newer task whose dependency
closure would bridge frozen train and development projects. It validates
artifact handles and merges by project and canonical IR closure.

For the recorded installed and combined checkpoints:

```bash
.venv-tinker/bin/python tools/universal_ir/bulk_packages/merge.py \
  --snapshot runs/ir-bulk-packages/installed-checkpoint \
  --snapshot runs/ir-bulk-packages/combined-checkpoint
```

The merged snapshot checks GitHub fork ancestry and canonical repository names.
Its ancestry receipt includes metadata digests and diagnoses lookup failures.
For example, the confirmed bytes-iec fork and its upstream bytes.js project
contribute one repository family.

## Signed distribution source lane

The distribution lane verifies Ubuntu Resolute's Debian-format source index
against the installed Ubuntu archive keyring, then compares each original
source archive against its SHA-256 entry in the signed index. Use the same
verified archive bytes from either configured HTTPS mirror. Materialization
extracts data only and never runs distro build scripts.

```bash
python3 tools/universal_ir/bulk_packages/debian_archive.py discover
python3 tools/universal_ir/bulk_packages/debian_archive.py materialize \
  --workers 12 --mirror https://mirrors.edge.kernel.org/ubuntu
.venv-tinker/bin/python tools/universal_ir/bulk_packages/collect.py \
  --distribution runs/ir-bulk-packages/debian/sources \
  --out runs/ir-bulk-packages/debian/qualification \
  --exclude-report runs/ir-bulk-packages/merged/report.json
```

Qualification independently matches each reachable source byte against a
pinned upstream Git release ref, checks license and fixture hashes, and
keeps the signed archive URI, checksum and source version. Package runtime
sources and fixtures come from the distribution archives. ESM syntax in
tests, literal table loops, and static JSON companion files can supply
fixtures even when the runnable package is CommonJS. The fixture extractor
evaluates only its limited static data forms. It never executes upstream
test harness code.

## Archive-authenticated consumer call lane

Run `consumers.py` against the previously materialized signed source index
to collect package inputs from literal call sites in independent downstream
projects, upstream executable examples, and upstream Markdown examples.

```bash
.venv-tinker/bin/python tools/universal_ir/bulk_packages/consumers.py \
  --out runs/ir-bulk-packages/consumer-expansion
```

The scanner resolves an explicit CommonJS or ES import and statically recovers
the literal arguments. Consecutive calls on a returned factory object can
preserve one runtime instance. It skips dynamic arguments and does not execute
the enclosing consumer or its test harness. The collector reopens each exact
source archive to confirm the call-site file and its license notice, then
replays the recovered call in a fresh native sandbox twice and in the shared
IR sandbox. The existing per-module omission and portable artifact verification
also apply. The report distinguishes these observed execution fixtures from
upstream assertions and records both individual calls and stateful fixtures.

Independent consumers enter the lineage graph using their signed archive
revision. Preserve the `notices/` directory and the upstream target artifact
store when packaging a portable snapshot. Deduplicate root Git repositories
and IR closures, and exclude prior frozen source and dependency lineages.

Freeze a completed snapshot against the earlier package and shared-vocabulary
lineages. The freeze resolves repository fork families and copies only each
split's referenced target artifact blobs and source notices into its own store.

```bash
.venv-tinker/bin/python tools/universal_ir/bulk_packages/freeze_consumers.py \
  --source runs/ir-bulk-packages/consumer-expansion \
  --out runs/ir-bulk-packages/consumer-expansion-frozen
```

The optional dynamic lane opens only the training partition of the frozen
snapshot. For each pinned runtime dependency it traces callable exports inside
the native consumer sandbox, repeats the trace for determinism, and verifies
that instrumentation leaves the complete native observation unchanged. It then
replays the recorded arguments against the standalone native dependency and its
published shared IR. Consumer module and original fixture digests travel with
the cases. Namespaced dynamic rows cite both parent tasks and remain in the
parent training split. They add consumer evidence to existing lineages.

```bash
.venv-tinker/bin/python tools/universal_ir/bulk_packages/dynamic_consumers.py
```

## Rescreen a grammar change

`loop_rescreen.py` compares the same archived package closures against two
frozen compiler snapshots. It qualifies only roots whose first prior failure
was one of the selected syntax types and whose entire closure now lowers.
Already-admitted and reserved evaluation lineages are excluded. The optional
npm catalog pass skips roots already screened in the signed distribution lane.

```bash
.venv-tinker/bin/python tools/universal_ir/bulk_packages/loop_rescreen.py
.venv-tinker/bin/python tools/universal_ir/bulk_packages/freeze_consumers.py \
  --source runs/ir-bulk-packages/lexical-for \
  --out runs/ir-bulk-packages/lexical-for-frozen \
  --exclude runs/ir-bulk-packages/consumer-expansion-frozen \
  --exclude runs/ir-bulk-packages/consumer-dynamic \
  --reserve https://github.com/sindresorhus/camelcase
```

A successful static lower produces a candidate. Portable admission requires
the same exact authored upstream fixtures, native repeats, shared IR equality,
and module omission control as the canonical collector. The screen report
records follow-on blockers, representative source modules and AST diagnostics.

For the control-flow and compound-assignment change, pass `--before cb9fcb2`
and select `SwitchStatement`, `DoWhileStatement`, `SequenceExpression`,
`EmptyStatement`, and `AssignmentExpression` with repeated `--reason` options.
The strict freeze checks repository ancestry and earlier normalized IR closures.
The portable notice manifest records each original and workspace path and the
digest of its split-specific notice copy. Run `portable_check.py` on a frozen
snapshot to render its ordinary Stage17 prompts and verify exact artifact
republication through the normal submission path.

## Pinned npm examples and cross-file course

`collect.py --npm-examples --band multimodule` accepts calls from released npm
documentation and executable examples, including files in the exact Git commit
declared by the release. The collector recovers bounded literal inputs
without running their enclosing test or example. It records the site hash and
offset, archive integrity and observation origin. These are execution fixtures,
counted separately from upstream assertions. Published artifacts still have
to match repeated native Node execution and pass the module omission check.
Use a separate output directory and pass previous snapshot reports with
`--exclude-report`. Apply `freeze_consumers.py --strict-disjoint` before using
the result in the paired course.

```bash
.venv-tinker/bin/python tools/universal_ir/bulk_packages/middle_course.py \
  --source runs/ir-bulk-packages/control-syntax-qualified \
  --source runs/ir-npm-example-expansion/frozen-final \
  --out runs/ir-cross-file-course
```

Each admitted train package produces one encoder and one Apply row tied to the
same published artifact. Its public call enters functions defined in at least
two implementation files. Every held fixture has a separate input, and native
replay and the published IR must agree on every ordered outcome and final
filesystem. Held packages receive replay evidence in the report only. The
course validates frozen archive hashes and checks that train and development
share no dependency or fork families.

For the middle size band, pass `--minimum-train-modules 10 --include-reexports`
and a distinct output directory. A pure forwarding entry qualifies only when
the public call enters an implementation and the native-backed panel reaches
multiple separate implementations inside the initialized package. The
18-module js-convert-case package exercises eight leaf implementations across
its public input and 23 private inputs. The held Pretty Time workload is
shared with the cross-file receipt and contributes one independent project
across the two reports. Both report native rehearsal.

[Cross-file course](cross-file-course-observed.json) ·
[Middle-band dispatch course](medium-dispatch-course-observed.json) ·
[Bulk qualification and Stage17 publication](npm-examples-observed.json)

The separate [frozen executor diagnostic](held-dispatch-probe-observed.json)
used the same held String Convert input under two native-verified
export bindings. The published artifact passed. The model returned the
published result again after the export was redirected to the sibling
implementation, whose native result differed. The diagnostic evaluates one
held call and records both requests. Reproduce the two sampler calls with
`PYTHONPATH=training .venv-tinker/bin/python tools/universal_ir/bulk_packages/held_dispatch_probe.py --out runs/held-dispatch-probe`.

## Sibling export routing

Build the train-only routing interventions from the existing frozen package
shards.

```bash
.venv-tinker/bin/python tools/universal_ir/bulk_packages/sibling_routes.py \
  --out runs/ir-sibling-routing-final
```

Each intervention forwards one callable export to another implementation
already present in the pinned package. The public method name, arguments,
initial world, and submitted module names stay the same between the two
Apply examples. Upstream source code supplies the sibling implementations
and the native probes. The altered source is labeled as an intervention on
the pinned revision. Native execution and the shared IR must agree on each
arm. Every paired observation fails the opposite native oracle. The source
transformation task must publish the full changed artifact through the
ordinary Stage17 environment and reject the unchanged artifact.

Where the upstream panel has multiple discriminating fixtures, the
transformation verifier keeps a changed input separate from the Apply
examples. Single-input routes still carry distinct private checks on
preserved behaviors. The paired corpus has no String Convert or other held
examples. The registry export carries the training shards and their verified
license notices.

[Routing qualification and Stage17 preflight](sibling-routing-observed.json)
