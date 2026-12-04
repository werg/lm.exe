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
