# Cat’s Eye authored native guest suites

This collector pins standalone language distributions from the Cat’s Eye
catalogue and extracts stock Falderal program, input, and expected-output
blocks from their upstream documentation. Each accepted fixture executes
twice in fresh network-isolated worlds. The recorded answer includes exit
status, exact stdout and stderr, and the final working directory. Workloads
using an upstream bounded prefix observer keep that boundary in the task
and receipt. Compilation uses a single host worker.

Whole repositories define development versus training. Within a language,
two authored programs with different observations supply public support.
The remaining query programs have distinct source digests from both supports.
Only training shards and their notices enter the release registry. The held
Exanoke project has its own output. No optimizer or model sampler is used.

The collector checks labels against the pinned Hakerh400 manifest, the
bangyen source archive, and the PLE receipt before qualification. The
first frozen stage is deliberately limited to the four distributions
actually replayed successfully. Catalogue leads, skipped dialects and
unavailable builds add no labels.

Populate `runs/catseye-breadth/sources/<name>` from the exact revisions in
[pins.json](pins.json). Use the existing host toolchain and bounded runner.

```bash
nice -n 19 ionice -c3 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=training \
  .venv-tinker/bin/python tools/polyglot_farm/breadth/catseye/collect.py --limit 12 \
  --only ALPACA Castile Exanoke Nhohnhehr
```

Per-case receipts preserve independently confirmed outcomes across retries.
Pass `--cached-only --skip-render` to materialize those receipts without
compiling or executing guests during host pressure.

## Expanded verified release

The expanded release qualifies 15 standalone language projects on 157
authored fixtures, with 156 distinct guest programs by language and source
digest. Ten training repositories yield 85 supervised queries. Five
independent development repositories yield 42 queries. The Stage17
renderer accepted all 85 training rows at a maximum of 1,021 context tokens
and each corrupted observation failed its normal grader. GraNoLa/M remains
outside the qualified count.

To regenerate the expanded release use the same command with
`--out runs/catseye-breadth/expanded` and omit `--only`. The current GHC
build uses the installed GMP runtime ABI through a private build-directory
linker alias. It does not install a system package. The expanded registry
supersedes the preliminary native-only inventory. The frozen receipts
retain both historical qualification scopes.

[Expanded evidence](expanded-observed.json) · [Initial native evidence](observed.json)
