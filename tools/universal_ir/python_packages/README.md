# Python packages to shared IR

The training project is wcwidth 0.1.7. Its four Python modules include the
package entry, the width algorithm, and both upstream Unicode lookup tables.
The Python AST lowering emits ordinary lm.pseudo/1 operations through the
existing compiler. The target artifact keeps the original module names and
contains no Python interpreter. Python serves only as the native oracle.
The bounded frontend covers this package's sibling imports, exact integral
arithmetic in scope, Unicode code points and slices, and control flow.

The training artifact passed 46 authored calls across eight test groups.
The encoder and Apply rows share the published artifact and the authored
Japanese phrase observation. Seven other groups remain concealed from both
training prompts. Omitting any of the four files fails verification.
Replacing the East Asian width data with a valid lookup table that returns
the wrong widths also fails even though the altered package remains runnable.

The independent development root is durationpy. Its two upstream modules
have 83 authored calls across 15 groups. The checked package-specific
lowering keeps the upstream units and represents Python timedelta at the
JSON boundary with normalized day, second and microsecond fields. Tests
cover large and signed durations, fractional precision, formatting and
reported errors. Development files, examples and notices have separate
outputs and do not enter the training registry. Both packages have pure
computation APIs in this panel. The recorded final filesystem is empty.

Use the pinned revisions in `course.py` to materialize the upstream Git
objects, then build the release.

```bash
mkdir -p runs/python-package-ir/upstream
git init -q runs/python-package-ir/upstream/wcwidth
git -C runs/python-package-ir/upstream/wcwidth fetch --depth 1 https://github.com/jquast/wcwidth c71459ea91af86f3bbcdac2c8ed5e7773da2d848
git init -q runs/python-package-ir/upstream/durationpy
git -C runs/python-package-ir/upstream/durationpy fetch --depth 1 https://github.com/icholy/durationpy 98eb26b1d33747a0a119c277fbb9d6124b7f3e45
nice -n 19 ionice -c3 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv-tinker/bin/python tools/universal_ir/python_packages/course.py
```

The registry lists only the interactive task, reference trajectory, encoder
and Apply training shards. The split-specific stores carry the exact
published artifacts and notices. [Qualification and trainer preflight](observed.json)
