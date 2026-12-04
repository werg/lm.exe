# Whole-package Open Location Code translations

The curriculum covers all 30 directed translations among the C, C++, Go, JavaScript,
Python and Ruby runtime packages in Google's pinned Open Location Code repository.
The learner starts with the complete source implementation and a TSV adapter,
writes into a fresh target tree, and submits a standalone executable. Each
direction has a matched full-source, single-response reference. Six directions
also have file-by-file reference demonstrations. Six additional repair tasks
start with the other implementation and expose a genuine behavioral difference.
These packages share one upstream project. The references come from upstream
code and verified source-based edits. [Upstream](https://github.com/google/open-location-code/tree/83986da0156bbf51fba33d0327d8ca4b7f955c89)

The 777 distinct authored requests cover 302 encodings, 416 decodings, 25
validity checks, 15 shortenings and 19 recoveries. Every native implementation
ran twice on every request. Decoding compares the integer coordinates of the
actual cell boundaries in the finest native latitude and longitude grid units.
Outputs, exit status, stderr and the complete final filesystem must match the
source. The Ruby implementation multiplies by two scale factors in succession.
The other five implementations multiply by their product. The order changes the
result on 17 inputs. The ten directions involving Ruby retain all these cases
and reproduce the source's operation order. The receipt also records where the
source's floating-point encoding differs from the upstream CSV expectation.
[Translation receipts](observed.json)

The evaluation uses the coordinates for 312 entries in the independent IANA
timezone table. The evaluator preserves that table's latitude and longitude
resolution. An order-sensitive control reverses a native input batch while
retaining its expected output. The held JSONL stays outside the training
registry. [Timezone data](https://github.com/eggert/tz/blob/115529ec750b60d9e1f29212f1cb9b842c83ef82/zone1970.tab)

From the repository root, regenerate the training shards and the separate held
rows with the pinned sources, native compilers and installed production runtimes.

```sh
PYTHONPATH=training .venv-tinker/bin/python tools/transform_curriculum/location_code/course.py
PYTHONPATH=training .venv-tinker/bin/python tools/transform_curriculum/location_code/held.py
```

The training registry lives under `runs/location-code-ports/release/`. Native
observation receipts and accepted route checkpoints remain outside the
trainer-visible workspace. The collector resumes individual completed routes.
