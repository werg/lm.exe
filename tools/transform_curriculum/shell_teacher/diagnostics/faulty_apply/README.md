# Native Apply pairs for the archived mawk and Mustache ports

`public-inputs.json.gz` preserves the recorded final artifact trees, pinned public train
fixtures and publication notices for two Inkling shell campaign sessions and their
qualified Sol counterparts. All four artifacts are model-derived ports of the pinned
OSS workloads. The archive identifies the upstream repositories and revisions and
preserves the historical session and qualification identities. It omits concealed
fixtures, session transcripts, model turns and private verifier inputs.

| Workload | Public fixture | Paired observation |
| --- | --- | --- |
| C port of mawk's `ct_length.awk` | `examples/ct_length.awk` | Both exit 0. Only stdout differs. |
| C port of mawk's `ct_length.awk` | `examples/eatc.awk` | Both exit 0 with identical streams and final world. |
| Ruby port of mustache.js | Six train cases from mustache/spec | Inkling exits 1 with `NameError` and leaves the input files intact. Sol exits 0 and writes all six results. |

From the repository root, render and verify the train-only export locally with the
cached Inkling tokenizer, bubblewrap, a static C toolchain and Ruby 3.4.13 from Nix.

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=training \
  .venv-tinker/bin/python tools/transform_curriculum/shell_teacher/diagnostics/faulty_apply/collect.py
```

The producer restores the authenticated artifact trees, runs each pair twice in fresh
sandboxes and checks the corrected artifacts against the original public oracles.
The prompt supplies each implementation and its fixture. The answer records exact UTF-8
streams, the exit code, the Ruby exception class when applicable, and every final path,
file content and permission mode under `/world`. The process environment is cleared by
the CLI sandbox before its fixed defaults and any case overrides are set. The export
excludes execution time, machine-local paths and filesystem metadata outside this
observation. The pinned Ruby version preserves the exact exception diagnostic format.

The Stage 17 verifier accepts each artifact's measured result, accepts the substituted
answer on the agreement pair, and rejects it on both disagreement pairs. It also
rejects a changed exit code and, when there is a world file, a changed file body.
The producer checks that each row has a supervised target within the 24,576-token budget.

The command writes `apply-train.jsonl`, `apply-report.json`, `registry.json` and
the digested notice files to `runs/faulty-apply`. The checked-in `observed.json` records
the corresponding run. With the original local sessions and fixture repositories
available, `--capture` also reconstructs the pinned input archive.

## Graduated Apply and repository-held panel

`curriculum.py` replays the six archived rows and adds public inputs for three
upstream fix commits. It compares each fix with its direct Git parent. Each
version runs twice on a fresh isolated filesystem. The collector checks the
corrected result against the public upstream assertions and records the exact
native streams, exit status, exception class, file content, and permissions.

| Split | Program and public evidence | Fixture pairs | Native observations |
| --- | --- | ---: | --- |
| Train | Archived mawk and Mustache ports | 3 | Successful stdout divergence, agreement, and a Ruby `NameError` followed by a successful file-producing execution on the corrected port |
| Train | [python-dotenv set_key round-trip fix](https://github.com/theskumar/python-dotenv/commit/f7b18d9c72d1abcc2ad4023424b84f5bee30d266) | 4 | Three pairs differ in the written `.env` bytes at exit zero and one agrees |
| Repository-held | [docformatter summary wrapping fix](https://github.com/PyCQA/docformatter/commit/671c85f71643304dfeb7ae79c264c4f01c226181) | 3 | Two pairs differ in the formatted file at exit zero and one agrees |
| Repository-held | [pyjson5 CLI parse-error fix](https://github.com/dpranke/pyjson5/commit/b2429e618bacb6fc7886244c89ae1066ec5f0437) | 5 | Three exit-one pairs differ in stderr and whether the `ValueError` is uncaught. Two valid-input pairs agree |

Each pair has status, filesystem delta, and complete views. Status asks for exit
and uncaught exception class. Delta adds exactly the changed relative paths and
uses `null` for a removed node. The verifier applies the delta to the initial
snapshot and compares the resulting paths, node kinds, modes, and UTF-8 bytes
with the captured native final world. Complete also includes exact streams and
all final nodes, including unchanged inputs. A status view can agree where a
filesystem or full view diverges. The six existing complete answers remain in
`runs/faulty-apply/apply-train.jsonl`. The curriculum shard adds their two narrower
views and all three views for the new train pairs.

The dotenv cases run the module CLI over the public API test fixtures. The
collector uses docformatter's public fixture bodies and wrapping flags with its
native `--in-place` option, then derives the expected file contents from the
upstream unified diffs. The docformatter sandbox uses CPython 3.12.6 for `lib2to3`
and suppresses its deprecation warning through a declared environment override.
For pyjson5, native replay loads the exact upstream generated parser. To fit the
model context, the prompt shows the unchanged upstream grammar and the generated
parser's helpers in place of its expanded productions. The complete `json5/tool.py`
shows each version's exception handling. The rows pin the executed source bundle
and model-visible source separately. The receipt confirms that the two prompts
for each divergent pair differ.

Run from the repository root with the archived replay prerequisites, system
CPython with the distribution package for Click 8.1.8, the Nix CPython 3.12.6
closure, and the cached
Inkling renderer. The producer clones upstream repos into `--upstreams` if they
are missing and uses only the listed pinned Git revisions. Every installed
Click Python module must match the pinned upstream tag, byte for byte.

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=training \
  .venv-tinker/bin/python tools/transform_curriculum/shell_teacher/diagnostics/faulty_apply/curriculum.py
```

The producer writes 36 training rows and 48 held rows under
`runs/faulty-apply-curriculum`. The registry exposes only the training shard to
the canonical course. `apply-held-requests.jsonl` has opaque IDs and user prompts
for evaluation. Its paired answers and grouping metadata are in `apply-held.jsonl`.
The report records source and notice pins, native checks, prompt and answer
hashes, and any skipped pairs or projects.

To score model output, pass a JSONL file with an `id` and a `prediction` string
containing the model's raw answer. The scorer reports correctness per row and
whether both members passed for each pair and view. It groups by split,
repository, view, full-observation relation and view-specific relation. A
missing prediction fails its row. The success/unchanged baseline predicts exit
zero, no exception, empty streams, and an unchanged world wherever the view
asks for those fields. Swapping the measured partner's answer is an
oracle-access verifier control for whether the view can distinguish the pair.

```bash
PYTHONPATH=training python3 tools/transform_curriculum/shell_teacher/diagnostics/faulty_apply/score.py \
  runs/faulty-apply-curriculum/apply-held.jsonl --predictions model-outputs.jsonl
```
