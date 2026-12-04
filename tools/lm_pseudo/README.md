# Executable CommonJS pseudocode

`lm.pseudo/1` is a JSON instruction tree for a bounded JavaScript subset. The compiler lowers CommonJS source with Acorn. The runtime interprets the tree, resolves dependencies from an explicit module map and caches CommonJS initialization. Native packages execute through Node's ordinary CommonJS loader as an independent oracle. The corpus launches both engines in separate Bubblewrap namespaces with fresh temporary filesystems, a cleared environment, disabled networking, runtime and output limits, and read-only mounts for the Node runtime and trusted worker. The interpreter alone does not provide a security boundary.

The subset covers closures, hoisted function and var declarations, block-scoped let and const, destructuring, default parameters, object spread, regular expressions, synchronous calls, callback and Promise APIs, try/catch, while loops and for loops with var. Unsupported syntax fails during lowering. The checked cases do not establish JavaScript-wide equivalence. The native oracle and interpreted worker use the installed Linux Node version, recorded in the verification report. The interpreter supplies selected Node builtins directly to the IR. The existing text-only `tools/ast-to-pseudocode.mjs` uses a different representation.

## Verified workloads

| Workload | Split | Modules | Scenarios | Observations |
| --- | --- | ---: | ---: | --- |
| is-odd with is-number | Train | 2 | 21 | Coercion, numeric bounds, booleans and error names/messages |
| jsonfile with universalify | Train | 2 | 6 | JSON returns, errors, byte-exact file contents and final modes through sync, callback and Promise APIs |
| strip-json-comments | Train | 1 | 4 | Comment stripping, escaped quotes, line endings and whitespace handling |
| is-plain-object with isobject | Train | 2 | 2 | Object and primitive classification and altered constructors |
| find-up with path-exists and pinkie-promise | Dev | 3 | 3 | Real filesystem ancestor discovery, misses, absolute paths and directory markers through sync and Promise APIs |
| mkdirp | Dev | 7 | 9 | Repeated and recursive directory creation, modes, non-directory collisions, async paths, environment-selected dispatch and invalid inputs |

[Provenance](provenance.json) identifies immutable upstream revisions. Each vendored package includes its license. Node provides the native Promise in the supported runtime, so the fallback dependency `pinkie` is never loaded. The `jsonfile` scenarios adapt upstream cases for line endings, bad JSON and sync error handling. The `mkdirp` scenarios adapt upstream repeat, native/manual and version-gate checks, and observe full filesystem trees across downstream calls.

## Reproduce the corpus and grade candidates

```bash
node --test tools/lm_pseudo/core.test.mjs
node tools/lm_pseudo/corpus.mjs export runs/lm-pseudo
node tools/lm_pseudo/corpus.mjs grade mkdirp:lower:mkdirp/lib/use-native.js candidate.json
```

The exporter checks each scenario against untouched vendored sources and checks both the generic VM and the VM with its guarded numeric remainder route enabled. It logs workload failures and keeps independently verified workloads. It writes conversational JSONL with assistant targets only in the training split, together with a verification report containing source and output digests, branch and call counts, and rejected controls. Fresh isolated Node runs regenerate the oracle for grading. A model-produced module replaces that module alone in its native caller's verified IR graph. A candidate passes only if its replacement is reached and all reached scenarios match. Apply grading requires all flat returns, errors and final filesystem entries, including mode and content.

The specializer folds pure immutable initializers inside the original `mkdirp` dispatch module under an explicit static Node version and leaves filesystem bindings dynamic. It reads IR and does not instantiate guest code during specialization. The native oracle matched both specialization profiles. The compact JSON representation of this module dropped from 3,645 bytes to 2,166 bytes for the current version and 1,715 bytes for the legacy version. The current module run covered seven scenarios and the legacy module run covered two. The grader rejects the generic module for size and the wrong-profile residual for observed behavior. These byte measurements are specific to this residualized module. The full IR is larger than the original source. Runtime speedup and self-application were not measured.

## Tier3C control samples

Two initial live samples used the passing Tier3C checkpoint and one sealed held-out source-to-pseudo row for `mkdirp/lib/use-native.js`. The two requests hit their generation caps at 4,096 and 8,192 tokens. The first emitted a truncated JSON answer and the second emitted no visible answer. Both failed strict JSON grading. Request metadata, candidates and grades are under `runs/lm-pseudo/tier3c/`.

## Stage17 specialist warmup

Run with a configured Tinker credential and the repository training environment.

```bash
.venv-tinker/bin/python tools/train-operator-pilot.py training/configs/inkling-v17-operator-pseudo.json
```

The operator pilot reruns native verification and checks byte equality with the archived corpus before training. It freezes eleven training rows from four project families and keeps the model's evaluation prompts for the two dev families outside the training file. The matched panel runs two TranslatePseudo module replacements, one `find-up` ApplyPseudo task, two `mkdirp` ApplyPseudo tasks on the same seven current-version scenarios using generic and residual IR, and one legacy dispatch specialization task. The translation and specialization tasks execute the emitted artifacts in the held-out caller. The application tasks grade predicted calls and final worlds using fresh independent native runs.

The full JSON trees total 86,552 bytes versus 15,595 bytes of source across these six workloads. The matched `mkdirp` ApplyPseudo prompts occupy 22,552 tokens with generic IR and 21,721 tokens with the reference residual. Both baseline application requests hit the same 8,192-token completion cap.

The frozen Tier3C control passed 0 of 6 jobs. Four completions hit the cap and emitted no valid answer. Of the two translation replies that completed, one emitted invalid JSON and one produced an IR the executor rejected. The [matched protocol](../../runs/inkling-v17-operator-pseudo/protocol.json) and [baseline grades](../../runs/inkling-v17-operator-pseudo/before/report.json) preserve the exact evaluation boundary.

Tinker has registered the specialist run and is pausing model creation because the concurrent training-client limit is in effect. The latest recorded check found no learner steps and no saved training or sampler checkpoint. The baseline protocol and input data remain available while the original client waits. [Queue observation](../../runs/inkling-v17-operator-pseudo/queue-observation.json)

## Stage17 specialist pilot

On the frozen corpus, the four-step pilot trained on all 11 verified public rows per step. The training loss fell from 207.78116 to 188.69882. On the same six sealed prompts, the gated checkpoint passed 0 of 6 jobs and the specialist passed 1 of 6. The specialist's legacy mkdirp artifact passed both native continuation checks and reduced 3,645 bytes of IR to 891. TranslatePseudo stayed at 0 of 2. ApplyPseudo, including specialized reuse, stayed at 0 of 3.

Each evaluation used 54,221 prompt tokens. Gated completion used 46,168 tokens and specialist completion used 46,792. The dated report contains the exact checkpoint IDs, input digests, training metrics and independent grading failures. The separate dotenv cohort did not enter this pilot.

[Matched evaluation](../../runs/inkling-v17-operator-pseudo/comparison.json) · [Final checkpoints](../../runs/inkling-v17-operator-pseudo/summary.json)

Classic `for` loops with `let` create new bindings for each iteration, including the first after initialization. The `switch` instruction has a discriminant and an ordered array of cases. Each case has a test (null for default) and a statement list called body. Clause tests share the switch's lexical scope and stop at the first strict match. Execution falls through later bodies until an abrupt completion. `sequence` evaluates its values left to right and returns the last value. `doWhile` executes the body before its test. These instructions can use named objects in both shared-IR text and positional modules. Compound assignments evaluate the left reference once. Logical assignments conditionally skip the right side and the write.
