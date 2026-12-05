# Stage 5 operator portfolio and promotion ledger

Run from the repository root:

```bash
.venv-tinker/bin/python tools/operator_portfolio/ledger.py --output runs/operator-portfolio
```

The command writes three fingerprinted reports. `coverage.json` inventories
source manifests and splits and deduplicates upstream lineages within each
coverage cell. `promotion.json` reports checkpoint-bound gate decisions.
`curriculum.json` records the four isolated specialists, typed teacher
selectors, audited training references and the missing consolidation inputs.
Use `--require promotion` or `--require sealed` for a nonzero exit when that
decision is blocked.

The policy implements §6.2 of the [program transformation curriculum](../../docs/program-transformation-curriculum.md).
It reruns the existing RL canary evidence checks and applies the Stage 5
retention floor of 83%, frontier floor of 50%, numerical floor of 13 of 21,
and complete 92-task numerical evidence. Empty thinking, truncation and
loops retain the 5%, 25% and 12% ceilings. AlienLangBench remains
informational. Independent two-step and autonomous numerical evaluation,
Wave 41 navigation and hidden edit/build/test, clean-room transpilation and
pseudocode, HyperPolyglot-50 and the full Futamura chain need their own
native scored cases. The full 50-task RealPolyglot panel and sealed
HyperPolyglot families are required for the sealed decision.

Reference executions, developmental model samples and grammar structure have
separate evidence labels. The native farm archive supplies its 33 verified
language suites and their underlying pins. The operational jq entry covers
242 training and 444 blind examples checked against native JSON stream
semantics. That entry measures semantic Apply. Interpreter synthesis has
its own evidence sources. Compact v2 package and Kaitai routes and the
positional gettext routes are the registered training references. Their
expanded predecessor files are recorded as matching parent tasks by ID,
split and upstream identity, and do not increase the coverage counts.
Coverage cells retain unknown dimensions as null and report repository
reuse across existing splits.

## Frozen panel inputs

Pass the candidate's legacy canary with `--candidate-gate`. The current
Tier3C canary provides the default historical input. Expanded scoring uses
`--frozen-plan` and `--panel-results`. The policy declares required panels
and metric names. Where the curriculum supplies no numeric cutoff, the
frozen plan must supply that cutoff before model evaluation.

The frozen plan uses schema `lm.exe/operator-frozen-plan/1` and a timezone-aware
`frozen_at` timestamp. Its `lineages` map records `repo`, `revision`,
`lineage_group` and `partition` for each ID. HyperPolyglot requires
`guest_language` and `language_family`, with 50 languages split among the
development, promotion and sealed panels. Each `panels` entry contains a
fixed partition, a `cases` map with lineage, input and verifier SHA-256
digests, and `checks` with reducer, operator and numeric threshold. Cases
in P7 additionally identify their repository size band. P1 full and P6
declare the datasets named in the policy.

Each result file is named after its panel. It supplies the same checkpoint,
model, partition and frozen plan digest, an `evaluated_at` timestamp and
`evidence: native_model`. Its cases reproduce the frozen IDs, lineages and
digests, carry graded numeric metrics, and reference relative native
execution receipts by path and digest. A receipt ties its native metrics
to the exact case, input, verifier and checkpoint. The ledger reads the
receipts and reduces the per-case metrics itself. Missing, invalid or
cross-partition evidence stays unscored.

## Consolidation inputs

A runnable config requires an explicit `--stage4-gate`, `--frozen-plan`,
`--specialist-results` and `--curriculum-inputs`. For each of the four
specialists, the results directory contains paired Phase A and Phase B
trainer summaries and their saved configs, plus matched `base.json`,
`stage4.json` and `specialist.json` panel reports and their native receipts.
The frozen specialist panel declares a comparison metric and minimum gain.
Both baseline arms use the same frozen cases and renderer-independent
grading evidence as the specialist.

The consolidation-input manifest uses schema
`lm.exe/operator-consolidation-inputs/1` and the frozen plan digest. It lists
pinned train-only JSONL pools for Bridge, visual, Base-agentic and best-of-run
replay from each of the four qualified specialists. Best-of-run evidence
names the qualified sampler and the existing optimum-trajectory filter.
The builder checks actual source pins, split and frozen lineage overlap.
The emitted configuration uses the gated Stage 4 weights and sampler for
training and the KL reference, requires all four exact typed source
selectors, and uses 50 consolidation steps by default within the plan's
40–60 range. `--emit-config` writes a content-addressed trainer config only
when every input qualifies. The ledger never starts training.

## Current receipt

In the December 4 inventory, 158 manifests yielded 2,111 cells. The source
counts include 348 native-reference, two native semantic-Apply, 398 native
structural-query and 409 structural acquisition repository lineages.
These categories can overlap. Tier3C satisfies the documented core checks.
Expanded reports and specialist qualification receipts remain unscored,
so the promotion, sealed and consolidation decisions are all blocked.

## Registered specialist inputs

The regular Stage17B trainer accepts the configuration field `operator_course_specialist`. Its values are `transpile`, `pseudo`, `interpreter` and `specialize`. It loads that specialist's public datasets into the corresponding interactive, single-turn and likelihood pools alongside the other sources in the chosen configuration. Each reference carries a required file digest. The trainer checks it before reading rows. The Stage 5 consolidation builder also attaches the digests after checking the frozen evaluation lineages and teacher evidence. A permitted pilot, a proposed specialist recipe and a promoted main checkpoint therefore have separate records. [Trainer source map](specialist-inputs.json) · [Local input verification](course-observed.json)

The staged warm-up uses 51 matched native cases to move from return values to sparse filesystem effects and complete observations. Its final phase retains those complete observations and adds 11 linked compile, encode and Apply rows. All four phases passed both the SFT and the RL/OPSD trainer dry runs from a clean restore. [Warm-up recipe and evidence](attainability/README.md)

The [portable data bundle](data/README.md) contains the registered source files, their recovery dependencies and upstream notices. From a clean checkout, restore the corpus before loading a recipe.

```bash
python3 tools/operator_portfolio/data_bundle.py verify --policy tools/operator_portfolio/portfolio.json
python3 tools/operator_portfolio/data_bundle.py restore --runs runs
```

The translation pool adds seven verified whole-workload tasks from JSON Patch, CSV, and YAML. Its seven demonstrations include two complete upstream reference trajectories and five prefixes of fully verified references that fit the training context. The pseudocode pool includes 17 npm-derived and 21 dependency-disjoint signed-distribution whole-package tasks, a shared-IR Apply course for OpenType font residuals, and one independently graded public execution example using the component returned by the teacher for the pinned jsonfile package. That component reproduces the provided body. The specialization pool includes archive-backed HVAR tasks and 239 schema-specialization examples verified against the pinned native suite and Ajv. The native execution pool adds 6,933 source and 5,320 shared-IR Test262 renderings, 3,299 independently verified portable PHP tasks, and 36 native tasks spanning 21 guest profiles. The portable PLE projection excludes the reserved Uiua case. Test262 source and IR candidates can share the same upstream program. The document pool adds 960 Markdown tasks checked against canonical HTML trees from five independent fixture projects. The accessibility pool adds 2,334 Braille projection tasks across 36 table-family labels. The Markdown project holdout and Braille table-family holdout remain in evaluation. The interpreter pool includes one model-generated jq component trajectory with exact upstream public and held-out verification.

The shared-vocabulary course has 82 matched encoder and executor examples from 79 pinned package projects. Both roles use their production likelihood loaders and share native input and output evidence. The release contains 164 role rows. The canonical recipe samples 81 encoder artifacts and all 82 executor worlds. The previous 68 pairs retain their exact bytes. The latest 14 package roots qualified against authored native fixtures and use named control instructions where the compiled source requires them. Four native-verified Markdown-to-C tasks exercise native grading of whole Python, Ruby, and TypeScript source workspaces. Pulldown is held out as a transpilation implementation. Its fixtures also appear in the interpreter curriculum. The five private development documents are byte-disjoint from the interpreter training documents.

The CSV writing pilot preserves two public views of one semantically verified artifact. The core likelihood mix keeps the incremental view through deterministic task-and-artifact deduplication. The one-shot view stays in the materialized corpus for matched experiments. The ordinary-shell record was replayed on read-only pinned source with the austere repository tools. Both views passed the public and private CSV Spectrum cases. The public transcripts omit the private fixture payloads. The CSV repair view starts from a genuine sampled student prefix. Its eight student actions are excluded from the loss and four archived shell continuation actions are supervised. The view reuses the already counted source program and runnable artifact. The libyaml suffix starts from a genuine nonempty student checkpoint with a pinned Go YAML dependency explicitly supplied. It teaches dependency integration, repository editing, and test-driven continuation. The accepted artifact passed two public and four concealed native cases.

A blind ordinary-shell Codex teacher ported the pinned Starcounter-Jack JSON Patch workload from JavaScript to Go. The sealed artifact passed four public and 36 concealed fixtures. The archive retains the incremental and one-shot views of the same artifact. The transpilation likelihood recipe selects the incremental view through task-and-artifact deduplication. The workload and its upstream projects were already represented. [Teacher receipt](../transform_curriculum/shell_teacher/diagnostics/json-patch-pilot.json)

Two API repair tasks exercise the behavior of omitted arguments, explicit nulls, and falsy values. Each supplies a read-only Python caller and a faulty port. The likelihood pool teaches the repair after three masked student actions. The visual-loop pool lets the student test, edit, retest, and submit its own tree to the same native grader. Together the tasks cover 94 calls. [Repair rows and interactive replay](../transform_curriculum/shell_teacher/diagnostics/api_repair/README.md)

Seven further ordinary-shell Codex ports passed native replay across 36 public and 135 concealed batches. The tasks cover Mustache renderers, AWK, TOML, zlib, and JSON Patch. The archive retains the original demonstrations and one-shot views. The transpilation likelihood recipe selects the bounded demonstrations for all seven artifacts. [Bounded projections and sampled-prefix repair](../transform_curriculum/shell_teacher/diagnostics/bounded_ports/README.md) The new views use upstream projects already represented in the course. [Verified cohort](../transform_curriculum/shell_teacher/diagnostics/ordinary_ports/observed.json)

A separate JSON Patch repair starts from an unfinished Inkling workspace. The loss mask excludes four sampled student actions, and the likelihood recipe supervises two verified teacher actions. The repaired Go artifact passed four public and 36 concealed fixtures. The interpreter recipe also corrects the mask on six failed-prefix actions across three existing repair rows. [Shell repair evidence](../transform_curriculum/shell_teacher/diagnostics/inkling_shell_repair/observed.json) · [Interpreter repair evidence](../polyglot_farm/breadth/guest_encoder_worlds/observed.json)

Native source-level additions include 18 CUE CLI fixtures, 72 Futhark inputs qualified by the interpreter and compiled C, five Koka effect and specialization fixtures, and ten Thue rewrite observations. The published guest expansion adds 30 verified rows for 29 programs across 15 previously unrepresented language labels. They share one pinned fixture and implementation project. A fresh replay of the standalone capsule reproduced the registered train shard and its receipt byte for byte. Reproduce that historical admission with the collector and 107-label baseline at commit `608bb03`; the current breadth audit includes the 15 additions. The specialization pool also includes four native-verified Larceny F1 residual references. Transpilation adds the 27 non-overlapping directed workspaces from the 34-route corpus. The 19 YAML and four Fastq reference windows teach reconstruction of two previously qualified parent artifacts. Six further bidirectional unified-diff port tasks exercise Python, Go and JavaScript implementations on identical native Git-verified filesystem outcomes.

The package IR pool adds 19 signed-source root workspaces and one downstream dependency objective derived from six native calls between two of those roots. The latter is a separate task view of existing lineages. The configuration pool adds 11 complete-state Augeas edits verified by systemd on three pinned projects. The five Podman units remain project-held-out. The interpreter adds 12 Lua scalar Apply observations replayed from three weval-specialized WASM targets. A separate utility cohort adds 92 Toybox-authored cases over 14 applets where pinned BusyBox and uutils agree on the result, including one case with an observed filesystem write. The large-package course adds the whole 313-module date-fns and 115-module Remeda closures. Their exact targets and parallel behavior passed 1,098 upstream test observations. The paged Apply warmup adds 376 action targets over 35 public call episodes. The specialist selects 160 targets balanced by operation, keeping all 35 submissions and all 35 initial searches. The R6RS course adds 134 authored Scheme programs from 11 upstream Redex suites. Deterministic selection caps that source at 32 rows to balance the cost of the full operational-model prompt. The archive retains all verified cases.

The EditorConfig course adds seven repository translation tasks and 14 one-shot and incremental reference views. Its consumer panel compares pinned implementations on 19 downstream repositories. A blind ordinary-shell port contributes two verified views of one artifact that passed one public and 45 concealed fixtures. The new shared-IR cohorts add paired cross-file encoder and executor tasks and sibling-export routing. Native execution checks distinguish the pivoted route by its return, ordered calls and final filesystem state.

The guest suite adds 1,073 verified native rows from Lox, Luau, Starlark and Wren. The Lox expression course separately supplies two interpreter-producing likelihood demonstrations and 76 executable single-turn Apply cases. The effectful specialization shard adds 50 scaffold rows and five shared-IR rows. Its Compile target emits an actual module, and the grader compares its deferred filesystem effects and caller-owned tape on additional native worlds. [Effectful course and controls](../futamura/effect-course.md)

The independent language tranche adds 133 training rows for Elvish, Teal, PARI/GP and GAP, from 212 native checks that included 78 authored negative controls. Seven Elvish cases changed filesystem state. The Python package cohort adds four training views of one pinned wcwidth package. All four source modules are represented, and its executable IR matches 46 authored calls across eight fixtures. The independently held durationpy package matches 83 authored calls across 15 fixtures. The portable training bundle leaves the held package and its fixtures outside its inputs. [Native language evidence](../polyglot_farm/breadth/independent/README.md) · [Python package evidence](../universal_ir/python_packages/README.md)

The paired guest course adds 14 Encode and 94 Apply rows across seven native-verified families. The paired JSON Logic and CertLogic course adds four Encode and 314 Apply rows from 116 authored workloads. Its independent held native contrast distinguishes the two dialects when the condition is an empty object. The JavaScript interpreter suite adds 147 rows, including 28 interactive repository tasks, 28 supervised Encode views and 91 exact Apply cases. Its 52 language witnesses and 212 native cases come from one pinned upstream suite. The shared starter omits all 86 protected implementation files across the training tasks and all 23 across seven held packages. Student contexts stay within 21,237 tokens in the production renderer. The sampled package handoff adds one Encode and one Apply row tied to the exact model-produced package, which passed native and concealed verification on its qualified task.

The SQLite application port adds four interactive translation tasks and two views of a shell-written target. The port passed 46 native training worlds and eight project-held worlds after a WAL-state repair. Removing any one of its five required modules fails the paired control. The frozen GNU M4 course adds nine rows over M4sugar and M4sh, with native shell filesystem effects and a runnable wrong-guest control. [Paired guest course](../polyglot_farm/breadth/encoder_campaign/README.md) · [SQLite verification](../transform_curriculum/sqlite_diffable/observed.json) · [Frozen M4 evidence](../futamura/m4_frozen/README.md)

The Cat’s Eye Falderal cohort adds 85 native-verified single-turn Apply rows across ten upstream projects. Five other project roots remain development-only. A whole-interpreter course adds 12 Write, Encode and Apply rows for the ALPACA and Castile projects already represented in that cohort. Their executable Python closures contain ten and eighteen upstream modules. The restored Apply capsule contains those two artifacts. The independently held Exanoke and Xoomonk artifacts use a separate capsule. [Cat’s Eye fixtures and host replay](../polyglot_farm/breadth/catseye/README.md)

Five native Mustache implementations replay 169 authored template and data pairs from the Mustache specification and Mustache.js repositories. The shared course adds 16 interactive repository translations and 22 dialect Apply cases whose results differ across implementations. Source-faithful whole and renderer-repair tasks add two further interactive examples.

The blind Chevron-to-JavaScript port adds two shell-teacher views of one verified artifact. The native replay covers 16 public and 114 concealed training queries, and the same artifact passes all 39 queries from a held project. Removing any one of the three renderer modules fails the paired control.

The Hogan F1 course compiles pinned Mustache templates into executable residuals that render dynamic data and preserve output files. It adds eight interactive specialization tasks and eight native-compiler demonstrations. The native panel verifies 13 targets across 30 worlds, with five targets held out, and rejects all 13 wrong-residual substitutions. Two paired measurements reduced deployed size from about 33 KB to 20 KB and earned zero speed bonus. [Hogan F1 evidence](../transform_curriculum/mustache/f1-observed.json)

The Jed Gettext course adds five interactive tasks and five native demonstrations for specializing plural selection. Direct specialization, the generated compiler and the compiler produced by the compiler generator emitted matching residuals for all ten pinned catalogs. The training tasks use Django catalogs. Four dynamic Git catalogs supply project-held evaluation. [Jed replay and course](../futamura/lm_mix/gettext/README.md)

The opt-in free-pseudocode pool has a separate portable release and inventory entry. Its 80 objectives across 79 pinned root projects and 754 concealed native verifier worlds are available to the gated two-executor phase. The regular specialist recipe uses the shared-vocabulary course.

The Python I/O package expansion covers three iniconfig modules and two Tomli-W modules. It adds two repository tasks, two encoder targets, two verified action traces and 12 artifact-conditioned Apply examples. Two initial INI files are read in fresh worlds, while the TOML writer creates an output file whose final bytes and mode are checked. The CPython workload ports cover in-place file editing and file comparison in separate multi-file targets. URI Template Apply uses a 128-row cap balanced across fixture families and host and pseudocode artifact forms. The archive retains all 1,434 Apply rows and both encoder targets. [Course evidence](../../docs/operator-training-course-review.md)

Large prerequisite sources carry explicit `max_rows` budgets in the specialist recipe. The ordinary trainer uses seeded round-robin sampling over the declared source domains and prompt-size bands or font and Braille table families. The Test262 source and IR draws share one exclusion set keyed by upstream revision and program digest. The font Apply draw selects at most one rendering per residual. The bundle preserves the complete verified train-only files. The course receipt records both counts, the actual per-pool composition, and reproducible selection digests.

Run the local audit from the repository root with the usual training environment. It checks the required rows and upstream pins, opens every repository episode, checks each single-answer oracle against positive and negative controls and renders the supervised examples with the production loss mask. It also records the number of source repositories represented across the four specialists. Model sampling and weight updates are separate operations.

```bash
.venv-tinker/bin/python tools/operator_portfolio/course.py
```

To audit an individual specialist through the trainer, set `operator_course_specialist` in a scratch copy of its intended recipe and pass the copy to `python -m tinker_js.stage17b_unified_rl --dry-run --config …` with `PYTHONPATH=training`. Task sampling budgets come from that recipe. The checked-in source map leaves learning rates, starting checkpoints, replay and step counts to the training course.

Regenerate both registered input files after changing a source or a supplier's native evidence, then rerun the four dry runs. Alternative renderings, different scaffolds and speed-reward variants can share underlying programs. Counts in the course receipt refer to training tasks and identify the upstream projects. The native breadth audit records executable source-language witnesses separately from package leads. The [prospective holdout registry](hyperpolyglot/README.md) applies language aliases, family labels and project attributions to packing and consolidation. Its native qualification and private Apply packets remain outside training. The interpreter pool includes 228 SQL execution prerequisites with strict result and state verification. A separate set of 180 DuckDB-authored development cases is held out of training. Both reference engines for this collection execute SQLite semantics.

```bash
.venv-tinker/bin/python tools/operator_portfolio/course.py \
  --output tools/operator_portfolio/course-observed.json \
  --pool-output tools/operator_portfolio/specialist-inputs.json
```
