# Repository translation, dialect execution and specialization with Mustache

The source programs come from six pinned repositories. The native panel runs Chevron, Pystache, Hogan.js, Mustache.js and Ruby Mustache with the same filesystem interface. The input comprises a template file, a JSON context, named partial files and output destinations. The panel contains 130 distinct workloads authored by the specification project and 39 authored by the Mustache.js project. The split holds out the latter project's fixture programs. Its library implementation also appears in training. [Source revisions and licenses](pins.json)

| Course component | Training | Independent check |
| --- | --- | --- |
| Cross-language translation | 16 directed library pairs across Python, JavaScript and Ruby. Each pair uses inputs for which the source and target agree. | Both libraries reproduce the complete world independently across 80 training batches and 48 development batches. There are 1,982 and 580 pair–workload comparisons respectively. |
| Dialect execution | 22 queries sample distinct observed output strings when the engines disagree on an identical input. | 13 project-held queries. The verifier compares the complete rendered string, preserving whitespace and line endings. |
| Source-faithful translation | One normal-shell teacher's Chevron port supplies a whole-project task, a renderer reconstruction task and two verified teacher views. | The sealed port passes 39 project-held queries. Removing any one of its three engine modules fails. The off-the-shelf Mustache.js implementation fails five Chevron filesystem comparisons. |
| Partial evaluation | 8 tasks and 8 reference traces bind a real template and its static partials, leaving the JSON context dynamic. | Four held library tasks and one downstream SDK-generation task. Each of the 13 accepted tasks rejects a wrong compiled residual. The two timed tasks save deployed bytes and earn zero speed bonus. |

The five complete library applications were repeatable on all 169 inputs. They matched the fixture author's expected bytes on between 160 and 168 workloads each. Some differences come from their file adapters, including Python universal-newline reads. The cross-language panel conditions on native agreement. The source-faithful port and dialect tasks preserve differences. [Native route receipt](observed.json) · [Teacher replay](blind-observed.json) · [Interactive controls](blind-interactive-observed.json) · [Specialization receipt](f1-observed.json)

OpenAPI Generator produced full TypeScript clients for the pinned Open-Meteo forecast and climate schemas. Its built-in and externalized template trees matched on all 32 generated files. Changing one shared partial changed 20 files. Mustache.js independently reproduced three emitted files per schema using the original Java context. Its two renderings of `runtime.ts` differed from the Java outputs. Both schemas come from one application project. [File-by-file observations](codegen.receipt.json)

## Replay from the repository root

Use the project's Python environment with JSON5, Bubblewrap, the JavaScript, Python and Nix Ruby runtimes, Git and Java. Acquisition fetches immutable source revisions and verifies the OpenAPI inputs against pinned SHA-256 digests. Native and course preparation use local CPUs.

```bash
export PYTHONPATH=training
.venv-tinker/bin/python tools/transform_curriculum/mustache/suite.py
.venv-tinker/bin/python tools/transform_curriculum/mustache/release.py
.venv-tinker/bin/python tools/transform_curriculum/mustache/blind_release.py
.venv-tinker/bin/python tools/transform_curriculum/mustache/blind_interactive.py
.venv-tinker/bin/python tools/transform_curriculum/mustache/codegen.py --receipt runs/mustache-course/codegen-replay.json
.venv-tinker/bin/python tools/transform_curriculum/mustache/f1.py
```

The compiler reference, successful shell repair and independent native ports have separate receipts. The course registry admits training exports by digest. Development rows and upstream application comparisons remain available to the evaluator.
