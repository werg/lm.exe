# Stage17 effectful specialization course

Run the exporter from the repository root in the training environment with Node.js, Bubblewrap, Cookiecutter 2.6.0, and Jinja 3.1.6 installed.

```sh
.venv-tinker/bin/python tools/futamura/effect_course.py
```

The exporter restores the qualified artifacts and upstream notices, reruns the executable controls, and writes reports and Stage17 JSONL under runs/futamura-effect-course. The registry fragment supplies the inventory entries and specialization auxiliary sources. The inventory checks JSONL byte digests against the corresponding report. Each row also points to its native receipt and notice by digest relative to its course directory. [Registry fragment](effect-course-registry.json)

| Course | Train | Development | Model-visible input and expected output |
| --- | ---: | ---: | --- |
| Scaffold | 50 | 15 | Apply receives the residual and resolved runtime config and predicts the generated path list and selected text. Compile receives exact templates, mode bits, and the runtime ABI and emits a Python residual. |
| Shared-IR effects | 5 | 5 | Compile receives interpreter IR and fixed guest and bracket-table bindings and emits an executable shared-IR module. Apply receives the real F3 residual and the initial tape and input file and predicts the return, final tape, output file text, and ordered effects. |

Development prompts omit assistant completions. Scaffold development uses a held template repository. Shared-IR development uses a held guest repository with the same interpreter used in training. All 55 training rows rendered through the Stage17 datum builder within 24,576 tokens.

The paired substitution check runs the same native cases on emitted artifacts. The scaffold's wrong-slice residual keeps all four return passes and loses all four filesystem passes. The shared-IR control removes only the residual's write and keeps all twelve return and tape passes while losing all twelve filesystem passes. These are execution differences under artifact substitution. [Observed course counts and paired scores](effect-course-observed.json)

For a sampled Shared-IR Compile completion, pass a complete JSON module to the candidate grader. Runtime contexts and native results are read by the grader from receipts outside the Compile prompt. Each guest has two additional cases that are absent from Apply demonstrations. On those four hidden executions the authentic residuals pass all four, and replacing the static guest binding or removing the deferred write passes zero of four.

```sh
node tools/futamura/lm_mix/effect/grade.mjs \
  runs/futamura-effect-course/lm-mix/native 666 candidate.json
```
