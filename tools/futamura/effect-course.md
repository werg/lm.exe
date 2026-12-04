# Stage17 effectful specialization course

Run the exporter from the repository root in the training environment with Node.js, Bubblewrap, Cookiecutter 2.6.0, and Jinja 3.1.6 installed.

```sh
.venv-tinker/bin/python tools/futamura/effect_course.py
```

The exporter restores the qualified artifacts and upstream notices, reruns the executable controls, and writes reports and Stage17 JSONL under runs/futamura-effect-course. The registry fragment supplies the inventory entries and specialization auxiliary sources. The inventory checks JSONL byte digests against the corresponding report. Each row also points to its native receipt and notice by digest relative to its course directory. [Registry fragment](effect-course-registry.json)

| Course | Train | Development | Model-visible input and expected output |
| --- | ---: | ---: | --- |
| Scaffold | 50 | 15 | Apply receives the residual and resolved runtime config and predicts the generated path list and selected text. Compile receives exact templates, mode bits, and the runtime ABI and emits a Python residual. |
| Shared-IR effects | 4 | 4 | Apply receives the real F3 residual and the initial tape and input file. It predicts the return, final caller-owned tape, generated output text, and ordered filesystem operations. |

Development prompts omit assistant completions. Scaffold development uses a held template repository. Shared-IR development uses a held guest repository with the same interpreter used in training. All 54 training rows rendered through the Stage17 datum builder within 24,576 tokens. Maximum contexts were 15,152 for scaffold and 4,154 for shared IR.

The paired substitution check runs the same native cases on emitted artifacts. The scaffold's wrong-slice residual keeps all four return passes and loses all four filesystem passes. The shared-IR control removes only the residual's write and keeps all eight return and tape passes while losing all eight filesystem passes. These are execution differences under artifact substitution. [Observed course counts and paired scores](effect-course-observed.json)
