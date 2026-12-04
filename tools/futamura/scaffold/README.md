# Effectful template specialization with Cookiecutter

This panel fixes the project-tree templates and leaves the resolved Cookiecutter context dynamic. It compiles Jinja expressions and control flow in path and file templates to Python render functions. Literal file bodies and mode bits go into the same plan. The residual creates directories, writes files and restores file permissions in a fresh output directory. It returns the generated project root name. Its supplied runtime depends on Cookiecutter and Jinja runtime objects.

The workloads are tracked, unmodified files from three pinned project template repositories. Training uses the Python packaging and Django repositories. Development uses a separate data-science repository. Each selected slice includes only the paths in its panel entry, and the native route runs Cookiecutter's own generation API on that slice with hooks disabled. Resolution of Cookiecutter settings, post-generation hooks, and execution of the generated projects are outside this panel. [Exact repository pins and source selectors](panel.json)

The receipt compares the relative project return value, every created directory and file, permission bits, and the byte count and SHA-256 of every final file. It records text directly for a selected template in Apply exercises where such a template fits the context budget. Each verified target also has a runnable omission control. The target runs from a separate scratch directory containing the emitted module and support runtime. Its Jinja compilation entry points are blocked before it loads.

The native and target timings measure project generation with fresh filesystem output and exclude process startup and tree hashing. Target timings include importing the generated Python module. Specialization timing and static source and residual byte counts appear separately in the machine receipt. The receipt's measurements come from one local run.

Across 13 template slices and four dynamic contexts per slice, 52 residual executions matched all 52 native worlds, and all 52 omission controls changed the world. The independent development grading run accepted all 12 cases from their verified residuals and rejected all four cases when supplied a residual from the wrong slice. [Release measurements and grader results](evidence/release.json)

## Course inputs

The generated bundle contains 50 train rows and 15 development prompts. A sampler with an 8,192-token completion cap can select seven train and all three development Compile rows by supervised token count. Use the train.jsonl and dev.jsonl from the generated bundle. Load rows with task=apply before rows with task=compile for a progression from reading residuals to emitting them. Apply prompts contain the complete residual and the resolved context, and the completion gives the root, all relative paths, and selected generated text when requested. Compile prompts contain the exact tracked template bytes, source paths, mode bits, and runtime ABI. They receive no case context or native observations. Reference completions are absent from the development rows. The trusted receipts remain separate grading inputs.

## Collect and grade

In the repository training environment, install cookiecutter==2.6.0 and jinja2==3.1.6. The exporter uses the repository's Inkling renderer and records context, prompt, and supervised token counts in every row.

```sh
.venv-tinker/bin/python tools/futamura/scaffold/collect.py --resume
.venv-tinker/bin/python tools/futamura/scaffold/grade.py \
  runs/futamura-scaffold/data-science/pipeline/receipt.json \
  runs/futamura-scaffold/data-science/pipeline/residual.py
```

The grader uses Bubblewrap and compares candidate artifacts against the trusted receipt. It examines the resulting directory from outside the candidate process. Substitute a complete sampled module for the last argument to grade a model's compilation output on the same dynamic cases. The published bundle contains generated artifacts, receipts, course rows, and upstream notices.

```sh
mkdir -p runs/futamura-scaffold
tar -xJf tools/futamura/scaffold/evidence/bundle.tar.xz -C runs/futamura-scaffold
```
