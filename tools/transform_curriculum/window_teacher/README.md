# Verified multi-window reference reconstruction

The Python-to-JavaScript YAML task reconstructs the complete certified JavaScript
port, including source notices. The Fastq task reconstructs a stateful CommonJS
package in shared IR, including its reusify dependency and both notices. The
teacher here is deterministic upstream reference replay. These windows provide
supervision for dependency-aware assembly, navigation, and checkpoint
continuation. They do not measure learned reconstruction.

Each trajectory starts from the normal source-only transformation environment.
The first window reads the source entry. The target dependency atlas supplies
dependency order and file groups. A large import cycle may span several windows
when it exceeds the context budget. File names guide each group. All file bytes
enter the actual target only through ordinary repository edit actions. Each
handover is a live tool call, and a fresh environment restores a midpoint
checkpoint and continues from its persisted workspace and observations.

The reference collector verifies all published target bytes, all target paths
and modes, and the final runnable artifact ID against the independently certified
artifact. It runs the native public and concealed cases through the normal
target verifier, and removes one real imported module in a separate control.
No concealed results are added to the learner messages. The Stage17 renderer
qualifies each exported window with loss on assistant actions only.

From the repository root, with the existing directed-port and IR-package
receipts available:

```sh
export PYTHONPATH=training:tools/transform_curriculum/bulk_ports
.venv-tinker/bin/python tools/transform_curriculum/window_teacher/reconstruct.py
.venv-tinker/bin/python tools/transform_curriculum/window_teacher/reconstruct.py \
    --profile fastq --release runs/multifile-window-teacher-fastq
```

The two profiles produce separate train-only exports and evidence reports under
`runs/multifile-window-teacher` and `runs/multifile-window-teacher-fastq`.
All windows in a profile descend from the same task and artifact. Keep them
together in course splits and count them as one underlying workload.
