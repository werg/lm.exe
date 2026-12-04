# Native Markdown ports

The pair collector evaluates six separately authored implementations in fresh Bubblewrap worlds. Cmark is C, Kramdown is Ruby, markdown-it-py is Python, Pulldown is Rust, and markdown-it and Marked are two TypeScript source projects running as separate JavaScript bundles. The shared DOM decoder preserves text, order, and attributes according to the adjacent markup corpus profile. An implementation qualifies for a document only when both runs independently agree with the original fixture author's asserted tree. An eligible cross-project pair also excludes each implementation's own fixture project. Disagreements are recorded, including differences due to Markdown dialect.

The source-to-C task generator selects only cases where original source and standalone cmark agree on complete stdout and stderr bytes, exit code, and final world snapshot. Each admitted source tree includes its parser implementation and license and carries the exact input adapter in the prompt. The source and reference are independently authored equivalent implementations for the checked profile. The C reference is the pinned official cmark sources with CMake's two generated version/export headers. Ruby and JS packaging dependencies still come from the pinned runtime installations in the collector. No target parser is present in any task's source workspace.

The ordinary `repo_transform_cli` environment builds the C reference from tool edits for every task. It verifies public tests and final submission with all cases. An otherwise identical compiled artifact suppresses output for one private document. It must pass every public case and fail private stdout grading. The C oracle is valid for this exact-byte subset. Output formatting differences and semantics outside that subset are excluded. Both TypeScript tasks remain separate project rows. The Pulldown Rust source is reserved for development, with private fixtures from the separate PHP League project. Training tasks exclude all PHP League input identities.

With the pinned builders described in the parent corpus documentation and the six native executables and bundles present:

```sh
uv pip install --target runs/collection-deps/markup-python html5lib==1.1 markdown-it-py==3.0.0
export PYTHONPATH=runs/collection-deps/markup-python
.venv-tinker/bin/python tools/operational_semantics/markup/ports/verify_pairs.py
.venv-tinker/bin/python tools/operational_semantics/markup/ports/tasks.py
.venv-tinker/bin/python tools/operational_semantics/markup/ports/release.py
```

The immutable release includes license notices for both fixture origin and implementation. Tool traces and gold implementation files are excluded from the task rows.
