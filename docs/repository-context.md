# Repository context and recovery

The bridge starts with a bounded source preload. For a large checkout it supplies a directory summary and lets the model fetch source on demand. A withheld entry stays available to read. A search hit or a path in the manifest does not mean its contents have been loaded.

- Use `code.list` to navigate the bridge manifest and `code.search` to locate source. Use `code.load` for files, ranges, symbols, outlines and imports. For paged text, send the same request with `cursor` set to the last `nextCursor`. The offset is measured in UTF-8 bytes and the revision binds the view to the source. Refresh the view after an edit invalidates its cursor. With a batch, `retryFrom` identifies the first request left to send.
- In the editable workspace, `repo.list` accepts its previous `next_offset`. Batch up to 12 related views in `repo.read` with `{"requests":[{"path":"src/main.py","mode":"imports"},{"path":"src/model.py","mode":"outline"}]}`. Read a symbol or range to check the implementation. Use `mode=file` for exact UTF-8 text and `artifact.slice` with base64 for binary bytes. Structural indexes have language-specific coverage. Search remains available for unresolved references and opaque build steps.
- For a Ninja project, `repo.build_graph` accepts its manifest, a mode and an optional target. Use `targets` to enumerate build targets, `query` to inspect producing rules and dependents, and `deps` to read compiler-discovered inputs recorded by a preceding build. The tool runs native Ninja inspection in a read-only workspace. Results support byte paging and revision-bound cursors. On upstream Ninja revision `2d5f93382a99e061313b91a47b9fb14ceeee81be`, four reconstructed views matched native output byte for byte, including the compiler-recorded headers for `build/graph.o`.
- Call `context.handover` with a short work note containing the pending interface, paths and next action. The environment carries the original objective, read and edited paths, test status, remaining turns and working-tree digest across windows. Training and evaluation also compact when the rendered prompt leaves fewer than 768 tokens or the requested generation allowance, whichever is smaller. A fresh window replaces the generated file listing with a retrieval hint, keeps the task and tool contract, and includes recent observations on automatic recovery. The distillation exporter and replay pool preserve the closed window and its last assistant action as a separate training example. With an artifact directory the manual handover returns a checkpoint that a fresh episode can load with `restore_checkpoint`. Keep that directory for as long as recovery is required. The training loop's per-episode temporary directory expires when the episode exits.
- Linux Wave 41 runs public and final tests with Bubblewrap. Grading compares the submitted workspace against the row's public and hidden test commands. Capture V2 also accepts an explicit `observationBoundary.privateTextFiles` on tasks that observe final file content. Other visible effects keep their multiplicity and causal ordering. SQL and HTTP need trusted resource evidence before cross-resource reordering is admitted.

## Wave 41 comparison

The frozen split contains two repairs in each of eight upstream repositories. The original workspace at `d2dff67` and the preliminary changes at `5cefbd9` used the same Tier 3C sampler, Linux test isolation, warmed Go standard library, eight turns, 2,048 output tokens per turn, 12,288 context tokens, temperature zero and effort 0.5. Input tokens below sum the rendered prompt across turns, including repeated context.

| Opening context and tools | Passed public and hidden | Input tokens | Generated tokens | Total turns |
|---|---:|---:|---:|---:|
| Original stored prompt and original tools | 16/16 | 377,059 | 11,525 | 83 |
| Stored prompt and new tools | 16/16 | 377,136 | 11,790 | 83 |
| Expanded prompt and new tools, first run | 14/16 | 410,590 | 10,713 | 86 |
| Expanded prompt and new tools, repeat | 15/16 | 410,374 | 10,918 | 86 |
| Inline text of entire checkout | 0/16 fit before generation | 3,140,718 | 0 | 0 |

Inline opening prompts ranged from 85,824 to 489,367 tokens. Both expanded runs missed the coordinated Python repair by exhausting the turn budget. The first also missed a single-file Python repair on hidden verification. Existing stored contracts therefore remain the default. New rows without a stored contract advertise the additional navigation operations. This split measures repair and successful submission. Each known-good coordinated repair also passed after closing the first workspace and restoring a checkpoint in a fresh environment (8/8). That latter measurement is a scripted recovery test.

Reproduce from a populated Wave 41 checkout using the training environment and the same sampler. Select a different output directory for each profile. Add `--resume` in the same directory to reuse completed rows under a matching protocol.

```sh
.venv-tinker/bin/python tools/eval-wave26-29-suite.py --suites wave41 \
  --checkpoint 'tinker://93e45dbb-f195-52d8-81b2-8c05aa1c39b0:train:0/sampler_weights/stage17b-rl-final-000010' \
  --repo-context stored --max-ctx 12288 --max-turns 8 --max-tokens 2048 \
  --output-dir runs/prelim-context/stored-final
.venv-tinker/bin/python tools/eval-repo-handover.py --output runs/prelim-context/handover-final.jsonl
```

The evaluator accepts `stored`, `expanded` and `inline`, records the row, archive, grader and toolchain digests, and records the candidate digest upon final verification. The local comparison records are under `runs/prelim-context`. Whole-package transformation, model-chosen recovery on longer episodes, generated-source navigation and mixed-language dependency closure require additional held-out measurements.

## Smaller windows and verified training examples

At 6,144 tokens the first automatic recovery strategy passed **3/16** on Wave 41. It reserved the entire 2,048-token generation allowance on every turn, repeated the initial directory listing and could lose the file span needed to finish an edit. Using the smaller reservation, dropping the generated directory listing at reset and carrying two recent tool observations together raised the observed result to **15/16** (89 turns and 12,571 generated tokens). Seven episodes compacted at least once, with nine resets in total; six of those seven passed. The outstanding failure was the two-file Rust Wain repair, which exhausted eight turns. The final implementation's 12,288-token control passed **16/16** in 83 turns with zero resets. This split informed development of the policy, so a promotion claim needs an untouched panel.

The training exporter uses Wave 41's existing train partition. Its deterministic reference teacher locates upstream repair hunks, requests batched source ranges through the model-facing tools and applies the reference edits. It saves a handover, closes the checkout, restores it, runs public tests and submits for hidden verification. Only fully verified episodes contribute training windows. Each example includes its upstream commit, license, source type, candidate digest and evidence key. The attempt journal is resumable and includes failures. The export contains **48 windows from 24 upstream repositories across eight languages** and shares zero upstream repository IDs with the evaluation panel. It can be consumed as a standard JSONL replay or SFT source. Rebuild it with the original Wave 41 archives and training rows available.

```sh
.venv-tinker/bin/python tools/eval-repo-handover.py \
  --output runs/prelim-context/train-reference-log.jsonl \
  --training-output runs/prelim-context/train-reference.jsonl
```
