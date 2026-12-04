# Published guest language addendum

This standalone shard adds 15 previously uncounted language labels, 29 distinct
upstream guest programs and 30 native-verified training rows. The collector
audits the existing 107 labels, the HyperPolyglot reservations and all eight
AlienLangBench labels before opening the pinned source archive. It excludes
aliases, closely related re-expressions, and examples without meaningful
native outcomes.

Every admitted label has two positive observations and two authored native
failure controls, each replayed in fresh network-isolated worlds. The 30
positive observations yield 30 supervised Stage17 datums with a maximum
rendered context of 578 tokens. The typed failure controls are separate replay
evidence. The fixture corpus and all guest implementations come from one
project, bangyen/esolangs, and all execute under the same byte-pinned Python
interpreter. This shard measures language breadth across that collection;
it provides no independent cross-runtime or held-out claim.

The capsule at `runs/polyglot-breadth/published-guests/capsule.tar.gz` contains
the train shard, the policy preflight, the replay evidence, the source archive,
and the exact upstream GPL-3.0-or-later notice. Obtain the checksums and revision
from `observed.json`.

```sh
tool_dir=tools/polyglot_farm/breadth/published_guests
.venv-tinker/bin/python "$tool_dir/collect.py" --archive /path/to/unpacked/upstream.tar.gz --out /path/to/replay
.venv-tinker/bin/python "$tool_dir/release_capsule.py" /path/to/replay /path/to/replay.tar.gz
```

Replay uses the local Stage17 tokenizer and renderer and the Python runtime
identified by pathname and binary hash in the report. The collector performs
no model calls. The sealed course pack remains independent of this addendum.
