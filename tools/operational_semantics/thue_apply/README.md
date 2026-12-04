# Thue guest execution with frozen shared IR

The existing jq and JSON Pointer ApplyInterp prompts already separate the reusable
interpreter, guest source, and input. This panel adds a typed Stage17 route for
that contract and evaluates a different execution model, ordered string rewriting.
Each guest supplies its original rules, initial string, and standard input. The
same frozen `lm.pseudo/1` module serves every guest under each policy. The guest
source is never compiled into that module.

`collect.py` freezes the two shared IR modules before opening any guest fixtures,
then replays pinned `bangyen/esolangs` examples for training and `catseye/Thue`
examples for development. It removes the normalized guest program shared by the
two repositories. The original C executable independently confirms stdout.
An observation-only build produces the terminal string and the first six
`[rule_index, offset, resulting_state]` transitions. Both policies must agree
with the shared IR on every admitted guest. The bounded ASCII fragment excludes
nonterminating fixtures, incomplete input, and native failures.

The learner receives the structured interpreter and guest arguments rendered as
one question. Native labels are supervised targets. The normal renderer and
reward router verify the binding between that question, its separate guest
arguments, and the digest of the parsed shared IR. Malformed binding controls
are rejected. Swapping the artifact on the same guest and input yields a
different native trace for two guests, one per split. Their terminal state and
stdout agree across policies, so the control tests operational behavior rather
than surface output. The remaining guests are positive compatibility controls.

Run from the repository root with the preexisting pinned esoteric archive cache.

```sh
PYTHONPATH=training .venv-tinker/bin/python tools/operational_semantics/thue_apply/collect.py
```

The generated `runs/thue-guest-apply/train.jsonl` is the public training export.
`dev.jsonl` has answer-free prompts and `dev.private.jsonl` holds the corresponding
oracle separately. The output directory includes frozen artifact hashes and both
upstream notices. The checked-in report records native agreement and local
Stage17 qualification. No model was sampled or trained for this panel.
