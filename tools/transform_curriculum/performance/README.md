# Verified CLI wall-time bonus

The opt-in verifier first checks the submitted binary on every public and
private case using the existing output and final-world observer. Public
`repo.run_test` remains a semantic check. Final submission runs the additional
trials only after complete semantic success. Each arm of every trial must pass
the same strict checks, including typed JSON where declared, exit status, stderr
and the entire final fixture tree. A candidate failure in any repetition gives
zero reward. Missing or broken timing evidence gives zero speed bonus.

The corpus builder starts from three existing certified ports and publishes a
new opt-in dataset. It preserves their pinned source revisions, input cases,
split, target artifact IDs, and native observations. Compiled sources are
reproduced with their original recipe and checked against the qualified binary
digest. Interpreted sources pin the checkout, runtime command and executable
digest. Qualification and replay use the published target source artifact
and build exactly the certified destination entry. The receipt records the
actual destination binary digest used for verification.

```bash
.venv-tinker/bin/python tools/transform_curriculum/performance/run.py qualify
.venv-tinker/bin/python tools/transform_curriculum/performance/run.py replay
```

Rows live in `runs/transform-performance/train.jsonl`. Reports include every
paired timing and per-case summaries. Model-facing prompts omit the measurement
configuration and private cases. Existing corpus files and frozen jobs retain
their existing reward.

A deterministic selection covers both public and private cases, with success
and failure represented where available. Each selected input runs eight paired
trials in shuffled, balanced AB/BA order. Both processes run under the same
allowed CPU affinity and get independent fresh filesystem worlds. Wall time
includes process and sandbox startup and output collection. It excludes
compilation, fixture construction, and final world hashing. The OS page cache
is shared. This measures fresh-process latency on the recorded host, with
scheduler and startup variance. It does not measure steady-state throughput,
CPU consumption, or memory.

The maximum reward is 1.5. The bonus is the fractional reduction in the worst
per-case median target/source ratio, capped at 0.5. To award it, every measured
case must show at least a 20% median ratio reduction, at least 1 ms median
latency saved, and a faster target in at least seven of eight pairs. These are
conservative reward criteria for a small panel rather than a statistical claim
about a new host or workload distribution.
