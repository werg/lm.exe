# Agent guidelines

## Pre-release development

`lm.exe` and its paired consumer, `werg/megatoken`, are pre-release.
Nobody depends on compatibility with the current implementation or saved formats.

- Make the smallest direct change that solves the problem. Change APIs, formats,
  schemas, and implementations in place when that is the quickest sensible path.
- Do not require version bumps, migrations, compatibility shims, deprecation
  periods, or a format-release process. Existing version labels may stay in place
  while their definitions evolve. Do not make versioning a blocker for a PR.
- Update affected producers, consumers, tests, fixtures, and examples together.
  Regenerate affected artifacts when necessary; do not preserve an obsolete
  format merely to keep old generated data working.
- Keep correctness checks and honest evidence. Historical results describe their
  recorded code and inputs; they are not proof that a later change works.
- Save authorized work in small commits and push completed increments promptly.

## Continuous data & training discipline

- **Real OSS programs only for training & eval data**: never fabricate synthetic toy programs for training or benchmarks. Always harvest real open-source repositories (any OSS license is fine — permissive or copyleft/restrictive such as GPL/LGPL/AGPL/MPL), schemas, scripts, and compiled OSS binaries across every supported language, and exercise them with real native stdlib/OS side-effect capture (filesystem, HTTP/sockets, env, subprocesses, databases, DOM).
- **100% semantic verification**: grade flat semantic return values, semantic JSON HTTP bodies, case-insensitive / transport-default HTTP headers, and real final world state—never pointer-aliasing `$ref` ceremony.
- **Always keep thinking ahead on data**: while remote RL/training runs execute on Tinker, continuously analyze the latest validation and benchmark bottlenecks and collect targeted, non-bloated new data (especially real-world OSS multi-file repos and messy stateful I/O) on local CPUs to feed the next stage.
- **Fault tolerance & no wasted recomputation**: never let batch pipelines die on a single task failure; skip and log individual errors cleanly, preserve already-collected trajectories, and auto-prune superseded remote recovery checkpoints.
- **Do ALL worthwhile improvements, always**: whenever a review, diagnostic, or plan surfaces multiple valid improvements, fixes, gaps, or capability stretches, assume by default that we want to execute **all** of them—not just a narrower subset—prioritizing cleanly and shipping every one end-to-end without waiting to be asked.
- **Timers**: always set scheduled check-in timers to **at most 45 minutes** (`<= 2700s`) for prompt-cache reasons.
