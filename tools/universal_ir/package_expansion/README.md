# Whole CommonJS package expansion

Build this separate collection from pinned upstream Git objects:

```bash
.venv-tinker/bin/python tools/universal_ir/package_expansion/build_course.py
```

The output defaults to `runs/universal-ir-package-expansion`. It includes two
public train tasks, two project-disjoint development tasks, and verified
reference trajectories for the train tasks. Each task translates a complete
reachable CommonJS closure of two upstream modules. The development package and
dependency repositories also differ from the existing package corpus.

| Split | Closure | Behaviors |
| --- | --- | --- |
| Train | Fastq → Reusify | Pause, queue order and length, isolated instances, callback completion, filesystem operations and errors |
| Train | is-glob → is-extglob | Globs, escaping, malformed patterns, strict versus relaxed options, and long patterns |
| Dev | once → wrappy | Callable results, independent wrappers, strict repeat errors, consumed failures, and final directories |
| Dev | ansi-gray → ansi-wrap | Escape sequences, Unicode, coercion, and long log lines |

The helper maps npm bare dependency names to the declared CommonJS main file for
Reusify and wrappy. The receipt includes these relocations and the upstream
file and notice digests. Source code is unmodified. Call inputs exercise the
real upstream APIs in bounded, fresh worlds. The longest single argument is
4,680 characters, and the largest full scenario payload is 12,442 bytes.
The builder caps source closures at 64 KiB, scenarios at 32 KiB and each
scenario at 24 calls.

The fixture field `saveAs` stores an object or callable result in a slot,
emitting only its slot label in the observation. A later call can name the
slot as `receiver`. This preserves private closure state and method receiver
semantics. The worker allows at most 16 slots per fixture and uses its
existing named filesystem primitives.

The independent audit compares native and interpreted ordered outputs, errors
and world snapshots. It verifies all eight modules were loaded, checks that
removing each produces divergence, and compares wrong receivers or a
truncated call sequence. The ordinary package verifier then replays
twice-run native gold against published compact IR through its public and
private observations. The development output contains tasks and verifier
cases. Reference trajectories are exported only for training projects.

Task exports are deterministic for the pinned inputs. A fresh reference
trajectory can record different execution durations in tool feedback.
