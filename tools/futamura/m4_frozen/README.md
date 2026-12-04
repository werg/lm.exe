# Frozen M4sugar and M4sh libraries

In this F1 panel, GNU M4 specializes two libraries from GNU Autoconf 2.72 by freezing their initialized macro state. M4sugar expands the upstream conformance programs directly, and M4sh emits shell programs from a second upstream suite. The case bodies come from the pinned Autoconf checkout. The runner reproduces Autoconf's generated version include from its pinned template. [Autoconf 2.72 source](https://github.com/autotools-mirror/autoconf/tree/6199cff2909e0ac84c9391aa49ed097d6a33268d) · [GNU M4 frozen state](https://www.gnu.org/software/m4/manual/m4.html#Frozen-state)

The freezer receives the static library files and writes the snapshot in a fresh directory, with no guest program or runtime inputs mounted there. Independent target directories use the snapshot and one pinned runtime support file, foreach.m4. That file supplies the official M4 1.4 implementation of foreach during guest initialization. The ordinary source route reads the original library files. Both routes use autom4te for its normal postprocessing, including quadrigraph replacement.

The five M4sugar fixtures matched their upstream expected status and streams, including authored diagnostics from two fixtures. Five M4sh fixtures produced byte-identical shell scripts. Running the scripts under Bubblewrap matched all eight native shell worlds, including nested directory creation, file writes, preservation of pre-existing file modes and rejection of a blocking regular file. The reference shell script passed all three mkdir grading worlds. An unrelated runnable script passed none, returning the same status in two worlds while leaving the required directories absent. Changing the static snapshot was rejected on all ten expansions. [Native observations](evidence/observed.json)

| Family | Static library bytes | Frozen bytes | Native time / frozen time |
| --- | ---: | ---: | ---: |
| M4sugar | 123,214 | 30,939 | 1.37× |
| M4sh | 201,297 | 74,858 | 1.68× |

The times summarize the median across five fixture ratios per family, each derived from three interleaved process timings on one host. They include autom4te process startup and expansion, excluding shell execution. Snapshot creation has a separate measurement. Individual results vary, including one M4sugar fixture that was slower with the frozen state. Both size columns exclude the common foreach runtime support file.

## Replay and course

Use GNU M4 1.4.21, autom4te 2.72, Bubblewrap, and the repository training environment.

```sh
.venv-tinker/bin/python tools/futamura/m4_frozen/replay.py --repeat 3
.venv-tinker/bin/python tools/futamura/m4_frozen/course.py
.venv-tinker/bin/python tools/futamura/m4_frozen/course.py grade shell/mkdir runs/futamura-m4/shell/mkdir/emitted
```

Compile prompts use real M4sh source and supervise complete portable shell scripts. Apply prompts use the emitted shell residual or pinned M4sugar guest and grade the resulting streams and selected filesystem observations. The Compile grader accepts a standalone shell script and compares it against the native world receipts. Development examples use distinct upstream programs from the same Autoconf release. [Exact snapshots and output artifacts](evidence/artifacts.tar.xz) · [Course receipt](evidence/course.json).

## Stage 5 filesystem extension

The Stage 5 shard adds the upstream generated-child, directory-cleanup, and
executable-file tests. Native source and frozen-state expansion produce the
same shell scripts. The first two tests provide four Compile and Apply training
rows. The executable-file test provides a held Compile prompt and two native
grading worlds. The wrong-mode control preserves both exits and both streams
in each world while removing the executable mode from the final file. The
positive reference passes both worlds and the control passes neither.

The receipt gives the exact snapshot and script sizes, freeze cost, and five
interleaved native/frozen expansion timings for each fixture. The timings
include autom4te startup and expansion. Shell execution runs separately.
The frozen library is smaller than the original static sources. Expansion
speed varies by fixture and run.

```sh
PYTHONPATH=training .venv-tinker/bin/python tools/futamura/m4_frozen/stage5.py
PYTHONPATH=training .venv-tinker/bin/python tools/futamura/m4_frozen/stage5.py --grade candidate.sh
```

[Stage 5 fragment](../../../runs/inkling-v17-stage5-m4-filesystem/fragment.json) · [Native receipt](../../../runs/inkling-v17-stage5-m4-filesystem/receipt.json)
