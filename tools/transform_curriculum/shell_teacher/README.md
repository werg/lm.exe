# Ordinary-shell teachers for multi-file transformations

A teacher receives a read-only upstream source tree, the task packet and public examples, and a writable target directory. Bash and the compiler run in a fresh network-isolated namespace. Only the target persists between commands. The recorder keeps command output, exit status, and before/after content-addressed trees outside the episode. The teacher can request the public verifier. The first submitted tree is sealed before private grading.

The projector derives student actions from the observed filesystem changes. It translates source-identical text to copy operations, emits explicit file permissions, and checks tree equality after each mutating step. A separate checkout rebuilds the published artifact against public and concealed native observations. Deletes, directory creation, binary writes and confined links use the same atomic edit interface. The structural replay verifies a pinned Kaitai binary asset workload and exercises recovery after these mutations. [Structural replay](structural-observed.json)

The real pilot translates the decoder workload of ruby/csv at revision 6ec77254a8cbd429185a3777d751f48c76031e57. The teacher saw 12 source files and public CSV Spectrum examples. It used the Go standard library, wrote four files in two mutating shell commands, and corrected the entry point. The target passed two public and five private documents. Removing either main.go or decoder.go causes a clean build failure. The upstream license is byte-identical. This establishes behavior for the selected decoder workload. The Ruby library exposes additional APIs outside this task.

The incremental SFT view includes a bounded source entry read followed by actual projected edits, public feedback and final submission. The single-response view gives the student the entry page and a file-edit output schema. Both publish the same runnable artifact. Both expose a teacher-only summary of measured writes and public-test outcomes for the existing OPSD path. These supervised targets come from replay. Stage17 likelihood OPSD samples the student's reasoning tokens and scores them with the privileged teacher against the fixed verified next action. Live interaction separately tests which edits the student chooses.

The frozen Tier3C checkpoint made seven reads and one search in its eight-turn incremental sample. The one-shot sample requested an atlas and produced no final edit object. The latter prompt still displayed the interactive contract before directing the model to emit a final object. The released one-shot training prompt presents only the final-object interface. No checkpoint has been evaluated on the revised prompt. [Shell and incremental receipts](observed.json) · [One-shot receipt](one-shot-observed.json)

Run the frozen independent replay with the native bulk-ports training rows restored. It checks the original incremental and one-shot artifact, native behavior, exact license and removal of each required Go file.

```bash
.venv-tinker/bin/python tools/transform_curriculum/shell_teacher/evidence.py verify
```

To collect another train-split native CLI task, use a fresh session directory. The host chooses the task and the teacher receives only the exec and public wrappers. Commands read from standard input with files rooted at /src and /work. Public tests use the row's trusted native compiler and fresh worlds.

```bash
recorder=tools/transform_curriculum/shell_teacher/record.py
session=runs/new-shell-teacher
.venv-tinker/bin/python "$recorder" init --session "$session" \
  --rows runs/bulk-ports/curriculum/train.jsonl --task bulk-ports/csv/ruby-csv-to-go \
  --instruction 'Implement the Go CLI entry main.go and the CSV decoder in separate .go files, both used by the build. Preserve the upstream LICENSE in the target.'
.venv-tinker/bin/python "$recorder" exec --session "$session" <<'SHELL'
cat /task.txt
cat /src/main.rb
SHELL
# The teacher makes additional exec calls to implement and test the target.
.venv-tinker/bin/python "$recorder" public --session "$session"
.venv-tinker/bin/python "$recorder" finish --session "$session"
```

The train export, sealed history and grading receipt are written inside the chosen session. The included CSV archive holds the public-only teacher transcript and tree history. The trusted grader reads its row and concealed fixtures from the separate bulk-ports release.

## Structural edits

Transform workspaces accept structural operations in the same `edits` list
as ordinary text and IR edits. Every changed path uses `dst://`.

- `remove: true` removes a regular file, symlink, hardlink entry, or empty
  directory. Remove children before removing their directory.
- `directory: true` creates a directory or sets its optional integer
  `file_mode`.
- `content_base64` writes up to 4 MiB of raw bytes. `copy_from` copies an
  existing regular `src://` asset, including binary assets.
- `symlink` takes a literal relative target that stays inside the destination.
  The editor rejects cycles, cross-root escapes, and writes through links.
- `hardlink` takes an existing regular `dst://` path. Both paths must be
  editable. An ordinary file replacement creates a new file without changing
  any remaining hardlink aliases.

Structural batches run in list order on a separate target tree and commit
together. `repo.edit` and final JSON submissions use the same path and scope
checks. Existing text-only edits keep the ordinary transaction. Set
`verifier.structural_edits` to show these forms in the task prompt. The shell
projector also adds the forms when its recorded differences require them.

Snapshots preserve regular bytes, ordinary permission bits, directories and
links. Special devices, sockets, FIFOs, set-ID and sticky modes, owner or
timestamp changes, ACLs, extended attributes and sparse allocation are outside
this projection. Directory modes must permit owner read and search for
checkpoints. Nonempty trees require explicit per-path removals.

The local `structural_replay.py` regression uses the certified CSV target and
two binary files from a pinned Kaitai Struct repository. Real sandboxed shell
mutations, two student edit batches with a restored checkpoint, and a single
final submission all publish the same tree. This infrastructure regression
does not export learning examples. The earlier CSV release retains its frozen
bytes. Reproduced incremental feedback can differ in measured native run time.

## Continue from a sampled student

`record.py init --student-run RUN --rows ROWS --task ID --session SESSION`
restores the student's content-addressed workspace and checks the exact row
fingerprint. The normal shell teacher receives its current target and visible
conversation. Every new target mutation is projected from the restored state.
The verified continuation is one incremental training view. Previous student
assistant turns stay visible for context with their SFT and OPSD loss masked.

The frozen CSV student had taken eight navigation actions and made zero edits.
Re-executing the archived normal-shell teacher's commands from that exact
state reproduced the original Go artifact, all seven native fixtures, and
four supervised continuation actions. This supplies one exact-prefix replay
and uses the original teacher's solution. [Continuation receipt](continuation-observed.json)

A separate `record.py dependency --session SESSION --dependency PIN.json`
action can open a dependency-supplied variant before the teacher changes the
student target. The pin names a repository, checkout, commit, file list,
license, and SHA-256 for each notice. Both participants receive the same
verified Git file bytes at the continuation boundary. The shell reads
`/deps`, and the repository student reads `src://_teacher_deps/NAME/`.
The new task instruction explicitly permits that library and the suffix
keeps distinct provenance and an identifier for the amended contract.

The libyaml pilot restored the same three student-written files in both arms.
The standard-library-only teacher built a flow-sequence parser, then failed
the first public example on nested maps, anchors and aliases. The
dependency-supplied teacher used go-yaml v3.0.1 and wrote the event renderer.
After one public-feedback repair, the 19-file static Go artifact passed two
public and four concealed cases. This upstream Go parser derives some files
from libyaml. Both licenses are preserved. Fourteen files were copied from
the source-visible dependency through ordinary student copy actions.
The two arms have distinct training dispositions. Only the successful
dependency-supplied suffix enters training.

```sh
PYTHONPATH=training .venv-tinker/bin/python tools/transform_curriculum/shell_teacher/suffix_archive.py
```

The [portable shell evidence](continuations/observed.json) includes the
starting and final target trees, intermediate shell effects and transcripts,
and the native case packets used for independent replay. The standard-library
arm contains its public cases only.
