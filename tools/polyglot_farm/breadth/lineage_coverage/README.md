# Paired native interpreter construction and application

This cohort uses the original source text of authored programs. Go and Python evaluate the CEL expressions. Go and Rust evaluate the Starlark expressions. GNU dc and Gavin Howard's dc run the stack programs. GNU sed and BusyBox sed run the stream programs on the corresponding upstream stdin. The four bounded interpreter profiles and their operational descriptions are in [build.py](build.py). The encoder produces either CommonJS or executable positional `lm.pseudo/1`. Both consume guest source directly.

The collector extracts closed operands from upstream Starlark assertions, literal CEL conformance expressions, complete calculator test lines and scripts, and literal invocations from the sed suites. It preserves source paths and locations. For sed, it passes multiple original script arguments to the interpreter as newline-delimited commands. It compares stdout including its final newline, checks authored sed outputs, and compares JSON numbers by numeric value while keeping booleans distinct. The independent runtimes and both interpreter artifacts must agree for a program to enter the encoder or Apply course. The raw receipt also records disagreements, errors and artifact failures.

For each language, support programs appear in the encoder prompt. A separate set of concealed programs grades a submitted interpreter on execution. The Apply source uses additional programs and the development queries are split by complete program text across inputs. This development partition measures within-cohort transfer. The production course selects up to 160 Apply rows, balanced across language and representation. All verified training programs remain in the restored shard.

The interactive task writes an interpreter into a clean destination, runs its public tests, repairs a genuine behavior-changing substitution, and publishes the artifact. Its reward takes the exact submitted artifact and separately grades the downstream executor's answer on concealed inputs. Collection replays an oracle answer, a wrong downstream answer, and a wrong interpreter for each language. These controls check the reward implementation. Model accuracy requires a model evaluation.

## Reproduction

Run from the repository root with the Stage17 Python environment. The capture uses Node, Go, Git, uv, the native-suite sandbox, GNU dc 1.4.1 and GNU sed 4.9. The collector finds Gavin's dc 7.1.0 and BusyBox 1.36.1 in the Nix store, or accepts their executable paths in `GAVIN_DC_BIN` and `BUSYBOX_BIN`. Training and bundle restoration use the published observations.

```sh
export PYTHONPATH=training:tools/operator_portfolio
d=tools/polyglot_farm/breadth/lineage_coverage
.venv-tinker/bin/python "$d/prepare.py"
.venv-tinker/bin/python "$d/build.py"
.venv-tinker/bin/python "$d/worlds.py"
```

The collection writes `runs/lineage-coverage/{encode,apply}.jsonl`, development prompts and answers, and `evidence/receipts.jsonl`. Its two registry fragments select the flat training sources and the construction worlds. The native checkpoints include the fixture definitions, binary and binding fingerprints. The [observed receipt](observed.json) records the release digests and control results.
