# GNU gettext interpreter encoding and Apply

The encoder emits a reusable interpreter for the GNU gettext `Plural-Forms` expression language. It receives a specification and observed catalog examples from Django. The evaluation process hands the encoded artifact to Apply and supplies held-out Git expressions and integer counts. Each result must match both the form index and the exact message translation observed by native gettext. [GNU gettext plural forms](https://www.gnu.org/software/gettext/manual/html_node/Plural-forms.html)

## Corpus and oracle

- Public programs are genuine `Plural-Forms` expressions from Django 5.2.1, BSD-3-Clause. Blind programs come from Git 2.49.0, GPL-2.0-only. The collector compiles unmodified upstream catalogs with GNU `msgfmt` and uses glibc `dngettext` to read each compiled file and evaluate a real translated plural message. CPython's gettext independently verifies the selected form indices. [Django revision](https://github.com/django/django/tree/bc833e8883db4a333a6485d91637b78c85e2b13b/django/conf/locale) · [Git revision](https://github.com/git/git/tree/683c54c999c301c2cd6f715c411407c413b1d84e/po)
- Count values are disjoint between public examples and Apply evaluation. The collector excludes cross-repository duplicates by observed form-index behavior on a separate 207-count probe panel, giving priority to the blind split. It also excludes catalogs whose translations would make two form indices indistinguishable through the native API. Source and compiled catalog hashes are recorded for each accepted program. The skipped file records deduplication and collection failures.
- This run retained five distinct public and five distinct blind programs. The blind panel has 19 counts per program. It covers the distinct catalog behaviors present in the accepted Git files. The panel is drawn from public upstream repositories and may overlap model pretraining.

## Artifact and training interface

`host-js` carries a JavaScript module and `lm.pseudo/1` carries a compiled, executable tree. A model can write the pseudocode in the portable JavaScript-shaped notation, with the supported forms declared in its prompt. Both artifacts export `(expression, counts, nplurals) => indices`. Apply launches a fresh offline worker for each program with bounded time, memory and output. The worker receives only one expression, its counts and its plural-form count. The caller retains the oracle data. Apply executes the submitted JavaScript in a separate VM context or interprets the serialized pseudocode tree. Both workers run inside Bubblewrap with Node permissions and explicit read-only runtime mounts.

The supervised export has 12 verified rows. Two are Encode demonstrations and ten are Apply demonstrations conditioned on the corresponding interpreter source. The public Apply solutions were checked against native outputs. The training export draws only from Django. Live encoder samples can be exported to a separate `split: dev` file by passing public verification. Blind grades do not drive that filter.

This is one language slice, scoped to valid decimal gettext expressions and observed arithmetic in JavaScript's exact integer range. The evaluation measures the expression result and reads of compiled catalogs by the native oracle. The submitted artifacts implement the expression language and receive the expression directly. A larger curriculum would need additional DSLs and independent repositories.

## Reproduce

From the repository root, install the Node dependencies and ensure Linux Bubblewrap, `prlimit`, GNU `msgfmt` and the `en_US.UTF-8` locale are available. For native file-open evidence, use `strace` with the collection command.

```bash
mkdir -p runs/interpreter-encoder/sources
curl -fsSL https://codeload.github.com/django/django/tar.gz/bc833e8883db4a333a6485d91637b78c85e2b13b | tar xz -C runs/interpreter-encoder/sources
curl -fsSL https://codeload.github.com/git/git/tar.gz/683c54c999c301c2cd6f715c411407c413b1d84e | tar xz -C runs/interpreter-encoder/sources
python3 tools/interpreter_encoder/corpus.py --sources runs/interpreter-encoder/sources --output runs/interpreter-encoder
python3 tools/interpreter_encoder/evaluate.py --data runs/interpreter-encoder
node --test tools/interpreter_encoder/apply.test.mjs
```

With a configured Tinker credential, supply a passing gate JSON containing `model` and `checkpoint` to run a paired model comparison.

```bash
PYTHONPATH=training .venv-tinker/bin/python tools/interpreter_encoder/evaluate.py \
  --data runs/interpreter-encoder \
  --gate runs/eval-v17-tier3c-final-canary-gate/canary_gate.json \
  --dev-export
```

Use a new data directory with copies of `public.jsonl` and `blind.jsonl` for additional protocols. `--compact` adds a compact parser hint and compares direct model Apply conditioned on both reference interpreter sources with the unconditioned model baseline. `--replay` grades the recorded visible output against the same prompt and token-budget fingerprints without a Tinker call. The evaluator's private sample log, blind corpus and per-program reports stay in the ignored run directory.
