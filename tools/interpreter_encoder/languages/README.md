# OpenAPI references and Git attributes interpreters

Two additional interpreter-encoding slices use independent repositories for public examples and blind Apply. The [pinned source manifest](pins.json) identifies the source commits and license notices.

| Instruction language | Public programs | Blind programs | Native observation |
| --- | --- | --- | --- |
| Local OpenAPI JSON Pointer | Slack's production API specs | Twilio's production API specs | CPython jsonpointer and jq getpath agree on resolved values in the full documents |
| Git attributes globs | Git and curl | Django and CPython | git check-attr runs each source rule against tracked paths from the same commit |

OpenAPI programs are the literal `$ref` strings stored at the recorded document locations. The inputs passed to Apply retain the original keys, array positions, and resolved subtree while omitting unrelated document content. The collector verifies that the projected JSON resolves to the same value as both full-document oracles. The panel covers resolving, percent-free local references from these projects. It contains no observations of external references or failed lookup behavior.

For Git attributes, the collector copies a literal pattern into a one-rule temporary file so other attributes and overriding rules cannot mask whether it matched. Every probe path comes from the pinned repository tree. The matcher supports the observed segment globs, literal classes, root anchors and recursive directory wildcards. The collector chooses tracked matches and misses deterministically.

## Replay

Run with Python and jsonpointer, Git, jq, Node.js, Bubblewrap, and the workspace's Acorn package installed.

```sh
python3 tools/interpreter_encoder/languages/build.py \
  --sources runs/interpreter-encoder-languages/sources \
  --out runs/interpreter-encoder-languages
node --test tools/interpreter_encoder/apply.test.mjs
```

The collector fetches only the pinned commit for each source and verifies its recorded notice. It writes public and blind program files, public Encode and artifact-conditioned Apply training rows, and a blind prompt file. Apply compares complete JSON values and Boolean arrays, including their types. Both formats use the same Apply worker in fresh Bubblewrap namespaces. Host JavaScript runs in a VM without code generation, and pseudo uses the existing shared interpreter. Deadlines, CPU and address-space limits, and bounded output apply to every invocation.

The [reference observation](reference-observed-2026-12-04.json) records 37 public programs, 116 blind programs and 78 public training rows. Both hand-authored formats match every blind observation. The incomplete direct controls perform a single literal lookup for OpenAPI and apply a filesystem glob to the whole pathname for Git attributes. They match 0 of 24 and 91 of 92 blind programs respectively. The high Git control score reflects the predominance of simple patterns in the held-out repositories.

`sample.py` optionally samples direct JSON predictions first and then one Encode candidate per family and format using an explicitly passed checkpoint gate. A stable hash of the provenance-based ID selects the blind sampling panel without reading expected results. Code candidates run only inside the same bounded Apply worker. Sampling outputs and generated data stay under the selected run directory.

## Frozen model run

The [model observation](model-observed-2026-12-04.json) records the existing gated Tier3C checkpoint with effort 0.1. Direct JSON matched 7 of 8 local references and 8 of 8 Git attributes programs. The eight sampled Git programs all came from CPython.

The model produced host JS and pseudo JSON Pointer interpreters. Both passed 9 public programs and all 24 blind programs after local execution. The initial Git attributes Encode attempts reached their 4,096-token cap without emitting source. A separate 8,192-token compact host prompt produced a valid interpreter that passed 28 public and all 92 blind Git attributes programs, including Django. Compact pseudo emitted an unsupported lexical loop declaration. A separate recursion-only prompt then emitted an unsupported array literal. The pseudo compiler rejected both candidates before execution.

The full blind replay used the already captured artifacts. The sampled candidate source and direct prediction receipts remain in the local run directory. The checked-in report carries the checkpoint, prompts' hashes, stop reasons, artifact hashes and complete-match counts.
