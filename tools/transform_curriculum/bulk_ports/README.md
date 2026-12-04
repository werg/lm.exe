# Bulk native parallel ports

This collector checks pinned independent OSS implementations of JSON Patch, CSV, YAML, and TOML against upstream fixtures shared across languages. It uses actual Python, JavaScript/TypeScript, Ruby, and Go parser implementations. Go targets compile offline in the existing Wave53 sandbox. The interpreter adapters run in fresh isolated namespaces. The adapters supply a common stdin and JSON result boundary without recreating the underlying operations.

The native proof requires both observations of an implementation to match the upstream expectation. A pair receives credit for a case only when both implementations qualify independently. The report keeps distinct repository pairs, implementation programs, unique fixture inputs, and pair–case observations separate. A normalization that belongs to the format boundary, such as TOML typed number/date serialization, is also applied to the upstream result. CSV uses the first row as the field names, YAML preserves the full document stream, and JSON Patch returns the complete document after the ordered edit sequence. The cohort measures ordinary document editing and decoder behavior.

The implementation and fixture pins appear in `pins.json`. Git objects and generated datasets live under `runs/bulk-ports`. Per-implementation receipts are written independently, with fingerprints over the panel and collector inputs. Errors in one implementation are retained without stopping the others. When running only a subset of families, the combined report preserves already-collected reports for the other families. Actual OSS notices are retained next to the generated evidence. [JSON Patch tests](https://github.com/json-patch/json-patch-tests), [CSV Spectrum](https://github.com/max-mapper/csv-spectrum), [YAML Test Suite](https://github.com/yaml/yaml-test-suite), [TOML Test](https://github.com/toml-lang/toml-test).

## Replay

```sh
PYTHONPATH=training .venv-tinker/bin/python tools/transform_curriculum/bulk_ports/collect.py fetch
PYTHONPATH=training .venv-tinker/bin/python tools/transform_curriculum/bulk_ports/collect.py collect
PYTHONPATH=training .venv-tinker/bin/python tools/transform_curriculum/bulk_ports/curriculum.py
```

The Wave53 export uses the shared valid-result cases for Go-target tasks. It batches private fixture inputs to exercise complete executable boundaries through the normal `TransformRepoEnv`. The reference replay publishes the pinned upstream implementations with only adapters and offline module path adjustments. The default reference set contains one source–target example per qualifying family. `--replay-all` exercises all exported rows. No model or optimizer runs from this collector.
