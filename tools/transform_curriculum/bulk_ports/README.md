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

## Native results

| Workload | Programs | Repository pairs | Distinct inputs in panel | Inputs qualified by a pair | Qualified pair–case observations |
| --- | ---: | ---: | ---: | ---: | ---: |
| RFC 6902 JSON Patch | 4 | 6 | 108 | 108 | 620 |
| CSV | 3 | 3 | 8 | 7 | 21 |
| YAML | 3 | 3 | 373 | 320 | 860 |
| TOML 1.0 | 4 | 6 | 699 | 699 | 4,077 |
| Total | 14 | 18 | 1,188 | 1,134 | 5,578 |

Seventeen pairs cross languages and one compares two distinct Go TOML repositories. The suites exercise shared, format-level behavior. Coverage excludes prototype-mutation requests, non-UTF-8 TOML inputs, ambiguous CSV fixtures, and non-JSON YAML results. Fixture conformance does not certify complete specification coverage. The Wave53 tasks cover valid cases only and have no held-out project evaluation. The Go TOML adapters use native typed-value spellings and the Wave52 comparison canonicalizes those spellings, so TOML is currently native evidence only.

## Portable export

`training-export.tar.gz` contains the exact Wave53 training tasks and upstream reference tool trajectories, the Wave52 grouped reports and per-engine native results, a member-level SHA-256 manifest, and the upstream notices. The CSV Spectrum and JSON Patch suite repositories declare their licenses in package metadata. Those original metadata files are included. The remaining notices include Go YAML's Apache notice and the original Ruby CSV and Tomli supplemental files.

The seven Wave53 tasks across JSON Patch, CSV, and YAML all passed normal tool-based reference replay. They exercise 214 fixture instances across the seven tasks in 66 verified CLI invocations, including 24 public invocations. Each reference is the pinned upstream target, exercised through ordinary repository tools.

Extract the archive into a fresh directory to read the self-contained JSONL training rows under `curriculum/`. Both public tests and private verifier inputs of train tasks are present. The private payload is consumed by the environment verifier and is outside the learner-visible tool surface. Recreate the bundle after `curriculum.py --replay-all`.

```sh
PYTHONPATH=training .venv-tinker/bin/python tools/transform_curriculum/bulk_ports/archive.py \
    tools/transform_curriculum/bulk_ports/training-export.tar.gz
```

## Directed runtime targets

The full direction audit exercises all 12 ordered pairs among Go, JavaScript, Python and Ruby. It covers 34 implementation routes across 14 pinned repositories and 1,134 unique conformance inputs. All 9,812 route–fixture combinations agreed on native source and target execution in fresh worlds. The release adds 27 routes beyond the seven previously registered Go targets. The TOML cases preserve tag type and numeric value across serialization differences. Rejected documents compare the rejection status across language-specific exception names. TypeScript-authored implementations in this cohort are represented by their compiled CommonJS modules. [Route evidence](directed-observed.json)

Run the collector from the prepared upstream source caches, then pack the route archive. To verify the checked-in references using only the restored additional training rows, run the replay command. Replay restores each target, re-executes its public and private cases, and swaps the order of discriminating requests in a hidden batch. All 27 additional routes rejected the swapped control. [Independent replay](directed-replay.json)

```bash
PYTHONPATH=training .venv-tinker/bin/python tools/transform_curriculum/bulk_ports/directions.py
PYTHONPATH=training .venv-tinker/bin/python tools/transform_curriculum/bulk_ports/directed_release.py pack
PYTHONPATH=training .venv-tinker/bin/python tools/transform_curriculum/bulk_ports/directed_release.py replay
```
