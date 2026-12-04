# Native JSON Schema specialization

The static input is an upstream schema. The dynamic input is a JSON document. The generated target is a standalone CommonJS validator. Ajv 8.17.1 compiles the schema; a separate filesystem namespace executes the residual with the original validator absent. Every admitted program matches the upstream outcomes and Python jsonschema on both accepting and rejecting inputs. The producer saves the real dynamic cases and output checksums for replay.

This collection contains 239 training schemas from JSON-Schema-Test-Suite and 79 development schemas from SchemaStore, with 1,388 dynamic assertions in total. The repository split applies to this workload. Dialects are selected using the upstream suite's ordered compatibility constraints. Remote references, assertion-mode formats and unsupported values are excluded. [Qualification receipt](observed.json)

The eight alternating paired timing batches compare the cached normal Ajv validation path with a closed generated function. Each batch exercises eight repetitions of all upstream inputs for that candidate. Timings include JS realm differences, and construction cost includes validation compilation and source generation. Inspect per-case size and break-even before using performance rewards. [Per-case timings](costs.json.gz)

Run `python3 tools/operational_semantics/schema_specialization/collect.py --out runs/standalone-schema` with Bubblewrap, the pinned fixture repositories under `runs/transform-sources`, the Debian Node runtime with Ajv 8.17.1, and Python jsonschema/referencing. The producer keeps native targets, timings and a separate compressed case key under the output directory.
