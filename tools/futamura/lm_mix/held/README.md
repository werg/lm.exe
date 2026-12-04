# Held interpreter-to-consumer replay on GitHub OpenAPI

This development panel starts from the original Stage58 encoder description and its recorded model output. Both byte sequences match the original sampling receipt. Lowering the recorded CommonJS source reproduces the exact earlier shared IR, and closure conversion reproduces the archived lifted interpreter. The frozen `lm.mix` generator accepts that interpreter and regenerates its compiler. No model is called during replay. [Original interpreter composition](../../../../docs/grand-pointer-composition.md) · [Frozen description](evidence/description.txt) · [Recorded encoder output](evidence/encoded-interpreter.cjs)

The new static programs are 15 actual response `$ref` strings published by GitHub at one pinned repository state. Each is compiled before the execution stage receives any OpenAPI document or example. The held inputs cross the 15 programs with three complete upstream descriptions for github.com, GHES 3.18, and GHES 3.19. Each input supplies its existing documented response example without rewriting it. The standalone F3 target gets only the full document. F1, F2, and F3 produce byte-identical targets per reference. [Pinned GitHub API descriptions](https://github.com/github/rest-api-description/tree/1a0299db2bb18ac99a6321d1211d9da8664a9dba/descriptions)

The original interpreter and all 45 standalone F3 target executions match the full schema values resolved independently by CPython jsonpointer. Each value returned by the standalone target then goes to the pinned OpenAPI Schema Validator's OAS 3.0 response validator. It validates the actual documented payload using the document's components for local references. The 45 final consumer observations match the native resolver/validator chain, including structured diagnostic paths. The upstream examples produce 35 accepts and 10 rejects under this validator, and both outcomes remain in the development panel. [Native OpenAPI consumer](https://github.com/python-openapi/openapi-schema-validator/tree/140092da18d0c994c7b766a5f0e07d4c795f7c0f)

| Substitution | Observed result |
| --- | --- |
| The Pointer compiler in the generator slot | Rejects an unexpected static program binding. |
| The Mixwell interpreter in the generator input | Produces a running Mixwell compiler that rejects the Pointer reference binding. |
| The frozen Mixwell compiler in the Pointer compiler slot | Rejects the Pointer reference binding. |
| The compiled rate-limit target in the API-root target slot | The native consumer rejects all three documented root payloads, which their intended schema accepts. |

The archive retains the exact generated IR stages. The development cases identify the upstream schema and response example locations, plus their native observations and document digests. The replay fetches and verifies the complete upstream documents and the exact native consumer wheel when they are absent from the local cache. No development cases enter the training sources.

Run from the root with Node.js, Bubblewrap, the repository JavaScript dependencies, and Python with jsonpointer, jsonschema, and referencing installed.

```sh
python3 tools/futamura/lm_mix/held/qualify.py
python3 tools/futamura/lm_mix/held/qualify.py --restore --out runs/lm-mix-held/restore-check
```

[Held cases](evidence/development.jsonl) · [Observed results](evidence/observed.json) · [Portable IR stages](evidence/stages.tar.xz)
