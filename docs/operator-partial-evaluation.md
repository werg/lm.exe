# Stage 4A specialization on jq and Natvis

Two deterministic specializers produce standalone residuals from pinned OSS
consumer workloads:

- The Wave 52 filter becomes a direct field predicate and projection over
  ODEFormer JSON records. The residual contains no query file or jq runtime.
- The nlohmann/json Natvis template becomes a direct renderer over dynamic
  ABI namespace lists. Specialization folds constant macro calls, their
  branches, and the static default-base loop. The generator's upstream
  `abi_info` function supplies the valid ABI tags and ordering. The residual
  writes the actual `result.natvis` file using only Python's standard library.

Run from the repository root with the Wave 52 evidence bundle, the pinned
`runs/transform-sources/json` objects, Python 3, system Jinja and MarkupSafe,
bubblewrap, strace and the verified jq 1.8.1 binary on the host.

```bash
.venv-tinker/bin/python tools/eval-operator-pe.py --output runs/operator-pe
```

Specialization receives only the static program or template and runs with a
read-only runtime world. Reference and residual then run in new sandboxes
with explicit mounts. The residual sandbox lacks both original engines
and the static inputs. The checker compares typed JSON values and the
complete final filesystem snapshot. Natvis also compares the exact bytes
of the written result, and its warm batches report each write's digest.
Each fresh case rejects substitution of another dynamic case. The controls
also alter the static jq predicate or Natvis type definition and reject
engine-forwarding source.

Each cold trial uses a new process and filesystem with the normal host
page cache. Each warm trial runs twelve inputs through one process and
amortizes startup across the batch. The runner shuffles which arm runs
first within a pair. It reports wall times including sandbox startup and
observed regular-file runtime footprints from separate strace runs. The
footprint counts the executable and files actually opened during the
documented trial. Break-even divides the one-time specialization time by
the median paired saving per call when that saving is positive.

`runs/operator-pe/manifest.json` includes the source and artifact hashes,
scope, per-case results, controls, size measurements, raw paired timings
and break-even estimates. The output also preserves each residual, its
reference inputs and entry point, and the Natvis license. This qualification
applies to the selected jq record schema and valid Natvis namespace inputs.

## Measured results

| Residual | Fresh cases | Reference text to residual source | Runtime read footprint | Cold speedup | Warm speedup | Cold / warm break-even calls |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Wave 52 jq projection | 4 | 89 B → 411 B | 4.40 MB → 11.62 MB | 0.54× | 0.79× | No finite break-even |
| Natvis rendering | 4 | 9,927 B → 13,375 B | 13.99 MB → 11.70 MB | 2.55× | 1.94× | 2 / 13 |

Both residuals matched every fresh case, rejected all eight tampered-static
runs and rejected distinct-input substitutions on every case. The jq
residual removes query evaluation and incurs Python startup and runtime
costs. The Natvis residual expands some source fragments while reducing
runtime dependencies and latency on this host.
