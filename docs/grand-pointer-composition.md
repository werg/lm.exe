# Composing a sampled JSON Pointer interpreter into a standalone target

A live Tier3C EncodeInterp sample produced a CommonJS JSON Pointer interpreter. This check lowered that exact sample to the shared `lm.pseudo/1` representation, specialized its execution on two fixed OpenAPI references, and emitted independent Node programs from the residual IR. The dynamic inputs were three complete Twilio OpenAPI documents. Two were real revisions of the v2010 API that returned different schema definitions for both references. The third was the pinned Video API definition, where both references miss.

| Stage | Artifact it consumes | Artifact it produces |
| --- | --- | --- |
| Lower | The visible `pointer/encode/lm.pseudo/1` response from the recorded Tier3C request | Shared IR for the generic binary interpreter |
| Specialize | The serialized shared IR and one fixed Twilio `$ref` | Unary shared IR that reads a dynamic JSON document |
| Emit | The serialized unary IR | CommonJS target with a JSONL CLI and a unary export |
| Execute | Only the target, Node, and the dynamic document | A flat JSON value, a missing result, or a structured error |

The specializer walks the supplied IR, evaluates the static string and array operations that decode the reference, and unfolds recursive calls as the static path index advances. It keeps runtime object/array checks and property reads in the residual according to the supplied interpreter. The backend emits the residual expressions as JavaScript. Running the target in a separate sandbox mounts the target and Node runtime without the generic interpreter, compiler, static-reference argument, or IR. The original sampled CommonJS interpreter runs in its own sandbox as a separate check on the lowering.

The chain passed 12 of 12 observations at each stage across two interpreters, two pinned references, and three documents. Holding the sampled interpreter fixed and swapping the recording-source reference for the message-direction reference changes the emitted target and the returned values. Holding the reference fixed and swapping in the existing recursive control interpreter changes the emitted target and changes the natural miss from an undefined result to an `Unresolved pointer` exception. Each interpreter retains its own error convention through lowering, specialization and standalone execution. CPython `jsonpointer` 2.4 and jq 1.8.1 independently agreed on the presence and contents of the resulting schema values.

The supported profile uses local percent-free fragments and the pure recursive IR subset used by the sampled implementation. The verifier records explicit rejections for a percent-encoded reference and the separate sampled host-JS interpreter, whose mutable iteration falls outside this profile. The two sampled-interpreter residuals occupy 4,603 and 4,605 compact IR bytes, compared with 4,603 bytes for the generic IR. The runnable targets are 1,416 and 1,418 bytes, including the JSONL CLI. These size counts describe different representations and the experiment measures semantic agreement on this workload.

Run with Python `jsonpointer`, jq, Node and Bubblewrap installed. The encoder directory supplies its original private sampled outputs, public protocol and blind provenance. The driver fetches the pinned complete documents into the cache and checks that the two references occur in the harvested v2010 revision.

```bash
python3 tools/universal_ir/pointer-compose.py \
  --encoder-run runs/interpreter-encoder-languages \
  --output runs/grand-pointer-composition
```

[Verification report](../runs/grand-pointer-composition/report.json), [sampled shared IR](../runs/grand-pointer-composition/sampled-interpreter.json), [recording residual](../runs/grand-pointer-composition/sampled-recording.pseudo.json), [standalone recording target](../runs/grand-pointer-composition/sampled-recording.cjs)
