# Self-application in shared lm.pseudo IR

`lm.mix` is an online partial evaluator for a first-order subject subset of `lm.pseudo/1`. Its source notation is compiled once with the normal shared IR compiler. Generation and execution then use the shared IR evaluator in separate Bubblewrap workers. All workers receive just one executable module and its explicit arguments. The specialization and execution stages do not load external Scheme interpreters, Similix, the host implementation of the mixer, or other projection artifacts.

The mixer propagates immutable static JSON data, specializes conditionals, folds a bounded set of primitive operations, and memoizes first-order variants by procedure and static arguments. It emits ordinary shared IR functions and a CommonJS entry. Generated modules carry an `entry` metadata field identifying that entry. A variant removes the bound formals from its signature. An active variant is allocated before its body is processed, so recursive calls refer to the emitted function. The unfolding counter is marked dynamic when the mixer specializes itself to avoid generating a variant for every counter value.

| Stage | Executed module | Bound arguments | Result |
| --- | --- | --- | --- |
| F1 | `M` | `I`, then guest definitions and entry | Standalone target `T(args)` |
| F2 | `M` | `M`, then the interpreter as the inner program | Standalone compiler `C(bindings)` |
| F3 | `M` | `M`, then `M` as the inner program | Standalone generator `G(bindings)` |
| F3 continuation | `G` | The interpreter as the inner program | Standalone compiler `C(bindings)` |
| Compiler application | `C` | Guest definitions and entry | Standalone target `T(args)` |

The verifier reads the pinned upstream cogen Scheme interpreter and guest programs as datums, then mechanically lowers the interpreter's first-order definitions to shared IR. Racket runs the original interpreter independently. The executable port covers the proper-list, symbol, Boolean, and exact bounded integer operations exercised by these guests. Unsupported Scheme primitives surface as errors if reached. The mixer supports local bookkeeping mutations in its own IR and takes immutable bindings. Static data is immutable JSON. The separate effectful replay exercises mutable dynamic identity and deferred filesystem effects. Arbitrary JS and unsupported Scheme forms remain outside the verified subset.

| Upstream guest | Dynamic inputs | Verified F1/F2/F3 executions | Original IR → target IR | Generic / target IR procedure calls |
| --- | ---: | ---: | ---: | ---: |
| Primality tests | 10 | 30 | 96,501 → 20,956 bytes | 26.6× fewer |
| Integer powers | 11 | 33 | 96,501 → 17,424 bytes | 25.2× fewer |
| Knuth–Morris–Pratt search | 11 | 33 | 96,501 → 58,351 bytes | 14.4× fewer |

The panel contains 17 upstream observations and 15 additional runtime inputs checked in native Racket. The runner constructs runtime cases after generating all artifacts for that guest. F2 and F3 produce byte-identical compilers, and all three routes produce byte-identical targets per guest. The targets expose only the dynamic argument list. Their largest serialized data literal is two bytes. The target compiled for the upstream square function runs successfully and disagrees with the power oracle on 9 of 11 inputs. Generated compiler and generator code retains generic specialization operations on dynamic data while the fixed program's declaration table is precomputed. Compiler and generator artifacts grow compared to the mixer. The call-count ratios describe shared IR instruction execution and do not estimate wall-clock speedup.

Run from the root with Node.js, the installed Acorn package, Git, Racket with R5RS and JSON support, and Bubblewrap.

```sh
node tools/futamura/lm_mix/replay.mjs runs/lm-mix
```

[Archive of the exact generated modules](evidence/artifacts.tar.xz) · [Native and stage receipt](evidence/observed.json) · [Pinned cogen interpreter and guests](https://github.com/darius/cogen/tree/8aef5822bb49b22b840a8f7ac0f9b27d7112e1cf) · [Upstream GPL-3.0 notice](https://github.com/darius/cogen/blob/8aef5822bb49b22b840a8f7ac0f9b27d7112e1cf/LICENSE)

## Frozen generator applied to a second interpreter

The Mixwell replay restores the exact generator from the first archive and checks its SHA-256 before supplying a new interpreter. The subject is a direct port of Anders Bondorf's Mixwell interpreter for upstream `examples/app.mw`. The port implements the original pattern dispatch and environment constructors over proper lists. The oracle runs the original Scheme Mixwell implementation with its primitive declarations, using only the Similix runtime loader. The host specialization modules are absent from this oracle directory.

F1, F2, and F3 each match all eight native list observations. This includes the four established witness cases and four additional inputs with nested lists, symbols, and signed integers. The independently produced compilers match byte for byte, and all three residuals match. F3 used the archived shared-IR generator before any Mixwell-specific compiler or target existed.

```sh
node tools/futamura/lm_mix/mixwell-replay.mjs runs/lm-mix-mixwell
```

[Mixwell source and examples](https://github.com/shih-liang/Similix/tree/44ac2d70fbb1367bb6029d1267a7adc282b5415a/examples) · [Verification receipt](evidence/mixwell-observed.json) · [Generated modules](evidence/mixwell-artifacts.tar.xz)

## Frozen model interpreter → shared IR generator → Twilio targets

The same archived generator produces a compiler for the exact Stage58 Tier3C JSON Pointer interpreter emitted by the existing encoder pilot. The receipt binds the unchanged 4,604-byte artifact by SHA-256. A deterministic closure conversion lifts the nested recursive walker and turns its one immutable captured path array into an explicit argument. The verifier checks the original and the converted IR independently against jq. No new model sampling was used.

The resulting compiler specializes the interpreter to two pinned OpenAPI references from Twilio. The mixer folds the known string slicing, splitting, the sampled pointer-escape replacement operations, and the static one-argument decode callback. Each target accepts only a full dynamic JSON document and retains the sampled interpreter's undefined result on a missing reference. The panel crosses both references with two different v2010 API revisions and a Video API document. F1, F2, and F3 each match all six independent jq observations, and targets match byte for byte per reference. Each reference's three document runs reduce from 8, 8, and 7 IR calls to 5, 5, and 4. The actual generated target files grow to 4,833 and 4,835 bytes. Substituting the recording target for the message target disagrees on the two positive documents and preserves the common miss.

```sh
node tools/futamura/lm_mix/pointer-replay.mjs runs/lm-mix-pointer
```

The reference coverage is two pinned local percent-free fragments and the observed complete documents. The closure conversion is constrained to the hash-bound sampled module layout. This does not qualify a general JavaScript closure converter, arbitrary encoder output, or host effects.

[Frozen model interpreter](evidence/pointer-sampled.ir.json) · [Twilio execution receipt](evidence/pointer-observed.json) · [Generated Pointer modules](evidence/pointer-artifacts.tar.xz) · [Original encoder and native observations](../../../docs/grand-pointer-composition.md)

The held GitHub panel restores the same model interpreter and generator on 15 new response references across three complete upstream documents. It checks all 45 resolved schemas and runs the actual documented payloads through an independent native OpenAPI schema validator. The panel and exact stages are published as development-only artifacts. [Held GitHub consumer replay](held/README.md)

## Imperative programs with dynamic filesystem and tape effects

The Brainfuck panel uses the self-applied mixer to bind real OSS guest source and bracket tables while retaining a caller-owned mutable tape and actual filesystem I/O. All three projections agree with the native interpreter across 36 target executions. Staging controls reject a static tape and distinguish an unchanged return value from a missing output file. [Effectful replay, receipts, and artifact limits](effect/README.md)
