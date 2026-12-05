# Futamura projection 1 with weval and Lua

The Bytecode Alliance's `weval` partially evaluates the PUC-Rio Lua VM compiled to WebAssembly. This run fixes the actual bytecode of three upstream `testes/bitwise.lua` closures. Each guest retains the original Lua function body, with a small loader that returns the named closure. The two integer operands remain runtime inputs. The source pin includes Lua 5.5.1 development code. [Lua guest source](https://github.com/lua/lua/blob/84f4a3763ce47e4a517e719d821275ce2625b20b/testes/bitwise.lua) · [Lua license](LUA-LICENSE) · [weval v0.5.1 source](https://github.com/bytecodealliance/weval/tree/47164ae9e5bacfdcc23ddaeb2fa491c8f61c644d)

Wizer initializes the interpreter and compiles the guest to its Lua bytecode. The bridge registers its instruction buffer as static memory and marks the bytecode program counter as a specialization context, including at PC changes before control-flow joins. `weval` emits a specialized VM function and installs a pointer to it in the resulting module. The runtime verifies dispatch to that function with an entry counter. The specialization applies to the selected Lua prototype. In `rrotate`, the outer specialized closure invokes the ordinary VM for its Lua helper call. The WASI port excludes standard-library modules irrelevant to the guests and traps on Lua error unwinding because this build lacks a compatible `setjmp` implementation. The scoped claims concern valid calls on the selected kernels. [VM bridge](lua.patch) · [Runtime driver](driver.c)

A generic Wizer snapshot and the specialized target both run in V8. The verifier also loads each specialized module by itself in a fresh Bubblewrap world with no external Lua source, native Lua executable, compiler, or specializer. Direct execution of the same Lua kernel in unmodified GCC-compiled Lua matches an independent Python integer oracle over signed 64-bit inputs, boundary shifts and deterministic random runtime cases. The negative control presents the real left-rotate residual as an arithmetic-shift artifact. [Machine receipt](evidence/observed.json)

| Kernel | Native matches | Generic / specialized VM IR instructions | Generic / specialized WASM bytes | Generic / specialized warm time |
| --- | ---: | ---: | ---: | ---: |
| Left rotate | 128/128 | 3,981 / 479 | 196,940 / 200,224 | 1.36× |
| Arithmetic right shift | 128/128 | 3,981 / 717 | 197,047 / 201,750 | 1.43× |
| Right rotate | 128/128 | 3,981 / 99 | 197,467 / 198,276 | 1.26× |

The wrong-guest substitution disagreed with the arithmetic-shift oracle on 72 of 128 inputs. The largest dispatch-table branch in the emitted function has 17 alternatives, down from 84 in the generic VM IR. The complete module retains the generic VM and the specialized module grows by 809–4,703 bytes on this run. Snapshot bytes varied across runs using Lua's standard state initializer.

The receipt distinguishes the complete WASM module size from the operation count of the specialized Waffle IR function. Runtime measurements are median warmed wall-clock nanoseconds per call across five interleaved batches of 100,000 calls. Timings include the JavaScript-to-WASM call boundary, the Lua C API and runtime overhead. Every timed batch checks its result checksum. Snapshot and specialization wall time is measured separately and excludes the initial C-to-WASM build.

## Replay

On x86-64 Linux, use Git, GCC, Bubblewrap, Node.js 22, and the project's Python environment. The runner downloads the pinned WASI SDK and weval release binaries, checks their SHA-256 digests, and fetches exact Git objects for the Lua and weval sources.

```sh
PYTHONPATH=training .venv-tinker/bin/python tools/futamura/weval/replay.py
```

The output includes each runnable WASM, the original and emitted VM IR, stage logs and the verification receipt. The pipeline qualifies a distinct WASM F1 substrate.

## Scalar Apply teaching view

The train-only shard contains 12 source-conditioned questions from one pinned Lua lineage. The user message supplies the exact readable guest closure and two decimal strings that preserve signed 64-bit inputs. The assistant message supplies the exact resulting JSON integer. Four rows per closure were checked by running the exact specialized WASM from the native receipt. The observation boundary is a pure scalar return. The aggregate receipt records compiled instruction counts and module bytes separately from the training prompts and labels. [Training rows](evidence/apply-train.jsonl) · [Export receipt](evidence/apply-observed.json)

The published artifact archive contains the three verified modules. The verifier extracts only the requested guest, validates its SHA-256, and checks that the specialized entry ran. An optional `answer` field requests exact JSON-integer grading and exits with status 1 on a mismatch. The same binaries can answer fresh cases without reading an oracle table.

```sh
PYTHONPATH=training .venv-tinker/bin/python tools/futamura/weval/apply.py apply <<'JSON'
{"guest":"lrotate","args":["2147483648","1"],"answer":1}
JSON
```

The published `targets.tar.xz` is tied to the exact native receipt. Exporting it requires the matching run directory from `replay.py`. The archive includes runtime code from wasi-libc and LLVM compiler-rt linked by WASI SDK 28. [Lua license](LUA-LICENSE) · [weval license](WEVAL-LICENSE) · [Linked runtime notices](licenses)

## Additional left and right shift guests

The same independent weval engine specializes two more unmodified upstream Lua closures, `bit.lshift` and `bit.rshift`. Each specialized WebAssembly module matches native Lua and the integer oracle on 128 cases. The left-shift residual disagrees with 36 of the right-shift oracle's cases. The matching generic snapshots execute the original VM with zero specialized calls on the teaching inputs. The native evidence covers F1, with four exact left-shift Apply rows and four prompt-only right-shift development rows. [Receipt](evidence/shift-observed.json)

```sh
PYTHONPATH=training .venv-tinker/bin/python tools/futamura/weval/replay.py --held-shifts --out runs/weval-lua-held-shifts
PYTHONPATH=training .venv-tinker/bin/python tools/futamura/weval/stage5.py
```
