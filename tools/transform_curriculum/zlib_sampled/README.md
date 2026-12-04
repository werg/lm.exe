# Sampled zlib pufftest recovery

The original base-teacher task reached 8,000 tokens without submitting. Its two captured Go files failed public-first verification because the decoder used the Go keyword `type` as a variable. Adding only a standard `go.mod` produced identical diagnostics. The trusted verifier builds this task with `GO111MODULE=off`.

The qualified offline patch fixes the decoder's Go declarations and completes the CLI wiring for the sampled two-file implementation. It retains the sampled decoder, uses no third-party dependencies and builds without a module manifest. Removing `main.go` fails the entry point check in the native build. Removing `puff.go` leaves the CLI's calls to `puff` undefined.

The patched build matched the original two public and three concealed cases. It also matched pinned upstream C on ten independent observations using real Go standard-library inputs and native DEFLATE encoding. These cover stored, fixed and dynamic blocks, file and stdin reads, a wrapped stream with an offset and unused trailing bytes, truncated input, and input and argument errors. Each comparison includes exact stdout and stderr bytes, process exit, and the final filesystem tree. The qualification covers the original valid-stream contract and the listed independent cases.

The aggregate receipt preserves both failed public-first attempts, the unassisted task outcome, and hashes of the assistance and binaries. The compressed capture preserves the exact original two files as replay evidence. This recovery adds no training rows.

```sh
PYTHONPATH=training .venv-tinker/bin/python tools/transform_curriculum/zlib_sampled/replay.py
PYTHONPATH=training .venv-tinker/bin/python tools/transform_curriculum/zlib_sampled/replay.py --repair
```

Replay uses the original campaign row and C source snapshot, the pinned zlib Git objects in `runs/transform-sources/zlib`, and the three digest-pinned flate inputs from Go 1.24.2. Outputs are written to `runs/sampled-zlib-repair`.
