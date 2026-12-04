# Native Flow Chart Language specialization

The original pe-gen C specializer generated six residual FCL programs from five upstream sources. The original source and each generated artifact ran in separate Bubblewrap worlds using the recovered C interpreter. The residual world contained the interpreter and residual program. All 24 native observations agreed with an independent arithmetic oracle. Repeated generation reproduced the same six artifacts. A control that changed the fixed exponent returned 81 in place of 243 and failed semantic grading.

The pinned pe-gen revision is GPL-3.0-or-later. On this toolchain, both unmodified binaries aborted on the upstream power example. The local patch initializes the interpreter's store, checks positional arity, aligns integer division and modulo with the FCL specializer, accepts signed literals in the residual syntax, and fixes the specializer's copied string boundaries, residual label capacity, block list initialization, and residual argument order. It retains the upstream specialization algorithm and uses unmodified upstream FCL files.

| Profile | Native matches | Source bytes | Residual bytes | Original CPU / residual CPU |
| --- | ---: | ---: | ---: | ---: |
| Power with fixed exponent | 6/6 | 339 | 172 | 2.76 |
| Power with fixed base | 6/6 | 339 | 4,887 | 0.42 |
| Euclid with fixed first argument | 5/5 | 373 | 327 | 1.12 |
| Euclid modulo with fixed first argument | 5/5 | 361 | 297 | 1.01 |
| Fibonacci with all inputs fixed | 1/1 | 373 | 47 | 134.32 |
| Next perfect number with all inputs fixed | 1/1 | 1,467 | 43 | 9,018.40 |

CPU time is the median of five alternating batches, normalized per call. Each timed run checked the aggregate result. The harness parses each program before starting the process CPU clock and excludes specialization, parser startup, and subprocess startup. The two fully static profiles return constants after specialization. Their ratios do not include the one-time cost of doing the computation during specialization. The power profile with fixed base emitted a larger program and ran slower.

The train-only JSONL contains the six exact verified artifacts as assistant completions. All six rows passed the Stage17 text renderer with a maximum length of 2,691 tokens. Use `tools/futamura/fcl/evidence/train.jsonl` as a standard conversational SFT source. Each row includes the pinned source file, revision, repository, license and binding prompt. No project-disjoint evaluation shard or model run was created.

The documented `fcl_spec mix` target calls CMix. The sandboxed build failed because `cmix` was unavailable. The executable evidence covers program specialization and residual reuse.

```sh
.venv-tinker/bin/python tools/futamura/fcl/verify.py
```

The runner uses GCC, GNU Make, Bubblewrap, Flex and Bison. If Flex and Bison are installed in an extracted tool root, supply it via `--tools`. The output directory contains the separate runnable FCL artifacts, JSONL and verification receipt.

[Verified train shard](evidence/train.jsonl) · [Native checks and timing](evidence/proof.json) · [Renderer check](evidence/renderer.json) · [Upstream source](https://github.com/bonii/pe-gen/tree/2a99b7cf27ee075ae4e5129a8e4ed23424c8b104) · [GPL notice](COPYING)
