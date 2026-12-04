# Stage5 training source bundle

This versioned bundle contains exact training bytes from the registered specialist and auxiliary sources. The manifest binds the full curriculum registry digest, dataset rows, genuine upstream notices, train-only inventory receipts, and any required file dependencies. The archive leaves private case data embedded in its original authorized training verifier rows. It contains no stand-alone development or evaluation datasets.

## Restore

From the repository root, use Python 3 to verify and restore into a fresh runs directory.

```sh
python3 tools/operator_portfolio/data_bundle.py verify --policy tools/operator_portfolio/portfolio.json
python3 tools/operator_portfolio/data_bundle.py restore --runs /path/to/clean-runs
PYTHONPATH=training .venv-tinker/bin/python tools/operator_portfolio/data_bundle.py check-loader --runs /path/to/clean-runs
```

The ordinary default restore directory is `runs/`. Restore checks the entire bundle and every existing destination first. Existing matches stay in place. If any destination differs, the command refuses to write the bundle into that directory. The clean loader check uses the normal Stage17 weighted source loader and materializes each visual-loop workspace through its actual training environment.

The training inventory projection at `.stage5-bundle/portfolio.train.json` retains the exact registered specialist sources and train parent files. Its receipt paths point to train-only projections with hashes of the original evidence. The full registry remains the authority for promotion. Use the original repository and installed toolchains for execution. The bundle does not replace system runtimes, dependencies, training configuration, or evaluation manifests.

## Repack

Run `data_bundle.py pack --prune --policy tools/operator_portfolio/portfolio.json` when intentionally publishing a new source version. The prune option removes unreferenced managed payloads after the replacement manifest is written. Additional exact upstream Git repositories can be supplied with repeated `--notice-cache` arguments. The notice map records the origin of each copied upstream file or declaration. The gzip streams use a fixed timestamp and store both the compressed and uncompressed SHA-256 digests.

This snapshot restored 63 files from 30 registered sources and loaded all 901 train rows. The additions are 228 SQLite execution tasks, two stateful package tasks, and two package reference trajectories. Their development rows remain outside the bundle. The normal environment materialized all 78 visual-loop rows. The local check found no missing declared runtime conditions on the verification host. Independent packing reproduced the manifest, gzip payloads, and notices byte-for-byte. The manifest maps notices or source-local declarations for all 46 upstream provenance pins. Two Kaitai provenance pins preserve the actual file-local declarations rather than a repository-wide license document. [Manifest](manifest.json) · [Verification receipt](verification.json).
