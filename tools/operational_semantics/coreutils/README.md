# Cross-implementation utility observations

This train-only corpus uses literal tests from one pinned Toybox repository as
fixture inputs. It compares two independently installed native binaries,
BusyBox and Rust uutils. The rows teach a scalar CLI observation contract
covering exit status, exact stdout and stderr, and the final sandbox working
directory. The two binaries are execution oracles for the same fixture
lineage.

The collector decodes the five test fields with the pinned Toybox harness's
Bash `echo -ne` convention. It accepts plain literal argv and rejects general
shell workflows and external setup. Two explicitly recognized projections
retain file effects from the original fixtures. For `sort -o`, the original
`cat` expectation becomes the written file's expected content. For `tee`,
the original stdout/file equality check becomes an exact stdout plus output
file observation. Rejected cases and native implementation disagreements
stay in the report.

Every retained fixture matches the upstream expected stdout or projected file
bytes, returns zero with empty stderr, and yields the same complete regular-file
world in both boxed native implementations and a repeat of each. The observed
scope is the working directory. Stage17 verifies strict JSON observations and
checks concrete altered status and file-mode controls. No model was sampled.

Run from the repository root with the pinned archive and exact distro binaries
described in the evidence report.

```sh
PYTHONPATH=training .venv-tinker/bin/python tools/operational_semantics/coreutils/collect.py
```

The generated `runs/utility-ports/coreutils/train.jsonl` is the canonical
training export. The adjacent report includes the binary digests, fixture
revision and archive checksum, notice digests, and per-case receipts. The
collector preserves the Toybox license and both distro copyright notices in
the output directory. Case receipts resume the same protocol without
rerunning already observed cases.
