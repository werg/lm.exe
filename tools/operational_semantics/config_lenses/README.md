# Native Augeas bidirectional configuration

The corpus edits the `[Unit]` description in real CUPS, Avahi, NetworkManager and Podman systemd unit fixtures. Each replacement and each wrong-state control uses a distinct Description literal from another unit in the same pinned upstream repository. CUPS, Avahi and NetworkManager supply training units. Podman supplies the project-disjoint evaluation. Both partitions use the same pinned Augeas lens to test transfer to new configuration documents.

Each independent world loads the exact staged file with `augtool` and `Systemd.lns`, checks that saving the initial value preserves all bytes, writes and saves the donor description, then reopens the file in a new Augeas process. The collector checks the complete final file with an independent one-line replacement and rejects any extra path. A second identical put must preserve all bytes. A deliberately different donor must change the file and the independently read description. The two successive puts must converge on the final donor’s file and consumer observation. Two fresh worlds must return identical results.

The independent reader is `systemd-analyze verify --man=no --generators=no` in an offline, capability-free namespace. It checks the unit in isolation and extracts the Description only when the exact input fragment appears in a loaded unit block. The raw exit status can be nonzero because companions or installed application binaries are absent. It is included as fixed fixture context. These data cover declarative parsing and persisted file state. Unit processes and generators are never started.

The collector instantiates known upstream configure macros using the explicit substitution table in `collect.py`. It records the original and configured byte digests. The bundled Augeas lens is checked byte for byte against the pinned upstream source file. Each redistributable upstream source has its exact project notice under `notices/`.

## Reproduce

From the repository root, acquire the five pinned GitHub source archives named `runs/augeas-workloads/src/<project>.tgz` using the project and revision in [pins.json](pins.json). Use `https://codeload.github.com/<repo>/tar.gz/<revision>`. The runner checks each archive’s SHA-256. Acquire the following Debian-format packages from the Ubuntu Resolute signed index and extract them unprivileged with `dpkg-deb -x <package> runs/augeas-workloads/runtime`.

```sh
mkdir -p runs/augeas-workloads/debs runs/augeas-workloads/runtime
cd runs/augeas-workloads/debs
apt-get download augeas-tools=1.14.1-1build4 augeas-lenses=1.14.1-1build4 libaugeas0=1.14.1-1build4
cd ../../..
for package in runs/augeas-workloads/debs/*.deb; do
  dpkg-deb -x "$package" runs/augeas-workloads/runtime
done
PYTHONPATH=training .venv-tinker/bin/python tools/operational_semantics/config_lenses/collect.py
```

The observed systemd binary, package hashes, and train-only receipt are in [observed.json](observed.json). The local `runs/augeas-workloads/report.json` retains both partitions' native controls. The normal single-turn interpreter verifier checks one JSON object with both reads, consumer observations, saved file path, and complete final file contents.

The observed release contains 11 training and five project-held-out rows. A separate collector run regenerated both row shards and all notices byte for byte. All 16 rows produced ordinary Stage17 loss targets. The strict grader accepted each native result and rejected the unchanged-file, stale-read, wrong-consumer, and missing-save mutations.
