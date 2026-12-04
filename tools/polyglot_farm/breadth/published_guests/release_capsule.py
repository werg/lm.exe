"""Pack the published guest shard and its byte-pinned replay evidence."""
import argparse
import gzip
from io import BytesIO
import json
from pathlib import Path
import tarfile

from collect import digest, wire


def pack(root, output):
    report = json.loads((root / "report.json").read_bytes())
    expected = {
        "train.jsonl": report["exports"]["train"],
        "preflight.json": report["preflight_sha256"],
        "LICENSE": report["license_sha256"],
        "upstream.tar.gz": report["fixture_archive_sha256"],
        "native.private.json": report["receipts_sha256"],
    }
    files = {"report.json": (root / "report.json").read_bytes()}
    for name, sha256 in expected.items():
        raw = (root / name).read_bytes()
        signed = wire(json.loads(raw)).encode() if name == "native.private.json" else raw
        if digest(signed) != sha256:
            raise ValueError(f"{name} digest differs from the qualification report")
        files[name] = raw
    with output.open("wb") as file, gzip.GzipFile(filename="", fileobj=file, mode="wb", mtime=0) as compressed:
        with tarfile.open(fileobj=compressed, mode="w") as archive:
            for name, content in sorted(files.items()):
                entry = tarfile.TarInfo(name)
                entry.size = len(content)
                archive.addfile(entry, BytesIO(content))
    return digest(output.read_bytes())


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("shard", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    print(pack(args.shard, args.output))
