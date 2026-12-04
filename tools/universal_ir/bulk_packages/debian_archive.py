#!/usr/bin/env python3
"""Materialize independently signed Debian-format source archives and their test inputs."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import io
import json
import lzma
from pathlib import Path, PurePosixPath
import re
import subprocess
import tarfile
import tempfile

from registry import cached, digest, probe_path

ARCHIVE = "https://archive.ubuntu.com/ubuntu"
MIRROR = "https://mirrors.edge.kernel.org/ubuntu"
RELEASE = "resolute"
SIGNED_RELEASE = Path("/var/lib/apt/lists/archive.ubuntu.com_ubuntu_dists_resolute_InRelease")
KEYRING = Path("/usr/share/keyrings/ubuntu-archive-keyring.gpg")
INDEX = "universe/source/Sources.xz"
MAX_PACKAGE = 12 * 1024 * 1024
MAX_TREE = 3 * 1024 * 1024


def paragraphs(text):
    for block in text.split("\n\n"):
        fields = {}
        last = None
        for line in block.splitlines():
            if line.startswith((" ", "\t")) and last:
                fields[last] += "\n" + line.strip()
            elif ":" in line:
                last, value = line.split(":", 1)
                fields[last] = value.lstrip()
        if fields:
            yield fields


def signed_index(out, cache):
    index_path = out / "universe-Sources.xz"
    raw = index_path.read_bytes() if index_path.exists() else cached(cache, f"{ARCHIVE}/dists/{RELEASE}/{INDEX}")
    with tempfile.TemporaryDirectory() as temp:
        message = Path(temp) / "release.txt"
        subprocess.run(["gpgv", "--keyring", str(KEYRING), "--output", str(message), str(SIGNED_RELEASE)],
                       check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        signed = next(paragraphs(message.read_text()))
    checks = next(line.split() for line in signed["SHA256"].splitlines() if line.endswith(" " + INDEX))
    if digest(raw) != checks[0] or len(raw) != int(checks[1]):
        raise ValueError("Source index does not match the signed Ubuntu Release")
    return lzma.decompress(raw).decode(), {
        "archive": ARCHIVE, "suite": RELEASE, "index": INDEX, "index_sha256": digest(raw),
        "inrelease_sha256": digest(SIGNED_RELEASE.read_bytes()), "keyring_sha256": digest(KEYRING.read_bytes()),
    }


def discover(out, cache):
    text, receipt = signed_index(out, cache)
    primary, components = [], []
    for package in paragraphs(text):
        name = package.get("Package", "")
        if not re.fullmatch(r"node-[a-z0-9._-]+", name):
            continue
        file_info = [line.split() for line in package.get("Checksums-Sha256", "").strip().splitlines() if line]
        for sha, size, archive in file_info:
            archive_match = re.search(r"\.orig(?:-([a-z0-9._-]+))?\.tar\.(gz|xz|bz2)$", archive)
            if not archive_match or int(size) > MAX_PACKAGE or Path(archive).name != archive:
                continue
            if not re.fullmatch(r"pool/[a-zA-Z0-9._/+~-]+", package["Directory"]):
                continue
            row = {
                "source_package": name, "distribution_version": package["Version"], "homepage": package.get("Homepage"),
                "tar_url": f"{ARCHIVE}/{package['Directory']}/{archive}", "tar_sha256": sha,
                "tar_bytes": int(size), "archive_index_sha256": receipt["index_sha256"],
            }
            component = archive_match[1]
            if component:
                if not component.startswith("types-"):
                    components.append({**row, "component": component})
            else:
                primary.append(row)
    for filename, rows in (("catalog.jsonl", primary), ("components.jsonl", components)):
        rows.sort(key=lambda row: (row["source_package"], row.get("component", "")))
        (out / filename).write_text("".join(json.dumps(row) + "\n" for row in rows))
    (out / "source-index.json").write_text(json.dumps({**receipt, "candidate_sources": len(primary),
                                                       "component_archives": len(components)}, indent=2) + "\n")
    print(f"Verified signed source index and froze {len(primary)} sources and {len(components)} component archives",
          flush=True)



def safe_members(data):
    files = {}
    total = 0
    with tarfile.open(fileobj=io.BytesIO(data), mode="r|*") as archive:
        for index, item in enumerate(archive):
            if index >= 12000:
                raise ValueError("source archive contains too many entries")
            path = PurePosixPath(item.name)
            if path.is_absolute() or ".." in path.parts or len(path.parts) < 2:
                continue
            relative = "/".join(path.parts[1:])
            if not item.isfile() or item.size > 96 * 1024 or "node_modules" in path.parts:
                continue
            if (not relative.endswith((".js", ".cjs", ".json", ".yaml", ".yml", ".md")) and
                    path.name.lower().split(".")[0] not in {"license", "licence", "copying", "notice"}):
                continue
            total += item.size
            if total > MAX_TREE:
                raise ValueError("source tree exceeds source staging cap")
            if relative in files:
                raise ValueError("ambiguous source archive member")
            files[relative] = archive.extractfile(item).read()
    return files


def materialize(out, cache, workers, offset, limit, mirror, components):
    package_root = out / "sources"
    package_root.mkdir(exist_ok=True)
    catalog = "components.jsonl" if components else "catalog.jsonl"
    records = [json.loads(line) for line in (out / catalog).read_text().splitlines()]
    staged = {}
    for path in package_root.glob("*/.distribution-pin"):
        info = json.loads(path.read_text())
        staged[info["tar_sha256"]] = info["package"]


    def get(row):
        try:
            if row["tar_sha256"] in staged:
                return {**row, "package": staged[row["tar_sha256"]], "status": "cached"}
            preferred = mirror + row["tar_url"].removeprefix(ARCHIVE)
            try:
                raw = cached(cache, preferred, max_bytes=MAX_PACKAGE)
                if len(raw) != row["tar_bytes"] or digest(raw) != row["tar_sha256"]:
                    raise ValueError("mirror source archive differs from signed index")
            except (OSError, ValueError):
                if preferred == row["tar_url"]:
                    raise
                raw = cached(cache, row["tar_url"], max_bytes=MAX_PACKAGE)
                if len(raw) != row["tar_bytes"] or digest(raw) != row["tar_sha256"]:
                    raise ValueError("official archive differs from the signed index")
            files = safe_members(raw)
            metadata = json.loads(files["package.json"])
            name = metadata["name"]
            if not re.fullmatch(r"[a-z0-9._-]+", name):
                raise ValueError("unsupported installed package name")
            if metadata.get("type") == "module":
                raise ValueError("ES modules outside CJS scope")
            target = package_root / name
            if target.is_dir():
                if json.loads((target / ".distribution-pin").read_text())["tar_sha256"] != row["tar_sha256"]:
                    raise ValueError("different distribution archive already staged for this package")
                return {**row, "package": name, "status": "cached"}
            notices = sorted(path for path in files if Path(path).name.lower().split(".")[0] in
                             {"license", "licence", "copying"})
            if not notices:
                raise ValueError("package notice missing from signed original archive")
            with tempfile.TemporaryDirectory(dir=package_root) as tmp:
                stage = Path(tmp) / "candidate"
                stage.mkdir()
                for path, content in files.items():
                    destination = stage / path
                    destination.parent.mkdir(exist_ok=True, parents=True)
                    destination.write_bytes(content)
                (stage / ".distribution-pin").write_text(json.dumps({
                    **row, "package": name, "version": metadata["version"],
                    "test_files": {path: digest(raw) for path, raw in files.items() if probe_path(path)},
                    "notice_files": {path: digest(files[path]) for path in notices},
                }))
                stage.rename(target)
            return {**row, "package": name, "status": "ready"}
        except (OSError, ValueError, KeyError) as err:
            return {**row, "status": str(err)[:200]}

    counts = Counter()
    kind = "components-materialized" if components else "materialized"
    filename = f"{kind}.jsonl" if not offset else f"{kind}-{offset}.jsonl"
    selected = records[offset:offset + limit if limit else None]
    with ThreadPoolExecutor(max_workers=workers) as pool, (out / filename).open("a") as audit:
        jobs = [pool.submit(get, row) for row in selected]
        for complete in as_completed(jobs):
            row = complete.result()
            audit.write(json.dumps(row) + "\n")
            audit.flush()
            counts[row["status"]] += 1
    print(json.dumps(dict(counts)), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("discover", "materialize"))
    parser.add_argument("--out", type=Path, default=Path("runs/ir-bulk-packages/debian"))
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--components", action="store_true")
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--mirror", choices=(ARCHIVE, MIRROR), default=ARCHIVE)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    cache = args.out / "downloads"
    if args.stage == "discover":
        discover(args.out, cache)
    else:
        materialize(args.out, cache, args.workers, args.offset, args.limit, args.mirror, args.components)


if __name__ == "__main__":
    main()
