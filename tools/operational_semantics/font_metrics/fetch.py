"""Fetch hash-checked OFL variable fonts and their notices from a fixed Google Fonts tree."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import tempfile
import time
from urllib.parse import quote
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "runs/font-specialization"
PIN = "3e6a55cf5c3a745ae5a90fef4229e9bcb8f1352a"
LANG = "4b64a18f91a921287147d7dca95671f00a59e9ca"


def sha(b):
    return hashlib.sha256(b).hexdigest()


def oid(b):
    return hashlib.sha1(b"blob " + str(len(b)).encode() + b"\0" + b).hexdigest()


def persist(path, raw):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as t:
        t.write(raw)
        tmp = Path(t.name)
    tmp.replace(path)


def dump(p, v):
    persist(
        p,
        json.dumps(
            v, ensure_ascii=True, sort_keys=True, separators=(",", ":")
        ).encode(),
    )


def blob(cache, r):
    p = cache / "blobs" / r["sha"]
    if p.exists() and oid(p.read_bytes()) == r["sha"]:
        return p
    for attempt in range(3):
        try:
            url = (
                "https://raw.githubusercontent.com/google/fonts/"
                + PIN
                + "/"
                + quote(r["path"], safe="/")
            )
            with urlopen(url, timeout=40) as res:
                b = res.read(r["size"] + 1)
            if len(b) != r["size"] or oid(b) != r["sha"]:
                raise ValueError("published Git blob mismatch")
            persist(p, b)
            return p
        except (OSError, ValueError):
            if attempt == 2:
                raise
            time.sleep(2**attempt)


def catalog(cache):
    tree = cache / "tree.json"
    if not tree.is_file():
        with urlopen(
            f"https://api.github.com/repos/google/fonts/git/trees/{PIN}?recursive=1",
            timeout=60,
        ) as res:
            persist(tree, res.read())
    listing = json.loads(tree.read_bytes())
    if listing["truncated"]:
        raise ValueError("incomplete upstream tree")
    rows = {r["path"]: r for r in listing["tree"] if r["type"] == "blob"}
    entries = []
    for path, r in sorted(rows.items()):
        if not (path.startswith("ofl/") and path.endswith("].ttf") and "[" in path):
            continue
        parent = path.rsplit("/", 1)[0]
        if parent + "/OFL.txt" in rows:
            entries.append(
                {
                    "font": r,
                    "notice": rows[parent + "/OFL.txt"],
                    "metadata": rows.get(parent + "/METADATA.pb"),
                }
            )
    return entries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    cache = args.out / "cache"
    rows = catalog(cache)
    items = {r["sha"]: r for row in rows for r in row.values() if r is not None}
    errors = {}
    with ThreadPoolExecutor(max_workers=10) as pool:
        futures = {pool.submit(blob, cache, r): r for r in items.values()}
        for i, f in enumerate(as_completed(futures)):
            try:
                f.result()
            except Exception as e:
                errors[futures[f]["path"]] = str(e)
            if (i + 1) % 200 == 0:
                print(i + 1, "/", len(items), flush=True)
    dump(
        args.out / "fetch.json",
        {"revision": PIN, "candidates": len(rows), "errors": errors},
    )
    print(len(rows), len(errors), flush=True)


if __name__ == "__main__":
    main()
