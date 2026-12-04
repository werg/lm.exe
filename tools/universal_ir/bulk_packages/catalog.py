#!/usr/bin/env python3
"""Materialize exact npm registry candidates without scripts or package installation."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path, PurePosixPath
import re
import tempfile
from urllib.parse import urlencode

from registry import cached, digest, members, release

ROOT = Path(__file__).resolve().parents[3]
TERMS = (
    "string utility", "path normalize", "glob matcher", "cli arguments", "validation CommonJS",
    "json transform", "yaml parse", "color convert", "text wrap", "promise queue", "stream utility",
    "array utility", "object utility", "filesystem utility", "string parser", "unicode utility",
    "semver utility", "http header", "url parse", "configuration parse", "cache utility",
    "module resolution", "binary encode", "markdown utility",
)
IDENTIFIER = re.compile(r"[a-z0-9._-]+")
VERSION = re.compile(r"[0-9]+\.[0-9]+\.[0-9]+(?:[-+][\w.-]+)?")


def freeze(out, depth, cache, workers):
    if out.exists():
        return
    candidates = {}
    seeds = [(term, offset) for term in TERMS for offset in range(0, depth, 125)]

    def harvest(seed):
        term, offset = seed
        query = urlencode({"text": term, "size": min(125, depth - offset), "from": offset})
        url = f"https://registry.npmjs.org/-/v1/search?{query}"
        try:
            return seed, json.loads(cached(cache, url, max_bytes=8 * 1024 * 1024)), None
        except (OSError, ValueError) as err:
            return seed, None, str(err)

    failures = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for (term, offset), response, error in pool.map(harvest, seeds):
            if error:
                failures.append({"query": term, "offset": offset, "error": error})
                continue
            for result in response["objects"]:
                package = result["package"]
                name, version = package["name"], package["version"]
                if not IDENTIFIER.fullmatch(name) or not VERSION.fullmatch(version):
                    continue
                candidates.setdefault(name, {"name": name, "version": version,
                                             "listed_at": package.get("date"), "query": term, "offset": offset})
    out.with_suffix(".report.json").write_text(json.dumps({
        "candidates": len(candidates), "planned_pages": len(seeds), "failed_pages": failures,
    }, indent=2) + "\n")
    if not candidates:
        raise ValueError("No accessible registry search results")
    out.write_text("".join(json.dumps(value) + "\n" for _, value in sorted(candidates.items())))
    print(f"Frozen {len(candidates)} exact npm candidates", flush=True)


def populate(out, input_rows, cache, workers, limit):
    root = out / "npm-sources"
    root.mkdir(exist_ok=True)
    records = [json.loads(line) for line in input_rows.read_text().splitlines() if line.strip()]

    def materialize(item):
        name, version = item["name"], item["version"]
        if not IDENTIFIER.fullmatch(name) or not VERSION.fullmatch(version):
            return name, "invalid package or version"
        target = root / name
        receipt = target / ".source-pin"
        try:
            if receipt.exists():
                archived = json.loads(receipt.read_text())
                if archived["version"] != version:
                    return name, "existing materialized package has another exact version"
                return name, "cached"
            pin, raw = release(cache, name, version)
            picked = members(raw, lambda path: path == "package.json" or
                             path.endswith(".js") and "node_modules" not in PurePosixPath(path).parts,
                             max_files=160, max_total=512 * 1024)
            if "package.json" not in picked:
                return name, "release has no readable package.json"
            meta = json.loads(picked["package.json"])
            if meta.get("type") == "module":
                return name, "ES modules outside CJS scope"
            with tempfile.TemporaryDirectory(dir=root) as tmp:
                stage = Path(tmp) / "package"
                stage.mkdir()
                for path, content in picked.items():
                    destination = stage / path
                    destination.parent.mkdir(exist_ok=True, parents=True)
                    destination.write_bytes(content)
                (stage / ".source-pin").write_text(json.dumps({**pin, "registry_sha256": digest(raw)}))
                stage.rename(target)
            return name, "ready"
        except (OSError, ValueError, KeyError) as err:
            return name, str(err)[:160]

    with ThreadPoolExecutor(max_workers=workers) as pool, (out / "catalog-materialization.jsonl").open("a") as audit:
        jobs = [pool.submit(materialize, item) for item in records[:limit or None]]
        for job in as_completed(jobs):
            name, status = job.result()
            audit.write(json.dumps({"name": name, "status": status}) + "\n")
            audit.flush()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "populate"))
    parser.add_argument("--out", type=Path, default=ROOT / "runs/ir-bulk-packages")
    parser.add_argument("--depth", type=int, default=250)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    catalog = args.out / "candidate-catalog.jsonl"
    cache = args.out / "downloads"
    if args.action == "freeze":
        freeze(catalog, args.depth, cache, args.workers)
    else:
        populate(args.out, catalog, cache, args.workers, args.limit)


if __name__ == "__main__":
    main()
