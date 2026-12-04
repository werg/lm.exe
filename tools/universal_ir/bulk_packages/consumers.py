"""Harvest direct and stateful package call sites from signed OSS consumer sources."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import re

from collect import HERE, ROOT, REPO_PROTOCOL, digest, export, key, node, protocol, qualify, save
from debian_archive import safe_members
from registry import GITHUB

BASE = ROOT / "runs/ir-bulk-packages"
DISTRO = BASE / "debian"
MIRRORS = ("https://archive.ubuntu.com/ubuntu", "https://mirrors.edge.kernel.org/ubuntu")
MAX_DOCS = 72
MAX_DOC_BYTES = 48_000
MAX_PROBES = 36
MAX_CONSUMERS = 4


def git_repo(meta, pin):
    link = meta.get("repository") or ""
    if isinstance(link, dict):
        link = link.get("url") or ""
    matched = GITHUB.search(link) or GITHUB.search(meta.get("homepage") or "") or GITHUB.search(pin.get("homepage") or "")
    if matched:
        return "https://github.com/" + "/".join(matched.groups()).lower().removesuffix(".git")
    shorthand = link.removeprefix("github:")
    if re.fullmatch(r"[\w.-]+/[\w.-]+", shorthand):
        return "https://github.com/" + shorthand.lower().removesuffix(".git")
    return None


def metadata(stage):
    packages = {}
    for folder in sorted(stage.iterdir()):
        try:
            meta = json.loads((folder / "package.json").read_text())
            pin = json.loads((folder / ".distribution-pin").read_text())
            repo = git_repo(meta, pin)
            if repo:
                license_id = meta.get("license")
                if isinstance(license_id, dict):
                    license_id = license_id.get("type")
                packages[folder.name] = (folder, meta, pin, repo, license_id)
        except (OSError, ValueError, TypeError):
            continue
    return packages


def documents(item, targets):
    folder, meta, pin, _, _ = item
    name = folder.name
    dependencies = set().union(*(meta.get(k, {}).keys() for k in (
        "dependencies", "devDependencies", "optionalDependencies", "peerDependencies"
    ) if isinstance(meta.get(k), dict)))
    eligible = targets & (dependencies | {name})
    if not eligible:
        return []
    docs = []
    for path in folder.rglob("*"):
        rel = path.relative_to(folder)
        if path.is_symlink() or not path.is_file() or any(
            part.startswith(".") or part in {"vendor", "node_modules", "dist", "coverage"} for part in rel.parts
        ):
            continue
        if path.suffix not in (".js", ".cjs", ".md") or path.stat().st_size > MAX_DOC_BYTES:
            continue
        rank = 0 if any(p in {"test", "tests", "__tests__", "spec", "examples", "example"} for p in rel.parts) else (
            1 if path.name.lower().startswith(("readme", "test", "example")) else 2
        )
        docs.append((rank, len(rel.parts), rel.as_posix(), path))
    payload = []
    for _, _, rel, path in sorted(docs)[:MAX_DOCS]:
        try:
            raw = path.read_bytes()
            text = raw.decode()
        except (OSError, UnicodeError):
            continue
        if not any(package in text for package in eligible) and name not in eligible:
            continue
        payload.append({"consumer": name, "file": rel, "source": text, "sha256": digest(raw)})
    return payload


def index(packages, targets, workers):
    def one(name):
        docs = documents(packages[name], targets)
        if not docs:
            return []
        hashes = {d["file"]: d["sha256"] for d in docs}
        group = node({"mode": "consumer", "documents": docs, "targets": sorted(targets)})
        consumers = packages[name][1]
        declared = set().union(*(value.keys() for key, value in consumers.items()
                                 if key in ("dependencies", "devDependencies", "optionalDependencies", "peerDependencies")
                                 and isinstance(value, dict)))
        return [{**r, "fixture_sha256": hashes[r["file"]]} for r in group
                if r["package"] == name or r["package"] in declared]

    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(one, sorted(packages)))


@lru_cache(maxsize=8)
def local_source_archive(cache, url, expected):
    for mirror in MIRRORS:
        local = cache / digest((mirror + url.removeprefix(MIRRORS[0])).encode())
        if local.is_file():
            raw = local.read_bytes()
            if digest(raw) != expected:
                raise ValueError("consumer source archive differs from signed hash")
            return raw
    # Some earlier materializations used a different mirror. Cache an index of their raw bytes.
    fallback = local_archive_index(cache).get(expected)
    if fallback:
        raw = fallback.read_bytes()
        if digest(raw) == expected:
            return raw
    raise ValueError("local source archive for consumer missing")


@lru_cache(maxsize=2)
def local_archive_index(cache):
    result = {}
    for path in cache.iterdir():
        if path.is_file():
            with path.open("rb") as source:
                checksum = hashlib.file_digest(source, "sha256").hexdigest()
            result[checksum] = path
    return result


@lru_cache(maxsize=12)
def archive_files(cache, url, expected):
    return safe_members(local_source_archive(cache, url, expected))


def verify_fixture(request, packages, cache, source_index, notices):
    folder, meta, pin, repo, license_id = packages[request["consumer"]]
    if pin["archive_index_sha256"] != source_index or not license_id or not pin["notice_files"]:
        raise ValueError("consumer has no usable signed revision or notice")
    files = archive_files(cache, pin["tar_url"], pin["tar_sha256"])
    source = files[request["file"]]
    if digest(source) != request["fixture_sha256"]:
        raise ValueError("consumer fixture differs from signed archive")
    notice_path = min(pin["notice_files"], key=lambda n: (n.count("/"), n))
    notice = files[notice_path]
    notice_digest = digest(notice)
    if notice_digest != pin["notice_files"][notice_path]:
        raise ValueError("consumer notice differs from signed archive")
    target = notices / notice_digest
    if not target.is_file():
        save(target, notice.decode())
    consumer = {
        "repository": repo, "revision": pin["tar_sha256"], "version": meta["version"],
        "license": license_id, "archive_url": pin["tar_url"], "distribution_version": pin["distribution_version"],
        "archive_index_sha256": source_index, "notice_path": notice_path, "notice_sha256": notice_digest,
    }
    if request["consumer"] != request["package"]:
        origin = "signed-downstream-consumer"
    else:
        origin = "signed-upstream-documentation" if request["file"].endswith(".md") else "signed-upstream-executable-site"
    calls = request["calls"]
    request_key = key(calls)[:20]
    return {"id": request_key, "calls": calls}, {
        "file": request["file"], "offset": request["offset"], "origin": origin,
        "origin_sha256": pin["tar_sha256"], "fixture_sha256": request["fixture_sha256"],
        "companion_fixture_sha256": {}, "suite_probe": False, "consumer": consumer,
    }


def historical_lineages():
    old = json.loads((ROOT / "tools/lm_pseudo/provenance.json").read_text())
    repos = {pin["repository"].lower().removesuffix(".git") for pin in old.values()}
    package_expansion = HERE.parent / "package_expansion/observed-2026-12-04.json"
    if package_expansion.is_file():
        for receipt in json.loads(package_expansion.read_text())["qualified"].values():
            repos.update(pin["repository"].lower().removesuffix(".git") for pin in receipt["sources"].values())
    for source in ("universal-ir-package-routes-v2", "lm-pseudo-parsers-routes",
                   "universal-ir-package-expansion", "shared-vocabulary", "lm-pseudo"):
        for split in ("train", "dev", "encoder"):
            shard = ROOT / "runs" / source / f"{split}.jsonl"
            if not shard.is_file():
                continue
            for line in shard.read_text().splitlines():
                row = json.loads(line)
                repo = row.get("oss_repo")
                if isinstance(repo, str) and repo.startswith("https://github.com/"):
                    repos.add(repo.lower().removesuffix(".git"))
                for pin in (row.get("provenance") or {}).values():
                    repo = pin.get("repository") if isinstance(pin, dict) else None
                    if repo:
                        repos.add(repo.lower().removesuffix(".git"))
    return repos


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=BASE / "consumer-expansion")
    parser.add_argument("--distribution", type=Path, default=DISTRO / "sources")
    parser.add_argument("--archive-cache", type=Path, default=DISTRO / "downloads")
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--exclude-report", action="append", type=Path,
                        default=[BASE / "merged/report.json", DISTRO / "merged/report.json"])
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    (args.out / "notices").mkdir(exist_ok=True)
    downloads = args.out / "downloads"
    if not downloads.exists():
        downloads.symlink_to(args.archive_cache.resolve(), target_is_directory=True)
    packages = metadata(args.distribution)
    excluded = set()
    for path in args.exclude_report:
        manifest = json.loads(path.read_text())
        excluded.update(r["oss_repo"].lower().removesuffix(".git") for r in manifest["qualified"].values())
        for split in ("train", "dev"):
            for line in (path.parent / f"{split}.jsonl").read_text().splitlines():
                excluded.update(pin["repository"].lower().removesuffix(".git")
                                for pin in json.loads(line)["provenance"].values())
    excluded.update(historical_lineages())
    args.excluded = excluded
    catalog = {p.name: str(p) for p in args.distribution.iterdir() if (p / "package.json").is_file()}
    names = [name for name in sorted(packages) if packages[name][3] not in excluded]
    candidates, screening = {}, Counter()
    for offset in range(0, len(names), 64):
        for result in node({"mode": "screen", "catalog": catalog, "names": names[offset:offset+64]}):
            if "value" in result:
                candidates[result["name"]] = result["value"]
            else:
                screening[result["error"].split(" at ", 1)[0].split(":", 1)[0]] += 1
    print(json.dumps({"packages": len(packages), "screened": len(names), "lowerable": len(candidates),
                      "screen_rejections": dict(screening)}), flush=True)
    fingerprints = {p.name: digest(p.read_bytes()) for p in (
        HERE / "collect.py", HERE / "inspect.mjs", HERE / "consumers.py", HERE / "distribution_pins.py"
    )}
    index_marker = key([fingerprints, str(args.distribution.resolve()), sorted(
        (name, value[2]["tar_sha256"]) for name, value in packages.items()
    ), sorted(candidates)])
    index_file = args.out / "indexed-consumers.json"
    if index_file.is_file() and (stored := json.loads(index_file.read_text())).get("key") == index_marker:
        all_inputs = stored["groups"]
    else:
        all_inputs = index(packages, set(candidates), args.workers)
        save(index_file, json.dumps({"key": index_marker, "groups": all_inputs}))
    source_index = json.loads((args.distribution.parent / "source-index.json").read_text())["index_sha256"]
    targets = defaultdict(list)
    for group in all_inputs:
        for record in group:
            targets[record["package"]].append(record)
    print(json.dumps({"indexed_call_sites": sum(map(len, targets.values())), "targets_with_calls": len(targets),
                      "consumer_source_projects": len({packages[r["consumer"]][3] for group in all_inputs for r in group}),
                      "stateful_sites": sum(len(r["calls"]) > 1 for group in all_inputs for r in group)}), flush=True)
    chosen = sorted(targets, key=lambda n: (-sum(r["consumer"] != n for r in targets[n]),
                                           -len(candidates[n]["modules"]), n))[:args.limit or None]
    fingerprint = protocol(REPO_PROTOCOL, (("node", "--version"), ("bwrap", "--version")))

    def verify_candidate(name):
        picked, consumers, seen = [], set(), set()
        candidate = candidates[name]
        for request in sorted(targets[name], key=lambda r: (r["consumer"] == name, -len(r["calls"]),
                                                            r["consumer"], r["file"], r["offset"])):
            digest_key = key(request["calls"])
            consumer_repo = packages[request["consumer"]][3]
            if digest_key in seen or consumer_repo in excluded or (
                consumer_repo not in consumers and len(consumers) == MAX_CONSUMERS
            ):
                continue
            seen.add(digest_key)
            try:
                fixture = verify_fixture(request, packages, args.archive_cache, source_index, args.out / "notices")
            except (OSError, KeyError, ValueError, UnicodeError):
                continue
            picked.append(fixture)
            consumers.add(consumer_repo)
            if len(picked) >= MAX_PROBES:
                break
        if len(picked) < 2:
            raise ValueError("fewer than two authenticated source observation candidates")
        return qualify(args, candidate, key([fingerprint, fingerprints, candidate, picked]), external_fixtures=picked)

    accepted, failures = {}, {}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(verify_candidate, name): name for name in chosen}
        for index_, future in enumerate(as_completed(futures), 1):
            name = futures[future]
            try:
                accepted[name] = future.result()
                print(f"{name}: {accepted[name]['cases']} verified", flush=True)
            except Exception as exc:
                failures[name] = str(exc)[:400]
                print(f"{name}: {failures[name]}", flush=True)
            if index_ % 15 == 0:
                export(args, accepted, failures, dict(screening), excluded)
    export(args, accepted, failures, dict(screening), excluded)


if __name__ == "__main__":
    main()
