#!/usr/bin/env python3
"""Pack, verify, and restore the Stage5 train-only source bundle."""
import argparse
from collections import defaultdict
import gzip
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
BUNDLE = HERE / "data"
POLICY = HERE / "portfolio.json"
SCHEMA = "lm.exe/stage5-train-sources/1"
LIMIT = 128 * 1024 * 1024
JSONL_LINE = re.compile(rb"[^\r\n]+")
HASH = re.compile(r"[a-f0-9]{64}\Z")
REVISION = re.compile(r"[a-f0-9]{40}\Z")
NOTICE = re.compile(r"(licen[cs]e|copying|notice|copyright|unlicense)(?:[._-].*)?\Z", re.I)
FILES = {"workspace_tar_gz", "target_starter_tar_gz", "repo_archive_path", "artifact_file", "image_path"}
NON_TRAIN = {"blind", "eval", "dev", "test", "validation", "sealed", "promotion", "holdout", "heldout", "hidden"}
TEMPLATE_DIR = ".stage5-bundle"
CACHE_DIRS = (
    "transform-sources", "polyglot-expansion-cache", "operational-jq/sources",
    "interpreter-encoder/upstream-cache", "interpreter-encoder-languages",
    "futamura-similix-verified/upstream", "grammar-navigation/sources",
    "polyglot-farm-cache", "operational-json-schema", "operational-jmespath",
    "universal-ir", "universal-ir-kaitai-routes", "universal-ir-package-routes",
    "operational-sqlite/cache",
    "universal-ir-package-expansion-cache", "sql-logic-collection/cache",
    "bulk-ports/sources", "collection-deps/test262", "polyglot-bulk/cache",
    "collection-deps/cmark", "collection-deps/markdown-it-py", "collection-deps/mdurl",
    "polyglot-breadth/sources",
)


def canonical(data):
    return json.dumps(data, ensure_ascii=True, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def path_relative(name):
    if not isinstance(name, str) or not name or "\\" in name or "\0" in name:
        raise ValueError(f"invalid relative path {name!r}")
    path = PurePosixPath(name)
    if path.is_absolute() or path.as_posix() != name or any(bit in {".", ".."} for bit in name.split("/")):
        raise ValueError(f"unsafe or noncanonical relative path {name!r}")
    return name


def safe(root, name):
    """Reject symlink traversal, including existing parent components."""
    path_relative(name)
    here = root
    for bit in PurePosixPath(name).parts:
        here = here / bit
        if here.is_symlink():
            raise ValueError(f"symlink in bundle path: {here}")
    return here


def read(path):
    if not path.is_file() or path.is_symlink():
        raise ValueError(f"missing regular file {path}")
    if path.stat().st_size > LIMIT:
        raise ValueError(f"file exceeds bundle member limit: {path}")
    return path.read_bytes()


def atomic(path, content, *, replace=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
        handle.write(content)
    try:
        temporary.chmod(0o644)
        if replace:
            os.replace(temporary, path)
        else:
            try:
                os.link(temporary, path)
            except FileExistsError:
                if read(path) != content:
                    raise ValueError(f"refusing to overwrite {path}")
    finally:
        temporary.unlink(missing_ok=True)


def compress(raw):
    buffer = io.BytesIO()
    with gzip.GzipFile(fileobj=buffer, mode="wb", filename="", mtime=0, compresslevel=9) as stream:
        stream.write(raw)
    return buffer.getvalue()


def rows(raw, name):
    """Validate training rows while retaining only the identities within a shard."""
    from ledger import lineages, require_training_lineages

    identities = set()
    for match in JSONL_LINE.finditer(raw):
        line = match.group()
        if line.strip():
            row = json.loads(line)
            if not isinstance(row, dict) or row.get("split") != "train":
                raise ValueError(f"{name}: all rows must explicitly declare split=train")
            if not isinstance(row.get("id"), str) or not row["id"]:
                raise ValueError(f"{name}: missing row identity")
            pins = lineages(row)
            require_training_lineages(pins, row)
            if row["id"] in identities:
                raise ValueError(f"{name}: missing or duplicate training rows")
            identities.add(row["id"])
            yield row
    if not identities:
        raise ValueError(f"{name}: missing or duplicate training rows")


def selection(policy):
    from tinker_js.course_mix import source_options

    selected, inventory_paths = {}, defaultdict(list)
    for specialist, spec in sorted(policy["specialists"].items()):
        paths = [{"path": spec["source"], "inventory": spec["inventory"]}, *spec.get("auxiliary_sources", [])]
        for entry in paths:
            name = path_relative(entry["path"])
            item = {"specialist": specialist, "inventory": entry["inventory"], "pool": entry.get("pool", spec["pool"])}
            item.update(source_options(entry))
            if name in selected and selected[name] != item:
                raise ValueError(f"{name}: conflicting source declarations")
            selected[name] = item
            inventory_paths[item["inventory"]].append(name)
    return selected, inventory_paths


def children(value):
    if isinstance(value, dict):
        for key, child in value.items():
            yield key, child
            yield from children(child)
    elif isinstance(value, list):
        for child in value:
            yield from children(child)


def dependency_keys(record):
    for key, value in record.items():
        if isinstance(value, str) and value and (key in FILES or key == "path" and record.get("type") == "image_path"):
            yield key


def row_dependencies(record, runs):
    stack = [record]
    while stack:
        item = stack.pop()
        if isinstance(item, list):
            stack.extend(item)
        elif isinstance(item, dict):
            stack.extend(item.values())
            for key in dependency_keys(item):
                value = item[key]
                name = path_relative(value)
                if name.startswith("runs/"):
                    relative = name.removeprefix("runs/")
                    if set(PurePosixPath(relative).parts) & NON_TRAIN:
                        raise ValueError(f"forbidden nontraining dependency {value}")
                    yield "runs", relative, read(safe(runs, relative))
                else:
                    source = safe(ROOT, name)
                    if not source.is_file():
                        raise ValueError(f"dependency must be repo-relative or under runs/: {value}")
                    yield "checkout", name, read(source)


def restored_dependency_paths(value, runs):
    """Point copies of portable row paths at the chosen runs directory."""
    if isinstance(value, list):
        return [restored_dependency_paths(item, runs) for item in value]
    if not isinstance(value, dict):
        return value
    record = {key: restored_dependency_paths(child, runs) for key, child in value.items()}
    for key in dependency_keys(value):
        if value[key].startswith("runs/"):
            path = safe(runs, value[key].removeprefix("runs/"))
            if not path.is_file():
                raise FileNotFoundError(f"restored row dependency is absent: {path}")
            record[key] = str(path.resolve())
    return record


def train_summary(value):
    """Keep ledger summary fields while removing explicitly non-train receipt records."""
    skip = object()

    def held_key(key):
        label = PurePosixPath(key).stem.replace("_", "-")
        return key in NON_TRAIN or label.rsplit("-", 1)[-1] in NON_TRAIN

    def clean(item):
        if isinstance(item, dict):
            if isinstance(item.get("split"), str) and item["split"] in NON_TRAIN:
                return skip
            return {key: member for key, child in item.items() if not held_key(key)
                    and (member := clean(child)) is not skip}
        if isinstance(item, list):
            return [member for child in item if (member := clean(child)) is not skip]
        return item

    return clean(value)


def scoped_inventory(policy, selected, runs, add, source_entries):
    from ledger import require_reported_digest

    specs = {spec["id"]: spec for spec in policy["inventory"]}
    projection = {**policy, "inventory": []}
    audit = {}
    scoped_sources = {key: [] for key, spec in specs.items() if spec.get("portable_reference")}
    scoped_sources.update(selected)
    for key, paths in sorted(scoped_sources.items()):
        spec = specs[key]
        original_path = path_relative(spec["path"])
        original_root = ROOT if spec.get("repository_relative") else runs
        raw = read(safe(original_root, original_path))
        data = json.loads(raw)
        for path in paths:
            require_reported_digest(spec, data, path, source_entries[path]["sha256"])
        allowed = train_summary({key: data[key] for key in spec.get("select", []) if key in data})
        if "records" in spec:
            position = allowed
            raw_position = data
            for field in spec["records"][:-1]:
                position = position.setdefault(field, {})
                raw_position = raw_position[field]
            leaf = spec["records"][-1]
            record_set = raw_position[leaf]
            if isinstance(record_set, list):
                position[leaf] = [r for r in record_set if isinstance(r, dict) and r.get("split") == "train"]
            elif isinstance(record_set, dict):
                position[leaf] = {k: r for k, r in record_set.items() if isinstance(r, dict) and r.get("split") == "train"}
            else:
                raise ValueError(f"{key}: unsupported inventory record shape")
        if any(field == "split" and isinstance(value, str) and value in NON_TRAIN for field, value in children(allowed)):
            raise ValueError(f"{key}: selected inventory fields contain non-train row payloads")
        locator = f"{TEMPLATE_DIR}/receipts/{path_relative(key)}.json"
        add(locator, canonical(allowed) + b"\n", "inventory_receipt")
        included = sorted(set(paths))
        originals = set(spec.get("rows", []))
        if not set(included) <= originals:
            raise ValueError(f"{key}: selected sources absent from the inventory")
        projected = {k: v for k, v in spec.items() if k not in {"repository_relative", "parent_rows", "rows", "path"}}
        projected.update(path=locator, rows=included)
        if "row_sha256" in spec:
            projected["row_sha256"] = {name: key for name, key in spec["row_sha256"].items() if name in included}
        parents = []
        for parent in spec.get("parent_rows", []):
            path_relative(parent)
            if PurePosixPath(parent).name != "train.jsonl":
                continue
            raw_parent = read(safe(runs, parent))
            sum(1 for _ in rows(raw_parent, parent))
            add(parent, raw_parent, "inventory_parent")
            parents.append(parent)
        if "parent_rows" in spec and not parents:
            raise ValueError(f"{key}: no explicit train parent path")
        if parents:
            projected["parent_rows"] = parents
        audit[key] = {"original": original_path, "original_sha256": sha(raw), "bundled": locator}
        projection["inventory"].append(projected)
    add(f"{TEMPLATE_DIR}/portfolio.train.json", canonical(projection) + b"\n", "inventory_policy")
    return audit


def git(cwd, *args):
    return subprocess.run(["git", "-C", str(cwd), *args], stdout=subprocess.PIPE,
                          stderr=subprocess.DEVNULL, check=False, timeout=30)


def git_repositories(roots, repo_slug):
    indexed = defaultdict(list)
    for root in roots:
        if not root.is_dir():
            continue
        for directory, dirs, files in os.walk(root, followlinks=False):
            if ".git" not in dirs and ".git" not in files and not (
                "objects" in dirs and "refs" in dirs and "HEAD" in files
            ):
                if len(Path(directory).relative_to(root).parts) >= 4:
                    dirs[:] = []
                continue
            dirs[:] = []
            path = Path(directory)
            result = git(path, "config", "--get", "remote.origin.url")
            identity = repo_slug(result.stdout.decode().strip()) if result.returncode == 0 else None
            indexed[identity].append(path)
    return {name: sorted(set(paths)) for name, paths in indexed.items()}


def notice_paths(repos, commit, *, explicit=()):
    for repo in repos:
        listing = git(repo, "ls-tree", "-z", "-r", "--name-only", commit)
        if listing.returncode:
            continue
        matches = []
        for raw in listing.stdout.split(b"\0"):
            name = raw.decode("utf-8", errors="replace")
            path = PurePosixPath(name)
            if name not in explicit and (len(path.parts) > 3 or not NOTICE.fullmatch(path.name)):
                continue
            if name not in explicit and len(path.parts) > 1 and path.parts[0] not in {"docs", "doc", "src", "licenses"}:
                continue
            result = git(repo, "show", f"{commit}:{name}")
            if result.returncode == 0 and result.stdout and len(result.stdout) <= 256 * 1024:
                matches.append((name, result.stdout))
        if matches:
            return matches
    return []


def archive_notices(roots, revision):
    """Find notices in existing source archives extracted under their pinned revision."""
    for root in roots:
        if not root.is_dir():
            continue
        for directory, dirs, names in os.walk(root, followlinks=False):
            path = Path(directory)
            if path.name == revision or path.name.endswith("-" + revision):
                for name in sorted(n for n in names if NOTICE.fullmatch(n)):
                    file = path / name
                    if file.is_file() and not file.is_symlink() and file.stat().st_size <= 256 * 1024:
                        yield name, file.read_bytes()
                dirs[:] = []
            elif ".git" in dirs or len(path.relative_to(root).parts) >= 2:
                dirs[:] = []


def staged_notice_catalog(runs, repo_slug):
    """Notices already recorded by earlier audited upstream collectors."""
    known = defaultdict(list)
    js = ROOT / "tools/lm_pseudo"
    for package, record in json.loads(read(js / "provenance.json")).items():
        fixture = js / "fixtures" / package
        for path in sorted(fixture.glob("*")):
            if path.is_file() and NOTICE.fullmatch(path.name):
                known[(repo_slug(record["repository"]), record["revision"])].append(
                    (path.name, read(path), "repository_vendored_notice"))
    sqlite_receipt = runs / "operational-sqlite/report.json"
    if sqlite_receipt.is_file():
        for key, record in json.loads(read(sqlite_receipt))["sources"].items():
            notice = runs / f"operational-sqlite/licenses/{key}.txt"
            if notice.is_file():
                raw = read(notice)
                if sha(raw) != record["license_sha256"]:
                    raise ValueError(f"{notice}: license checksum differs from the original source receipt")
                known[(repo_slug(record["repo"]), record["revision"])].append(
                    (record["license_path"], raw, "upstream_notice_with_receipt"))
    return known


def row_notices(records, pin):
    """Use a notice recorded inline in a training row's own pinned workspace."""
    repo, commit, license = pin
    from ledger import repo_slug

    for row in records:
        verifier = row.get("verifier") or {}
        files = verifier.get("workspace_files", {})
        if not isinstance(files, dict):
            continue
        provenance = row.get("provenance")
        if isinstance(provenance, dict):
            for spec in provenance.values():
                if (not isinstance(spec, dict) or not isinstance(spec.get("repository"), str)
                        or (repo_slug(spec["repository"]), spec.get("revision"), spec.get("license")) != pin):
                    continue
                for path, content in files.items():
                    if (isinstance(content, str) and NOTICE.fullmatch(PurePosixPath(path).name)
                            and sha(content.encode()) == spec.get("notice_sha256")):
                        yield spec.get("license_path", path), content.encode(), row["id"]
        if not isinstance(row.get("oss_repo"), str) or (repo_slug(row["oss_repo"]), row.get("oss_commit")) != (repo, commit):
            continue
        for path, content in files.items():
            if (isinstance(content, str) and NOTICE.fullmatch(PurePosixPath(path).name)
                    and len(PurePosixPath(path).parts) == 1 and content.strip()):
                # Preserve the recorded source text verbatim.
                yield path, content.encode(), row["id"]
        # Kaitai format files often publish their SPDX declaration in the schema itself.
        schema = row.get("upstream_schema")
        if isinstance(schema, str) and schema.endswith(".ksy") and schema in files and row.get("oss_license") == license:
            text = files[schema]
            if isinstance(text, str):
                for line in text.splitlines(keepends=True):
                    match = re.fullmatch(r"  license:\s*([^#\n]+)(?:\s*#.*)?\n?", line)
                    if match and match[1].strip() == license:
                        yield schema, line.encode(), row["id"]
                        break


def archive_member(raw, name):
    """Read one bounded regular file from a pinned workspace archive."""
    path_relative(name)
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as archive:
        members = [member for member in archive if member.name == name]
        if len(members) != 1 or not members[0].isfile() or not 0 < members[0].size <= 256 * 1024:
            raise ValueError(f"{name}: workspace archive does not contain one bounded notice")
        with archive.extractfile(members[0]) as member:
            return member.read()


def prune(archive, manifest):
    """Remove obsolete managed payloads after an explicit bundle refresh."""
    current = {
        "blobs": {f"{entry['sha256']}.gz" for entry in manifest["entries"].values()},
        "notices": {f"{notice['sha256']}.txt" for source in manifest["notices"] for notice in source["notices"] if "workspace" not in notice},
    }
    removed = 0
    for folder, keep in current.items():
        directory = safe(archive, folder)
        if not directory.exists():
            continue
        extension = ".gz" if folder == "blobs" else ".txt"
        for path in directory.iterdir():
            if path.name not in keep and path.suffix == extension and HASH.fullmatch(path.stem):
                if not path.is_file() or path.is_symlink():
                    raise ValueError(f"obsolete bundle payload is not a regular file: {path}")
                path.unlink()
                removed += 1
    return removed


def previous_notices(bundle):
    """Reuse previously verified notice bytes when source checkouts have been removed."""
    if not (bundle / "manifest.json").is_file():
        return {}
    # Packaging a changed reservation registry can legitimately update checkout
    # dependencies. The notice bytes come from the old authenticated archive.
    previous = verified(argparse.Namespace(bundle=bundle, policy=None), check_checkout=False)
    return {(entry["repo"], entry["revision"], entry["license"]): [
        (notice, read(safe(bundle, f"notices/{notice['sha256']}.txt"))) for notice in entry["notices"] if "workspace" not in notice
    ] for entry in previous["notices"]}


def pack(args):
    from hyperpolyglot.registry import PROJECT_REGISTRY, REGISTRY
    from ledger import lineages, pinned_revision, repo_slug, require_train_language

    policy_raw = read(args.policy)
    policy = json.loads(policy_raw)
    selected, inventories = selection(policy)
    entries, materials, row_counts = {}, {}, {}
    archive = args.bundle
    archive.mkdir(parents=True, exist_ok=True)

    def add(name, raw, kind):
        path_relative(name)
        digest = sha(raw)
        compressed = compress(raw)
        entry = {"sha256": digest, "bytes": len(raw), "gzip_sha256": sha(compressed), "kind": kind}
        if name in entries and entries[name] != entry:
            raise ValueError(f"duplicate bundle destination {name}")
        entries[name] = entry
        materials.setdefault(digest, compressed)

    inventory_index = {entry["id"]: entry for entry in policy["inventory"]}
    inline_notice_rows, checkout, workspace_notices = [], {}, defaultdict(dict)
    supporting = {(repo_slug(item["repo"]), item["revision"], item["license"]): item
                  for spec in policy["inventory"] if spec["id"] in inventories
                  for item in spec.get("supporting_notices", [])}
    fixture_paths = {pin: set() for pin, item in supporting.items() if item.get("checkout_map")}
    lineage_pins = set(supporting)
    for registry in (REGISTRY, PROJECT_REGISTRY):
        registry_raw = read(registry)
        checkout[registry.relative_to(ROOT).as_posix()] = {"sha256": sha(registry_raw), "bytes": len(registry_raw)}
    for name in sorted(selected):
        raw = read(safe(args.runs, name))
        row_counts[name] = 0
        add(name, raw, "training_source")
        notice_spec = inventory_index[selected[name]["inventory"]].get("workspace_notice")
        for record in rows(raw, name):
            row_counts[name] += 1
            require_train_language(record)
            pins = lineages(record)
            if not pins or any(not license for _, _, license in pins):
                raise ValueError(f"{name}: missing pinned, licensed provenance for {record['id']}")
            lineage_pins.update(pins)
            for pin in pins:
                if pin in fixture_paths:
                    fixture_paths[pin].add(record["source_path"])
            files = (record.get("verifier") or {}).get("workspace_files")
            if isinstance(files, dict):
                schema = record.get("upstream_schema")
                notice_files = {path: content for path, content in files.items() if isinstance(content, str)
                                and (path == schema or NOTICE.fullmatch(PurePosixPath(path).name))}
                if notice_files:
                    fields = ("id", "oss_repo", "oss_commit", "oss_license", "upstream_schema", "provenance")
                    notice_row = {key: record[key] for key in fields if key in record}
                    notice_row["verifier"] = {"workspace_files": notice_files}
                    inline_notice_rows.append(notice_row)
            for scope, dependency, data in row_dependencies(record, args.runs):
                if scope == "runs":
                    digest = sha(data)
                    if dependency not in entries:
                        add(dependency, data, "workspace_dependency")
                    elif entries[dependency]["sha256"] != digest:
                        raise ValueError(f"{dependency}: workspace dependency changed during packing")
                    if notice_spec and record["verifier"].get("workspace_tar_gz") == f"runs/{dependency}":
                        if PurePosixPath(dependency).name != digest + ".tar.gz":
                            raise ValueError(f"{dependency}: workspace archive differs from its address")
                        source_path = PurePosixPath(path_relative(record[notice_spec["row_source_path"]]))
                        upstream = str(source_path.with_name(notice_spec["upstream_basename"]))
                        pin = (repo_slug(record["oss_repo"]), record["oss_commit"], record["oss_license"])
                        if dependency not in workspace_notices[pin]:
                            member = notice_spec["member"]
                            text = archive_member(data, member)
                            workspace_notices[pin][dependency] = {
                                "upstream_path": upstream, "sha256": sha(text), "bytes": len(text),
                                "origin": "pinned_inline_workspace_archive", "workspace": dependency, "member": member,
                            }
                else:
                    checkout[dependency] = {"sha256": sha(data), "bytes": len(data)}
    audit = scoped_inventory(policy, inventories, args.runs, add, entries)

    cache_roots = [args.runs / name for name in CACHE_DIRS] + args.notice_cache
    repositories = git_repositories(cache_roots, repo_slug)
    notices = []
    contents = {}
    already_staged = staged_notice_catalog(args.runs, repo_slug)
    existing_notices = previous_notices(Path(__file__).parent / "data")
    if archive.resolve() != (Path(__file__).parent / "data").resolve():
        existing_notices.update({pin: notices for pin, notices in previous_notices(archive).items() if notices})
    farm_pins = json.loads(read(ROOT / "tools/operational_semantics/farm/pins.json"))
    farm_notices = {(repo_slug(pin["repo"]), pin["commit"]): pin["notice"] for pin in farm_pins.values()}
    for repo, revision, license in sorted(lineage_pins):
        if not pinned_revision(revision):
            raise ValueError(f"{repo}: expected an exact upstream revision, got {revision!r}")
        pin = (repo, revision)
        explicit = [farm_notices[pin]] if pin in farm_notices else []
        if repo == "jqlang/jq" and license == "CC-BY-3.0":
            explicit.append("docs/templates/shared/_footer.html.j2")
        supplement = supporting.get((repo, revision, license), {})
        if "path" in supplement:
            explicit.append(supplement["path"])
        notice_revision = supplement.get("notice_revision", revision)
        known = (notice_paths([*repositories.get(repo, []), *repositories.get(None, [])], notice_revision,
                              explicit=explicit) if REVISION.fullmatch(notice_revision) else [])
        matched = [(path, raw, "pinned_git_object") for path, raw in known]
        if supplement.get("checkout_map"):
            local = path_relative(supplement["checkout_map"])
            raw = read(safe(ROOT, local))
            if sha(raw) != supplement["sha256"]:
                raise ValueError(f"{local}: pinned notice catalog digest changed")
            fixture_notices = json.loads(gzip.decompress(raw))
            paths = sorted(fixture_paths[repo, revision, license])
            for path in paths:
                text = fixture_notices[path].encode()
                if not text.strip():
                    raise ValueError(f"{path}: missing upstream fixture notice")
                matched.append((path, text, "repository_vendored_fixture_notice"))
        # A distribution notice can cover the installed copy in addition to the upstream license.
        copies = supplement.get("checkout_copies", [supplement] if "checkout_copy" in supplement or "runs_copy" in supplement else [])
        known_digests = {sha(raw) for _, raw, _ in matched}
        for copy in copies:
            if copy["sha256"] in known_digests:
                continue
            scope, local = (ROOT, copy["checkout_copy"]) if "checkout_copy" in copy else (args.runs, copy["runs_copy"])
            local = path_relative(local)
            raw = read(safe(scope, local))
            if sha(raw) != copy["sha256"]:
                raise ValueError(f"{local}: pinned notice digest changed")
            matched.append((copy["path"], raw, "repository_vendored_notice"))
            known_digests.add(copy["sha256"])
        if not matched:
            matched.extend(already_staged.get(pin, []))
        if not matched:
            matched.extend((path, raw, "pinned_source_archive") for path, raw in archive_notices(cache_roots, revision))
        records = list(workspace_notices.get((repo, revision, license), {}).values())
        for path, raw, origin in matched:
            key = sha(raw)
            contents[key] = raw
            records.append({"upstream_path": path, "sha256": key, "bytes": len(raw), "origin": origin,
                            **({"notice_revision": notice_revision} if notice_revision != revision else {})})
        if not records:
            for path, raw, row_id in row_notices(inline_notice_rows, (repo, revision, license)):
                key = sha(raw)
                contents[key] = raw
                records.append({"upstream_path": path, "sha256": key, "bytes": len(raw),
                                "origin": "schema_license_declaration" if path.endswith(".ksy") else "pinned_inline_workspace", "row": row_id})
        if not records:
            for notice, raw in existing_notices.get((repo, revision, license), []):
                contents[notice["sha256"]] = raw
                records.append(notice)
        unique = {(item["sha256"], item.get("workspace"),
                   item["upstream_path"] if item["origin"] == "repository_vendored_fixture_notice" else None): item
                  for item in records}
        notices.append({"repo": repo, "revision": revision, "license": license,
                        "status": "copied" if records else "not_found_in_supplied_cache",
                        "notices": list(unique.values())})

    missing_notices = [f"{item['repo']}@{item['revision']}" for item in notices if not item["notices"]]
    if missing_notices:
        raise ValueError(f"stage5 publishing requires upstream notices for {', '.join(missing_notices)}")

    manifest = {
        "schema": SCHEMA, "policy_sha256": sha(policy_raw),
        "sources": {name: {**selection, "rows": row_counts[name]} for name, selection in selected.items()},
        "inventory": audit, "entries": entries, "checkout_dependencies": checkout, "notices": notices,
    }
    manifest["bundle_id"] = "sha256:" + sha(canonical(manifest))
    for fingerprint, compressed in materials.items():
        atomic(safe(archive, f"blobs/{fingerprint}.gz"), compressed)
    for fingerprint, text in contents.items():
        atomic(safe(archive, f"notices/{fingerprint}.txt"), text)
    display = json.dumps(manifest, sort_keys=True, indent=2, allow_nan=False)
    atomic(safe(archive, "manifest.json"), (display + "\n").encode(), replace=True)
    if args.prune:
        print(f"removed {prune(archive, manifest)} unreferenced managed payloads")
    print(f"{manifest['bundle_id']} {len(selected)} sources, {sum(row_counts.values())} rows, {len(entries)} files")
    print(f"OSS notices available for {sum(bool(x['notices']) for x in notices)}/{len(notices)} provenance pins")


def payload(archive, entry):
    name = entry["sha256"]
    if not HASH.fullmatch(name) or not HASH.fullmatch(entry["gzip_sha256"]) or not 0 <= entry["bytes"] <= LIMIT:
        raise ValueError("invalid blob identity or size")
    compressed = read(safe(archive, f"blobs/{name}.gz"))
    if sha(compressed) != entry["gzip_sha256"]:
        raise ValueError(f"gzip blob checksum mismatch for {name}")
    with gzip.GzipFile(fileobj=io.BytesIO(compressed), mode="rb") as stream:
        raw = stream.read(entry["bytes"] + 1)
    if len(raw) != entry["bytes"] or sha(raw) != name:
        raise ValueError(f"uncompressed blob checksum mismatch for {name}")
    return raw


def verified(args, *, check_checkout=True):
    from ledger import pinned_revision

    content = json.loads(read(safe(args.bundle, "manifest.json")))
    checksum = content.pop("bundle_id")
    if content["schema"] != SCHEMA or "sha256:" + sha(canonical(content)) != checksum:
        raise ValueError("invalid version or content-addressed bundle identity")
    content["bundle_id"] = checksum
    if args.policy is not None and sha(read(args.policy)) != content["policy_sha256"]:
        raise ValueError("bundle does not match the specified full registry")
    declared_sources = {name for name, entry in content["entries"].items() if entry["kind"] == "training_source"}
    if declared_sources != content["sources"].keys():
        raise ValueError("the bundle entry table differs from the declared training sources")
    for path, entry in content["entries"].items():
        path_relative(path)
        raw = payload(args.bundle, entry)
        if entry["kind"] in {"training_source", "inventory_parent"}:
            count = sum(1 for _ in rows(raw, path))
            if entry["kind"] == "training_source" and count != content["sources"][path]["rows"]:
                raise ValueError(f"{path}: manifest row count differs")
    for path, expected in content["checkout_dependencies"].items():
        path_relative(path)
        if not check_checkout:
            continue
        raw = read(safe(ROOT, path))
        if sha(raw) != expected["sha256"] or len(raw) != expected["bytes"]:
            raise ValueError(f"checkout dependency differs: {path}")
    for source in content["notices"]:
        if source["status"] != "copied" or not source["notices"]:
            raise ValueError(f"{source['repo']}: missing portable notice")
        if not pinned_revision(source["revision"]):
            raise ValueError("invalid notice revision")
        for notice in source["notices"]:
            digest = notice["sha256"]
            if not HASH.fullmatch(digest):
                raise ValueError("invalid notice digest")
            if workspace := notice.get("workspace"):
                entry = content["entries"].get(workspace)
                if not entry or entry["kind"] != "workspace_dependency":
                    raise ValueError(f"{workspace}: absent workspace for pinned notice")
                text = archive_member(payload(args.bundle, entry), notice["member"])
            else:
                text = read(safe(args.bundle, f"notices/{digest}.txt"))
            if sha(text) != digest or len(text) != notice["bytes"]:
                raise ValueError(f"unexpected notice bytes for {source['repo']}")
    return content


def verify(args):
    content = verified(args)
    print(f"verified {content['bundle_id']} ({len(content['entries'])} files)")


def restore(args):
    data = verified(args)
    destination = args.runs
    todo = {}
    for name, entry in data["entries"].items():
        path = safe(destination, name)
        if path.exists():
            existing = read(path)
            if len(existing) != entry["bytes"] or sha(existing) != entry["sha256"]:
                raise ValueError(f"refusing to overwrite {path}")
        else:
            if any(parent.exists() and not parent.is_dir() for parent in path.parents):
                raise ValueError(f"invalid existing parent for {path}")
            todo[path] = entry
    for path, entry in todo.items():
        atomic(path, payload(args.bundle, entry))
    print(f"restored {len(todo)} files; preserved {len(data['entries']) - len(todo)} matching files")


def check_loader(args):
    data = verified(args)
    from ledger import admitted_pool, inventory
    from tinker_js.multimodal_stage17 import load_weighted_sft_pool
    from tinker_js.course_mix import dedup_identity, source_options
    from tinker_multimodal.multi_env import classify_interactive_env, create_interactive_env

    projection = json.loads(read(safe(args.runs, f"{TEMPLATE_DIR}/portfolio.train.json")))
    audited = inventory(projection, args.runs)["sources"]
    result = {}
    missing = defaultdict(set)
    for name, record in sorted(data["sources"].items()):
        item = audited[record["inventory"]]
        if item["status"] != "observed":
            raise ValueError(f"{name}: fresh ledger inventory failed: {item}")
        fingerprint = item["row_sources"][name]["sha256"]
        if fingerprint != data["entries"][name]["sha256"]:
            raise ValueError(f"{name}: fresh ledger rows changed")
        admission = admitted_pool({"path": name, "sha256": fingerprint}, args.runs, {}, verified=False)
        loaded = load_weighted_sft_pool([{"path": admission["path"], "required": True, "name": name}])
        if len(loaded) != record["rows"] or any(row["split"] != "train" for row in loaded):
            raise ValueError(f"{name}: normal Stage17 loader did not preserve the training rows")
        sampled_rows = len(loaded)
        mix = source_options(record)
        if mix:
            sample = load_weighted_sft_pool([{"path": admission["path"], "required": True,
                                              "sha256": fingerprint, **mix}])
            sampled_rows = len(sample)
            distinct = len(loaded)
            if fields := mix.get("dedup_fields"):
                distinct = len({dedup_identity(row, fields) for row in loaded})
            if sampled_rows != min(mix.get("max_rows", distinct), distinct):
                raise ValueError(f"{name}: normal Stage17 loader did not enforce the sampling configuration")
        materialized = 0
        for row in loaded:
            verifier = row.get("verifier") or {}
            target = verifier.get("target_contract") or {}
            kind = classify_interactive_env(row)
            if record["pool"] == "visual_loop_sources" and kind is None:
                raise ValueError(f"{name}: Stage17 would drop noninteractive row {row['id']}")
            if record["pool"] == "single_turn_sources" and not isinstance(row.get("verifier"), dict):
                raise ValueError(f"{name}: Stage17 would drop row without verifier {row['id']}")
            if record["pool"] == "visual_loop_sources":
                with tempfile.TemporaryDirectory() as work, create_interactive_env(
                    restored_dependency_paths(row, args.runs), artifact_dir=Path(work),
                ):
                    materialized += 1
            for cmd in (row.get("source_cmd"), target.get("build_cmd")):
                if not isinstance(cmd, list) or not cmd:
                    continue
                executable = cmd[0]
                present = shutil.which("go") if executable == "/tool/go/bin/go" else shutil.which(executable)
                if not present:
                    missing[name].add(str(executable))
            if verifier.get("kind") == "native_language_probe_encode":
                host = shutil.which("jq")
                if not host or sha(read(Path(host))) != verifier.get("jq_sha256"):
                    missing[name].add("jq binary matching the pinned probe SHA-256")
            if kind == "large_repo_loop":
                for tool in ("bwrap", "prlimit"):
                    if not shutil.which(tool):
                        missing[name].add(tool)
            if target.get("run_interface", {}).get("kind") == "pseudo_apply" and (
                not shutil.which("node") or not (ROOT / "node_modules/acorn").exists()
            ):
                missing[name].add("Node and repository acorn package")
        result[name] = {"loaded": len(loaded), "sampled_rows": sampled_rows, "materialized": materialized, "pool": record["pool"]}
    # Resolve cross-shard alternative views in the trainer's declared source order.
    # Individual shard checks above also cover sources fully represented by an earlier shard.
    from course import composition
    counts = {name: {"sha256": data["entries"][name]["sha256"]} for name in result}
    composition(projection, args.runs, counts)
    for name in result:
        result[name]["sampled_rows"] = counts[name]["sampled_rows"]
    print(json.dumps({"bundle_id": data["bundle_id"], "sources": result,
                      "external_runtime_requirements_unavailable": {k: sorted(v) for k, v in missing.items()}},
                     indent=2, sort_keys=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("pack", "verify", "restore", "check-loader"))
    parser.add_argument("--bundle", type=Path, default=BUNDLE)
    parser.add_argument("--runs", type=Path, default=ROOT / "runs")
    parser.add_argument("--policy", type=Path, help="override or verify against this full registry")
    parser.add_argument("--notice-cache", type=Path, action="append", default=[])
    parser.add_argument("--prune", action="store_true", help="on pack, remove obsolete managed payloads")
    args = parser.parse_args()
    args.bundle = args.bundle.absolute()
    args.runs = args.runs.absolute()
    if args.bundle.resolve() != args.bundle or args.runs.resolve() != args.runs:
        raise ValueError("bundle and runs roots must not traverse symlinks or parent paths")
    if args.prune and args.command != "pack":
        parser.error("--prune requires pack")
    if args.command == "pack" and args.policy is None:
        args.policy = POLICY
    sys.path.insert(0, str(ROOT / "training"))
    {"pack": pack, "verify": verify, "restore": restore, "check-loader": check_loader}[args.command](args)


if __name__ == "__main__":
    main()
