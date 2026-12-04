"""Match signed distribution source closures to independent upstream Git objects."""

import json
import re
from pathlib import Path
import subprocess

from registry import COMMIT, GITHUB, digest, github_archive, members

ALLOWED_TERMS = {"license", "licence", "copying"}
SLUG = re.compile(r"[\w.-]+/[\w.-]+")


def license_file(path):
    name = Path(path).name.lower()
    return any(name == term or name.startswith((term + ".", term + "-")) for term in ALLOWED_TERMS)


def upstream_revision(repo, version):
    desired = (f"refs/tags/v{version}", f"refs/tags/{version}")
    probes = ["HEAD", *desired, *(tag + "^{}" for tag in desired)]
    result = subprocess.check_output(["git", "ls-remote", repo, *probes], text=True, timeout=16,
                                     stderr=subprocess.PIPE)
    refs = {name: sha for sha, name in (line.split("\t") for line in result.splitlines()) if COMMIT.fullmatch(sha)}
    for name in (*desired, "HEAD"):
        if name + "^{}" in refs:
            yield refs[name + "^{}"], name
        elif name in refs:
            yield refs[name], name


def distribution_pins(candidate, cache, distribution_root):
    pins, archived, notices = {}, {}, {}
    for name, version in candidate["versions"].items():
        package_path = distribution_root / name
        archive = json.loads((package_path / ".distribution-pin").read_text())
        metadata = json.loads((package_path / "package.json").read_text())
        repository = metadata.get("repository") or ""
        if isinstance(repository, dict):
            repository = repository.get("url") or ""
        shorthand = repository.removeprefix("github:")
        match = GITHUB.search(repository) or GITHUB.search(metadata.get("homepage") or "") or GITHUB.search(
            archive.get("homepage") or ""
        )
        slug = "/".join(match.groups()) if match else shorthand if SLUG.fullmatch(shorthand) else None
        license_id = metadata.get("license")
        if isinstance(license_id, dict):
            license_id = license_id.get("type")
        if not license_id and isinstance(metadata.get("licenses"), list) and len(metadata["licenses"]) == 1:
            license_id = metadata["licenses"][0].get("type")
        if not slug or not isinstance(license_id, str):
            raise ValueError(f"{name}: distribution source lacks GitHub origin or an upstream license")
        repo = "https://github.com/" + slug.removesuffix(".git").lower()
        closure = {item["file"]: candidate["sources"][target].encode()
                   for target, item in candidate["members"].items() if item["package"] == name}
        attempts = 0
        for revision, ref in upstream_revision(repo, version):
            attempts += 1
            base = {"repository": repo, "revision": revision, "license": license_id, "version": version}
            raw = github_archive(cache, base)
            if members(raw, lambda path: path in closure) == closure:
                pin = {**base, "verified_git_ref": ref, "upstream_archive_sha256": digest(raw)}
                break
        else:
            raise ValueError(f"{name}: no byte-equivalent Git closure among {attempts} upstream refs")
        for path, source in closure.items():
            if (package_path / path).read_bytes() != source:
                raise ValueError(f"{name}: staged distribution sources changed")
        notices_files = [path for path in archive["notice_files"] if license_file(path)]
        if not notices_files:
            raise ValueError(f"{name}: missing upstream license notice")
        notice_name = min(notices_files, key=lambda value: (value.count("/"), value))
        notice = (package_path / notice_name).read_bytes()
        if digest(notice) != archive["notice_files"][notice_name]:
            raise ValueError(f"{name}: staged license notice changed")
        pins[name] = {**pin, "license_path": notice_name, "notice_sha256": digest(notice),
                      "distribution_source": {key: archive[key] for key in ("source_package", "distribution_version",
                                                                           "tar_url", "tar_sha256", "archive_index_sha256", "component")
                                              if key in archive}}
        tests = {name: (package_path / name).read_bytes() for name in archive["test_files"]}
        if any(digest(raw) != archive["test_files"][name] for name, raw in tests.items()):
            raise ValueError("staged distribution fixtures changed")
        archived[name] = tests
        notices[name + "/LICENSE"] = notice.decode()
    return pins, archived, notices
