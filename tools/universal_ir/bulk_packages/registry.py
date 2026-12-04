"""Exact npm release and GitHub test archives, cached before inspection."""

import base64
import hashlib
import io
import json
from pathlib import PurePosixPath
import re
import tarfile
import tempfile
import time
from urllib.error import HTTPError
from urllib.parse import quote, urlparse
from urllib.request import urlopen

GITHUB = re.compile(r"github\.com[/:]([\w.-]+)/([\w.-]+)")
COMMIT = re.compile(r"[0-9a-f]{40}")
MAX_ARCHIVE = 16 * 1024 * 1024


def digest(value):
    return hashlib.sha256(value).hexdigest()


def read_url(url, max_bytes=MAX_ARCHIVE):
    for attempt in range(3):
        try:
            with urlopen(url, timeout=16) as response:
                raw = response.read(max_bytes + 1)
            if len(raw) > max_bytes:
                raise ValueError("archive exceeds download cap")
            return raw
        except OSError as err:
            if attempt == 2 or (isinstance(err, HTTPError) and err.code in (400, 401, 403, 404)):
                raise
            time.sleep(0.4 * (attempt + 1))


def cached(cache, url, max_bytes=MAX_ARCHIVE):
    cache.mkdir(parents=True, exist_ok=True)
    file = cache / digest(url.encode())
    if file.is_file():
        if file.stat().st_size > max_bytes:
            raise ValueError("cached archive exceeds download cap")
        return file.read_bytes()
    raw = read_url(url, max_bytes)
    with tempfile.NamedTemporaryFile(dir=cache, delete=False) as pending:
        pending.write(raw)
    type(file)(pending.name).replace(file)
    return raw


def release(cache, name, version):
    url = f"https://registry.npmjs.org/{quote(name, safe='')}/{quote(version, safe='')}"
    info = json.loads(cached(cache, url, max_bytes=2 * 1024 * 1024))
    if (info["name"], info["version"]) != (name, version):
        raise ValueError("registry version differs from candidate")
    repo = info.get("repository") or ""
    if isinstance(repo, dict):
        repo = repo.get("url") or ""
    match = GITHUB.search(repo)
    revision = info.get("gitHead") or ""
    notice = info.get("license")
    if isinstance(notice, dict):
        notice = notice.get("type")
    if not match or not COMMIT.fullmatch(revision) or not isinstance(notice, str):
        raise ValueError("release lacks a pinned GitHub commit or declared license")
    repository = "/".join(match.groups()).removesuffix(".git").lower()
    tar_url = info["dist"]["tarball"]
    if urlparse(tar_url).netloc != "registry.npmjs.org" or not tar_url.startswith("https://"):
        raise ValueError("release tarball is outside the pinned registry host")
    integrity = info["dist"]["integrity"]
    if not integrity.startswith("sha512-"):
        raise ValueError("registry release lacks SHA-512 integrity")
    raw = cached(cache, tar_url)
    if base64.b64encode(hashlib.sha512(raw).digest()).decode() != integrity.removeprefix("sha512-"):
        raise ValueError("registry integrity check failed")
    return {"repository": f"https://github.com/{repository}", "revision": revision, "license": notice,
            "version": version, "registry_tarball": tar_url, "registry_integrity": integrity}, raw


def members(raw, wanted, *, max_files=120, max_total=512 * 1024):
    result = {}
    total = 0
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r|gz") as archive:
        for index, item in enumerate(archive):
            if index >= 12000:
                raise ValueError("archive member cap reached")
            path = PurePosixPath(item.name)
            if path.is_absolute() or ".." in path.parts or len(path.parts) < 2:
                continue
            relative = "/".join(path.parts[1:])
            if not item.isfile() or not wanted(relative):
                continue
            if len(result) >= max_files or total + item.size > max_total or item.size > 64 * 1024:
                continue
            if relative in result:
                raise ValueError("ambiguous archive member")
            result[relative] = archive.extractfile(item).read()
            total += item.size
    return result


def test_path(path):
    parts = PurePosixPath(path).parts
    return path.endswith((".js", ".cjs")) and (
        any(part in {"test", "tests", "__tests__", "spec"} for part in parts[:-1])
        or path.endswith((".test.js", ".spec.js")) or parts[-1] in {"test.js", "tests.js", "spec.js"}
    )


def probe_path(path):
    parts = PurePosixPath(path).parts
    return test_path(path) or (path.endswith(".json") and any(
        name in {"test", "tests", "__tests__", "spec", "fixtures", "testdata"} for name in parts[:-1]
    ))


def github_archive(cache, pin):
    slug = pin["repository"].removeprefix("https://github.com/")
    return cached(cache, f"https://codeload.github.com/{slug}/tar.gz/{pin['revision']}")


def github_tests(cache, pin):
    raw = github_archive(cache, pin)
    return members(raw, probe_path), digest(raw)
