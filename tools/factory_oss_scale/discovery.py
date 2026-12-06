"""Programmatic zero-hand-curation real-OSS repository discovery from GitHub API, Go Module Index, npm, and crates.io."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

from .common import normalize_repo_url

PERMISSIVE_GH_LICENSES = ("mit", "apache-2.0", "bsd-3-clause", "bsd-2-clause", "isc", "unlicense", "zlib")


def _get_gh_token() -> str | None:
    tok = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
    if tok:
        return tok.strip()
    try:
        out = subprocess.check_output(["gh", "auth", "token"], text=True, stderr=subprocess.DEVNULL, timeout=5).strip()
        if out:
            return out
    except Exception:
        pass
    return None


def _http_get_json(url: str, headers: dict[str, str] | None = None, timeout: int = 20) -> Any:
    req = urllib.request.Request(url, headers={"User-Agent": "lm-exe-oss-factory/1.0", **(headers or {})})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8", errors="replace"))


def _http_get_text(url: str, headers: dict[str, str] | None = None, timeout: int = 20) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": "lm-exe-oss-factory/1.0", **(headers or {})})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read().decode("utf-8", errors="replace")


def _github_search_repos(
    query: str,
    *,
    per_page: int = 100,
    pages: int = 1,
    cache_dir: Path,
    token: str | None,
) -> list[dict[str, Any]]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha256(f"{query}|pp={per_page}|p={pages}".encode("utf-8")).hexdigest()[:16]
    cpath = cache_dir / f"gh_{key}.json"
    if cpath.is_file():
        try:
            return json.loads(cpath.read_text(encoding="utf-8"))
        except Exception:
            pass

    headers = {"Accept": "application/vnd.github+json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"

    items: list[dict[str, Any]] = []
    for page in range(1, pages + 1):
        params = urllib.parse.urlencode({
            "q": query,
            "sort": "stars",
            "order": "desc",
            "per_page": str(per_page),
            "page": str(page),
        })
        url = f"https://api.github.com/search/repositories?{params}"
        for attempt in range(3):
            try:
                data = _http_get_json(url, headers=headers, timeout=20)
                batch = data.get("items") or []
                for it in batch:
                    if it.get("fork") or it.get("archived") or it.get("disabled"):
                        continue
                    slug = str(it.get("full_name") or "").strip()
                    if not slug or "/" not in slug:
                        continue
                    lic_spdx = str((it.get("license") or {}).get("spdx_id") or "")
                    items.append({
                        "slug": slug,
                        "norm_url": normalize_repo_url(slug),
                        "language": str(it.get("language") or "").lower(),
                        "stars": int(it.get("stargazers_count") or 0),
                        "size_kb": int(it.get("size") or 0),
                        "license_hint": lic_spdx,
                        "description": str(it.get("description") or "")[:240],
                        "source": "github_search",
                    })
                if len(batch) < per_page:
                    break
                time.sleep(2.1)
                break
            except urllib.error.HTTPError as e:
                if e.code in (403, 429):
                    retry_after = int(e.headers.get("Retry-After") or "15")
                    time.sleep(min(retry_after, 35))
                    continue
                break
            except Exception:
                time.sleep(2.0)
                continue

    if items:
        cpath.write_text(json.dumps(items, ensure_ascii=False), encoding="utf-8")
    return items


def _discover_from_go_index(cache_dir: Path, limit: int = 300) -> list[dict[str, Any]]:
    """Pull real GitHub Go module repositories directly from index.golang.org."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    cpath = cache_dir / f"go_index_{limit}.json"
    if cpath.is_file():
        try:
            return json.loads(cpath.read_text(encoding="utf-8"))
        except Exception:
            pass

    items: list[dict[str, Any]] = []
    seen: set[str] = set()
    since_dates = (
        "2023-06-01T00:00:00Z",
        "2024-01-01T00:00:00Z",
        "2024-07-01T00:00:00Z",
        "2025-01-01T00:00:00Z",
        "2025-06-01T00:00:00Z",
        "2026-01-15T00:00:00Z",
        "2026-06-01T00:00:00Z",
        "2026-09-01T00:00:00Z",
    )
    for since in since_dates:
        if len(items) >= limit:
            break
        try:
            raw = _http_get_text(f"https://index.golang.org/index?since={since}&limit=2000", timeout=20)
        except Exception:
            continue
        for line in raw.splitlines():
            if len(items) >= limit:
                break
            try:
                rec = json.loads(line)
            except ValueError:
                continue
            path = str(rec.get("Path") or "")
            m = re.match(r"^github\.com/([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)(?:/|$)", path)
            if not m:
                continue
            slug = m.group(1)
            nu = normalize_repo_url(slug)
            if nu in seen:
                continue
            seen.add(nu)
            items.append({
                "slug": slug,
                "norm_url": nu,
                "language": "go",
                "stars": 0,
                "size_kb": 0,
                "license_hint": "",
                "description": "",
                "source": "go_module_index",
            })
    if items:
        cpath.write_text(json.dumps(items, ensure_ascii=False), encoding="utf-8")
    return items


def _discover_from_npm(cache_dir: Path, limit: int = 250) -> list[dict[str, Any]]:
    """Pull real permissive JS/Node CLI & library GitHub repositories from npm registry."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    cpath = cache_dir / f"npm_registry_{limit}.json"
    if cpath.is_file():
        try:
            return json.loads(cpath.read_text(encoding="utf-8"))
        except Exception:
            pass

    queries = (
        "keywords:cli", "keywords:parser", "keywords:utility", "keywords:format", "keywords:encoding",
        "keywords:string", "keywords:json", "keywords:math", "keywords:validation", "keywords:path",
        "keywords:url", "keywords:csv", "keywords:markdown", "keywords:template", "keywords:diff",
    )
    items: list[dict[str, Any]] = []
    seen: set[str] = set()
    for q in queries:
        if len(items) >= limit:
            break
        try:
            url = f"https://registry.npmjs.org/-/v1/search?text={urllib.parse.quote(q)}&size=100"
            data = _http_get_json(url, timeout=20)
        except Exception:
            continue
        for obj in data.get("objects") or []:
            pkg = obj.get("package") or {}
            repo_url = str(((pkg.get("links") or {}).get("repository")) or "")
            m = re.search(r"github\.com/([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)", repo_url)
            if not m:
                continue
            slug = m.group(1).removesuffix(".git")
            nu = normalize_repo_url(slug)
            if nu in seen:
                continue
            seen.add(nu)
            items.append({
                "slug": slug,
                "norm_url": nu,
                "language": "javascript",
                "stars": 0,
                "size_kb": 0,
                "license_hint": "",
                "description": str(pkg.get("description") or "")[:240],
                "source": "npm_registry",
            })
    if items:
        cpath.write_text(json.dumps(items, ensure_ascii=False), encoding="utf-8")
    return items


def _discover_from_crates(cache_dir: Path, limit: int = 160) -> list[dict[str, Any]]:
    """Pull real permissive Rust crates with GitHub URLs from crates.io."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    cpath = cache_dir / f"crates_io_{limit}.json"
    if cpath.is_file():
        try:
            return json.loads(cpath.read_text(encoding="utf-8"))
        except Exception:
            pass

    items: list[dict[str, Any]] = []
    seen: set[str] = set()
    for page in (1, 2, 3):
        if len(items) >= limit:
            break
        try:
            url = f"https://crates.io/api/v1/crates?page={page}&per_page=80&sort=downloads"
            data = _http_get_json(url, timeout=20)
        except Exception:
            break
        for cr in data.get("crates") or []:
            repo_url = str(cr.get("repository") or "")
            m = re.search(r"github\.com/([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)", repo_url)
            if not m:
                continue
            slug = m.group(1).removesuffix(".git")
            nu = normalize_repo_url(slug)
            if nu in seen:
                continue
            seen.add(nu)
            items.append({
                "slug": slug,
                "norm_url": nu,
                "language": "rust",
                "stars": 0,
                "size_kb": 0,
                "license_hint": "",
                "description": str(cr.get("description") or "")[:240],
                "source": "crates_io",
            })
        time.sleep(1.1)
    if items:
        cpath.write_text(json.dumps(items, ensure_ascii=False), encoding="utf-8")
    return items


def discover_candidates(
    *,
    line: str,
    blocked_urls: set[str],
    cache_dir: Path,
    extra_pages: int = 1,
) -> list[dict[str, Any]]:
    """Programmatically discover permissive real-OSS candidates for a given assembly line,
    pre-filtered against `blocked_urls` (4-axis global leakage index).
    """
    token = _get_gh_token()
    raw: list[dict[str, Any]] = []

    if line == "git":
        # Diverse languages & permissive licenses, compact-to-medium repos with active test suites
        queries = [
            "language:Go license:mit stars:40..4000 size:15..6000 archived:false fork:false",
            "language:Go license:apache-2.0 stars:40..4000 size:15..6000 archived:false fork:false",
            "language:Go license:bsd-3-clause stars:30..5000 size:15..6000 archived:false fork:false",
            "language:Go license:mit topic:library stars:20..4000 size:10..5000 archived:false fork:false",
            "language:Go license:mit topic:parser stars:15..4000 size:10..5000 archived:false fork:false",
            "language:Go license:mit topic:cli stars:25..3500 size:10..5000 archived:false fork:false",
            "language:Go license:mit stars:10..60 size:15..3000 archived:false fork:false",
            "language:Go license:bsd-2-clause stars:10..5000 size:10..5000 archived:false fork:false",
            "language:Python license:mit stars:40..3000 size:15..5000 archived:false fork:false pytest",
            "language:Python license:bsd-3-clause stars:25..4000 size:15..5000 archived:false fork:false",
            "language:Python license:apache-2.0 stars:30..3500 size:15..5000 archived:false fork:false parser",
            "language:Python license:mit topic:library stars:25..3000 size:10..4000 archived:false fork:false",
            "language:Python license:mit topic:cli stars:25..2500 size:10..4000 archived:false fork:false",
            "language:Python license:mit topic:parser stars:15..3000 size:10..4000 archived:false fork:false",
            "language:JavaScript license:mit stars:30..3000 size:10..4000 archived:false fork:false node:test",
            "language:JavaScript license:isc stars:15..4000 size:10..4000 archived:false fork:false",
            "language:JavaScript license:mit topic:utility stars:20..3000 size:10..3000 archived:false fork:false",
            "language:C license:mit stars:40..4000 size:10..5000 archived:false fork:false",
            "language:C license:bsd-2-clause stars:25..4000 size:10..5000 archived:false fork:false",
            "language:C++ license:mit stars:50..3000 size:15..5000 archived:false fork:false",
            "language:Rust license:mit stars:30..3000 size:10..4000 archived:false fork:false",
        ]
        for q in queries:
            raw.extend(_github_search_repos(q, per_page=100, pages=extra_pages, cache_dir=cache_dir, token=token))
        raw.extend(_discover_from_go_index(cache_dir, limit=800))
        raw.extend(_discover_from_npm(cache_dir, limit=400))
        raw.extend(_discover_from_crates(cache_dir, limit=150))

    elif line == "binary":
        # Compact real permissive C, C++, and Go CLI tools + pure libraries (compiled to -O2 stripped ELF / WASI WASM)
        queries = [
            "language:Go license:mit topic:library stars:15..5000 size:5..1500 archived:false fork:false",
            "language:Go license:mit topic:encoding stars:10..5000 size:5..1500 archived:false fork:false",
            "language:Go license:mit topic:parser stars:10..5000 size:5..1500 archived:false fork:false",
            "language:Go license:bsd-3-clause stars:10..4000 size:5..1500 archived:false fork:false",
            "language:Go license:apache-2.0 topic:library stars:15..4000 size:5..1500 archived:false fork:false",
            "language:Go license:mit topic:string stars:5..4000 size:5..1200 archived:false fork:false",
            "language:Go license:mit topic:hash stars:10..4000 size:5..1500 archived:false fork:false",
            "language:Go license:mit topic:cli stars:15..3000 size:5..1500 archived:false fork:false",
            "language:Go license:mit topic:json stars:10..4000 size:5..1500 archived:false fork:false",
            "language:Go license:mit topic:math stars:5..4000 size:5..1500 archived:false fork:false",
            "language:Go license:mit topic:crypto stars:10..4000 size:5..1500 archived:false fork:false",
            "language:Go license:mit topic:format stars:5..4000 size:5..1500 archived:false fork:false",
            "language:Go license:mit topic:text stars:5..4000 size:5..1500 archived:false fork:false",
            "language:Go license:bsd-2-clause stars:10..4000 size:5..1500 archived:false fork:false",
            "language:Go license:isc stars:5..4000 size:5..1500 archived:false fork:false",
            "language:C license:mit topic:library stars:15..5000 size:5..1500 archived:false fork:false",
            "language:C license:mit topic:cli stars:10..4000 size:5..1500 archived:false fork:false",
            "language:C license:mit topic:parser stars:10..4000 size:5..1500 archived:false fork:false",
            "language:C license:mit topic:hash stars:5..4000 size:5..1500 archived:false fork:false",
            "language:C license:bsd-3-clause stars:10..4000 size:5..1500 archived:false fork:false",
            "language:C license:bsd-2-clause stars:10..4000 size:5..1500 archived:false fork:false",
            "language:C license:unlicense stars:10..5000 size:5..1500 archived:false fork:false",
            "language:C license:isc stars:10..4000 size:5..1500 archived:false fork:false",
            "language:C license:zlib stars:5..4000 size:5..1500 archived:false fork:false",
            "language:C++ license:mit topic:cli stars:15..3000 size:5..1500 archived:false fork:false",
        ]
        for q in queries:
            raw.extend(_github_search_repos(q, per_page=100, pages=extra_pages, cache_dir=cache_dir, token=token))
        raw.extend(_discover_from_go_index(cache_dir, limit=1800))

    elif line == "nocrutch":
        # Multi-file permissive Python, JS, Go, and C packages/CLIs/libraries
        queries = [
            "language:Go license:mit topic:library stars:15..5000 size:5..2000 archived:false fork:false",
            "language:Go license:mit topic:parser stars:10..4000 size:5..2000 archived:false fork:false",
            "language:Go license:mit topic:encoding stars:10..4000 size:5..2000 archived:false fork:false",
            "language:Go license:bsd-3-clause stars:15..4000 size:5..2000 archived:false fork:false",
            "language:Go license:mit topic:string stars:5..4000 size:5..1500 archived:false fork:false",
            "language:Go license:mit topic:format stars:5..4000 size:5..1500 archived:false fork:false",
            "language:Python license:mit topic:library stars:20..4000 size:5..2000 archived:false fork:false",
            "language:Python license:mit topic:parser stars:15..4000 size:5..2000 archived:false fork:false",
            "language:Python license:bsd-3-clause stars:20..4000 size:5..2000 archived:false fork:false",
            "language:Python license:mit topic:utility stars:10..4000 size:5..2000 archived:false fork:false",
            "language:Python license:mit topic:text stars:10..4000 size:5..2000 archived:false fork:false",
            "language:Python license:mit topic:json stars:10..4000 size:5..2000 archived:false fork:false",
            "language:Python license:apache-2.0 topic:library stars:20..4000 size:5..2000 archived:false fork:false",
            "language:JavaScript license:mit topic:library stars:20..4000 size:5..2000 archived:false fork:false",
            "language:JavaScript license:mit topic:utility stars:15..4000 size:5..2000 archived:false fork:false",
            "language:JavaScript license:isc stars:10..4000 size:5..2000 archived:false fork:false",
            "language:JavaScript license:mit topic:parser stars:15..4000 size:5..2000 archived:false fork:false",
            "language:JavaScript license:mit topic:string stars:10..4000 size:5..1500 archived:false fork:false",
            "language:JavaScript license:mit topic:json stars:10..4000 size:5..1500 archived:false fork:false",
            "language:C license:mit topic:library stars:15..4000 size:5..1800 archived:false fork:false",
            "language:C license:zlib stars:5..4000 size:5..1800 archived:false fork:false",
            "language:C license:bsd-2-clause stars:10..4000 size:5..1800 archived:false fork:false",
        ]
        for q in queries:
            raw.extend(_github_search_repos(q, per_page=100, pages=extra_pages, cache_dir=cache_dir, token=token))
        raw.extend(_discover_from_npm(cache_dir, limit=1200))
        raw.extend(_discover_from_go_index(cache_dir, limit=1500))

    # Deduplicate, pre-filter against blocked_urls, and round-robin interleave by language for diversity
    by_lang: dict[str, list[dict[str, Any]]] = {}
    seen: set[str] = set()
    for item in raw:
        nu = item["norm_url"]
        if not nu or nu in seen or nu in blocked_urls:
            continue
        seen.add(nu)
        lang = item.get("language") or "other"
        by_lang.setdefault(lang, []).append(item)

    interleaved: list[dict[str, Any]] = []
    langs = sorted(by_lang.keys())
    max_len = max((len(v) for v in by_lang.values()), default=0)
    for i in range(max_len):
        for lang in langs:
            if i < len(by_lang[lang]):
                interleaved.append(by_lang[lang][i])
    return interleaved
