"""Automated GitHub permissive OSS repository discovery engine for Frontier Realism v2 Systems."""
from __future__ import annotations

import json
import subprocess
import time
import urllib.parse
from pathlib import Path
from typing import Any

from .common import (
    DISCOVERY_DIR,
    STRICT_PERMISSIVE_LICENSES,
    load_all_excluded_repo_urls,
    normalize_repo_url,
)

SPDX_MAP = {
    "mit": "MIT",
    "apache-2.0": "Apache-2.0",
    "bsd-2-clause": "BSD-2-Clause",
    "bsd-3-clause": "BSD-3-Clause",
    "isc": "ISC",
    "unlicense": "Unlicense",
    "cc0-1.0": "CC0-1.0",
    "zlib": "Zlib",
}


def _gh_search_repos(query: str, *, per_page: int = 100, page: int = 1, sort: str = "stars") -> list[dict[str, Any]]:
    params = urllib.parse.urlencode({
        "q": query,
        "sort": sort,
        "order": "desc",
        "per_page": str(per_page),
        "page": str(page),
    })
    url = f"search/repositories?{params}"
    for attempt in range(3):
        proc = subprocess.run(
            ["gh", "api", url],
            capture_output=True,
            text=True,
            timeout=30,
        )
        if proc.returncode == 0:
            data = json.loads(proc.stdout)
            return list(data.get("items") or [])
        if "rate limit" in proc.stderr.lower() or "403" in proc.stderr:
            time.sleep(20 * (attempt + 1))
            continue
        if "422" in proc.stderr:
            print(f"[github_miner WARN] 422 for query={query!r}: {proc.stderr.strip()[:200]}", flush=True)
            return []
        time.sleep(2)
    return []


def _filter_items(
    items: list[dict[str, Any]],
    excluded_urls: set[str],
    seen_slugs: set[str],
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for it in items:
        if it.get("fork") or it.get("archived") or it.get("disabled"):
            continue
        slug = str(it.get("full_name") or "").strip()
        if not slug or "/" not in slug:
            continue
        nu = normalize_repo_url(slug)
        if nu in excluded_urls or slug.lower() in seen_slugs:
            continue
        lic_obj = it.get("license") or {}
        spdx = str(lic_obj.get("spdx_id") or "").strip()
        key = str(lic_obj.get("key") or "").strip().lower()
        lic = spdx if spdx in STRICT_PERMISSIVE_LICENSES else SPDX_MAP.get(key)
        if lic not in STRICT_PERMISSIVE_LICENSES:
            continue
        seen_slugs.add(slug.lower())
        out.append({
            "slug": slug,
            "license": lic,
            "language": it.get("language") or "",
            "stars": int(it.get("stargazers_count") or 0),
            "size_kb": int(it.get("size") or 0),
            "default_branch": it.get("default_branch") or "main",
            "description": str(it.get("description") or "")[:240],
            "topics": list(it.get("topics") or [])[:12],
        })
    return out


# Targeted queries (STRICTLY <= 4 OR operators per query per GitHub Search API limit!)
DISCOVERY_SPEC: dict[str, list[str]] = {
    "go_small_cli": [
        "language:Go size:5..500 stars:40..6000 parser OR encoder OR converter OR formatter in:description,topics",
        "language:Go size:5..500 stars:30..6000 hash OR base64 OR hex OR csv OR json in:description,topics",
    ],
    "c_small_cli": [
        "language:C size:5..600 stars:30..8000 parser OR hash OR compress OR json OR csv in:description,topics",
        "language:C size:5..500 stars:20..6000 base64 OR hex OR regex OR markdown OR ini in:description,topics",
    ],
    "cpp_small_cli": [
        "language:C++ size:5..600 stars:30..6000 parser OR json OR csv OR hash OR compress in:description,topics",
    ],
    "rust_small_cli": [
        "language:Rust size:5..350 stars:30..5000 cli OR converter OR hash OR parser in:description,topics",
    ],
    "go_libs": [
        "language:Go size:10..900 stars:60..8000 string OR format OR encoding OR glob OR path in:description,topics",
        "language:Go size:10..900 stars:50..8000 diff OR retry OR backoff OR trie OR tree in:description,topics",
    ],
    "go_race_concurrent": [
        "language:Go size:10..1800 stars:60..20000 concurrent OR lock-free OR thread-safe OR worker-pool in:description,topics",
        "language:Go size:10..1800 stars:50..20000 cache OR queue OR ring-buffer OR sync OR mutex in:description,topics",
    ],
    "python_libs": [
        "language:Python size:15..1200 stars:60..15000 parser OR text OR format OR retry OR backoff in:description,topics",
        "language:Python size:15..1200 stars:50..15000 path OR glob OR validator OR csv OR diff in:description,topics",
    ],
    "js_libs": [
        "language:JavaScript size:10..1000 stars:80..15000 parser OR glob OR path OR retry OR backoff in:description,topics",
        "language:JavaScript size:10..1000 stars:60..15000 format OR csv OR ini OR url OR color in:description,topics",
    ],
    "ruby_libs": [
        "language:Ruby size:15..1200 stars:40..12000 parser OR text OR format OR json OR csv in:description,topics",
        "language:Ruby size:15..1200 stars:25..10000 string OR diff OR template OR validator OR path in:description,topics",
    ],
    "c_multifile": [
        "language:C size:40..1800 stars:40..12000 library OR parser OR xml OR url OR tree in:description,topics",
    ],
    "reactive_signals": [
        "language:TypeScript size:10..1200 stars:60..15000 signals OR reactive OR observable OR state-machine in:description,topics",
        "language:JavaScript size:10..1000 stars:60..15000 signals OR reactive OR pubsub OR event-emitter in:description,topics",
    ],
    "c_tsan_concurrent": [
        "language:C size:10..1200 stars:30..10000 thread-pool OR threadpool OR lock-free OR ringbuffer OR pthread in:description,topics",
    ],
    "go_extra_pure": [
        "language:Go size:3..300 stars:15..5000 slug OR case OR semver OR crc OR utf8 in:description,topics",
        "language:Go size:3..300 stars:15..5000 base58 OR base32 OR base62 OR roman OR morse in:description,topics",
        "language:Go size:3..300 stars:15..5000 levenshtein OR glob OR wildcard OR cron OR duration in:description,topics",
        "language:Go size:3..300 stars:15..5000 ulid OR luhn OR geohash OR color OR humanize in:description,topics",
    ],
    "c_extra_pure": [
        "language:C size:3..300 stars:15..5000 hash OR crc32 OR murmur OR fnv OR base64 in:description,topics",
        "language:C size:3..300 stars:15..5000 utf8 OR levenshtein OR glob OR wildcard OR semver in:description,topics",
    ],
    "py_extra_pure": [
        "language:Python size:10..500 stars:20..8000 slug OR case OR humanize OR semver OR cron in:description,topics",
        "language:Python size:10..500 stars:20..8000 base58 OR base62 OR roman OR color OR url in:description,topics",
    ],
    "js_extra_pure": [
        "language:JavaScript size:3..400 stars:30..10000 slug OR camelcase OR semver OR glob OR humanize in:description,topics",
        "language:JavaScript size:3..400 stars:30..10000 base58 OR color OR duration OR cron OR levenshtein in:description,topics",
    ],
    "go_extra_pure2": [
        "language:Go size:3..250 stars:10..4000 base64 OR base36 OR base85 OR z85 OR ascii85 in:description,topics",
        "language:Go size:3..250 stars:10..4000 checksum OR crc16 OR crc32 OR fnv OR murmur in:description,topics",
        "language:Go size:3..250 stars:10..4000 soundex OR metaphone OR stemmer OR unidecode OR transliterate in:description,topics",
        "language:Go size:3..250 stars:10..4000 pluralize OR inflect OR camelcase OR snakecase OR kebab in:description,topics",
        "language:Go size:3..250 stars:10..4000 isbn OR iban OR creditcard OR email OR ipv4 in:description,topics",
        "language:Go size:3..250 stars:10..4000 filesize OR bytes OR ordinal OR fraction OR decimal in:description,topics",
    ],
    "c_extra_pure2": [
        "language:C size:3..250 stars:10..4000 crc16 OR crc32 OR adler32 OR siphash OR xxhash in:description,topics",
        "language:C size:3..250 stars:10..4000 base32 OR base58 OR base85 OR hex OR rot13 in:description,topics",
    ],
    "go_extra_pure3": [
        "language:Go size:3..250 stars:10..4000 base58 OR bech32 OR crockford OR hex OR encode in:description,topics",
        "language:Go size:3..250 stars:10..4000 sanitize OR escape OR normalize OR truncate OR wordwrap in:description,topics",
        "language:Go size:3..250 stars:10..4000 cidr OR mac OR url OR query OR mime in:description,topics",
        "language:Go size:3..250 stars:10..4000 expr OR math OR stats OR polyline OR geohash in:description,topics",
        "language:Go size:3..250 stars:10..4000 uuid OR nanoid OR ksuid OR snowflake OR xid in:description,topics",
        "language:Go size:3..250 stars:10..4000 markdown OR ini OR csv OR toml OR sexp in:description,topics",
    ],
    "py_extra_pure2": [
        "language:Python size:15..1200 stars:15..6000 markdown OR toml OR ini OR yaml OR html in:description,topics",
        "language:Python size:15..1200 stars:15..6000 duration OR escape OR sanitize OR inflect OR unicode in:description,topics",
        "language:Python size:15..1200 stars:15..6000 lexer OR tokenizer OR template OR expr OR math in:description,topics",
    ],
    "js_extra_pure2": [
        "language:JavaScript size:20..1200 stars:20..8000 markdown OR ini OR csv OR query OR diff in:description,topics",
        "language:JavaScript size:20..1200 stars:20..8000 escape OR sanitize OR truncate OR plural OR ordinal in:description,topics",
        "language:JavaScript size:20..1200 stars:20..8000 hex OR bytes OR uuid OR hash OR template in:description,topics",
    ],
    "ruby_extra_multifile": [
        "language:Ruby size:15..1200 stars:10..4000 slug OR case OR color OR url OR escape in:description,topics",
        "language:Ruby size:15..1200 stars:10..4000 convert OR encode OR decode OR humanize OR inflect in:description,topics",
    ],
}


def discover_all_pools(*, force: bool = False) -> dict[str, list[dict[str, Any]]]:
    DISCOVERY_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = DISCOVERY_DIR / "pools.json"
    existing_pools: dict[str, list[dict[str, Any]]] = {}
    if cache_path.is_file() and not force:
        existing_pools = json.loads(cache_path.read_text(encoding="utf-8"))
        missing = [k for k in DISCOVERY_SPEC if k not in existing_pools]
        if not missing:
            return existing_pools
    else:
        missing = list(DISCOVERY_SPEC.keys())

    excluded_urls = load_all_excluded_repo_urls()
    print(f"[github_miner] Excluding {len(excluded_urls)} already-used repos; fetching {len(missing)} pools.", flush=True)

    pools: dict[str, list[dict[str, Any]]] = dict(existing_pools)
    global_seen: set[str] = {x["slug"].lower() for lst in pools.values() for x in lst}
    req_count = 0

    for pool_name in missing:
        queries = DISCOVERY_SPEC[pool_name]
        pool_seen: set[str] = set()
        pool_items: list[dict[str, Any]] = []
        for q in queries:
            req_count += 1
            if req_count > 1:
                time.sleep(2.2)
            raw_items = _gh_search_repos(q, per_page=100, page=1)
            filtered = _filter_items(raw_items, excluded_urls, pool_seen)
            pool_items.extend(filtered)
            global_seen.update(x["slug"].lower() for x in filtered)
            print(f"[github_miner] {pool_name:20s}: +{len(filtered):3d} fresh repos (total pool={len(pool_items)})", flush=True)
        pools[pool_name] = pool_items

    cache_path.write_text(json.dumps(pools, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[github_miner] Saved {len(global_seen)} unique fresh permissive OSS repos across {len(pools)} pools to {cache_path}", flush=True)
    return pools


if __name__ == "__main__":
    discover_all_pools(force=False)
