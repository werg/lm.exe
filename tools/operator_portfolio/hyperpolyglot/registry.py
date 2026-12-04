"""Prospective family reservations shared by corpus packaging and consolidation."""

from functools import lru_cache
import json
from pathlib import Path
import re


REGISTRY = Path(__file__).with_name("registry.json")
PROJECT_REGISTRY = Path(__file__).with_name("project-holdouts.json")
HASH = re.compile(r"[0-9a-f]{64}")
REVISION = re.compile(r"[0-9a-f]{40}")
LANGUAGE_FIELDS = frozenset({"language", "lang", "guest", "guest_language", "source_language", "target_language"})
FAMILY_FIELDS = frozenset({"language_family", "guest_family", "source_language_family", "target_language_family", "family"})
DIGEST_FIELDS = frozenset({"source_sha256", "guest_sha256", "program_sha256", "fixture_sha256"})
CONTAINERS = frozenset({"metadata", "task", "target_contract", "source", "target", "guest", "provenance"})
PARTITIONS = ("dev", "promotion", "sealed")


def normalized(value):
    return re.sub(r"[\s_/-]+", " ", value.strip().casefold())


@lru_cache(maxsize=1)
def catalogue():
    data = json.loads(REGISTRY.read_bytes())
    if data["schema"] != "lm.exe/hyperpolyglot-reservations/1" or data["target_languages"] != 50:
        raise ValueError("invalid HyperPolyglot-50 reservation registry")
    languages, families, repositories, fixtures = {}, {}, {}, {}
    partitions = {}
    for item in data["reservations"].values():
        family = normalized(item["family"])
        partition = item["partition"]
        if (partition not in PARTITIONS or partition != partitions.setdefault(family, partition)
                or not REVISION.fullmatch(item["revision"]) or not item["license"]
                or not HASH.fullmatch(item["notice_sha256"]) or not item["fixtures"]):
            raise ValueError("invalid HyperPolyglot-50 reservation or split")
        language = normalized(item["language"])
        for label in [item["language"], *item["aliases"]]:
            name = normalized(label)
            if languages.setdefault(name, (language, family)) != (language, family):
                raise ValueError("ambiguous HyperPolyglot-50 language alias")
        for label in [family, *item["family_aliases"]]:
            if families.setdefault(normalized(label), family) != family:
                raise ValueError("ambiguous HyperPolyglot-50 family alias")
        if repositories.setdefault(item["repo"], family) != family:
            raise ValueError("overlapping HyperPolyglot-50 repository families")
        for digest in item["fixtures"].values():
            if not HASH.fullmatch(digest) or fixtures.setdefault(digest, family) != family:
                raise ValueError("unbound HyperPolyglot-50 guest fixture")
    return data, languages, families, repositories, fixtures, partitions


def attributed_metadata(value, *, recursive=False):
    """Inspect task and provenance metadata without treating example data as metadata."""
    if isinstance(value, dict):
        yield value
        for key, child in value.items():
            if recursive or key in CONTAINERS:
                yield from attributed_metadata(child, recursive=recursive or key == "provenance")
    elif isinstance(value, list):
        for child in value:
            yield from attributed_metadata(child, recursive=recursive)


def declared_repositories(row, pins, normalize_repo):
    repositories = {repo for repo, _, _ in pins}
    fields = ("oss_repo", "oss_url", "repo", "repository", "source", "target_oss_repo", "specializer_repo")
    for record in attributed_metadata(row):
        for field in fields:
            value = record.get(field)
            if isinstance(value, str) and 0 < len(value) <= 1024:
                repositories.add(normalize_repo(value))
    return repositories


def excluded_family(row, attributed_repos):
    _, languages, families, repositories, fixtures, _ = catalogue()
    for repo in attributed_repos:
        if repo in repositories:
            return repositories[repo]
    for owner in (row, (row.get("verifier") or {}).get("target_contract")):
        for record in attributed_metadata(owner):
            for key, value in record.items():
                if not isinstance(value, str):
                    continue
                if key in LANGUAGE_FIELDS and (language := languages.get(normalized(value))):
                    return language[1]
                if key in FAMILY_FIELDS and (family := families.get(normalized(value))):
                    return family
                if key in DIGEST_FIELDS and (family := fixtures.get(value)):
                    return family
    return None


def require_family_training(row, attributed_repos):
    if family := excluded_family(row, attributed_repos):
        raise ValueError(f"{row.get('id', '<unknown>')}: HyperPolyglot-50 family {family!r} is reserved")


def panel_languages(lineages, cases, partition):
    data, languages, families, _, _, partitions = catalogue()
    selectable = {normalized(label) for item in data["reservations"].values()
                  for label in [item["language"], *item["selector_aliases"]]}
    declared = set()
    for case in cases.values():
        entry = lineages[case["lineage"]]
        label = normalized(entry.get("guest_language", ""))
        guest = languages.get(label) if label in selectable else None
        family = families.get(normalized(entry.get("language_family", "")))
        if not guest or not family or guest[1] != family or partitions[family] != partition:
            raise ValueError("HyperPolyglot-50 panel language or family is absent from its prospective partition")
        declared.add(guest[0])
    return declared
