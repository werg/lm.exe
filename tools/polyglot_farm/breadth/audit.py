"""Count witnessed source languages from native receipts and check the Stage 5 quarantine."""

from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools/operator_portfolio"))
from ledger import require_train_language  # noqa: E402
from quarantine import QUARANTINED  # noqa: E402

ALIASES = {
    "cpp": "c++", "gnu make": "make", "gnu m4": "m4", "sqlite sql": "sql",
    "nu": "nushell", "gnu awk": "awk", "swi-prolog": "prolog",
}


def name(value):
    clean = value.strip().casefold()
    return ALIASES.get(clean, clean)


def main():
    witnessed, evidence = defaultdict(set), {}
    farm = "tools/polyglot_farm/"

    def record(path, extract):
        raw = (ROOT / path).read_bytes()
        labels = {name(item) for item in extract(json.loads(raw))}
        for lang in labels:
            witnessed[lang].add(path)
        evidence[path] = {"languages": sorted(labels), "sha256": hashlib.sha256(raw).hexdigest()}

    record(farm + "native-observed-2026-12-04.json",
           lambda d: [r["language"] for r in d["results"] if r["status"] == "verified"])
    record(farm + "expansion/observed-2026-12-04.json",
           lambda d: [r["language"] for r in d["cases"].values() if r["passed"]])
    record(farm + "expansion/esoteric-observed-2026-12-04.json", lambda d: d["qualified_guests"])
    record(farm + "bulk/evidence/wave56-portable-ple.json", lambda d: d["guests"])
    record(farm + "bulk/evidence/wave58/report.json", lambda d: [lang for lang, count in d["guest_counts"].items() if count])
    record("runs/expansion-declarative/verification.json",
           lambda d: [lang for lang, counts in d["language_counts"].items() if any(counts.values())])
    record("runs/expansion-datalog/verification.json", lambda d: ["Datalog"] if d["native_verified_train_rows"] else [])
    for lang in ("cue", "futhark", "koka", "xquery"):
        path = ROOT / f"runs/polyglot-breadth/{lang}/report.json"
        if path.is_file():
            record(str(path.relative_to(ROOT)), lambda d: [d["guest"]] if d["verified"] else [])

    published_guests = ROOT / "runs/polyglot-breadth/published-guests/report.json"
    if published_guests.is_file():
        record(str(published_guests.relative_to(ROOT)), lambda d: d["guests"] if d["train_rows"] else [])

    record(farm + "breadth/native_suites/observed.json",
           lambda d: [lang for lang, count in d["rows_per_language"].items() if count and d["native_verified"]])
    for receipt in ("observed.json", "gap-observed.json"):
        record(farm + "breadth/independent/" + receipt,
               lambda d: [lang for lang, count in d["rows_per_language"].items() if count and d["native_verified"]])
    record(farm + "breadth/native_host_packages/observed.json", lambda d: d["native_languages"])
    record(farm + "breadth/catseye/expanded-observed.json",
           lambda d: [name for name, result in d["languages"].items() if result["positive_programs"]])

    record(farm + "breadth/jsonlogic_pair/observed.json", lambda d: d["rows_per_language"])
    record(farm + "breadth/uri_templates/observed.json",
           lambda d: [lang for lang, count in d["rows_per_language"].items() if count and d["native_candidates"]])
    record(farm + "breadth/cellular/observed.json",
           lambda d: [lang for lang, count in d["rows_per_language"].items() if count and d["distinct_programs"]["train"]])
    record("runs/inkling-v17-stage5-flowchart-f3/receipt.json",
           lambda d: ["Flowchart"] if d["assembled_generator_produced_verified_compiler"] else [])
    record("tools/transform_curriculum/mustache/observed.json",
           lambda d: ["Mustache"] if any(d["native_stable"].values()) else [])

    record("tools/operational_semantics/config_lenses/observed.json",
           lambda d: ["systemd-unit"] if d["counts"]["train"] and d["counts"]["dev"] else [])

    policy = json.loads((ROOT / "tools/operator_portfolio/portfolio.json").read_bytes())
    registered = sorted({selection["path"] for spec in policy["specialists"].values()
                         for selection in [{"path": spec["source"]}, *spec.get("auxiliary_sources", [])]})
    row_count = 0
    for path in registered:
        with (ROOT / "runs" / path).open() as source:
            for line in source:
                require_train_language(json.loads(line))
                row_count += 1
    metadata = json.loads((ROOT / (farm + "inventory.json")).read_bytes())
    print(json.dumps({
        "evidence": evidence, "native_labels": len(witnessed),
        "native_non_reserved_labels": len(witnessed.keys() - QUARANTINED),
        "reserved_native_labels": sorted(witnessed.keys() & QUARANTINED),
        "reported_native_source_labels": sorted(witnessed),
        "registry_package_leads": metadata["count"], "registry_ecosystems": sorted(metadata["ecosystems"]),
        "registered_shards_checked": len(registered), "registered_rows_checked": row_count,
        "distinct_target": 400, "normalization": ALIASES,
        "scope": "Native receipt label union. The registry counts package leads. The audit checks declared source and target language fields in registered training rows.",
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
