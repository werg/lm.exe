"""Export executable repository tasks and compact neural Apply tasks from qualified font residuals."""

import argparse
from collections import Counter
import gzip
import json
from pathlib import Path

from fetch import OUT, PIN, LANG, ROOT, sha, dump, persist
from tinker_multimodal.pseudo_text import render


def wire(x):
    return json.dumps(x, separators=(",", ":"), ensure_ascii=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    out = args.out.resolve()
    data = json.loads((out / "matrix.json").read_bytes())
    native = json.loads((out / "report.json").read_bytes())
    totals = Counter()
    seen = set()
    families = {}
    maxglyph = 0
    writers = {}
    try:
        for name in ("train", "dev", "apply-train", "apply-dev"):
            writers[name] = (out / (name + ".tmp")).open("w")
        for font in sorted(data, key=lambda x: sha(x["path"].encode())):
            family = font["family"]
            split = "dev" if int(sha(family.encode())[:8], 16) % 10 == 0 else "train"
            for inst in font["instances"]:
                # Identical width functions represent a single specialization even across families.
                if inst["digest"] in seen:
                    continue
                seen.add(inst["digest"])
                families[family] = split
                rid = "hvar/" + font["font_oid"][:12] + "/" + inst["digest"][:16]
                source_path = out / font["source_archive"]
                pub = [
                    {"arguments": [o["ids"]], "expected_json": wire(o["expected"])}
                    for o in inst["public"][:2]
                ]
                priv = [
                    {
                        "glyph_count": font["glyph_count"],
                        "expected_sha256": inst["digest"],
                    }
                ]
                priv.extend({"arguments": [o["ids"]], "expected_json": wire(o["expected"])}
                            for o in inst["public"][2:])
                rows = {
                    "id": rid,
                    "split": split,
                    "language": "OpenType HVAR",
                    "track": "native_hvar_specialization",
                    "source_entry": "metrics.js",
                    "oss_repo": "google/fonts",
                    "oss_commit": PIN,
                    "oss_license": "OFL-1.1",
                    "font_sha256": font["font_sha256"],
                    "font_path": font["path"],
                    "family": family,
                    "static_normalized_coordinates": inst["norm"],
                    "expected_artifact_sha256": inst["ir_sha256"],
                    "provenance": {
                        "text_source": {
                            "repo": "googlefonts/lang",
                            "commit": LANG,
                            "license": "Apache-2.0",
                        }
                    },
                    "prompt": "Specialize the supplied OpenType HVAR horizontal advance program at normalized axis coordinates "
                    + wire(dict(zip(font["axes"], inst["norm"], strict=True)))
                    + ". Coordinates use F2Dot14 integers. Read metrics.js and data.json in src://. Produce dst://advance.ir.json "
                    "as a closed lm.pseudo/1 module exporting advance(glyphs). Return exact integer advances in input glyph order. "
                    "The source font and region interpreter are unavailable during residual execution.",
                    "verifier": {
                        "kind": "repo_transform_cli",
                        "workspace_tar_gz": str(source_path.relative_to(ROOT)),
                        "target_contract": {
                            "language": "lm.pseudo/1",
                            "entry": "advance.ir.json",
                            "build_cmd": [],
                            "run_interface": {
                                "kind": "pseudo_apply",
                                "exports": ["advance(glyphs)"],
                            },
                        },
                        "public_cases": pub,
                        "private_cases": priv,
                    },
                }
                writers[split].write(wire(rows) + "\n")
                totals[split] += 1
                maxglyph = max(maxglyph, font["glyph_count"])
                raw = gzip.decompress(
                    (out / "residuals" / (inst["ir_sha256"] + ".json.gz")).read_bytes()
                )
                if sha(raw) != inst["ir_sha256"]:
                    raise ValueError("residual content drift")
                ir = render(json.loads(raw))
                if len(ir.encode()) > 16000:
                    continue
                for n, o in enumerate(inst["public"][2:]):
                    answer = wire(o["expected"])
                    prompt = (
                        "Execute advance(glyphs) in this shared IR. Return exact advances in glyph order as a JSON list.\n"
                        + ir
                        + "\nGlyph IDs: "
                        + wire(o["ids"])
                    )
                    messages = [{"role": "user", "content": prompt}]
                    if split == "train":
                        messages.append(
                            {"role": "assistant", "content": answer, "train": True}
                        )
                    row = {
                        k: v
                        for k, v in rows.items()
                        if k not in ("verifier", "prompt", "source_entry")
                    }
                    row.update(
                        id=rid + "/apply/" + str(n),
                        track="native_hvar_residual_apply",
                        messages=messages,
                        sample_language_file=o["file"],
                        sample_field=o["field"],
                    )
                    if split == "train":
                        row["verifier"] = {
                            "kind": "neural_interpreter_apply",
                            "expected_json": answer,
                        }
                    writers["apply-" + split].write(wire(row) + "\n")
                    totals["apply-" + split] += 1
    finally:
        for w in writers.values():
            w.close()
    for name in writers:
        (out / (name + ".tmp")).replace(out / (name + ".jsonl"))
    report = {
        "native": {k: v for k, v in native.items() if k != "failures"},
        "rows": dict(totals),
        "max_glyphs": maxglyph,
        "unique_families": dict(Counter(families.values())),
        "exports": {n: sha((out / (n + ".jsonl")).read_bytes()) for n in writers},
    }
    dump(out / "exports.json", report)
    print(report["rows"], report["unique_families"], flush=True)


if __name__ == "__main__":
    main()
