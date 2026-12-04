"""Partially evaluate real OpenType HVAR programs at named locations and exhaustively verify their residuals."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import gzip
import io
import json
import math
from pathlib import Path
import re
import subprocess
import tarfile

import fontTools
from fontTools.ttLib import TTFont
import uharfbuzz as hb

from fetch import ROOT, OUT, LANG, PIN, blob, catalog, dump, persist, sha

HERE = Path(__file__).parent.resolve()
KERNEL = HERE / "kernel.js"


def wire(x):
    return json.dumps(x, separators=(",", ":"), ensure_ascii=True, allow_nan=False)


def families(repo):
    files = sorted((repo / "Lib/gflanguages/data/languages").glob("*.textproto"))
    actual = subprocess.check_output(
        ["git", "-C", repo, "rev-parse", "HEAD"], text=True
    ).strip()
    if actual != LANG:
        raise ValueError("language sample pin changed")
    samples = []
    for p in files:
        for line in p.read_text().splitlines():
            m = re.fullmatch(
                r'\s*(masthead_full|poster_sm|poster_md|poster_lg):\s*(".*")\s*', line
            )
            if m:
                try:
                    text = json.loads(m[2])
                except ValueError:
                    continue
                if 2 <= len(text) <= 32:
                    samples.append([p.name, m[1], text])
    return samples


def sandbox(worker, payload, with_kernel):
    mounts = [
        "--ro-bind",
        "/usr/bin/node",
        "/bin/node",
        "--ro-bind",
        str(ROOT / "tools/lm_pseudo/core.mjs"),
        "/app/core.mjs",
        "--ro-bind",
        str(ROOT / "node_modules/acorn"),
        "/app/node_modules/acorn",
        "--ro-bind",
        str(HERE / worker),
        "/app/worker.mjs",
    ]
    if with_kernel:
        mounts += ["--ro-bind", str(KERNEL), "/app/kernel.js"]
    for path in ("/lib", "/lib64", "/usr/share/nodejs"):
        if Path(path).exists():
            mounts += ["--ro-bind", path, path]
    result = subprocess.run(
        [
            "bwrap",
            "--unshare-all",
            "--new-session",
            "--die-with-parent",
            "--clearenv",
            "--tmpfs",
            "/tmp",
            "--dev",
            "/dev",
            *mounts,
            "--chdir",
            "/tmp",
            "/bin/node",
            "--jitless",
            "--max-old-space-size=320",
            "/app/worker.mjs",
        ],
        input=wire(payload).encode(),
        capture_output=True,
        timeout=100,
    )
    if result.returncode:
        raise RuntimeError(result.stderr.decode(errors="replace")[-300:])
    return json.loads(result.stdout)


def source_program(font):
    order = font.getGlyphOrder()
    var = font["HVAR"].table
    store = var.VarStore
    regions = [
        [
            [
                round(getattr(a, k) * 16384)
                for k in ("StartCoord", "PeakCoord", "EndCoord")
            ]
            for a in r.VarRegionAxis
        ]
        for r in store.VarRegionList.Region
    ]
    records = []
    lookup = {}
    ids = []
    for gid, name in enumerate(order):
        vi = var.AdvWidthMap.mapping[name] if var.AdvWidthMap else gid
        if vi == 0xFFFFFFFF:
            deltas = ()
        else:
            data = store.VarData[vi >> 16]
            deltas = tuple(
                (idx, d)
                for idx, d in zip(
                    data.VarRegionIndex, data.Item[vi & 65535], strict=True
                )
                if d
            )
        row = (font["hmtx"].metrics[name][0], deltas)
        if row not in lookup:
            lookup[row] = len(records)
            records.append(row)
        ids.append(lookup[row])
    return {"regions": regions, "records": records, "glyphRecords": ids}


def tar_blob(files):
    stream = io.BytesIO()
    with tarfile.open(fileobj=stream, mode="w") as archive:
        for name, raw in sorted(files.items()):
            info = tarfile.TarInfo(name)
            info.size = len(raw)
            info.mode = 0o644
            archive.addfile(info, io.BytesIO(raw))
    return gzip.compress(stream.getvalue(), mtime=0)


def observed_texts(hfont, samples, seed):
    chosen = []
    seen = set()
    # Deterministic upstream sample selection independently of metrics/axis location.
    for file, field, text in sorted(
        samples, key=lambda v: sha((seed + "\0" + v[0] + "\0" + v[1]).encode())
    ):
        ids = [hfont.get_nominal_glyph(ord(c)) for c in text]
        if all(g is not None and g > 0 for g in ids) and tuple(ids) not in seen:
            seen.add(tuple(ids))
            chosen.append({"file": file, "field": field, "text": text, "ids": ids})
            if len(chosen) == 4:
                break
    return chosen


def qualify(entry, out, protocol, samples):
    src = entry["font"]
    cache = out / "cache"
    path = src["path"]
    family = path.split("/")[1]
    result_path = out / "qualified" / protocol / (src["sha"] + ".json")
    if result_path.exists():
        rec = json.loads(result_path.read_bytes())
        if rec["sha256"] == sha(wire(rec["result"]).encode()):
            data = rec["result"]
            if not data["instances"] or (out / data["source_archive"]).is_file():
                return data
    native = blob(cache, src).read_bytes()
    notice = blob(cache, entry["notice"]).read_bytes()
    if b"SIL OPEN FONT LICENSE" not in notice.upper():
        raise ValueError("OFL notice missing")
    result = {
        "path": path,
        "font_oid": src["sha"],
        "font_sha256": sha(native),
        "family": family,
        "instances": [],
        "excluded": {},
    }
    skips = Counter()

    def finish():
        result["excluded"] = dict(skips)
        dump(result_path, {"sha256": sha(wire(result).encode()), "result": result})
        return result

    font = TTFont(io.BytesIO(native), lazy=True)
    if "HVAR" not in font or "fvar" not in font:
        skips["missing HVAR or fvar"] += 1
        return finish()
    num = len(font.getGlyphOrder())
    if not 2 <= num <= 20000:
        skips["glyph domain bound"] += 1
        return finish()
    program = source_program(font)
    hfont = hb.Font(hb.Face(native))
    texts = observed_texts(hfont, samples, src["sha"])
    if len(texts) < 2:
        skips["no independent real text inputs"] += 1
        return finish()
    hfont.scale = (font["head"].unitsPerEm,) * 2
    axes = [a.axisTag for a in font["fvar"].axes]
    baseline = [hfont.get_glyph_h_advance(i) for i in range(num)]
    baseline_hash = sha(wire(baseline).encode())
    seen = {baseline_hash}
    candidates = []
    for inst in font["fvar"].instances:
        coords = inst.coordinates
        hfont.set_variations(coords)
        norm = [round(x * 16384) for x in hfont.get_var_coords_normalized()]
        if len(norm) != len(axes):
            skips["axis length mismatch"] += 1
            continue
        advance = [hfont.get_glyph_h_advance(i) for i in range(num)]
        digest = sha(wire(advance).encode())
        if digest in seen:
            skips["default or duplicate native behavior"] += 1
            continue
        seen.add(digest)
        obs = [{**r, "expected": [advance[i] for i in r["ids"]]} for r in texts]
        candidates.append(
            {
                "norm": norm,
                "coords": coords,
                "name": font["name"].getDebugName(inst.subfamilyNameID),
                "native": advance,
                "digest": digest,
                "public": obs,
            }
        )
    if not candidates:
        return finish()
    arc = tar_blob(
        {
            "LICENSE.txt": notice,
            "metrics.js": KERNEL.read_bytes(),
            "data.json": wire(program).encode(),
        }
    )
    arcname = "sources/" + sha(arc) + ".tar.gz"
    persist(out / arcname, arc)
    result.update(
        source_archive=arcname,
        axes=axes,
        glyph_count=num,
        normalized_default_sha256=baseline_hash,
        native_table_program_bytes=len(wire(program).encode()),
        notice_oid=entry["notice"]["sha"],
    )
    derived = sandbox("verify.mjs", {"program": program, "instances": candidates}, True)
    accepted = [(c, r) for c, r in zip(candidates, derived, strict=True) if "ir" in r]
    for r in derived:
        if "error" in r:
            skips[r["error"]] += 1
    isolated = (
        sandbox("isolated.mjs", [{"ir": r["ir"], "n": num} for c, r in accepted], False)
        if accepted
        else []
    )
    for (c, r), digest in zip(accepted, isolated, strict=True):
        if digest != c["digest"]:
            raise ValueError("isolated residual lost native behavior")
        code = wire(r.pop("ir")).encode()
        code_hash = sha(code)
        persist(
            out / "residuals" / (code_hash + ".json.gz"), gzip.compress(code, mtime=0)
        )
        result["instances"].append(
            {
                **{k: v for k, v in c.items() if k != "native"},
                **r,
                "ir_sha256": code_hash,
                "ir_bytes": len(code),
                "wrong_default_control_mismatches": sum(
                    a != b for a, b in zip(baseline, c["native"], strict=True)
                ),
            }
        )
    return finish()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    out = args.out.resolve()
    rows = catalog(out / "cache")
    samples = families(ROOT / "runs/collection-deps/fontlang")
    files = [
        Path(__file__),
        HERE / "fetch.py",
        KERNEL,
        HERE / "verify.mjs",
        HERE / "isolated.mjs",
        ROOT / "tools/lm_pseudo/core.mjs",
    ]
    protocol = sha(
        wire(
            [
                PIN,
                LANG,
                fontTools.__version__,
                hb.version_string(),
                [sha(p.read_bytes()) for p in files],
            ]
        ).encode()
    )
    rows.sort(key=lambda r: r["font"]["size"])
    if args.limit:
        rows = rows[: args.limit]
    qualified = []
    failures = {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(qualify, row, out, protocol, samples): row for row in rows
        }
        for i, future in enumerate(as_completed(futures)):
            row = futures[future]
            try:
                qualified.append(future.result())
            except Exception as e:
                failures[row["font"]["path"]] = str(e)
            if (i + 1) % 25 == 0:
                print(
                    i + 1,
                    "/",
                    len(rows),
                    sum(len(f["instances"]) for f in qualified),
                    "eligible",
                    len(failures),
                    "errors",
                    flush=True,
                )
    qualified.sort(key=lambda r: r["path"])
    dump(out / "matrix.json", qualified)
    outcomes = {r["digest"] for f in qualified for r in f["instances"]}
    report = {
        "protocol": protocol,
        "revision": PIN,
        "language_sample_revision": LANG,
        "candidate_fonts": len(rows),
        "nonempty_fonts": sum(bool(f["instances"]) for f in qualified),
        "unique_residual_behaviors": len(outcomes),
        "instances": sum(len(f["instances"]) for f in qualified),
        "exhaustive_glyph_comparisons": sum(
            f.get("glyph_count", 0) * len(f["instances"]) for f in qualified
        ),
        "failures": failures,
        "fonttools": fontTools.__version__,
        "harfbuzz": hb.version_string(),
    }
    dump(out / "report.json", report)
    print({k: v for k, v in report.items() if k != "failures"}, flush=True)


if __name__ == "__main__":
    main()
