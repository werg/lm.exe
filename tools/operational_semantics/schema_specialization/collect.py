"""Generate standalone validators specializing a real schema engine; test them with fresh native consumers."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import gzip
import hashlib
import json
from pathlib import Path
from statistics import median
from math import ceil
import re
import subprocess
import tempfile

import jsonschema
from referencing import Registry

HERE = Path(__file__).parent.resolve()
ROOT = HERE.parents[2]
PINS = {
    "suite": (
        "json-schema-org/JSON-Schema-Test-Suite",
        "e2a68a15cd490750fd6b95e604e4054d7d978d1f",
        "MIT",
        "json-schema-suite",
    ),
    "store": (
        "SchemaStore/schemastore",
        "58bedbf12e62e6fadb51a27a7b8ba335364653eb",
        "Apache-2.0",
        "schemastore",
    ),
}
AV = "9050ba1359fb87cd7c143f3c79513ea7624ea443"
VALIDATORS = {
    "draft7": jsonschema.Draft7Validator,
    "2019-09": jsonschema.Draft201909Validator,
    "2020-12": jsonschema.Draft202012Validator,
}


def wire(x):
    return json.dumps(
        x, ensure_ascii=True, sort_keys=True, separators=(",", ":"), allow_nan=False
    )


def sha(x):
    return hashlib.sha256(x).hexdigest()


def save(p, b):
    if isinstance(b, str):
        b = b.encode()
    p.parent.mkdir(parents=True, exist_ok=True)
    t = p.with_suffix(p.suffix + ".tmp")
    t.write_bytes(b)
    t.replace(p)


def files(repo, pin, prefix):
    return subprocess.check_output(
        ["git", "-C", repo, "ls-tree", "-r", "--name-only", pin, "--", prefix],
        text=True,
    ).splitlines()


def get(repo, pin, path):
    return subprocess.check_output(["git", "-C", repo, "show", pin + ":" + path])


def safe(x):
    if isinstance(x, dict):
        if any(k in {"__proto__", "$dynamicRef", "$recursiveRef"} for k in x):
            return False
        if "$ref" in x and not x["$ref"].startswith("#"):
            return False
        return all(safe(v) for v in x.values())
    if isinstance(x, list):
        return all(map(safe, x))
    return not isinstance(x, int) or abs(x) < 2**53


def select_dialect(compatibility):
    """Match the ordered constraints with the algorithm in validation/README.md."""
    if not compatibility:
        return "draft7"
    terms = [re.fullmatch(r"(<=|=)?([0-9]+)", term) for term in compatibility.split(",")]
    if not all(terms):
        return None
    for version, draft in [(7, "draft7"), (2019, "2019-09"), (2020, "2020-12")]:
        for match in terms:
            op, limit = match[1], int(match[2])
            valid = version == limit if op == "=" else version <= limit if op == "<=" else version >= limit
            if version <= limit:
                break
        if valid:
            return draft
    return None


def gather(cache, skip):
    rows = []
    for src, (repo, pin, license_id, dir_name) in PINS.items():
        local = cache / dir_name
        if src == "suite":
            for path in files(local, pin, "validation/tests"):
                if not path.endswith(".json"):
                    continue
                raw = get(local, pin, path)
                for idx, g in enumerate(json.loads(raw).get("tests", [])):
                    if g.get("externalSchemas") or "format-assertion" in g.get("tags", []):
                        skip["external schemas or assertion-format semantics"] += 1
                        continue
                    draft = select_dialect(g.get("compatibility", ""))
                    if not draft:
                        skip["unsupported upstream dialect"] += 1
                        continue
                    examples = [
                        (e["data"], e["valid"], path, idx)
                        for e in g.get("tests", [])
                        if "data" in e and type(e.get("valid")) is bool
                    ]
                    rows.append((src, draft, path, idx, g.get("schema"), examples))
        else:
            positives = files(local, pin, "src/test")
            negatives = files(local, pin, "src/negative_test")
            by = {}
            for valid, paths in [(True, positives), (False, negatives)]:
                for p in paths:
                    bits = p.split("/")
                    if len(bits) >= 4 and p.endswith(".json"):
                        by.setdefault(bits[2], []).append((valid, p))
            for path in files(local, pin, "src/schemas/json"):
                name = Path(path).stem
                if name not in by or re.search(
                    r"(?i)exploit|attack|malware|payload|nuclei|metasploit|clinical|pathogen",
                    name,
                ):
                    continue
                try:
                    schema = json.loads(get(local, pin, path))
                except (ValueError, UnicodeError):
                    skip["unsupported schema JSON"] += 1
                    continue
                version = schema.get("$schema", "") if isinstance(schema, dict) else ""
                draft = next(
                    (k for k in VALIDATORS if k in version),
                    "draft7" if "draft-07" in version else None,
                )
                if not draft:
                    skip["unknown or unsupported declared draft"] += 1
                    continue
                examples = []
                ordered = [item for label in (True, False) for item in [v for v in by[name] if v[0] == label][:32]]
                for valid, p in ordered:
                    try:
                        raw = get(local, pin, p)
                        if len(raw) < 22000:
                            examples.append(
                                (json.loads(raw.decode("utf-8-sig")), valid, p, 0)
                            )
                    except (ValueError, UnicodeError):
                        pass
                rows.append((src, draft, path, 0, schema, examples))
    return rows


def isolated(script, data, compiler):
    cmd = [
        "bwrap",
        "--unshare-all",
        "--new-session",
        "--die-with-parent",
        "--clearenv",
        "--tmpfs",
        "/tmp",
        "--dev",
        "/dev",
        "--ro-bind",
        "/usr/bin/node",
        "/bin/node",
        "--ro-bind",
        str(HERE / script),
        "/app/worker.cjs",
    ]
    for folder in ("/lib", "/lib64"):
        if Path(folder).exists():
            cmd += ["--ro-bind", folder, folder]
    if compiler:
        cmd += ["--ro-bind", "/usr/share/nodejs", "/usr/share/nodejs", "--setenv", "NODE_PATH", "/usr/share/nodejs"]
    else:
        # Node's distro build imports its startup dependencies from the system JS tree.
        # Expose only its own startup modules, never ajv or the original input schema repository.
        for name in ("cjs-module-lexer", "undici", "acorn", "acorn-walk", "minimatch"):
            d = Path("/usr/share/nodejs") / name
            if d.exists():
                cmd += ["--ro-bind", str(d), str(d)]
    proc = subprocess.run(
        cmd
        + [
            "--chdir",
            "/tmp",
            "/bin/node",
            "--max-old-space-size=320",
            "/app/worker.cjs",
        ],
        input=wire(data).encode(),
        capture_output=True,
        timeout=50,
    )
    if proc.returncode:
        raise ValueError(proc.stderr.decode(errors="replace")[:600])
    results = json.loads(proc.stdout)
    if [r["id"] for r in results] != [r["id"] for r in data]:
        raise ValueError("worker lost cases")
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "runs/schema-specialization")
    args = parser.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    skip = Counter()
    records = gather(ROOT / "runs/transform-sources", skip)
    registry = Registry()
    candidates = {}
    bad = []
    for src, draft, path, idx, schema, examples in records:
        try:
            if (
                not isinstance(schema, dict)
                or not schema
                or not safe(schema)
                or len(wire(schema)) > 52000
            ):
                skip["unsupported schema boundary"] += 1
                continue
            val = VALIDATORS[draft](schema, registry=registry)
            cases = {
                wire(d): (d, expect, p, num)
                for d, expect, p, num in examples
                if safe(d) and len(wire(d)) < 22000
            }
            if len(cases) < 2 or {v[1] for v in cases.values()} != {True, False}:
                skip["no diverse asserted native answers"] += 1
                continue
            if not all(
                val.is_valid(d) == expect for d, expect, p, num in cases.values()
            ):
                skip["upstream vs Python semantics"] += 1
                continue
            identity = sha(wire([draft, schema]).encode())
            if identity in candidates:
                skip["duplicate static program"] += 1
                continue
            candidates[identity] = {
                "id": identity,
                "draft": draft,
                "schema": schema,
                "samples": list(cases.values()),
                "src": src,
                "path": path,
                "group": idx,
                "inputs": [v[0] for v in cases.values()],
                "expected": [v[1] for v in cases.values()],
            }
        except Exception as e:
            skip["python oracle unavailable: " + type(e).__name__] += 1
    protocol = sha(
        b"".join(
            p.read_bytes()
            for p in (Path(__file__), HERE / "compile.cjs", HERE / "residual.cjs")
        )
        + b"Ajv-8.17.1"
    )

    def pair(group):
        receipt = out / "receipts" / protocol / (sha(wire(group).encode()) + ".json")
        if receipt.exists():
            cached = json.loads(receipt.read_bytes())
            if sha(wire(cached["data"]).encode()) == cached["digest"]:
                return cached["data"]
        refs = isolated("compile.cjs", group, True)
        good = [(c, r) for c, r in zip(group, refs, strict=True) if "code" in r]
        if good:
            checked = isolated(
                "residual.cjs",
                [
                    {"id": c["id"], "code": r["code"], "inputs": c["inputs"]}
                    for c, r in good
                ],
                False,
            )
            for (c, r), test in zip(good, checked, strict=True):
                if test.get("answers") != c["expected"]:
                    r.pop("code")
                    r["error"] = "standalone execution discrepancy"
        save(receipt, wire({"data": refs, "digest": sha(wire(refs).encode())}))
        return refs

    def robust(group):
        try:
            return pair(group)
        except (ValueError, OSError, subprocess.TimeoutExpired) as e:
            if len(group) == 1:
                return [
                    {"id": group[0]["id"], "error": "infrastructure: " + str(e)[:160]}
                ]
            n = len(group) // 2
            return robust(group[:n]) + robust(group[n:])

    groups = list(candidates.values())
    refs = {}
    with ThreadPoolExecutor(max_workers=2) as pool:
        for i, rs in enumerate(
            pool.map(robust, [groups[i : i + 10] for i in range(0, len(groups), 10)])
        ):
            refs.update({r["id"]: r for r in rs})
            if i % 20 == 0:
                print("checked", (i + 1) * 10, flush=True)
    splitrows = {"train": [], "dev": []}
    timings = []
    oracle = []
    seen = set()
    for key, c in candidates.items():
        r = refs[key]
        if "error" in r:
            skip[r["error"].split(":")[0][:75]] += 1
            continue
        code = r["code"]
        h = sha(code.encode())
        if h in seen:
            skip["duplicate residual bytes"] += 1
            continue
        seen.add(h)
        # Entire independently authored consumer repository held back from this supervised task.
        split = "train" if c["src"] == "suite" else "dev"
        repo, pin, license_id, _ = PINS[c["src"]]
        msg = (
            "Specialize the "
            + c["draft"]
            + " JSON Schema validator for this static schema. Produce a complete standalone CommonJS validator module. "
            "The exported function takes dynamic data and returns a Boolean. Format keywords are annotations. No validator library is available at apply time.\n"
            + wire(c["schema"])
        )
        messages = [{"role": "user", "content": msg}]
        if split == "train":
            messages.append({"role": "assistant", "content": code, "train": True})
        row = {
            "id": "standalone-schema/" + key,
            "split": split,
            "track": "specialize_static_schema",
            "language": "JSON Schema",
            "oss_repo": repo,
            "oss_commit": pin,
            "oss_license": license_id,
            "static_schema_sha256": key,
            "source_path": c["path"],
            "source_group": c["group"],
            "residual_sha256": h,
            "specializer_repo": "ajv-validator/ajv",
            "specializer_commit": AV,
            "specializer_license": "MIT",
            "messages": messages,
        }
        splitrows[split].append(row)
        save(out / "residuals" / (h + ".cjs"), code)
        oracle.append({"id": row["id"], "cases": c["samples"]})
        saving = median((a-b)/(8*len(c["inputs"])) for a,b in r["timings"])
        timings.append(
            {
                "id": row["id"],
                "split": split,
                "break_even_applications": ceil(r["build_ns"]/saving) if saving>0 else None,
                "positive": sum(c["expected"]),
                "negative": len(c["expected"]) - sum(c["expected"]),
                "case_files": [v[2] for v in c["samples"]],
                "static_bytes": len(wire(c["schema"]).encode()),
                "residual_bytes": len(code.encode()),
                "specialization_ns": r["build_ns"],
                "repetitions_per_batch": 8,
                "original_residual_ns": r["timings"],
            }
        )
    for k, rows in splitrows.items():
        save(out / (k + ".jsonl"), "".join(wire(r) + "\n" for r in rows))
    save(out / "timings.json", wire(timings))
    save(out / "oracle.json.gz", gzip.compress(wire(oracle).encode(),mtime=0))
    report = {
        "rows": {k: len(v) for k, v in splitrows.items()},
        "registered_static_candidates": len(records),
        "compilation_candidates": len(candidates),
        "verified_dynamic_inputs": sum(x["positive"] + x["negative"] for x in timings),
        "exclusions": dict(skip),
        "protocol": protocol,
        "pins": PINS,
        "ajv_commit": AV,
        "qualified_positive_paired_savings": sum(t["break_even_applications"] is not None for t in timings),
        "oracle_sha256": sha((out / "oracle.json.gz").read_bytes()),
        "timing_sha256": sha((out / "timings.json").read_bytes()),
        "exports": {k: sha((out / (k + ".jsonl")).read_bytes()) for k in splitrows},
    }
    save(out / "report.json", json.dumps(report, indent=2))
    print(report["rows"], report["verified_dynamic_inputs"], flush=True)


if __name__ == "__main__":
    main()
