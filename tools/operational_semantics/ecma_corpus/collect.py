"""Qualify actual Test262 programs against V8, QuickJS and the shared pseudocode VM."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PIN = "44cb9212bee64bec2775f53af2c988662818eb66"
QPIN = "1febd3c32a91a246a452428b33020a4a5ebc2c21"
QUESTION = (
    "Execute this ECMAScript script in a fresh realm. __recordValue appends a typed observation. "
    "__recordThrow calls its argument and records the thrown exception's name as a string. Return the ordered JSON "
    "list of observations. Each is [type,value], except null and undefined are [type]. "
    'Numbers and bigints use the JS string spelling, preserving negative zero as "-0". '
    'Arrays contain typed elements and ["hole"] for absent positions.\n'
)


def wire(v):
    return json.dumps(v, ensure_ascii=True, separators=(",", ":"), allow_nan=False)


def digest(b):
    return hashlib.sha256(b).hexdigest()


def save(p, s):
    p.parent.mkdir(parents=True, exist_ok=True)
    t = p.with_suffix(p.suffix + ".tmp")
    t.write_text(s)
    t.replace(p)


def git(tree, *args):
    return subprocess.check_output(["git", "-C", tree, *args])


def attest(tree, paths, pin):
    if git(tree, "rev-parse", "HEAD").decode().strip() != pin:
        raise ValueError(f"{tree} revision differs")
    blobs = {
        s.split(b"\t", 1)[1].decode(): s.split(b"\t", 1)[0].split()[2]
        for s in git(tree, "ls-tree", "-rz", pin).split(b"\0")
        if s
    }
    for path in paths:
        b = (tree / path).read_bytes()
        if (
            hashlib.sha1(b"blob " + str(len(b)).encode() + b"\0" + b)
            .hexdigest()
            .encode()
            != blobs[path]
        ):
            raise ValueError(f"{tree}/{path} differs from pinned source")


def sandbox(mounts, cmd, rows):
    args = [
        "bwrap",
        "--unshare-all",
        "--new-session",
        "--die-with-parent",
        "--clearenv",
        "--setenv",
        "TZ",
        "UTC",
        "--setenv",
        "LC_ALL",
        "C",
        "--setenv",
        "PATH",
        "/usr/bin:/bin",
        "--tmpfs",
        "/tmp",
        "--dev",
        "/dev",
        "--proc",
        "/proc",
    ]
    for folder in (
        "/usr/lib",
        "/lib",
        "/lib64",
        "/usr/share/nodejs",
        "/usr/share/zoneinfo",
    ):
        if Path(folder).exists():
            args += ["--ro-bind", folder, folder]
    for src, dst in mounts:
        args += ["--ro-bind", str(src), dst]
    result = subprocess.run(
        args + ["--chdir", "/tmp", *cmd],
        input=wire(rows).encode(),
        capture_output=True,
        timeout=75,
    )
    if result.returncode:
        raise RuntimeError(result.stderr.decode(errors="replace")[-500:])
    records = json.loads(result.stdout)
    if [r["file"] for r in records] != [r["file"] for r in rows]:
        raise ValueError("worker lost or reordered cases")
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "runs/ecma-conformance")
    parser.add_argument("--deps", type=Path, default=ROOT / "runs/collection-deps")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    tc = args.deps.resolve() / "test262"
    qq = args.deps.resolve() / "quickjs"
    data = out / "candidates.jsonl"
    # Regeneration costs much less than native qualification. Source checkout and every accepted file are checked.
    selection = json.loads(
        subprocess.check_output(["node", HERE / "select.mjs", tc, data])
    )
    rows = [json.loads(line) for line in data.open()]
    if args.limit:
        rows = rows[: args.limit]
    attest(
        tc,
        ["LICENSE", "harness/assert.js", "harness/sta.js", *(r["file"] for r in rows)],
        PIN,
    )
    if git(qq, "rev-parse", "HEAD").decode().strip() != QPIN:
        raise ValueError("QuickJS checkout changed")
    inputs = [
        *sorted(HERE.glob("*.js")),
        *sorted(HERE.glob("*.mjs")),
        HERE / "quick.py",
        Path(__file__),
        ROOT / "tools/lm_pseudo/core.mjs",
        ROOT / "node_modules/acorn/dist/acorn.mjs",
        tc / "harness/assert.js",
        tc / "harness/sta.js",
        qq / "qjs",
        Path(shutil.which("node")),
    ]
    protocol = digest(wire([digest(p.read_bytes()) for p in inputs]).encode())
    cache = out / "verified-shards" / protocol
    cache.mkdir(parents=True, exist_ok=True)
    node = [
        (shutil.which("node"), "/bin/node"),
        (HERE, "/app/runner"),
        (HERE / "observer.js", "/app/observer.js"),
        (ROOT / "tools/lm_pseudo/core.mjs", "/app/core.mjs"),
        (ROOT / "node_modules/acorn", "/app/node_modules/acorn"),
        (tc / "harness/assert.js", "/fixtures/assert.js"),
        (tc / "harness/sta.js", "/fixtures/sta.js"),
    ]
    quick = [
        (qq / "qjs", "/bin/qjs"),
        (HERE, "/app"),
        (Path("/usr/bin/python3").resolve(), "/usr/bin/python3"),
    ]

    def batch(group):
        path = cache / (digest(wire(group).encode()) + ".json")
        if path.exists():
            cached = json.loads(path.read_bytes())
            if digest(wire(cached["results"]).encode()) == cached["digest"]:
                return cached["results"]
        initial = sandbox(
            node,
            [
                "/bin/node",
                "--jitless",
                "--max-old-space-size=128",
                "/app/runner/node.mjs",
            ],
            group,
        )
        eligible = [r for r, g in zip(group, initial, strict=True) if "output" in g]
        peers = (
            {
                r["file"]: r
                for r in sandbox(
                    quick, ["/usr/bin/python3", "-I", "/app/quick.py"], eligible
                )
            }
            if eligible
            else {}
        )
        candidate = [
            r
            for r in initial
            if "ir" in r
            and peers.get(r["file"], {}).get("output") == json.loads(r["output"])
        ]
        ir = (
            {
                r["file"]: r
                for r in sandbox(
                    node,
                    [
                        "/bin/node",
                        "--jitless",
                        "--max-old-space-size=128",
                        "/app/runner/ir.mjs",
                    ],
                    candidate,
                )
            }
            if candidate
            else {}
        )
        result = []
        for r in initial:
            if "output" not in r:
                result.append(
                    {"file": r["file"], "reason": "original_or_projected:" + r["error"]}
                )
                continue
            val = json.loads(r["output"])
            if peers[r["file"]].get("output") != val:
                result.append({"file": r["file"], "reason": "independent_peer"})
                continue
            entry = {"file": r["file"], "value": val}
            if ir.get(r["file"], {}).get("output") == r["output"]:
                entry["ir"] = r["ir"]
            result.append(entry)
        save(path, wire({"digest": digest(wire(result).encode()), "results": result}))
        return result

    groups = [rows[i : i + 48] for i in range(0, len(rows), 48)]
    qualified = {}
    failed = []
    excluded = Counter()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(batch, g): g for g in groups}
        for index, f in enumerate(as_completed(futures)):
            try:
                records = f.result()
            except Exception as exc:
                failed.append(
                    {
                        "first_file": futures[f][0]["file"],
                        "rows": len(futures[f]),
                        "reason": str(exc),
                    }
                )
                continue
            for r in records:
                if "value" in r:
                    qualified[r["file"]] = r
                else:
                    excluded[r["reason"]] += 1
            if (index + 1) % 25 == 0:
                print(
                    index + 1, "/", len(groups), len(qualified), "qualified", flush=True
                )
    from tinker_multimodal.semantic_json import verify_neural_apply

    outcomes = Counter()
    families = Counter()
    n_ir = 0
    n_calls = 0
    controls = 0
    witnesses = list(dict.fromkeys(wire(q["value"]) for q in qualified.values()))[:2]
    with tempfile.TemporaryDirectory(dir=out) as stage:
        stage = Path(stage)
        with (
            (stage / "train.jsonl").open("w") as train,
            (stage / "ir-train.jsonl").open("w") as compact,
        ):
            for r in rows:
                if (q := qualified.get(r["file"])) is None:
                    continue
                answer = wire(q["value"])
                outcomes[answer] += 1
                families[r["group"]] += 1
                n_calls += len(q["value"])
                base = {
                    "id": "ecma/" + r["file"],
                    "split": "train",
                    "language": "JavaScript",
                    "oss_repo": "tc39/test262",
                    "oss_commit": PIN,
                    "oss_license": "BSD-3-Clause",
                    "source_path": r["file"],
                    "source_sha256": r["sha256"],
                    "upstream_notice": r["notice"],
                    "verifier": {
                        "kind": "neural_interpreter_apply",
                        "expected_json": answer,
                    },
                }
                wrong = next((w for w in witnesses if w != answer), None)
                if (
                    wrong is None
                    or not verify_neural_apply(base, answer)["passed"]
                    or verify_neural_apply(base, wrong)["passed"]
                ):
                    raise ValueError(f"{r['file']}: semantic controls failed")
                controls += 1

                def output(prompt):
                    return [
                        {"role": "user", "content": prompt},
                        {"role": "assistant", "content": answer, "train": True},
                    ]

                train.write(
                    wire(
                        {
                            **base,
                            "track": "source_execution",
                            "messages": output(QUESTION + r["program"]),
                        }
                    )
                    + "\n"
                )
                if "ir" in q:
                    from tinker_multimodal.pseudo_text import render, parse

                    text = render(q["ir"])
                    if parse(text) != q["ir"]:
                        raise ValueError("IR round trip changed program")
                    compact.write(
                        wire(
                            {
                                **base,
                                "id": base["id"] + "/ir",
                                "track": "execute_shared_ir",
                                "messages": output(
                                    QUESTION.replace(
                                        "ECMAScript script",
                                        "lm.pseudo/1 instruction module",
                                    )
                                    + "\n"
                                    + text
                                ),
                            }
                        )
                        + "\n"
                    )
                    n_ir += 1
        for path in stage.iterdir():
            path.replace(out / path.name)
    shutil.copyfile(tc / "LICENSE", out / "TEST262-LICENSE")
    report = {
        "selection": selection,
        "processed": len(rows),
        "unique_native_programs": len(qualified),
        "observable_assertions": n_calls,
        "wrong_upstream_answer_controls_rejected": controls,
        "unique_ir_programs": n_ir,
        "distinct_native_outcomes": len(outcomes),
        "largest_identical_outcome_group": outcomes.most_common(1)[0][1]
        if outcomes
        else 0,
        "groups": dict(families),
        "exclusions": dict(excluded),
        "infrastructure_failures": failed,
        "source": PIN,
        "quickjs": QPIN,
        "node": subprocess.check_output(["node", "--version"], text=True).strip(),
        "protocol": protocol,
        "exports": {
            p: digest((out / p).read_bytes()) for p in ("train.jsonl", "ir-train.jsonl")
        },
    }
    save(out / "report.json", json.dumps(report, indent=2))
    print(
        {
            k: v
            for k, v in report.items()
            if k not in ("groups", "infrastructure_failures")
        },
        flush=True,
    )
    if failed:
        print("Retryable infrastructure failures:", failed[:2], flush=True)
    return int(bool(failed or not qualified))


if __name__ == "__main__":
    raise SystemExit(main())
