"""Run the pinned Redex operational semantics and an independent R6RS execution on upstream programs."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import gzip
import hashlib
import json
from pathlib import Path
import tempfile

from tinker_multimodal.transform_cli import invoke

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def file_sha(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "runs/r6rs-operational")
    parser.add_argument("--runtime", type=Path, default=ROOT / "runs/redex-runtime")
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    pin = json.loads((HERE / "pin.json").read_bytes())
    suite = json.loads(gzip.decompress((HERE / "suite.json.gz").read_bytes()))
    if {k: sha(v.encode()) for k, v in suite.items()} != pin["sources"]:
        raise ValueError("Redex source differs from the upstream revision")
    runtime = args.runtime.resolve() / "root"
    for package, digest in pin["runtime_packages"].items():
        if file_sha(args.runtime / package) != digest:
            raise ValueError(f"{package}: package hash mismatch")
    if file_sha(runtime / "usr/bin/racket") != pin["racket_sha256"]:
        raise ValueError("unexpected native Racket interpreter")
    protocol = sha(b"".join((HERE / f).read_bytes() for f in ("collect.py", "observe.rkt", "pin.json")))
    cache = args.out / "checked" / protocol
    cache.mkdir(exist_ok=True, parents=True)

    with tempfile.TemporaryDirectory() as source:
        for name, text in suite.items():
            (Path(source) / name).write_text(text)
        mounts = ["--ro-bind", "/lib", "/lib", "--ro-bind", "/lib64", "/lib64", "--dev", "/dev", "--tmpfs", "/tmp",
                  "--ro-bind", source, "/suite", "--ro-bind", str(HERE / "observe.rkt"), "/observe.rkt"]
        for path in ("/usr/bin/racket", "/usr/share/racket", "/usr/lib/x86_64-linux-gnu/racket", "/etc/racket"):
            mounts.extend(["--ro-bind", str(runtime / path[1:]), path])

        def run(start, size):
            code, body, errs, _ = invoke(mounts, ["/usr/bin/racket", "/observe.rkt", str(start), str(size)],
                                          cwd="/tmp", env={"HOME": "/tmp"}, seconds=80, memory_mb=2600)
            if code or errs or not body:
                raise ValueError(f"observer failed {code}: {errs[-300:]!r}")
            return [json.loads(line) for line in body.splitlines()]

        total = run(0, 0)[0]["total"]

        def qualify(batch):
            start, size = batch
            ids = list(range(start, start + size))
            target = cache / f"{start}-{size}.json"
            if target.is_file():
                return json.loads(target.read_bytes())
            try:
                a, b = run(start, size), run(start, size)
                if [r["index"] for r in a] != ids or [r["index"] for r in b] != ids:
                    raise ValueError("incomplete observer results")
                rows = [left if canonical(left) == canonical(right)
                        else {"index": i, "excluded": "fresh processes disagreed"}
                        for i, left, right in zip(ids, a, b, strict=True)]
            except (OSError, RuntimeError, ValueError) as exc:
                if size > 1:
                    n = size // 2
                    return qualify((start, n)) + qualify((start + n, size - n))
                return [{"index": start, "excluded": str(exc)[:400]}]
            pending = target.with_suffix(".tmp")
            pending.write_text(canonical(rows))
            pending.replace(target)
            return rows

        batches = [(i, min(12, total - i)) for i in range(0, total, 12)]
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            checked = [r for result in pool.map(qualify, batches) for r in result]

    tasks, seen, errors = [], set(), {}
    suites, named = Counter(), set()
    for r in checked:
        if "excluded" in r:
            errors[r["index"]] = r["excluded"]
            continue
        if r["guest"] in seen:
            errors[r["index"]] = "same upstream expression"
            continue
        seen.add(r["guest"])
        suites[r["suite"]] += 1
        named.update(step["rule"] for step in r["trace"])
        target = canonical({"first_rules": r["first_rules"], "allowed_values": r["allowed_values"]})
        prompt = ("Execute the guest with the supplied R6RS operational model. Start in an empty store. "
                  "Return one JSON object. first_rules is the sorted set of Redex rule names enabled at the "
                  "initial state. allowed_values is the set of all distinct terminal value sequences, sorted "
                  "lexicographically by their Scheme printed forms. Booleans and exact integers use JSON values. "
                  "Preserve the order of multiple values within each sequence.\nOperational model:\n"
                  + suite["r6rs.rkt"] + "\nGuest:\n" + r["guest"])
        tasks.append({"id": "redex-r6rs/" + sha(r["guest"].encode())[:24], "split": "train", "language": "Scheme",
                      "guest_language": "R6RS Scheme", "track": "operational_rules_apply",
                      "task_mode": "neural_interpreter_apply", "oss_repo": pin["repo"], "oss_license": pin["license"],
                      "oss_commit": pin["revision"], "family": r["suite"], "upstream_case": r["index"],
                      "source_path": pin["path"] + "r6rs-tests.rkt",
                      "mechanistic_trace": "Native Redex labeled small steps on one path (up to 12):\n" + canonical(r["trace"]),
                      "messages": [{"role": "user", "content": prompt}, {"role": "assistant", "content": target}],
                      "verifier": {"kind": "neural_interpreter_apply", "expected_json": target}})
    if not tasks:
        raise ValueError("no repeatable native observations")
    tasks.sort(key=lambda t: t["id"])
    raw = "".join(canonical(t) + "\n" for t in tasks).encode()
    (args.out / "train.jsonl").write_bytes(raw)
    (args.out / "observations.jsonl").write_text("".join(canonical(r) + "\n" for r in checked))
    report = {"exports": {"train": sha(raw)}, "source_cases": total, "rows": len(tasks), "suites": dict(suites),
              "protocol_sha256": protocol, "observed_reduction_rules": sorted(named), "excluded": errors,
              "reference": pin["revision"], "native": pin["racket_sha256"]}
    (args.out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(canonical({k: v for k, v in report.items() if k != "excluded"}))


if __name__ == "__main__":
    main()
