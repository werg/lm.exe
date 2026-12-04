#!/usr/bin/env python3
"""Build and execute Wave 52 natural-parallel OSS workloads.

The workload splits records from the pinned ODEformer ``strogatz_extended``
JSON dataset into independent shards, then runs the same jq filter through
three independently maintained implementations: jq, gojq, and jaq. The
comparison is semantic at the emitted JSON value level and byte reproducible
for normalized ``-c`` output. A gzip round-trip track uses the same real input
with GNU gzip, CPython gzip, and Go's standard-library gzip writer/reader.

Run ``python3 tools/wave52_natural_parallel.py`` to build pinned tools, compare
gold outputs, exercise negative checks, and write a manifest
and JSONL workload to ``runs/wave52-natural-parallel``.
"""

from __future__ import annotations

import concurrent.futures
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs/wave52-natural-parallel"
DATA_REPO = "https://github.com/sdascoli/ODEFormer.git"
DATA_REV = "c9193012ad07a97186290b98d8290d1a177f4609"
DATA_PATH = "odeformer/odebench/strogatz_extended.json"
DATA_LICENSE = "MIT"
DATA_SOURCE_URL = "https://github.com/sdascoli/ODEFormer/blob/c9193012ad07a97186290b98d8290d1a177f4609/odeformer/odebench/strogatz_extended.json"
IMPLEMENTATIONS = {
    # jq is supplied by the host image as the upstream 1.8.1 release binary;
    # record the immutable release commit and verify its version exactly.
    "jq": {"repo": "https://github.com/jqlang/jq.git", "rev": "4467af7068b1bcd7f882defff6e7ea674c5357f4", "license": "MIT", "release": "jq-1.8.1", "license_path": "COPYING"},
    "gojq": {"repo": "https://github.com/itchyny/gojq.git", "rev": "3cd8942ffc971b0f1392fbb891f83126922bf271", "license": "MIT", "license_path": "LICENSE"},
    "jaq": {"repo": "https://github.com/01mf02/jaq.git", "rev": "6b2abf3e833c9fc224a431d8999a16499f6d8b08", "license": "MIT", "license_path": "LICENSE-MIT"},
}
QUERY = '.[] | select(.dim == 1) | {id, eq, dim, source, solution_count: (.solutions | length)}'


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def run(cmd: list[str], *, cwd: Path | None = None, timeout: int = 180) -> subprocess.CompletedProcess[bytes]:
    return subprocess.run(cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=timeout, check=False)


def must_run(cmd: list[str], *, cwd: Path | None = None, timeout: int = 180, env: dict[str, str] | None = None) -> bytes:
    res = subprocess.run(cmd, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=timeout, check=False)
    if res.returncode:
        raise RuntimeError(f"command failed ({res.returncode}): {' '.join(cmd)}\n{res.stderr.decode(errors='replace')[-3000:]}")
    return res.stdout


def checkout(repo: str, rev: str, target: Path) -> None:
    must_run(["git", "clone", "--quiet", "--filter=blob:none", repo, str(target)], timeout=180)
    must_run(["git", "-C", str(target), "checkout", "--quiet", rev], timeout=60)
    actual = must_run(["git", "-C", str(target), "rev-parse", "HEAD"]).decode().strip()
    if actual != rev:
        raise RuntimeError(f"provenance mismatch: wanted {rev}, got {actual}")


def build_tools(build_root: Path) -> dict[str, Path]:
    tools: dict[str, Path] = {}
    jq_bin_s = shutil.which("jq")
    if not jq_bin_s:
        raise RuntimeError("jq 1.8.1 is required on PATH")
    jq_bin = Path(jq_bin_s)
    jq_version = must_run([str(jq_bin), "--version"], timeout=15).decode().strip()
    if jq_version != IMPLEMENTATIONS["jq"]["release"]:
        raise RuntimeError(f"expected pinned jq release {IMPLEMENTATIONS['jq']['release']}, got {jq_version}")
    tools["jq"] = jq_bin

    go_src = build_root / "gojq-src"
    checkout(IMPLEMENTATIONS["gojq"]["repo"], IMPLEMENTATIONS["gojq"]["rev"], go_src)
    go_bin = build_root / "gojq"
    must_run(["go", "build", "-trimpath", "-o", str(go_bin), "./cmd/gojq"], cwd=go_src, timeout=600)
    tools["gojq"] = go_bin

    jaq_src = build_root / "jaq-src"
    checkout(IMPLEMENTATIONS["jaq"]["repo"], IMPLEMENTATIONS["jaq"]["rev"], jaq_src)
    jaq_bin = build_root / "jaq"
    cargo_env = dict(os.environ)
    cargo_env["CARGO_TARGET_DIR"] = os.environ.get("WAVE52_CARGO_TARGET_DIR", str(build_root / "cargo-target"))
    must_run(["cargo", "build", "--release", "--locked", "--bin", "jaq"], cwd=jaq_src, timeout=900, env=cargo_env)
    shutil.copy2(Path(cargo_env["CARGO_TARGET_DIR"]) / "release" / "jaq", jaq_bin)
    tools["jaq"] = jaq_bin
    return tools


def tool_versions(tools: dict[str, Path]) -> dict[str, str]:
    versions = {}
    for name, path in tools.items():
        versions[name] = must_run([str(path), "--version"], timeout=15).decode(errors="replace").strip()
    return versions


def run_query(tool: Path, input_path: Path, query: str = QUERY) -> tuple[int, bytes, bytes]:
    res = run([str(tool), "-c", query, str(input_path)], timeout=90)
    return res.returncode, res.stdout, res.stderr


def normalized_lines(data: bytes) -> list[bytes]:
    """Canonicalize JSON objects, since jq-compatible engines may order object keys differently."""
    values = [json.loads(line) for line in data.splitlines() if line]
    return sorted(json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode() for value in values)


def _gzip_go_source() -> str:
    return r'''package main
import ("compress/gzip"; "io"; "os")
func main() {
  mode := os.Args[1]
  if mode == "compress" {
    w, err := gzip.NewWriterLevel(os.Stdout, gzip.BestCompression); if err != nil { panic(err) }
    if _, err = io.Copy(w, os.Stdin); err != nil { panic(err) }
    if err = w.Close(); err != nil { panic(err) }
  } else {
    r, err := gzip.NewReader(os.Stdin); if err != nil { panic(err) }
    if _, err = io.Copy(os.Stdout, r); err != nil { panic(err) }
    if err = r.Close(); err != nil { panic(err) }
  }
}'''


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="wave52-build-") as temp:
        build_root = Path(temp)
        data_repo = build_root / "data"
        checkout(DATA_REPO, DATA_REV, data_repo)
        source = data_repo / DATA_PATH
        data_bytes = source.read_bytes()
        payload = json.loads(data_bytes)
        if not isinstance(payload, list) or not payload or not all(isinstance(x, dict) for x in payload):
            raise RuntimeError("pinned dataset shape changed; expected nonempty array of objects")
        tools = build_tools(build_root)
        versions = tool_versions(tools)
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / "source.json").write_bytes(data_bytes)
        shards: list[list[dict[str, Any]]] = [payload[i::3] for i in range(3)]
        shard_paths = []
        for i, records in enumerate(shards):
            shard_path = OUT / f"json-shard-{i}.json"
            shard_path.write_text(json.dumps(records, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")
            shard_paths.append(shard_path)
        with concurrent.futures.ThreadPoolExecutor(max_workers=9) as pool:
            futures = {(i, name): pool.submit(run_query, path, shard_path)
                       for i, shard_path in enumerate(shard_paths) for name, path in tools.items()}
            executions = {key: future.result() for key, future in futures.items()}
        jobs: list[dict[str, Any]] = []
        all_results: list[dict[str, Any]] = []
        for i, records in enumerate(shards):
            shard_path = shard_paths[i]
            shard_bytes = shard_path.read_bytes()
            results = {name: executions[i, name] for name in tools}
            for name, (code, out, err) in results.items():
                if code != 0:
                    raise RuntimeError(f"{name} rejected gold query on shard {i}: {err.decode(errors='replace')}")
            expected = [{**{key: record[key] for key in ("id", "eq", "dim", "source")},
                         "solution_count": len(record["solutions"])}
                        for record in records if record["dim"] == 1]
            baseline = normalized_lines(b"\n".join(json.dumps(row).encode() for row in expected))
            for name, (_, output, _) in results.items():
                if normalized_lines(output) != baseline:
                    raise RuntimeError(f"semantic mismatch: {name} vs Python oracle on shard {i}")
            if not baseline:
                raise RuntimeError(f"empty gold output for shard {i}")
            # An intentionally wrong predicate must be observably different in all three engines.
            negatives = {}
            for name, path in tools.items():
                neg = run_query(path, shard_path, QUERY.replace(".dim == 1", ".dim == 999"))
                negatives[name] = {"exit_code": neg[0], "output_sha256": sha256(neg[1]), "rejected_by_gold": normalized_lines(neg[1]) != baseline}
                if neg[0] != 0 or normalized_lines(neg[1]) == baseline:
                    raise RuntimeError(f"negative query was not discriminated by {name} on shard {i}")
            task = {
                "id": f"w52-json-shard-{i}", "family": "jq-compatible-independent-record-filter",
                "source": {"repo": "sdascoli/ODEFormer", "revision": DATA_REV, "file": DATA_PATH, "license": DATA_LICENSE,
                           "url": DATA_SOURCE_URL, "source_file_sha256": sha256(data_bytes)},
                "fixture": {"file": shard_path.name, "record_count": len(records), "sha256": sha256(shard_bytes)},
                "parallel_unit": "independent JSON shards; each implementation invocation runs concurrently across the three shards",
                "contract": {"query": QUERY, "query_origin": "local workload adapter for the pinned upstream records", "stdout": "one compact JSON object per matching record; row order ignored across shards", "expected_record_count": len(baseline), "expected_output_sha256_sorted_lines": sha256(b"\n".join(baseline))},
                "implementations": {k: {**IMPLEMENTATIONS[k], "version": versions[k], "output_sha256_sorted_lines": sha256(b"\n".join(normalized_lines(results[k][1])))} for k in tools},
                "negative": {"query": QUERY.replace(".dim == 1", ".dim == 999"), "implementations": negatives},
            }
            jobs.append(task)
            all_results.append({"task_id": task["id"], "output": [json.loads(line) for line in baseline]})

        # Decode each implementation's output with all three consumers.
        go_src = build_root / "gzip.go"
        go_src.write_text(_gzip_go_source(), encoding="utf-8")
        go_gzip = build_root / "gzip-go"
        must_run(["go", "build", "-trimpath", "-o", str(go_gzip), str(go_src)], timeout=180)

        def codec(args: list[str], data: bytes) -> bytes:
            result = subprocess.run(args, input=data, capture_output=True, timeout=60, check=True)
            return result.stdout

        compressed = {
            "python-gzip": gzip.compress(data_bytes, compresslevel=9, mtime=0),
            "gnu-gzip": codec(["gzip", "-n", "-9", "-c"], data_bytes),
            "go-stdlib-gzip": codec([str(go_gzip), "compress"], data_bytes),
        }
        decoders = {
            "python-gzip": gzip.decompress,
            "gnu-gzip": lambda blob: codec(["gzip", "-d", "-c"], blob),
            "go-stdlib-gzip": lambda blob: codec([str(go_gzip), "decompress"], blob),
        }
        round_trips = {}
        for name, blob in compressed.items():
            decoded = {}
            negatives = {}
            crc_error = blob[:-8] + bytes([blob[-8] ^ 1]) + blob[-7:]
            for decoder_name, decode in decoders.items():
                back = decode(blob)
                if back != data_bytes:
                    raise RuntimeError(f"{decoder_name} failed to restore {name} source bytes")
                decoded[decoder_name] = sha256(back)
                for mutation, invalid in {"truncated": blob[:-8], "crc_mismatch": crc_error}.items():
                    try:
                        decode(invalid)
                    except (EOFError, OSError, subprocess.CalledProcessError):
                        negatives.setdefault(decoder_name, []).append(mutation)
                    else:
                        raise RuntimeError(f"{decoder_name} accepted {name} stream with {mutation}")
            round_trips[name] = {"compressed_sha256": sha256(blob), "bytes": len(blob),
                                 "decoded_sha256": decoded, "rejected_mutations": negatives}
        (OUT / "gzip-input.json").write_bytes(data_bytes)
        gzip_task = {
            "id": "w52-gzip-source-roundtrip", "family": "gzip-cross-implementation-roundtrip",
            "source": {"repo": "sdascoli/ODEFormer", "revision": DATA_REV, "file": DATA_PATH, "license": DATA_LICENSE,
                       "url": DATA_SOURCE_URL, "source_file_sha256": sha256(data_bytes)},
            "fixture": {"file": "gzip-input.json", "sha256": sha256(data_bytes), "bytes": len(data_bytes)},
            "contract": {"compress_then_decompress": "restored bytes must exactly equal source", "negative": "reject a missing trailer or an incorrect CRC in every decoder"},
            "implementations": round_trips,
        }
        manifest = {
            "wave": "wave52-natural-parallel", "schema": "lm.exe/wave52-natural-parallel/v1",
            "provenance": {"data_license_basis": "ODEFormer repository LICENSE.txt (MIT); source repository revision is pinned", "data_revision": DATA_REV,
                           "data_file": DATA_PATH, "data_sha256": sha256(data_bytes), "implementations": IMPLEMENTATIONS,
                           "toolchain": {"go": must_run(["go", "version"]).decode().strip(), "rust": must_run(["rustc", "--version"]).decode().strip(),
                                         "python": sys.version.split()[0], "jq_binary_sha256": sha256(tools["jq"].read_bytes()), "gnu_gzip": must_run(["gzip", "--version"]).decode().splitlines()[0]}},
            "counts": {"dataset_records": len(payload), "json_tasks": len(jobs), "gzip_tasks": 1,
                       "json_gold_rows": sum(x["contract"]["expected_record_count"] for x in jobs),
                       "negative_query_checks": sum(len(x["negative"]["implementations"]) for x in jobs), "gzip_producer_decoder_checks": sum(len(row["decoded_sha256"]) for row in round_trips.values()), "gzip_negative_checks": sum(len(checks) for row in round_trips.values() for checks in row["rejected_mutations"].values())},
            "tasks": jobs + [gzip_task],
            "limitations": ["gojq and jaq are built from pinned source revisions; jq uses the host binary, which must report the pinned jq 1.8.1 version (release commit recorded), with the executed binary hash recorded.",
                            "Parallelism is workload-level across independent shards and implementation processes; jq-family filters themselves are not internally parallel.",
                            "Gzip implementations are host GNU gzip 1.x, CPython stdlib, and the recorded Go stdlib; compressed bytes need not match because headers differ."]}
        (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        rows = jobs + [gzip_task]
        (OUT / "workloads.jsonl").write_text("".join(json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n" for row in rows), encoding="utf-8")
        (OUT / "gold.jsonl").write_text("".join(json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n" for row in all_results), encoding="utf-8")
        print(json.dumps(manifest["counts"], sort_keys=True))


if __name__ == "__main__":
    main()
