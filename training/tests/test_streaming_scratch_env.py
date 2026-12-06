"""Unit tests for StreamingScratchEnv (Out-of-Core Streaming & Hybrid Scratch Discovery)."""
from __future__ import annotations

import base64
import json
import sqlite3
import tarfile
import tempfile
from pathlib import Path

import pytest

from tinker_multimodal.large_repo_env import format_tool_call
from tinker_multimodal.repo_snapshot import snapshot
from tinker_multimodal.streaming_scratch_env import (
    KIND,
    StreamingScratchEnv,
    create_streaming_scratch_env,
)


def _b64(text: str) -> str:
    return base64.b64encode(text.encode("utf-8")).decode("ascii")


def _empty_world_sha() -> str:
    with tempfile.TemporaryDirectory() as td:
        return snapshot(Path(td))


def _make_streaming_row(tmp_path: Path, *, size_kb: int = 240) -> tuple[dict, dict]:
    """Build a realistic >200KB CSV + JSONL + SQLite workspace for unit testing StreamingScratchEnv."""
    # 1. Build a >200KB CSV artifact
    csv_lines = ["id,group,amount,tag"]
    counts: dict[str, int] = {}
    sums: dict[str, int] = {}
    row_idx = 0
    while len("\n".join(csv_lines).encode("utf-8")) < size_kb * 1024:
        grp = f"grp_{row_idx % 7}"
        amt = (row_idx * 37 + 13) % 997
        csv_lines.append(f"{row_idx},{grp},{amt},record_payload_segment_{row_idx:06d}")
        counts[grp] = counts.get(grp, 0) + 1
        sums[grp] = sums.get(grp, 0) + amt
        row_idx += 1
    csv_text = "\n".join(csv_lines) + "\n"

    # 2. Build a real SQLite DB binary artifact
    db_path = tmp_path / "sample.sqlite"
    conn = sqlite3.connect(str(db_path))
    conn.execute("CREATE TABLE items (k TEXT PRIMARY KEY, v INTEGER)")
    conn.executemany("INSERT INTO items VALUES (?, ?)", [(f"k{i}", i * 3) for i in range(40)])
    conn.commit()
    conn.close()
    db_bytes = db_path.read_bytes()

    # 3. Build a tar.gz artifact
    tar_path = tmp_path / "bundle.tar.gz"
    sample_a = tmp_path / "a.txt"
    sample_a.write_text("alpha-content\n", encoding="utf-8")
    with tarfile.open(tar_path, "w:gz") as tf:
        tf.add(sample_a, arcname="a.txt")
    tar_bytes = tar_path.read_bytes()

    expected_summary = {
        "rows": row_idx,
        "groups": {g: {"count": counts[g], "sum": sums[g]} for g in sorted(counts)},
    }

    query_py = (
        "import json, sys\n"
        "from pathlib import Path\n"
        "data = json.loads((Path(__file__).parent / 'analysis.json').read_text(encoding='utf-8'))\n"
        "req = json.loads(sys.stdin.read())\n"
        "if req['q'] == 'rows':\n"
        "    print(json.dumps({'rows': data['rows']}))\n"
        "else:\n"
        "    g = req['group']\n"
        "    print(json.dumps({'group': g, **data['groups'][g]}))\n"
    )

    w_sha = _empty_world_sha()

    def _case(req_obj: dict, exp_obj: dict) -> dict:
        return {
            "argv": [],
            "stdin": _b64(json.dumps(req_obj) + "\n"),
            "stdout_codec": "json",
            "expected": {
                "exit": 0,
                "stdout": _b64(json.dumps(exp_obj, separators=(",", ":")) + "\n"),
                "stderr": "",
                "world_sha256": w_sha,
            },
        }

    row = {
        "id": "unit_test_streaming_scratch_001",
        "prompt": "Stream src://data/events.csv out-of-core and write exact group counts and sums to dst://analysis.json.",
        "verifier": {
            "kind": "repo_transform_cli",
            "workspace_files": {
                "data/events.csv": csv_text,
                "data/meta.jsonl": '{"k":"a","n":1}\n{"k":"b","n":2}\n',
                "LICENSE": "MIT License\n",
            },
            "workspace_files_b64": {
                "data/sample.sqlite": base64.b64encode(db_bytes).decode("ascii"),
                "data/bundle.tar.gz": base64.b64encode(tar_bytes).decode("ascii"),
            },
            "target_starter_files": {
                "query.py": query_py,
            },
            "target_edit_files": ["analysis.json"],
            "required_source_copies": {},
            "target_contract": {
                "language": "python",
                "entry": "query.py",
                "build_cmd": [],
                "run_interface": {"kind": "cli", "exports": []},
            },
            "streaming_config": {
                "max_slice_bytes": 4096,
                "max_single_read_bytes": 4096,
                "large_artifact_threshold": 65536,
            },
            "streaming_constraints": {
                "max_case_seconds": 4.0,
            },
            "public_cases": [
                _case({"q": "rows"}, {"rows": row_idx}),
                _case({"q": "group", "group": "grp_0"}, {"group": "grp_0", "count": counts["grp_0"], "sum": sums["grp_0"]}),
            ],
            "private_cases": [
                _case({"q": "group", "group": "grp_6"}, {"group": "grp_6", "count": counts["grp_6"], "sum": sums["grp_6"]}),
            ],
        },
    }
    return row, expected_summary


def test_streaming_inspect_slice_scratch_handover_and_bwrap_verify(tmp_path: Path) -> None:
    row, expected_summary = _make_streaming_row(tmp_path, size_kb=220)
    store = tmp_path / "store"
    art_dir = tmp_path / "art"

    with create_streaming_scratch_env(row, artifact_dir=art_dir, repo_store=store, max_turns=25) as env:
        msgs = env.reset()
        assert "[Out-of-Core Streaming & Hybrid Scratch Contract]" in msgs[0]["content"]
        assert "src://data/events.csv" in msgs[0]["content"]
        assert len(env._large_artifacts) >= 4  # events.csv, meta.jsonl, sample.sqlite, bundle.tar.gz

        # 1. artifact.inspect across CSV, JSONL, SQLite, tar.gz
        r_csv = env.step(format_tool_call("artifact.inspect", {"path": "src://data/events.csv"})).tool_result
        assert r_csv["ok"] and r_csv["artifact"]["kind"] == "csv"
        assert r_csv["artifact"]["byte_length"] >= 220 * 1024
        assert r_csv["artifact"]["columns"] == ["id", "group", "amount", "tag"]

        r_jsonl = env.step(format_tool_call("artifact.inspect", {"path": "src://data/meta.jsonl"})).tool_result
        assert r_jsonl["ok"] and r_jsonl["artifact"]["kind"] == "jsonl"
        assert r_jsonl["artifact"]["record_lines"] == 2

        r_sql = env.step(format_tool_call("artifact.inspect", {"path": "src://data/sample.sqlite"})).tool_result
        assert r_sql["ok"] and r_sql["artifact"]["kind"] == "sqlite"
        assert r_sql["artifact"]["tables"]["items"]["row_count"] == 40

        r_tar = env.step(format_tool_call("artifact.inspect", {"path": "src://data/bundle.tar.gz"})).tool_result
        assert r_tar["ok"] and r_tar["artifact"]["kind"] == "tar"
        assert r_tar["artifact"]["entry_count"] == 1

        # 2. Out-of-core single-slice clamping (request 64KB, get clamped to 4096 bytes)
        r_sl0 = env.step(format_tool_call("artifact.slice", {
            "path": "src://data/events.csv",
            "offset": 0,
            "length": 65536,
            "encoding": "utf8",
        })).tool_result
        assert r_sl0["ok"]
        assert r_sl0["slice"]["length"] == 4096
        assert not r_sl0["slice"]["eof"]
        cursor = r_sl0["slice"]["nextCursor"]
        assert cursor["offset"] == 4096

        # 3. Cursor chaining + parallel-batched artifact.slice
        r_batch = env.step(format_tool_call("artifact.slice", {
            "requests": [
                {"path": "src://data/events.csv", "cursor": cursor, "length": 4096, "encoding": "utf8"},
                {"path": "src://data/events.csv", "offset": 8192, "length": 4096, "encoding": "utf8"},
            ]
        })).tool_result
        assert r_batch["ok"] and r_batch["batch_size"] == 2
        assert r_batch["results"][0]["slice"]["offset"] == 4096
        assert r_batch["results"][1]["slice"]["offset"] == 8192

        # 4. Out-of-core guard on repo.read clamps large src://data/ reads to max_single_read_bytes
        r_read = env.step(format_tool_call("repo.read", {
            "path": "src://data/events.csv",
            "mode": "file",
            "maxBytes": 99999,
        })).tool_result
        assert r_read["ok"]
        assert len(r_read.get("content", "").encode("utf-8")) <= 4096

        # 5. Hybrid scratch memory: scratch:// file AND scratch.mem batched ops
        r_sedit = env.step(format_tool_call("repo.edit", {
            "edits": [
                {"file": "scratch://running_index.json", "json_content": {"cursor_offset": 12288, "rows_seen": 250}},
                {"file": "scratch://notes.txt", "content": "chunk 0..2 processed\n"},
            ]
        })).tool_result
        assert r_sedit["ok"]

        r_smem = env.step(format_tool_call("scratch.mem", {
            "ops": [
                {"op": "set", "key": "stream_state", "value": {"offset": 12288, "phase": 1}},
                {"op": "bytes_set", "key": "hdr_buf", "offset": 0, "hex": "deadbeef"},
            ]
        })).tool_result
        assert r_smem["ok"] and r_smem["summary"]["keys"] == 2

        # 6. context.handover compacts window while keeping BOTH scratch:// and scratch.mem intact
        r_ho = env.step(format_tool_call("context.handover", {
            "state": "Phase 1 streamed 12288 bytes; index in scratch://running_index.json and scratch.mem:stream_state."
        })).tool_result
        assert r_ho["ok"]
        assert any(f["path"] == "scratch://running_index.json" for f in r_ho.get("scratch_files", []))
        assert any(k["key"] == "stream_state" for k in r_ho.get("scratch_mem_manifest", []))
        assert r_ho["streaming_progress"]["artifact_slices"] == 2
        assert r_ho["streaming_progress"]["handover_count"] == 1
        assert "checkpoint" in r_ho

        # 7. Post-handover restore from BOTH scratch:// and scratch.mem
        r_sread = env.step(format_tool_call("repo.read", {
            "path": "scratch://running_index.json",
            "mode": "range",
            "start_line": 1,
            "end_line": 20,
        })).tool_result
        assert r_sread["ok"]

        r_smget = env.step(format_tool_call("scratch.mem", {
            "ops": [
                {"op": "get", "key": "stream_state"},
                {"op": "bytes_get", "key": "hdr_buf", "offset": 0, "length": 4, "encoding": "hex"},
            ]
        })).tool_result
        assert r_smget["ok"]
        assert r_smget["results"][0]["value"]["offset"] == 12288
        assert r_smget["results"][1]["hex"] == "deadbeef"

        # 8. Write dst://analysis.json, run_test, and submit final response
        r_dst = env.step(format_tool_call("repo.edit", {
            "edits": [{"file": "dst://analysis.json", "json_content": expected_summary}]
        })).tool_result
        assert r_dst["ok"]

        r_test = env.step(format_tool_call("repo.run_test", {})).tool_result
        assert r_test["ok"] and r_test["passed"]

        final = env.step("Completed out-of-core analysis and verified dst://analysis.json.")
        assert final.done and final.passed
        assert not (env._require_ws() / "dst" / "scratch").exists()

        # Verify complete streaming telemetry in final metrics
        m = final.metrics
        assert m["artifact_inspects"] == 4
        assert m["artifact_slices"] == 2
        assert m["artifact_slice_items"] == 3
        assert m["artifact_slice_bytes"] == 12288
        assert m["artifact_unique_offsets"] == 3
        assert m["scratch_writes"] == 2
        assert m["scratch_reads"] == 1
        assert m["scratch_mem_calls"] == 2
        assert m["scratch_mem_writes"] == 2
        assert m["scratch_mem_reads"] == 2
        assert m["handover_count"] == 1
        assert m["parallel_batch_calls"] >= 4  # batch slice, 2-file scratch edit, 2x scratch.mem ops
        assert m["out_of_core_coverage_ratio"] > 0.0


def test_streaming_checkpoint_roundtrip_and_negative_control(tmp_path: Path) -> None:
    row, expected_summary = _make_streaming_row(tmp_path, size_kb=205)
    store = tmp_path / "store"
    art_dir = tmp_path / "art"

    # Part A: checkpoint save & restore preserves scratch.mem and streaming telemetry
    with StreamingScratchEnv(row, artifact_dir=art_dir, repo_store=store, max_turns=15) as env1:
        env1.reset()
        env1.step(format_tool_call("artifact.slice", {
            "path": "src://data/events.csv", "offset": 0, "length": 4096, "encoding": "utf8",
        }))
        env1.step(format_tool_call("scratch.mem", {
            "ops": [
                {"op": "set", "key": "acc", "value": {"n": 42}},
                {"op": "bytes_set", "key": "raw", "offset": 0, "hex": "cafe"},
            ]
        }))
        ckpt = env1.save_checkpoint()

    with StreamingScratchEnv(row, artifact_dir=art_dir, repo_store=store, max_turns=15) as env2:
        env2.reset()
        env2.restore_checkpoint(ckpt)
        tel = env2.streaming_telemetry()
        assert tel["artifact_slices"] == 1
        assert tel["artifact_slice_bytes"] == 4096
        assert tel["scratch_mem_calls"] == 1
        r = env2.step(format_tool_call("scratch.mem", {
            "ops": [
                {"op": "get", "key": "acc"},
                {"op": "bytes_get", "key": "raw", "offset": 0, "length": 2},
            ]
        })).tool_result
        assert r["ok"]
        assert r["results"][0]["value"]["n"] == 42
        assert r["results"][1]["hex"] == "cafe"

    # Part B: corrupted negative control MUST fail private verification
    corrupted = json.loads(json.dumps(expected_summary))
    corrupted["groups"]["grp_6"]["sum"] += 1  # Breaks private case only!
    with StreamingScratchEnv(row, artifact_dir=art_dir, repo_store=store, max_turns=10) as env3:
        env3.reset()
        env3.step(format_tool_call("repo.edit", {
            "edits": [{"file": "dst://analysis.json", "json_content": corrupted}]
        }))
        r_pub = env3.step(format_tool_call("repo.run_test", {})).tool_result
        assert r_pub["passed"]  # Public still passes...
        r_fin = env3.step("Submit corrupted analysis.")
        assert r_fin.done and not r_fin.passed  # ...but private catches it!
        assert r_fin.metrics["reason"] == "semantic_mismatch"


def test_stale_cursor_and_kind_validation(tmp_path: Path) -> None:
    row, _ = _make_streaming_row(tmp_path, size_kb=205)
    with StreamingScratchEnv(row, repo_store=tmp_path / "s") as env:
        env.reset()
        bad = env.step(format_tool_call("artifact.slice", {
            "path": "src://data/events.csv",
            "cursor": {"revision": "0" * 64, "offset": 4096},
        })).tool_result
        assert not bad["ok"] and "stale" in bad["error"]

    bad_row = {"id": "bad", "verifier": {"kind": "unsupported_kind"}}
    with pytest.raises(ValueError):
        create_streaming_scratch_env(bad_row)
    assert KIND == "streaming_scratch_cli"


def test_workspace_tar_gz_and_monotonic_coverage(tmp_path: Path) -> None:
    # Build a tar.gz workspace containing a >200KB gitlog artifact under data/
    stage = tmp_path / "stage"
    (stage / "data").mkdir(parents=True)
    log_lines = [f"commit {i:040x}\nAuthor: dev{i % 5} <dev{i % 5}@oss.org>\n\n    Fix issue #{i}\n" for i in range(2600)]
    (stage / "data" / "history.gitlog").write_text("".join(log_lines), encoding="utf-8")
    (stage / "LICENSE").write_text("MIT License\n", encoding="utf-8")
    tar_gz = tmp_path / "ws.tar.gz"
    with tarfile.open(tar_gz, "w:gz") as tf:
        tf.add(stage / "data" / "history.gitlog", arcname="data/history.gitlog")
        tf.add(stage / "LICENSE", arcname="LICENSE")

    w_sha = _empty_world_sha()
    case = {
        "argv": [],
        "stdin": _b64('{"ok":true}\n'),
        "stdout_codec": "json",
        "expected": {"exit": 0, "stdout": _b64('{"commits":2600}\n'), "stderr": "", "world_sha256": w_sha},
    }
    row = {
        "id": "unit_test_tar_gz_streaming",
        "prompt": "Stream src://data/history.gitlog and emit commit count.",
        "verifier": {
            "kind": "repo_transform_cli",
            "workspace_tar_gz": str(tar_gz),
            "target_contract": {
                "language": "python",
                "entry": "main.py",
                "build_cmd": [],
                "run_interface": {"kind": "cli", "exports": []},
            },
            "streaming_config": {"max_slice_bytes": 4096, "max_single_read_bytes": 4096},
            "public_cases": [case],
            "private_cases": [case],
        },
    }
    with StreamingScratchEnv(row, repo_store=tmp_path / "store") as env:
        env.reset()
        insp = env.step(format_tool_call("artifact.inspect", {"path": "src://data/history.gitlog"})).tool_result
        assert insp["ok"] and insp["artifact"]["kind"] == "gitlog"
        assert insp["artifact"]["byte_length"] >= 200 * 1024

        c0 = env.streaming_telemetry()["out_of_core_coverage_ratio"]
        env.step(format_tool_call("artifact.slice", {"path": "src://data/history.gitlog", "offset": 0, "length": 4096, "encoding": "utf8"}))
        c1 = env.streaming_telemetry()["out_of_core_coverage_ratio"]
        env.step(format_tool_call("artifact.slice", {"path": "src://data/history.gitlog", "offset": 4096, "length": 4096, "encoding": "utf8"}))
        c2 = env.streaming_telemetry()["out_of_core_coverage_ratio"]
        assert 0.0 == c0 < c1 < c2

        env.step(format_tool_call("repo.edit", {"edits": [{"file": "scratch://acc.json", "json_content": {"n": 2600}}]}))
        env.step(format_tool_call("repo.edit", {"edits": [{"file": "dst://main.py", "content": "import json\nprint(json.dumps({'commits': 2600}))\n"}]}))
        fin = env.step("Done.")
        assert fin.done and fin.passed
        assert not (env._require_ws() / "dst" / "scratch").exists()


def test_streaming_time_constraint_rejection(tmp_path: Path) -> None:
    row, expected_summary = _make_streaming_row(tmp_path, size_kb=205)
    row["verifier"]["streaming_constraints"] = {"max_case_seconds": 0.000001}  # Impossible 1us cap
    with StreamingScratchEnv(row, repo_store=tmp_path / "store") as env:
        env.reset()
        env.step(format_tool_call("repo.edit", {"edits": [{"file": "dst://analysis.json", "json_content": expected_summary}]}))
        fin = env.step("Submit.")
        assert fin.done and not fin.passed
        assert "streaming_time_limit_exceeded" in str(fin.metrics.get("reason", ""))

