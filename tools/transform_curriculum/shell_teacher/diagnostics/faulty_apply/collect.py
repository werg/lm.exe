"""Reproduce the two pinned native CLI Apply pairs and export their training rows."""
from __future__ import annotations

import argparse
import base64
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import subprocess
import tempfile

from tinker_multimodal import repo_snapshot, transform_cli, transform_script

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
ARCHIVE = HERE / "public-inputs.json.gz"
ARCHIVE_SHA256 = "ee0e18463fa96a72a6af75d0a78d3228c6315cfe31223d85175b50fb1a39e0c5"
INVENTORY = "faulty-port-native-apply"
PREFIX = "faulty-apply/"
MODEL = "thinkingmachines/Inkling-2-Mini:peft:65536:free"
ARTIFACTS = {
    "mawk": {
        "session": "753add47c6343963b779",
        "campaign": "manual",
        "row": "651ab7f33661a3fd0d4e23f72bb98c8a6b788ad196fe8bcde54ef4174ec7ed30",
        "faulty": "5cfda1a43f32feef4c93172fca36d5d1f9a5e33c27db846d549a1a1293147150",
        "corrected": "74d5469647963362208a064bc3d428e2826afa2b5df974c62caf15ae032996a6",
        "notice": "COPYING",
        "notice_sha256": "edaef632cbb643e4e7a221717a6c441a4c1a7c918e6e4d56debc3d8739b233f6",
    },
    "mustache": {
        "session": "f834b2e4237cd3df4aa6",
        "campaign": "automatic",
        "row": "44844705dfc85f547a7b907d4ba1b132ab191c4dd1c4f102e077263c462f6058",
        "faulty": "320807c42071e762e36694b873b5daef9208369fda0436cfcfd4b1c8045033d0",
        "corrected": "0daac1a2d72a89e817c0858e77490ab615218578e24f97dc36609df16095beaa",
        "notice": "LICENSE",
        "notice_sha256": "e60b280838180a70cbb4b934f825c8119cdcf8912259ff4c6da20b284231c832",
    },
}
EXTRA_NOTICES = {
    "spec": "c88803846063bced3d18099a88a5896c2e4279e65a879655367d58f6836e7617",
    "mustache-ruby": "95cc7738561546e511631983f4d4d8e6fccad9350e0bbc6cf48859d025f23b89",
}
WORLD_LIMIT = 16384
WORLD_NODES = 64
RUBY_VERSION = "3.4.13"
NORMALIZATION = (
    "Use UTF-8 strings and exact file bytes, stdout and stderr including all whitespace. "
    "Report permission bits in four octal digits, omitting only the filesystem type bits "
    "already represented by kind. The sandbox paths /target and /world are literal. "
    "Ignore inode numbers, timestamps, owners, elapsed time, and host paths outside the sandbox."
)


def canonical(value):
    return json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(",", ":"))


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def read_pin(path, digest):
    raw = path.read_bytes()
    if sha(raw) != digest:
        raise ValueError(f"content pin mismatch: {path}")
    return raw


def write(path, raw):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as out:
        tmp = Path(out.name)
        try:
            out.write(raw)
            out.flush()
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)


def capture_tree(session, digest):
    store = session / "trees"
    manifest = repo_snapshot.load_json(store, digest)
    files = {key: read_pin(store / key, key).decode()
             for _, _, kind, key in manifest if kind == "file"}
    if any(entry[2] not in {"file", "directory"} for entry in manifest):
        raise ValueError("unexpected artifact node")
    return {"manifest": manifest, "files": files}


def capture(sessions, mustache_runs):
    """Import only public fixture inputs, expected observations and final artifact bytes."""
    records = {}
    for name, pins in ARTIFACTS.items():
        key = pins["session"]
        failed = sessions / pins["campaign"] / "sessions" / key
        fixed = sessions / "sol" / key
        row = json.loads(read_pin(failed / "row.private.json", pins["row"]))
        read_pin(fixed / "row.private.json", pins["row"])
        report = json.loads((failed / "teacher-result.json").read_bytes())
        fixed_report = json.loads((fixed / "result.json").read_bytes())
        failed_state = json.loads((failed / "state.json").read_bytes())
        fixed_state = json.loads((fixed / "state.json").read_bytes())
        if (row["split"] != "train" or report["passed"] or not fixed_report["passed"]
                or failed_state["events"][-1]["after"] != pins["faulty"]
                or fixed_report["tree_sha256"] != pins["corrected"]
                or fixed_state["sealed"] != pins["corrected"]):
            raise ValueError(f"{name}: campaign provenance mismatch")
        source = {"repo": row["oss_repo"], "revision": row["oss_commit"], "license": row["oss_license"]}
        provenance = row.get("provenance", [source])
        notices = [{**source, "path": pins["notice"], "sha256": pins["notice_sha256"],
                    "text": read_pin(failed / "src" / pins["notice"], pins["notice_sha256"]).decode()}]
        if name == "mustache":
            for (repo, digest), ref in zip(EXTRA_NOTICES.items(), provenance[1:], strict=True):
                raw = subprocess.check_output(["git", "-C", str(mustache_runs / repo),
                                               "show", ref["revision"] + ":LICENSE"])
                if sha(raw) != digest:
                    raise ValueError(f"{repo}: upstream notice mismatch")
                notices.append({**ref, "path": "LICENSE", "sha256": digest, "text": raw.decode()})
        cases = []
        for i, case in enumerate(row["verifier"]["public_cases"]):
            exposed = failed / "public" / str(i)
            # Authenticate every input against the actual public surface as well as the pinned row.
            if (exposed / "stdin").read_bytes() != base64.b64decode(case["stdin"], validate=True):
                raise ValueError(f"{name}: public stdin mismatch")
            for path, body in case.get("files", {}).items():
                transform_cli.guest_path(path)
                if (exposed / "world" / path).read_bytes() != base64.b64decode(body, validate=True):
                    raise ValueError(f"{name}: public file mismatch")
            cases.append({k: case[k] for k in (
                "stdin", "argv", "env", "files", "directories", "expected", "lineage", "authored_queries",
                "initial_world_sha256",
            ) if k in case})
        records[name] = {
            "task": row["id"], "source": source, "provenance": provenance, "notices": notices,
            "contract": row["verifier"]["target_contract"], "cases": cases,
            "faulty": capture_tree(failed, pins["faulty"]),
            "corrected": capture_tree(fixed, pins["corrected"]),
            "campaign": {"sample_model": report["model"], "sample_checkpoint": report["checkpoint"],
                         "sample_submitted": report["submitted"], "sample_passed": report["passed"],
                         "corrected_passed": fixed_report["passed"],
                         "corrected_artifact_id": fixed_report["artifact"]["artifact_id"]},
        }
    packed = gzip.compress(canonical(records).encode(), mtime=0)
    if sha(packed) != ARCHIVE_SHA256:
        raise ValueError("the recaptured archive diverged from the reviewed public inputs")
    write(ARCHIVE, packed)


def checkout(record, role, digest, scratch):
    """Restore the exact captured tree, including original modes."""
    captured = record[role]
    store = scratch / "tree"
    if repo_snapshot.store_json(store, captured["manifest"]) != digest:
        raise ValueError(f"{role}: artifact tree pin mismatch")
    for blob, text in captured["files"].items():
        raw = text.encode()
        if sha(raw) != blob:
            raise ValueError(f"{role}: artifact file pin mismatch")
        write(store / blob, raw)
    target = scratch / "target"
    repo_snapshot.restore(target, store, digest)
    return target


def final_world(root):
    world = {}
    size = 0
    for path in sorted(root.rglob("*")):
        info = path.lstat()
        entry = {"mode": format(stat.S_IMODE(info.st_mode), "04o")}
        if stat.S_ISDIR(info.st_mode):
            entry["kind"] = "directory"
        elif stat.S_ISREG(info.st_mode) and info.st_nlink == 1:
            size += info.st_size
            if size > WORLD_LIMIT:
                raise ValueError("Apply world byte limit exceeded")
            entry.update(kind="file", content=path.read_bytes().decode())
        else:
            raise ValueError("unexpected Apply world node")
        world[path.relative_to(root).as_posix()] = entry
        if len(world) > WORLD_NODES:
            raise ValueError("Apply world node limit exceeded")
    return world


def observed_answer(actual, world, language):
    stdout = base64.b64decode(actual["stdout"]).decode()
    stderr = base64.b64decode(actual["stderr"]).decode()
    if len(stdout.encode()) + len(stderr.encode()) > WORLD_LIMIT:
        raise ValueError("Apply stream byte limit exceeded")
    exception = None
    if language == "ruby" and actual["exit"]:
        # Ruby's uncaught exception class appears on the first stderr line. Keep all stderr
        # including stack frames and source excerpts as well as the independently typed class.
        exception = re.search(r"^/target/[^\n]* \(([\w:]+)\)$", stderr, re.MULTILINE)
        if exception is None:
            raise ValueError("unrecognized Ruby failure output")
        exception = exception[1]
    return {"exit": actual["exit"], "exception": exception, "stdout": stdout, "stderr": stderr, "world": world}


def execute_pair(record, pins):
    observed, execution = {}, {}
    language = record["contract"]["language"]
    for role in ("faulty", "corrected"):
        with tempfile.TemporaryDirectory() as tmp:
            target = checkout(record, role, pins[role], Path(tmp))
            recipe = record["contract"]
            if language == "c":
                program = transform_cli.build_native(target, recipe)
                execution[role] = {"binary_sha256": sha(program)}
            elif language == "ruby":
                program = transform_script.prepare(target, recipe)
                version = subprocess.check_output([program.argv[0], "--version"], text=True).strip()
                if version.split()[:2] != ["ruby", RUBY_VERSION]:
                    raise ValueError(f"Ruby {RUBY_VERSION} required for exact exception diagnostics")
                execution[role] = {"runtime_sha256": sha(Path(program.argv[0]).read_bytes()), "runtime_version": version}
            else:
                raise ValueError(f"unsupported Apply target: {language}")
            seen = []
            for case in record["cases"]:
                samples = []
                for _ in range(2):
                    world = []
                    actual, _ = transform_cli.observe(case, program, world_observer=lambda root: world.append(final_world(root)))
                    answer = observed_answer(actual, world[0], language)
                    samples.append((actual, answer))
                if samples[0] != samples[1]:
                    raise ValueError(f"{role}: repeated fresh-world execution changed")
                if role == "corrected" and transform_cli.mismatches(case, samples[0][0]):
                    raise ValueError("corrected artifact diverged from pinned public oracle")
                seen.append(samples[0])
            observed[role] = seen
    return observed, execution


def row_for(name, record, pins, role, index, answer, relation):
    case = record["cases"][index]
    capture = record[role]
    recipe = record["contract"]
    language = recipe["language"]
    pair_id = f"{INVENTORY}/{name}/{index}"
    row_id = f"{pair_id}/{role}"
    source = record["source"]
    sources = []
    for path, _, kind, key in capture["manifest"]:
        if kind == "file" and not path.startswith("source-notices/"):
            sources.append(f"{path}\n```{language}\n{capture['files'][key]}```")
    initial = {
        "argv": case.get("argv", []),
        "stdin": base64.b64decode(case["stdin"]).decode(),
        "env_overrides": case.get("env", {}),
        "directories": case.get("directories", []),
        "files": {p: base64.b64decode(body).decode() for p, body in case.get("files", {}).items()},
    }
    invocation = ("Compile in /target using " + canonical(recipe["build_cmd"]) + ", then run /program."
                  if language == "c" else f"Run Ruby {RUBY_VERSION} on /target/main.rb.")
    prompt = (
        "Execute the supplied CLI implementation on the fixture below. " + invocation
        + " The process starts in /world with LANG=C, TZ=UTC, umask 0002 and the given argv suffix. "
        + "The fixture starts with the listed files at mode 0664 and their parent directories and any "
        + "listed directories at mode 0775.\n\n"
        + "Return one JSON object with exit (integer), exception (uncaught runtime exception class "
        + "or null), stdout and stderr (strings), and world (object keyed by relative path). "
        + "Include every file and directory remaining under /world, including unchanged inputs. "
        + "Use {kind, mode, content} for each file and {kind, mode} for each directory. "
        + "Set kind to file or directory. " + NORMALIZATION
        + "\n\nImplementation\n" + "\n\n".join(sources)
        + "\n\nFixture\n" + json.dumps(initial, indent=2, sort_keys=True)
    )
    text = canonical(answer)
    return {
        "id": row_id, "task_id": row_id, "split": "train", "passed": True, "language": language,
        "pair_id": pair_id, "artifact_role": role, "outcome_relation": relation,
        "track": "sampled_artifact_apply", "task_mode": "neural_interpreter_apply",
        "oss_repo": source["repo"], "oss_commit": source["revision"], "oss_license": source["license"],
        "provenance": record["provenance"], "parent_task_id": record["task"],
        "fixture": {"input_sha256": sha(canonical(initial).encode()), "lineage": case.get("lineage", []),
                    "authored_queries": case.get("authored_queries", [])},
        "artifact": {"origin": "model-derived port", "tree_sha256": pins[role], "session": pins["session"],
                     "campaign": pins["campaign"] if role == "faulty" else "sol",
                     "historical_qualification_passed": role == "corrected",
                     "files": [path for path, _, kind, _ in capture["manifest"] if kind == "file"]},
        "messages": [{"role": "user", "content": prompt}, {"role": "assistant", "content": text}],
        "verifier": {"kind": "neural_interpreter_apply", "expected_json": text},
    }


def export(out):
    from tinker_cookbook import model_info, renderers, tokenizer_utils
    from tinker_js.multimodal_stage17 import build_multimodal_sft_datums, dispatch_unified_verifier

    records = json.loads(gzip.decompress(read_pin(ARCHIVE, ARCHIVE_SHA256)))
    tokenizer = tokenizer_utils.get_tokenizer(MODEL)
    renderer = renderers.get_renderer(model_info.get_recommended_renderer_name(MODEL), tokenizer)
    rows, evidence, notices, pairs = [], {}, [], {}
    for name, pins in ARTIFACTS.items():
        record = records[name]
        for notice in record["notices"]:
            raw = notice["text"].encode()
            if sha(raw) != notice["sha256"]:
                raise ValueError(f"{name}: notice digest mismatch")
            rel = "notices/" + notice["sha256"]
            write(out / rel, raw)
            notices.append({**{k: v for k, v in notice.items() if k != "text"}, "runs_copy": PREFIX + rel})
        old_umask = os.umask(0o002)
        try:
            seen, execution = execute_pair(record, pins)
        finally:
            os.umask(old_umask)
        evidence[name] = {
            "session": pins["session"], "source": record["source"], "provenance": record["provenance"],
            "campaign": record["campaign"], "historical_row_sha256": pins["row"],
            "target_tree_sha256": {role: pins[role] for role in ("faulty", "corrected")},
            "launch_identity": execution,
            "target_contract": record["contract"],
        }
        for i, (faulty, corrected) in enumerate(zip(seen["faulty"], seen["corrected"], strict=True)):
            agreement = faulty[1] == corrected[1]
            relation = "agreement" if agreement else "disagreement"
            pair_id = f"{INVENTORY}/{name}/{i}"
            pair = {
                "outcome_relation": relation,
                "faulty_oracle_mismatch": transform_cli.mismatches(record["cases"][i], faulty[0]),
                "corrected_oracle_mismatch": transform_cli.mismatches(record["cases"][i], corrected[0]),
                "rows": {},
            }
            if agreement != (not pair["faulty_oracle_mismatch"]):
                raise ValueError(f"{pair_id}: grading and semantic observation disagree")
            for role, (raw, answer), other in (("faulty", faulty, corrected[1]), ("corrected", corrected, faulty[1])):
                row = row_for(name, record, pins, role, i, answer, relation)
                wrong_exit = {**answer, "exit": answer["exit"] + 1}
                own = dispatch_unified_verifier(row, json.dumps(answer, indent=2))["passed"]
                swapped = dispatch_unified_verifier(row, canonical(other))["passed"]
                mutated = dispatch_unified_verifier(row, canonical(wrong_exit))["passed"]
                if not own or swapped != agreement or mutated:
                    raise ValueError(f"{row['id']}: verifier controls failed")
                if answer["world"]:
                    file = next(path for path, entry in answer["world"].items() if entry["kind"] == "file")
                    changed = dict(answer["world"])
                    changed[file] = {**changed[file], "content": changed[file]["content"] + "\n"}
                    if dispatch_unified_verifier(row, canonical({**answer, "world": changed}))["passed"]:
                        raise ValueError(f"{row['id']}: verifier ignored exact final file content")
                datums, length = build_multimodal_sft_datums(
                    renderer, renderers.TrainOnWhat.CUSTOMIZED, row, max_ctx=24576,
                )
                if not datums or any(not any(w > 0 for w in d.loss_fn_inputs["weights"].data) for d in datums):
                    raise ValueError(f"{row['id']}: missing loss on the supervised answer")
                rows.append(row)
                pair["rows"][role] = {
                    "row_id": row["id"], "input_sha256": row["fixture"]["input_sha256"],
                    "answer_sha256": sha(canonical(answer).encode()), "raw_observation_sha256": sha(canonical(raw).encode()),
                    "world_sha256": raw["world_sha256"], "exit": raw["exit"], "exception": answer["exception"],
                    "context_tokens": length, "own_passed": own, "swapped_passed": swapped,
                    "changed_exit_passed": mutated, "changed_world_file_rejected": bool(answer["world"]),
                }
            if len({r["input_sha256"] for r in pair["rows"].values()}) != 1:
                raise ValueError(f"{pair_id}: pair input mismatch")
            pairs[pair_id] = pair
    if {pair["outcome_relation"] for pair in pairs.values()} != {"agreement", "disagreement"}:
        raise ValueError("the panel must cover agreement and disagreement")
    train = b"".join((canonical(row) + "\n").encode() for row in rows)
    receipt = {
        "train_sha256": sha(train), "rows": len(rows), "paired_queries": len(pairs),
        "archive_sha256": ARCHIVE_SHA256, "replays_per_artifact_fixture": 2, "split": "train",
        "evidence": evidence, "pairs": pairs, "supporting_notices": notices,
        "normalization": NORMALIZATION, "renderer_model": MODEL, "context_window": 24576,
    }
    shard = PREFIX + "apply-train.jsonl"
    registry = {
        "inventory_entry": {
            "id": INVENTORY, "operator": "interpreter", "evidence": "native_reference",
            "path": PREFIX + "apply-report.json", "rows": [shard], "row_sha256": {shard: ["train_sha256"]},
            "select": list(receipt), "workload": "paired_mawk_and_mustache_port_execution",
            "effect": "exact_cli_streams_and_final_filesystem", "supporting_notices": notices,
        },
        "sources": [{"path": shard, "inventory": INVENTORY, "pool": "single_turn_sources",
                     "dedup_group": INVENTORY, "dedup_fields": ["pair_id", "artifact_role"]}],
    }
    write(out / "apply-train.jsonl", train)
    write(out / "apply-report.json", (json.dumps(receipt, indent=2, sort_keys=True) + "\n").encode())
    write(out / "registry.json", (json.dumps(registry, indent=2, sort_keys=True) + "\n").encode())
    print(canonical({"rows": len(rows), "pairs": len(pairs), "sha256": sha(train),
                     "max_context_tokens": max(r["context_tokens"] for p in pairs.values() for r in p["rows"].values())}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "runs/faulty-apply")
    parser.add_argument("--capture", action="store_true", help="recreate the archive from the original local sessions")
    args = parser.parse_args()
    if args.capture:
        capture(ROOT / "runs/shell-write-feedback-check", ROOT / "runs/mustache-course")
    export(args.out)
