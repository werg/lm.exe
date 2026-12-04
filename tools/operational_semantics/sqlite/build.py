#!/usr/bin/env python3
"""Build a native SQLite transaction panel from upstream conformance and consumers."""

import argparse
from copy import deepcopy
import hashlib
import io
import json
from pathlib import Path
import re
import sqlite3
import subprocess
import sys
import tarfile
import tempfile

from capture import observation, source_id

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "training"))

from tinker_multimodal.transform_cli import invoke

SOURCES = {
    "sqlite": ("https://github.com/sqlite/sqlite.git", "f3d536d37825302e31ed0eddd811c689f38f85a3", "public-domain"),
    "sqlite-utils": ("https://github.com/simonw/sqlite-utils.git", "74c0b6cdce3e9234cdbcc0e3fcb339d950f04f19", "Apache-2.0"),
    "peewee": ("https://github.com/coleifer/peewee.git", "f3b33461f3655c208cb0fbdddd550949ce0cd679", "MIT"),
}
DOWNSTREAM = {
    "sqlite-utils": ("tests/test_atomic.py", (
        "test_nested_atomic_rolls_back_to_savepoint",
        "test_outer_atomic_rolls_back_released_savepoint",
        "test_executescript_does_not_commit_open_atomic_block",
        "test_nested_atomic_preserves_error_from_transaction_destroying_trigger",
    )),
    "peewee": ("tests/transactions.py", ("test_simple_nested", "test_transactions")),
}
SYSTEM = (
    "Read the actual SQLite operation stream. Predict the recorded transaction observations. "
    "Return only the requested JSON. No SQL or implementation is needed in the response."
)


def blob(raw):
    return hashlib.sha256(raw).hexdigest()


def encode(obj):
    return json.dumps(obj, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def write_jsonl(path, rows):
    pending = path.with_suffix(".tmp")
    pending.write_text("".join(encode(row) + "\n" for row in rows))
    pending.replace(path)


def source_cache(args, name):
    url, revision, _ = SOURCES[name]
    cache = args.output / "cache" / name
    if not (cache / ".git").exists():
        cache.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "init", "-q", str(cache)], check=True)
    command = ["git", "-C", str(cache)]
    if subprocess.run([*command, "cat-file", "-e", revision + "^{commit}"], capture_output=True).returncode:
        subprocess.run([*command, "fetch", "-q", "--depth=1", url, revision], check=True, timeout=180)
    return command


def source_file(git, name, path):
    return subprocess.check_output([*git, "show", f"{SOURCES[name][1]}:{path}"], timeout=45)


def split_sql(script):
    statement = ""
    for char in script:
        statement += char
        if char == ";" and sqlite3.complete_statement(statement):
            yield statement.strip()
            statement = ""
    if statement.strip():
        yield statement.strip()


def tcl_cases(raw, stem, ids, setup=()):
    text = raw.decode()
    cases = []
    for name in ids:
        test = re.search(
            rf"^do_test {re.escape(stem + '-' + name)} \{{\n(.*?)^\}} \{{([^\n]*)\}}$",
            text, re.M | re.S,
        )
        if not test:
            raise ValueError(f"Missing pinned upstream test {stem}-{name}")
        commands = re.findall(r"\b(execsql|catchsql)\s*\{(.*?)\}", test[1], re.S)
        if not commands or len(re.findall(r"\b(?:execsql|catchsql)\b", test[1])) != len(commands):
            raise ValueError(f"Unsupported Tcl conformance case {stem}-{name}")
        cases.append((name, commands, test[2]))
    return setup, cases


def apply_event(writer, reader, wire):
    error = None
    outputs = []
    try:
        if wire.get("action") in ("commit", "rollback"):
            getattr(writer, wire["action"])()
        elif "batch" in wire:
            cursor = writer.executemany(wire["sql"], wire["batch"])
            outputs = cursor.fetchall()
        else:
            cursor = writer.execute(wire["sql"], wire.get("params", []))
            # The downstream recorder checks immediately after execute, before
            # the cursor is consumed. Selected cases have no successful DML RETURNING.
            status = observation(writer, reader)
            return status, cursor.fetchall(), None
    except sqlite3.Error as exc:
        error = exc
    return observation(writer, reader, error), outputs, error


def replay(wires, autocommit_driver):
    with tempfile.TemporaryDirectory(prefix="lm-sqlite-replay-") as work:
        path = str(Path(work) / "panel.db")
        writer = sqlite3.connect(path, isolation_level=None if autocommit_driver else "")
        reader = sqlite3.connect(path, isolation_level=None)
        try:
            return [apply_event(writer, reader, wire)[0] for wire in wires]
        finally:
            reader.close()
            writer.close()


def public_capture(raw, stem, ids, setup=()):
    fixture, cases = tcl_cases(raw, stem, ids, setup)
    captured = []
    with tempfile.TemporaryDirectory(prefix="lm-sqlite-conformance-") as work:
        path = str(Path(work) / "public.db")
        writer = sqlite3.connect(path, isolation_level=None)
        reader = sqlite3.connect(path, isolation_level=None)
        try:
            for sql in fixture:
                wire = {"sql": sql, "params": []}
                seen, _, error = apply_event(writer, reader, wire)
                if error:
                    raise error
                captured.append({"wire": wire, "observed": seen})
            for name, commands, expected in cases:
                last = None
                for mode, script in commands:
                    flat = []
                    error = None
                    for sql in split_sql(script):
                        wire = {"sql": sql, "params": []}
                        seen, values, error = apply_event(writer, reader, wire)
                        captured.append({"wire": wire, "observed": seen})
                        flat.extend(str(item) for row in values for item in row)
                        if error:
                            break
                    if mode == "catchsql":
                        last = (f"1 {{{error}}}" if error else "0 {" + " ".join(flat) + "}")
                    elif error:
                        raise error
                    else:
                        last = " ".join(flat)
                if last != expected:
                    raise ValueError(f"Pinned SQLite conformance result mismatch: {stem}-{name}: {last!r} != {expected!r}")
        finally:
            reader.close()
            writer.close()
    return {"autocommit_driver": True, "events": captured}


def public_programs(git):
    savepoint_path = "test/savepoint.test"
    savepoint = source_file(git, "sqlite", savepoint_path)
    yield "sqlite/savepoint-2", savepoint_path, savepoint, public_capture(
        savepoint, "savepoint", [f"2.{index}" for index in range(1, 12)]
    )
    trigger_path = "test/trigger3.test"
    trigger = source_file(git, "sqlite", trigger_path)
    head = trigger.decode().split("# ABORT", 1)[0].split("# Test that we can cause", 1)[1]
    setup = ["pragma recursive_triggers = off"]
    for script in re.findall(r"\b(?:catchsql|execsql)\s*\{(.*?)\}", head, re.S):
        setup.extend(split_sql(script))
    if len(setup) != 4:
        raise ValueError("Pinned trigger preamble changed")
    yield "sqlite/trigger3-raise-modes", trigger_path, trigger, public_capture(
        trigger, "trigger3", ["1.1", "1.2", "1.3", "2.1", "2.2", "3.1", "3.2"], setup
    )


def capture_native(source, test, source_dir, vendor):
    mounts = ["--ro-bind", "/usr", "/usr", "--dev", "/dev", "--tmpfs", "/tmp",
              "--ro-bind", str(source_dir), "/source", "--ro-bind", str(vendor), "/vendor",
              "--ro-bind", str(Path(__file__).parent.resolve()), "/panel"]
    for name in ("/bin", "/lib", "/lib64"):
        path = Path(name)
        if path.is_symlink():
            mounts += ["--symlink", str(path.readlink()), name]
        elif path.exists():
            mounts += ["--ro-bind", name, name]
    with tempfile.TemporaryDirectory(prefix="lm-sqlite-capture-") as work:
        status, stdout, stderr, _ = invoke(
            [*mounts, "--bind", work, "/work"], ["/usr/bin/python3", "-S", "/panel/capture.py", source, test],
            cwd="/work", env={"PYTHONPATH": "/vendor:/source", "PYTHONDONTWRITEBYTECODE": "1",
                               "PEEWEE_TEST_BACKEND": "sqlite"},
            seconds=20,
        )
        if status:
            raise ValueError(stderr.decode(errors="replace")[-2000:])
    return json.loads(stdout)


def from_checkout(git, name, out):
    with tempfile.TemporaryDirectory(prefix="lm-sqlite-source-") as scratch:
        raw = subprocess.check_output([*git, "archive", SOURCES[name][1]], timeout=45)
        with tarfile.open(fileobj=io.BytesIO(raw)) as archive:
            archive.extractall(scratch, filter="data")
        target = Path(scratch)
        path, tests = DOWNSTREAM[name]
        for test in tests:
            try:
                yield f"{name}/{test}", path, (target / path).read_bytes(), capture_native(
                    name, test, target, out / "vendor"
                )
            except Exception as error:
                yield f"{name}/{test}", path, (target / path).read_bytes(), {"error": str(error)}


def checkpoint_indices(expected):
    chosen = []
    previous = None
    for index, value in enumerate(expected):
        if previous is None or value != previous:
            chosen.append(index)
        previous = value
    if len(expected) - 1 not in chosen:
        chosen.append(len(expected) - 1)
    return chosen


def forecast_prompt(wires, selected, autocommit_driver):
    lines = "\n".join(f"{index}: {encode(wire)}" for index, wire in enumerate(wires))
    reads = (
        "The writer starts with an empty file-backed SQLite database. A second autocommit connection "
        "reads the same file after each listed checkpoint. Its rows include only committed changes. "
        "Every command is a separate driver call. The writer operates in "
        + ("autocommit mode unless an explicit transaction or savepoint is open. "
           if autocommit_driver else
           "Python sqlite3 legacy mode with deferred implicit transactions for DML. ")
        + "A wire action named commit or rollback uses the driver's method. For an execution error, "
        "record its SQLite symbolic error name. Failed operations are followed by the subsequent wire events."
    )
    return (
        f"{reads}\n\n"
        f"Operations (index followed by a JSON operation)\n{lines}\n\n"
        f"Report indices {selected}. Return one JSON array in that order. Each element contains "
        "`event`, `in_transaction` (boolean on the writer), `writer`, `reader`, and `error` (null or SQLite error name). "
        "Each writer and reader value is an object containing `tables` and `triggers`. "
        "`tables` maps every currently present user table to its rows in rowid order, with each row an array of column values. "
        "`triggers` is the sorted list of trigger names visible on that connection."
    )


def exact(actual, expected):
    return encode(actual) == encode(expected) if not isinstance(actual, (dict, list)) else (
        json.dumps(actual, sort_keys=True, ensure_ascii=False, allow_nan=False)
        == json.dumps(expected, sort_keys=True, ensure_ascii=False, allow_nan=False)
    )


def qualify(captured):
    events = captured["events"]
    wires = [event["wire"] for event in events]
    expected = [event["observed"] for event in events]
    if not events or not exact(replay(wires, captured["autocommit_driver"]), expected):
        raise ValueError("Independent native replay differs from the original observations")
    observed_visibility = any(row["in_transaction"] and row["writer"] != row["reader"] for row in expected)
    observed_rollback_error = any(
        before["in_transaction"] and not after["in_transaction"] and after["error"]
        for before, after in zip(expected, expected[1:])
    )
    if not observed_visibility and not observed_rollback_error:
        raise ValueError("No distinguishable tentative state or transaction visibility")
    chosen = checkpoint_indices(expected)
    labels = [{"event": index, **expected[index]} for index in chosen]
    wrong = deepcopy(labels)
    wrong_index = next(index for index in range(1, len(labels) - 1) if labels[index] != labels[index - 1])
    wrong[wrong_index] = {**wrong[wrong_index - 1], "event": labels[wrong_index]["event"]}
    if exact(labels, wrong) or not exact(labels[-1], wrong[-1]):
        raise ValueError("Intermediate-only false forecast escaped the semantic comparator")
    mutated = deepcopy(wires)
    change = None
    for index, wire in enumerate(mutated):
        sql = wire.get("sql", "")
        if re.search(r"RAISE\(ROLLBACK", sql, re.I):
            wire["sql"] = re.sub(r"RAISE\(ROLLBACK", "RAISE(ABORT", sql, count=1, flags=re.I)
            change = index
            break
        if re.match(r"^\s*ROLLBACK\s+TO\b", sql, re.I):
            wire["sql"] = re.sub(r"^\s*ROLLBACK\s+TO\b", "RELEASE", sql, count=1, flags=re.I)
            change = index
            break
        if re.fullmatch(r"ROLLBACK\s*;?", sql.strip(), re.I) or wire.get("action") == "rollback":
            mutated[index] = {"sql": "COMMIT", "params": []}
            change = index
            break
    if change is None:
        raise ValueError("No transaction control available for discrimination")
    mutated_result = replay(mutated, captured["autocommit_driver"])
    differences = [index for index in chosen if not exact(expected[index], mutated_result[index])]
    if not differences:
        raise ValueError("Native mutation escaped every checkpoint")
    return wires, labels, {
        "native_replay": "matched", "wire_operations": len(wires), "checkpoints": len(labels),
        "tentative_visibility_observed": observed_visibility, "transaction_ended_by_error": observed_rollback_error,
        "native_mutation": {"index": change, "original": wires[change], "mutated": mutated[change],
                            "diverging_checkpoints": differences},
        "same_final_wrong_intermediate_rejected": True,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "runs/operational-sqlite")
    args = parser.parse_args()
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    cohorts = {"train": [], "blind": []}
    receipts, failures = {}, {}
    oracle = source_id()
    manifests = {name: {"repo": url, "revision": revision, "license": license_id}
                 for name, (url, revision, license_id) in SOURCES.items()}
    for name in SOURCES:
        try:
            git = source_cache(args, name)
            license_path = "LICENSE.md" if name == "sqlite" else "LICENSE"
            license_raw = source_file(git, name, license_path)
            license_dir = args.output / "licenses"
            license_dir.mkdir(exist_ok=True)
            (license_dir / f"{name}.txt").write_bytes(license_raw)
            manifests[name].update(license_path=license_path, license_sha256=blob(license_raw))
        except (OSError, subprocess.SubprocessError) as error:
            failures[name] = str(error)
            print(f"{name} {error}", flush=True)
            continue
        selected = public_programs(git) if name == "sqlite" else from_checkout(git, name, args.output)
        split = "train" if name == "sqlite" else "blind"
        for identifier, path, source, captured in selected:
            try:
                if captured.get("error"):
                    raise ValueError(captured["error"])
                if name != "sqlite" and captured.get("sqlite_source_id") != oracle:
                    raise ValueError("Pinned downstream observation and independent replay used different SQLite builds")
                wires, labels, evidence = qualify(captured)
                prompt = forecast_prompt(wires, [label["event"] for label in labels], captured["autocommit_driver"])
                provenance = {key: manifests[name][key] for key in ("repo", "revision", "license")}
                provenance.update(file=path, source_sha256=blob(source))
                row = {"id": identifier, "split": split, "track": "sqlite_stateful_semantic_apply",
                       "oss_repo": manifests[name]["repo"], "oss_commit": manifests[name]["revision"],
                       "oss_license": manifests[name]["license"], "provenance": provenance,
                       "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}]}
                if split == "train":
                    row["messages"].append({"role": "assistant", "content": encode(labels)})
                receipt = {"id": identifier, **evidence, "expected": labels, "provenance": provenance,
                           "raw_events": captured["events"], "prompt_sha256": blob(prompt.encode())}
                row["native_receipt_sha256"] = blob(encode(receipt).encode())
                receipts[identifier] = receipt
                cohorts[split].append(row)
                print(f"{identifier} {len(wires)} operations, {len(labels)} marked", flush=True)
            except Exception as error:
                failures[identifier] = str(error)
                print(f"{identifier} {error}", flush=True)

    for split, rows in cohorts.items():
        write_jsonl(args.output / f"{split}.jsonl", rows)
    write_jsonl(args.output / "receipts.private.jsonl", receipts.values())
    report = {"sqlite_version": sqlite3.sqlite_version, "sqlite_source_id": oracle,
              "sources": manifests, "failures": failures,
              "counts": {split: len(rows) for split, rows in cohorts.items()},
              "qualified_checkpoints": {identifier: receipt["checkpoints"] for identifier, receipt in receipts.items()},
              "scope": "Native transaction and trigger observations with a separate committed-state reader"}
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    return int(any(not rows for rows in cohorts.values()))


if __name__ == "__main__":
    raise SystemExit(main())
