"""Teach two independently verified interpretations of the same upstream circuit."""

from pathlib import Path
import tempfile
import json

from course import (
    CAT,
    HERE,
    OUT,
    PINS,
    SPECS,
    blob,
    digest,
    dispatch_unified_verifier,
    dump,
    guest_prompt,
    invoke,
    lineage,
    mounts_for,
    native,
    native_process_limit,
    parse,
    patterns,
    qualify_trainer,
    route,
    wire,
    write,
)


def independent(lang, boards):
    with tempfile.TemporaryDirectory() as work:
        script = HERE / (
            "reference_wire.py" if lang == "Wireworld" else "reference_circute.cjs"
        )
        root = PINS["wire"][4] if lang == "Wireworld" else CAT / "Circute"
        mounts = mounts_for(Path(work), {}) + [
            "--ro-bind",
            str(root),
            "/src",
            "--ro-bind",
            str(script),
            "/" + script.name,
        ]
        cmd = (
            ["/usr/bin/python3", "-B", "/" + script.name]
            if lang == "Wireworld"
            else ["/usr/bin/node", "--single-threaded", "/" + script.name]
        )
        status, stdout, stderr, _ = invoke(
            mounts,
            cmd,
            cwd="/work",
            stdin=wire(boards).encode(),
            seconds=20,
            memory_mb=1792,
            process_limit=native_process_limit(),
            env={"PYTHONPATH": "/src", "UV_THREADPOOL_SIZE": "1"},
        )
        if status or stderr or any(Path(work).iterdir()):
            raise ValueError(f"{lang} native reference failed {stderr.decode()[-350:]}")
        return json.loads(stdout)


def main():
    bank = json.loads((OUT / "artifacts.json").read_bytes())
    jobs = [
        c
        for c in patterns()
        if c["language"] == "Wireworld" and c["input"]["generations"] == 1
    ]
    out = OUT / "crossplay"
    out.mkdir(exist_ok=True)
    truth = {}
    for lang in ("Wireworld", "Circute"):
        ref = independent(lang, [c["program"] for c in jobs])
        key, source = SPECS[lang]
        bound = bank[lang]["pseudo"]
        vm = {"format": "lm.pseudo/1", "ir": parse(bound["text"])}
        for i, c in enumerate(jobs):
            queries = [
                {
                    **c,
                    "spec": blob(key, source),
                    "input": {"guess": False, "generations": ticks},
                }
                for ticks in (1, 2)
            ]
            first, second = native(queries)
            assert [first, second] == ref[i] and route(vm, queries) == [
                {"value": first},
                {"value": second},
            ]
            truth[(i, lang)] = [first, second]
    train, dev, oracles = [], [], []
    for i, c in enumerate(jobs):
        for lang, other in (("Wireworld", "Circute"), ("Circute", "Wireworld")):
            first, second = truth[(i, lang)]
            if second == truth[(i, other)][1]:
                continue
            bound = bank[lang]["pseudo"]
            binding = {
                "artifact": bound,
                "guest": {
                    "program": c["program"],
                    "input": {"guess": False, "generations": 2},
                },
            }
            verify = {"kind": "neural_guest_apply", "expected_json": wire(second)}
            row = {
                "id": "cellular/crossplay/" + lang + "/" + Path(c["source_path"]).stem,
                "split": c["split"],
                **lineage(c["key"]),
                "provenance": [
                    lineage("ALPACA"),
                    lineage(SPECS[lang][0]),
                    lineage("wire" if lang == "Wireworld" else "Circute"),
                ],
                "language": lang,
                "guest_language": lang,
                "task_mode": "neural_guest_apply",
                "family": lang,
                "track": "artifact_contrast",
                "source_path": c["source_path"],
                "source_sha256": digest(c["program"].encode()),
                "guest_execution": binding,
                "messages": [{"role": "user", "content": guest_prompt(binding)}],
            }
            test = {**row, "verifier": verify}
            assert dispatch_unified_verifier(test, wire(second))["passed"]
            assert not dispatch_unified_verifier(test, wire(truth[(i, other)][1]))[
                "passed"
            ]
            if c["split"] == "train":
                row["verifier"] = verify
                row["mechanistic_trace"] = (
                    "Independently replayed world after one synchronous generation:\n"
                    + wire(first)
                )
                row["messages"].append(
                    {"role": "assistant", "content": wire(second), "train": True}
                )
                train.append(row)
            else:
                dev.append(row)
                oracles.append({"id": row["id"], "expected_json": wire(second)})
    names = {
        split: dump(out / f"{split}.jsonl", rows)
        for split, rows in (("train", train), ("dev", dev), ("dev.private", oracles))
    }
    assert train and dev
    report = {
        "exports": names,
        "rows": len(train),
        "held_prompts": len(dev),
        "train_boards": len(train) // 2,
        "held_boards": len(dev) // 2,
        "native_routes": [
            "ALPACA",
            "yoob Circute JavaScript",
            "yackx Wireworld Python",
        ],
        "trainer": qualify_trainer(train),
    }
    write(out / "report.json", report)
    path = "cellular-guests/crossplay/train.jsonl"
    name = "native-cellular-cross-artifact-apply"
    write(
        out / "registry-entries.json",
        {
            "inventory_entry": {
                "id": name,
                "operator": "semantic_apply",
                "evidence": "native_reference",
                "path": "cellular-guests/crossplay/report.json",
                "rows": [path],
                "row_sha256": {path: ["exports", "train"]},
                "select": ["exports", "rows", "train_boards", "trainer", "native_routes"],
                "workload": "cross_artifact_stateful_execution",
            },
            "source": {
                "path": path,
                "inventory": name,
                "pool": "likelihood_rl_sources",
                "privileged_trace": True,
            },
        },
    )
    print(report)


if __name__ == "__main__":
    main()
