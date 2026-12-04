"""Reconstruct progressively larger pieces of the verified upstream TOML port through repository tools."""

import argparse
import hashlib
import json
from pathlib import Path
import tempfile

from toml_port import OUTPUT, ROOT, CONTRACT, save, sha
from tinker_multimodal.large_repo_env import format_tool_call
from tinker_multimodal.multi_env import create_interactive_env
from tinker_multimodal.repo_artifact import checkout

ENTRY = "main.go"
FLOAT_LINE = 'node["value"] = fmt.Sprintf("%016x", math.Float64bits(number))'


def problem(row, target, rung):
    starter = dict(target)
    if rung == "float-expression":
        # Retain a compilable target and the surrounding upstream adapter. It now emits a decimal spelling.
        # Imports and the typed parse path remain exercised by that real adapter.
        if target[ENTRY].count(FLOAT_LINE) != 1:
            raise ValueError("adapter selector no longer unique")
        starter[ENTRY] = target[ENTRY].replace(
            FLOAT_LINE, 'node["value"] = fmt.Sprintf("%g", number)'
        )
        repair = {ENTRY: (starter[ENTRY], target[ENTRY])}
    else:
        missing = {
            "cli": [ENTRY],
            "typed-output": [ENTRY, "toml/tag/add.go"],
            "parser": [ENTRY, "toml/tag/add.go", "toml/parse.go"],
            "lexer-and-parser": [
                ENTRY,
                "toml/tag/add.go",
                "toml/parse.go",
                "toml/lex.go",
            ],
            "whole": sorted(target),
        }[rung]
        repair = {p: (None, starter.pop(p)) for p in missing}
    base = {k: v for k, v in row.items() if k not in ("id", "prompt", "verifier")}
    v = {
        **row["verifier"],
        "target_starter_files": starter,
        "target_edit_files": sorted(repair),
    }
    prompt = (
        row["prompt"] + " Repair finite float canonicalization."
        if rung == "float-expression"
        else row["prompt"]
    )
    return {
        **base,
        "id": row["id"] + "/" + rung,
        "track": "graduated_repo_translation",
        "rung": rung,
        "prompt": prompt,
        "verifier": v,
    }, repair


def run(row, repair, out):
    with (
        tempfile.TemporaryDirectory() as tmp,
        create_interactive_env(
            row, max_turns=30, artifact_dir=Path(tmp), repo_store=out / "artifacts"
        ) as env,
    ):

        def tool(n, a):
            r = env.step(format_tool_call(n, a)).tool_result
            if not r["ok"]:
                raise ValueError(r["error"])
            return r

        sources = [
            {"path": "src://" + p, "mode": "file"} for p in ("main.py", "burntsushi.py")
        ]
        tool("repo.read", {"requests": sources})
        if row["rung"] == "float-expression":
            diff = tool("repo.run_test", {})
            if diff["passed"] or diff["reason"] != "semantic_mismatch":
                raise ValueError(
                    "public witnesses did not distinguish the initial result"
                )
            tool("repo.read", {"path": "dst://main.go", "mode": "file"})
            tool(
                "repo.edit",
                {
                    "edits": [
                        {
                            "file": "dst://main.go",
                            "old": 'node["value"] = fmt.Sprintf("%g", number)',
                            "new": FLOAT_LINE,
                        }
                    ]
                },
            )
        else:
            tool("repo.atlas", {"tree": "dst"})
            for file, (_, src) in repair.items():
                tool(
                    "repo.edit", {"edits": [{"file": "dst://" + file, "content": src}]}
                )
        if not tool("repo.run_test", {})["passed"]:
            raise ValueError("upstream port failed public cases")
        final = env.step("Publish the complete TOML port.")
        if not final.passed:
            raise ValueError(str(final.metrics))
        handle = final.metrics["artifact"]
        with checkout(out / "artifacts", handle["artifact_id"]) as (_, tree):
            for file, (_, src) in repair.items():
                if (tree / file).read_bytes() != src.encode():
                    raise ValueError("target bytes changed")
        replay = {
            "id": row["id"] + "/reference",
            "task_id": row["id"],
            "split": "train",
            "passed": True,
            "source": "upstream_target_reference",
            "artifact": handle,
            "messages": env.messages,
            **{
                k: row[k]
                for k in (
                    "oss_repo",
                    "oss_commit",
                    "target_oss_repo",
                    "target_oss_commit",
                    "rung",
                )
            },
        }
        return replay, {
            "artifact_id": handle["artifact_id"],
            "cases": final.metrics["verified_cases"],
            "target_files_supplied": len(row["verifier"]["target_starter_files"]),
            "editable_files": len(repair),
            "gold_changed_bytes": sum(
                len(b.encode()) if a is None else len(FLOAT_LINE.encode())
                for a, b in repair.values()
            ),
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=OUTPUT)
    parser.add_argument(
        "--out", type=Path, default=ROOT / "runs/translation-toml-ladder"
    )
    args = parser.parse_args()
    prototype = json.loads((args.data / "row.json").read_bytes())
    native = json.loads((args.data / "native.json").read_bytes())
    target = json.loads((args.data / "target-reference.json").read_bytes())
    if native["target_files"] != {p: sha(t.encode()) for p, t in target.items()}:
        raise ValueError("qualified target changed")
    if (
        len(prototype["verifier"]["public_cases"])
        + len(prototype["verifier"]["private_cases"])
        != native["qualified"]
    ):
        raise ValueError("native case count changed")
    args.out.mkdir(parents=True, exist_ok=True)
    successes = {}
    failures = {}
    tasks = []
    demos = []
    for rung in (
        "float-expression",
        "cli",
        "typed-output",
        "parser",
        "lexer-and-parser",
        "whole",
    ):
        try:
            row, repair = problem(prototype, target, rung)
            path = args.out / (rung + ".json")
            # Bind the recoverable record to the exact case/oracle, target and execution code.
            deps = [
                Path(__file__),
                ROOT / "training/tinker_multimodal/large_repo_env.py",
                ROOT / "training/tinker_multimodal/transform_env.py",
                ROOT / "training/tinker_multimodal/transform_cli.py",
            ]
            protocol = sha(
                json.dumps(
                    [row, native["target_files"], [sha(p.read_bytes()) for p in deps]],
                    sort_keys=True,
                ).encode()
            )
            cached = json.loads(path.read_bytes()) if path.exists() else {}
            if cached.get("protocol") == protocol and cached.get("sha256") == sha(
                json.dumps(cached.get("result"), sort_keys=True).encode()
            ):
                replay, receipt = cached["result"]
                with checkout(args.out / "artifacts", receipt["artifact_id"]):
                    pass
            else:
                replay, receipt = run(row, repair, args.out)
                result = [replay, receipt]
                save(
                    path,
                    {
                        "protocol": protocol,
                        "sha256": sha(json.dumps(result, sort_keys=True).encode()),
                        "result": result,
                    },
                )
            successes[rung] = receipt
            tasks.append(row)
            demos.append(replay)
            print(rung, receipt, flush=True)
        except (ValueError, TypeError, OSError, RuntimeError) as err:
            failures[rung] = str(err)
            print(rung, str(err)[:300], flush=True)
    for name, rows in [("train", tasks), ("reference-train", demos)]:
        path = args.out / (name + ".jsonl")
        tmp = path.with_suffix(".tmp")
        tmp.write_text("".join(json.dumps(r) + "\n" for r in rows))
        tmp.replace(path)
    save(
        args.out / "report.json",
        {"qualified": successes, "failures": failures, "native_pins": native["pins"]},
    )
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
