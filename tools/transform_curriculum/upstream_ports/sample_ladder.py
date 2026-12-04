"""Measure one-shot Go component reconstruction on the graduated native TOML port."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import sys
import tempfile

from curriculum import ENTRY, FLOAT_LINE, OUTPUT, ROOT, CONTRACT, problem, save
from tinker_multimodal.large_repo_env import format_tool_call
from tinker_multimodal.multi_env import create_interactive_env

sys.path.insert(0, str(ROOT / "tools/interpreter_encoder"))
from evaluate import sample_jobs

PLACEHOLDER = 'node["value"] = fmt.Sprintf("%g", number)'


def question(row, target, rung):
    if rung == "float-expression":
        context = target[ENTRY].replace(FLOAT_LINE, 'node["value"] = HOLE')
        return (
            "Complete the Go expression at HOLE. The available imports and in-scope variables are visible. "
            "Return the expression only. Its value must be the canonical 16-character lowercase hexadecimal encoding "
            "of the IEEE-754 binary64 bit pattern of the parsed finite number.\n"
            + context
        )
    src = row["verifier"]["workspace_files"]
    return (
        "Write one complete Go file main.go for this offline port of the following Python TOML decoder. "
        "Return Go source only. The supplied packages are imported with ./toml and ./toml/tag. "
        'Use toml.Decode(string, &decoded) and tag.Add("",decoded). '
        "Tables, []map[string]any arrays of tables, and []any may contain tagged leaves.\n"
        + CONTRACT
        + "\nPython adapter:\n"
        + src["main.py"]
        + "\nOriginal type conversion:\n"
        + src["burntsushi.py"]
    )


def grade(row, text, out):
    if len(text.encode()) > 16000 or not text:
        return {"passed": False, "reason": "invalid_size"}
    changes = (
        [
            {
                "file": "dst://main.go",
                "old": PLACEHOLDER,
                "new": 'node["value"] = ' + text,
            }
        ]
        if row["rung"] == "float-expression"
        else [{"file": "dst://main.go", "content": text}]
    )
    with (
        tempfile.TemporaryDirectory() as tmp,
        create_interactive_env(
            row, max_turns=4, artifact_dir=Path(tmp), repo_store=out / "artifacts"
        ) as env,
    ):
        res = env.step(format_tool_call("repo.edit", {"edits": changes})).tool_result
        if not res["ok"]:
            return {"passed": False, "reason": res["error"]}
        public = env.step(format_tool_call("repo.run_test", {})).tool_result
        if not public["passed"]:
            return {
                "passed": False,
                "public_passed": False,
                "reason": public["reason"],
                "public_diff": public.get("public_diff"),
            }
        final = env.step("Submit the complete target port.")
        return {
            "passed": final.passed,
            "public_passed": True,
            **{
                k: final.metrics[k]
                for k in ("verified_cases", "reason", "artifact")
                if k in final.metrics
            },
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out", type=Path, default=ROOT / "runs/translation-toml-one-shot"
    )
    parser.add_argument("--data", type=Path, default=OUTPUT)
    args = parser.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    row = json.loads((args.data / "row.json").read_bytes())
    target = json.loads((args.data / "target-reference.json").read_bytes())
    gate = json.loads(
        (ROOT / "runs/eval-v17-tier3c-final-canary-gate/canary_gate.json").read_bytes()
    )
    if not gate["passed"]:
        raise ValueError("unapproved baseline")
    tasks = {
        rung: problem(row, target, rung)[0] for rung in ("float-expression", "cli")
    }
    jobs = [
        (rung, question(row, target, rung), 512 if rung == "float-expression" else 4096)
        for rung in tasks
    ]

    def sample(arm):
        g = {**gate, "checkpoint": None} if arm == "base" else gate
        folder = out / arm
        folder.mkdir(exist_ok=True)

        def collect(batch, dest):
            dest.mkdir(exist_ok=True)
            protocol = hashlib.sha256(
                json.dumps([g["model"], g["checkpoint"], batch, 0.0, True]).encode()
            ).hexdigest()
            marker = dest / "protocol"
            if marker.exists() and marker.read_text() != protocol:
                raise ValueError("changed prompts or checkpoint")
            marker.write_text(protocol)
            path = dest / "samples.private.jsonl"
            partial = dest / "partial.private.jsonl"
            samples = {}
            for file in (partial, path):
                if file.exists():
                    samples.update(
                        {
                            r["job"]: r
                            for r in map(json.loads, file.read_text().splitlines())
                            if "text" in r
                        }
                    )
            missing = [j for j in batch if j[0] not in samples]
            if missing:
                samples.update(
                    sample_jobs(g, missing, partial, 0.0, visible_channel=True)
                )
            temp = path.with_suffix(".tmp")
            temp.write_text("".join(json.dumps(r) + "\n" for r in samples.values()))
            temp.replace(path)
            return samples

        def measure(task, prompt, sampled):
            if sampled["prompt_sha256"] != hashlib.sha256(prompt.encode()).hexdigest():
                raise ValueError("prompt mismatch")
            dependencies = [
                ROOT / "training/tinker_multimodal" / file
                for file in (
                    "large_repo_env.py",
                    "transform_env.py",
                    "transform_cli.py",
                    "repo_artifact.py",
                )
            ]
            key = hashlib.sha256(
                json.dumps(
                    [
                        tasks[task],
                        sampled,
                        [
                            hashlib.sha256(p.read_bytes()).hexdigest()
                            for p in [Path(__file__), *dependencies]
                        ],
                    ],
                    sort_keys=True,
                ).encode()
            ).hexdigest()
            cache = folder / (key + ".json")
            if cache.exists():
                return json.loads(cache.read_bytes())
            result = (
                grade(tasks[task], sampled["text"], folder)
                if sampled.get("stop_reason") == "stop"
                else {"passed": False, "reason": sampled.get("error", "incomplete")}
            )
            result.update(
                generated_tokens=sampled.get("tokens"),
                prompt_tokens=sampled["prompt_tokens"],
            )
            save(cache, result)
            return result

        samples = collect(jobs, folder)
        results = {name: measure(name, q, samples[name]) for name, q, _ in jobs}
        save(folder / "results.json", results)
        repairs = []
        for name, prompt, cap in jobs:
            first = results[name]
            if first.get("public_passed") is False and "text" in samples[name]:
                feedback = {
                    "reason": first["reason"],
                    "public_diff": first.get("public_diff"),
                }
                q = (
                    prompt
                    + "\nYour previous answer:\n"
                    + samples[name]["text"]
                    + "\nPublic verifier feedback:\n"
                    + json.dumps(feedback)
                    + "\nReturn a corrected complete answer in the original response format."
                )
                repairs.append((name, q, cap))
        if repairs:
            feedback_samples = collect(repairs, folder / "public-feedback")
            for name, q, _ in repairs:
                results[name]["public_feedback_retry"] = measure(
                    name, q, feedback_samples[name]
                )
        save(folder / "results.json", results)
        return results

    with ThreadPoolExecutor(max_workers=2) as pool:
        scores = dict(
            zip(("base", "gated"), pool.map(sample, ("base", "gated")), strict=True)
        )
    save(
        out / "report.json",
        {
            "checkpoint": gate["checkpoint"],
            "scores": scores,
            "scope": "two differently scaffolded tasks in one public upstream port",
        },
    )
    print(scores, flush=True)


if __name__ == "__main__":
    main()
