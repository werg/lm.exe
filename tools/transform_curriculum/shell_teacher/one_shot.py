"""One inference sample from a frozen checkpoint, followed by native grading."""
from __future__ import annotations

import fcntl
import json
import os
from pathlib import Path
import sys

from record import ROOT, episode

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agent_teacher import prompt_for, sample_turn, save, sha, visible_prefix
from project import checked_call
from tinker_js.spec_to_exec import _read_tinker_api_key
from tinker_multimodal.large_repo_env import parse_tool_call
from tinker_multimodal.transform_cli import compiler_mounts, go_toolchain, invoke

TASK = "bulk-ports/csv/ruby-csv-to-go"
INSTRUCTION = (
    "Implement the Go CLI entry main.go and the CSV decoder in separate .go files, "
    "both used by the build. Preserve the upstream LICENSE in the target."
)
CAP = 2400
SEED = 17
EFFORT = 0.0


def structure(env):
    workspace = env._require_ws()
    dst = workspace / "dst"
    license_path = dst / "LICENSE"
    license_exact = license_path.is_file() and license_path.read_bytes() == (
        workspace / "src" / "LICENSE"
    ).read_bytes()
    mounts, settings = go_toolchain()
    mounts += compiler_mounts() + ["--ro-bind", str(dst), "/target"]
    status, stdout, _, _ = invoke(mounts, ["/tool/go/bin/go", "list", "-json", "."], cwd="/target",
                                  env=settings, seconds=30, memory_mb=3072)
    build_files = json.loads(stdout).get("GoFiles", []) if status == 0 else []
    return {
        "submitted_go_files": sorted(p.relative_to(dst).as_posix() for p in dst.rglob("*.go")),
        "go_list_exit": status,
        "go_build_files": sorted(build_files),
        "two_go_build_files": "main.go" in build_files and len(build_files) >= 2,
        "exact_upstream_license": license_exact,
    }


def main():
    import tinker
    from tinker_cookbook import model_info, renderers, tokenizer_utils

    out = ROOT / "runs/multifile-one-shot-checkpoint"
    out.mkdir(parents=True, exist_ok=True)
    with (ROOT / "runs/bulk-ports/curriculum/train.jsonl").open() as fp:
        row, = [r for r in map(json.loads, fp) if r["id"] == TASK]
    row["prompt"] += "\n" + INSTRUCTION
    if row["id"] != TASK or row["source_entry"] != "main.rb":
        raise ValueError("Unexpected frozen workload")
    gate = json.loads((ROOT / "runs/eval-v17-tier3c-final-canary-gate/canary_gate.json").read_text())
    if not gate["passed"]:
        raise ValueError("Missing passing Tier3C control")
    model = gate["model"]
    renderer = renderers.get_renderer(model_info.get_recommended_renderer_name(model), tokenizer_utils.get_tokenizer(model))
    prefix = visible_prefix(renderer, EFFORT)
    with (out / "pilot.lock").open("a") as lock, episode(row, out) as env:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        source = checked_call(env, "repo.read", {"path": "src://main.rb", "mode": "file"})
        original = env.messages[0]["content"]
        prompt_text = (
            original + "\n" + INSTRUCTION
            + '\nReturn a single final JSON object {"edits":[...]} specifying every changed file. '
            + "Do not call tools or include prose.\nSource entry view: "
            + json.dumps(source, ensure_ascii=False)
        )
        env.messages[:] = [{"role": "user", "content": prompt_text}]
        prompt = prompt_for(renderer, env, EFFORT, prefix)
        protocol = {
            "task": TASK, "row_sha256": sha(row), "model": model, "checkpoint": gate["checkpoint"],
            "source_entry": "main.rb", "source_page_sha256": sha(source),
            "prompt_sha256": sha(prompt.to_ints()), "prompt_tokens": int(prompt.length),
            "cap": CAP, "seed": SEED, "effort": EFFORT, "requests": 1,
            "public_batches": len(env.public_cases), "private_batches": len(env.private_cases),
        }
        marker = out / "protocol.json"
        report_path = out / "report.json"
        if marker.exists():
            if json.loads(marker.read_text()) == protocol and report_path.exists():
                print(report_path.read_text())
                return
            raise RuntimeError("One request already reserved; refusing to sample again")
        api_key = _read_tinker_api_key()
        if not api_key:
            raise RuntimeError("Missing Tinker authentication")
        os.environ["TINKER_API_KEY"] = api_key
        sampler = tinker.ServiceClient().create_sampling_client(model_path=gate["checkpoint"]).result(timeout=90)
        save(marker, protocol)
        sample = sample_turn(sampler, renderer, prompt, CAP, prefix, SEED)
        save(out / "sample.private.json", sample)
        try:
            edits = json.loads(sample["visible"])
        except ValueError:
            edits = None
        strict_json = isinstance(edits, dict) and set(edits) == {"edits"} and isinstance(edits["edits"], list)
        try:
            tool = parse_tool_call(sample["visible"])
        except ValueError:
            tool = None
        complete = sample["stop_reason"] not in {"length", "max_tokens", "max_length"}
        grade = {}
        if complete and strict_json:
            result = env.step(sample["visible"])
            grade = result.metrics
        files = structure(env)
        report = {
            **protocol,
            "response_sha256": sha(sample["visible"]),
            "generated_tokens": sample["tokens"], "stop_reason": sample["stop_reason"],
            "elapsed_seconds": sample["elapsed_seconds"], "complete": complete,
            "single_final_json_edits": strict_json, "edits": len(edits["edits"]) if strict_json else 0,
            "unexecuted_tool_call": tool[0] if tool else None,
            "public_fixtures": sum(len(case.get("lineage", [])) for case in env.public_cases),
            "private_fixtures": sum(len(case.get("lineage", [])) for case in env.private_cases),
            "semantic_pass": bool(grade.get("passed")),
            "native_graded": bool(grade.get("submitted_final")),
            "native_reason": grade.get("reason"),
            "candidate_sha256": grade.get("candidate_sha256"),
            **files,
        }
        report["structural_pass"] = files["two_go_build_files"] and files["exact_upstream_license"]
        save(report_path, report)
        print(report_path.read_text())


if __name__ == "__main__":
    main()
