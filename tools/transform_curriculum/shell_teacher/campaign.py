"""Plan, initialize, and collect a bounded native writing campaign without sampling."""
import argparse
import fcntl
import gzip
from hashlib import sha256
import json
import os
from pathlib import Path
import tempfile

from evidence import pack, restore_members
from project import qualification
from record import ROOT, episode, save, teacher_task_text
from sample_shell import GUIDE, NEXT_GUIDANCE, PAGED_GUIDE, initial_prompt, record
from paged_prompt import RESPONSE_MARGIN
from writing_guidance import writing_guidance
from agent_teacher import sha, visible_prefix
from tinker_multimodal import repo_snapshot
from tinker_multimodal.writing_packet import install_prompt

HERE = Path(__file__).resolve().parent
INSTRUCTION = "Inspect the public fixtures and run public checks before submitting your target."
GATE = ROOT / "runs/eval-v17-tier3c-final-canary-gate/canary_gate.json"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def rows(path):
    return [read(path)] if path.suffix == ".json" else [json.loads(line) for line in path.read_bytes().splitlines() if line]


def write_rows(path, records):
    temp = path.with_suffix(".tmp")
    temp.write_text("".join(json.dumps(row, ensure_ascii=True, sort_keys=True) + "\n" for row in records))
    temp.replace(path)


def with_public(row):
    from copy import deepcopy
    row = deepcopy(row)
    row["verifier"]["expose_public_cli_worlds"] = True
    return row


def checks(row, renderer, plan, directory, *, public_after_write=True):
    verifier = row["verifier"]
    source_files = verifier.get("workspace_files", {})
    source_bytes = sum(len(text.encode()) for text in source_files.values() if isinstance(text, str))
    archive = bool(verifier.get("workspace_tar_gz") or verifier.get("target_starter_tar_gz"))
    band = ("archive" if archive else "small" if source_bytes <= 16_384 else
            "medium" if source_bytes <= 65_536 else "large")
    result = {"source_bytes_inline": source_bytes, "source_files_inline": len(source_files), "band": band,
              "archive": archive, "route": "paged", "one_shot_prompt_tokens": None}
    public = with_public(row)
    prefix_tokens = len(visible_prefix(renderer, 0))

    def count_tokens(messages):
        return int(renderer.build_generation_prompt(messages, effort=0).length) + prefix_tokens

    with episode(public, directory) as env:
        guidance = "\n" + writing_guidance(row) if public_after_write else ""
        text, mode = teacher_task_text(env, public, INSTRUCTION)
        _, shell_tokens, mode = initial_prompt(GUIDE + guidance, text, mode, count_tokens,
                                              context=plan["shell_context"], response_tokens=plan["generated_tokens"])
        paged_text, _ = teacher_task_text(env, public, INSTRUCTION, paged=True)
        paged_tokens = count_tokens([{"role": "user", "content": PAGED_GUIDE + guidance + NEXT_GUIDANCE + "\n" + paged_text}])
        result.update(shell_prompt_tokens=shell_tokens, shell_teacher_source_context=mode,
                      paged_shell_prompt_tokens=paged_tokens)
        if archive:
            return result | {"reason": "archive_requires_paging"}
        if not source_files or any(not isinstance(text, str) for text in source_files.values()):
            return result | {"reason": "non_inline_context_requires_paging"}
        install_prompt(env, public, "one_shot")
        env.messages[0]["content"] += "\n" + INSTRUCTION
        prompt_tokens = renderer.build_generation_prompt(env.messages, effort=0).length
    fit = int(prompt_tokens) + plan["reserved_one_shot_answer_tokens"] + RESPONSE_MARGIN <= plan["one_shot_context"]
    shell_fit = mode == "inline" and shell_tokens + plan["generated_tokens"] + RESPONSE_MARGIN <= plan["shell_context"]
    return result | {"one_shot_prompt_tokens": int(prompt_tokens),
                     "route": "ordinary_shell" if fit and shell_fit else "paged",
                     "reason": "complete_prompt_with_answer_reserve" if fit and shell_fit else "context_budget_requires_paging"}


def prepare(config, out, *, public_after_write=True):
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    from tinker_cookbook import model_info, renderers, tokenizer_utils

    plan = read(config)
    gate = read(GATE)
    model = gate["model"]
    renderer_name = model_info.get_recommended_renderer_name(model)
    renderer = renderers.get_renderer(renderer_name, tokenizer_utils.get_tokenizer(model))
    qualified, failures, sources = [], [], []
    seen = set()
    with tempfile.TemporaryDirectory() as work:
        for group in plan["source_groups"]:
            path, evidence = (ROOT / group[k] for k in ("rows", "evidence"))
            source = {**group, "rows_sha256": digest(path), "evidence_sha256": digest(evidence)}
            sources.append(source)
            allowed = ({ref["task_id"] for ref in rows(evidence) if ref.get("passed")}
                       if group.get("match_task_id") else None)
            for row in rows(path):
                task = row["id"]
                if task in seen or task not in group.get("task_ids", [task]):
                    continue
                verifier = row.get("verifier", {})
                if row["split"] != "train" or verifier.get("kind") != "repo_transform_cli":
                    continue
                if allowed is not None and task not in allowed:
                    continue
                if not verifier.get("public_cases") or not verifier.get("private_cases"):
                    failures.append({"task": task, "reason": "no public/private native comparison"})
                    continue
                seen.add(task)
                try:
                    receipt = checks(row, renderer, plan, Path(work), public_after_write=public_after_write)
                except Exception as exc:
                    failures.append({"task": task, "reason": str(exc)[:500]})
                    continue
                qualified.append(({**receipt, "task": task, "repo": row["oss_repo"],
                                   "domain": row.get("domain") or group["domain"],
                                   "language": row["language"], "source": group["rows"]}, row))
    chosen = []
    remaining = list(qualified)
    covered = {repo.removeprefix("https://github.com/").lower() for repo in plan["existing_shell_repositories"]}
    for route in ("ordinary_shell", "paged"):
        members = [x for x in remaining if x[0]["route"] == route]
        if members:
            selected = min(members, key=lambda x: (x[0]["repo"].removeprefix("https://github.com/").lower() in covered, x[0]["task"]))
            chosen.append(selected)
            remaining.remove(selected)
    while remaining and len(chosen) < plan["max_selected"]:
        def rank(candidate):
            item = candidate[0]
            ordinary = sum(x[0]["route"] == "ordinary_shell" for x in chosen)
            prefer = "ordinary_shell" if ordinary < plan["ordinary_shell_target"] else "paged"
            return (item["route"] != prefer, sum(x[0]["repo"] == item["repo"] for x in chosen),
                    item["repo"].removeprefix("https://github.com/").lower() in covered,
                    sum(x[0]["domain"] == item["domain"] for x in chosen),
                    sum(x[0]["band"] == item["band"] for x in chosen),
                    sum(x[0]["language"] == item["language"] for x in chosen), item["task"])
        best = min(remaining, key=rank)
        chosen.append(best)
        remaining.remove(best)
    jobs = []
    for item, _ in chosen:
        jobs.append(item | {"key": sha256(item["task"].encode()).hexdigest()[:20]})
    row_path = out / "candidates.jsonl"
    write_rows(row_path, [row for _, row in chosen])
    manifest = {"model": model, "renderer": renderer_name, "depth": plan["turns"],
                "sampler": gate["checkpoint"], "gate_sha256": digest(GATE),
                "source_config_sha256": digest(config), "candidate_rows_sha256": digest(row_path),
                "generated_tokens": plan["generated_tokens"], "instruction": INSTRUCTION,
                "one_shot_context": plan["one_shot_context"],
                "reserved_one_shot_answer_tokens": plan["reserved_one_shot_answer_tokens"],
                "public_after_write": public_after_write,
                "source_groups": sources, "candidates": [item for item, _ in qualified],
                "selection": jobs, "skipped": failures}
    save(out / "manifest.json", manifest)
    return manifest


def run_campaign(out, action, *, paged_shell=False):
    manifest = read(out / "manifest.json")
    path = out / "candidates.jsonl"
    if digest(path) != manifest["candidate_rows_sha256"]:
        raise ValueError("the candidate row file changed")
    candidate_rows = {row["id"]: row for row in rows(path)}
    result = []
    attempted = 0
    for job in manifest["selection"]:
        session = out / "sessions" / job["key"]
        shell_route = job["route"] == "ordinary_shell" or paged_shell
        is_paged_shell = shell_route and job["route"] == "paged"
        started = any(session.glob("model-*.private.json")) or any((session / "samples").glob("*.private.json"))
        if not started and shell_route:
            try:
                started = bool(read(session / "state.json")["events"])
            except (OSError, ValueError, KeyError):
                pass
        attempted += int(started or (session / "result.json").exists() or (session / "teacher-result.json").exists())
        try:
            if not shell_route:
                paged = HERE.parent / "agent_teacher.py"
                command = [str(paged), "--rows", str(path), "--id", job["task"], "--output", str(session),
                           "--checkpoint", manifest["sampler"], "--turns", str(manifest["depth"]), "--generated-tokens", str(manifest["generated_tokens"])]
                state = "awaiting_paged_learner"
            else:
                command = [str(HERE / "sample_shell.py"), "--rows", str(path), "--task", job["task"],
                           "--session", str(session), "--instruction", manifest["instruction"],
                           "--turns", str(manifest["depth"]), "--tokens", str(manifest["generated_tokens"]),
                           "--checkpoint", manifest["sampler"], "--expose-public-worlds"]
                feedback_mode = "--public-after-write" if manifest.get("public_after_write", False) else "--no-public-after-write"
                command.append(feedback_mode)
                if is_paged_shell:
                    command.append("--paged-writing-context")
                if action == "init" and not (session / "state.json").exists():
                    outcome = record(session, "init", "--rows", str(path), "--task", job["task"],
                                     "--paged-writing-context" if is_paged_shell else "--complete-writing-context",
                                     "--expose-public-worlds", feedback_mode,
                                     "--instruction", manifest["instruction"])
                    if outcome.returncode:
                        raise ValueError(outcome.stderr.decode(errors="replace")[-800:])
                state = "initialized" if (session / "state.json").exists() else "awaiting_shell"
            marker = session / "result.json"
            if marker.exists():
                verdict = read(marker)
                state = "accepted" if verdict["passed"] else "rejected"
                if verdict["passed"]:
                    export = session / "train.jsonl"
                    views = rows(export)
                    if not views or not all(v["passed"] and v["split"] == "train" for v in views):
                        raise ValueError("no verified train views found")
                    archive = out / "qualified" / job["key"]
                    archive.mkdir(parents=True, exist_ok=True)
                    if shell_route:
                        original = with_public(candidate_rows[job["task"]])
                        original["parent_task_id"] = original["id"]
                        original["id"] += "/public-fixtures"
                        if read(session / "row.private.json") != original:
                            raise ValueError("the sealed shell session used a different task row")
                        if digest(export) != verdict["train_sha256"]:
                            raise ValueError("the sealed view digest changed")
                        if is_paged_shell:
                            if verdict.get("source_context") != "paged" or not verdict.get("projected_source_pages"):
                                raise ValueError("paged shell submission requires verified source navigation")
                            if len(views) != verdict["views"] or any(
                                v["view"] != "incremental" or v.get("source_context") != "paged"
                                or v["task_id"] != original["id"] or v["artifact"] != verdict["artifact"]
                                for v in views
                            ):
                                raise ValueError("paged shell views do not match the verified incremental submission")
                        shell_archive = archive / "shell.json.gz"
                        staged_archive = archive / "shell.json.gz.tmp"
                        pack(session, staged_archive)
                        staged_archive.replace(shell_archive)
                    else:
                        protocol = read(session / "protocol.json")
                        if protocol["row_sha256"] != sha(candidate_rows[job["task"]]) or protocol["sampler"] != manifest["sampler"]:
                            raise ValueError("the paged submission used another row or sampler")
                        if verdict["verified_distillation_rows"] != len(views) or not verdict["submitted_final"]:
                            raise ValueError("paged views are not bound to a verified final submission")
                        if any(v["task_id"] != job["task"] or v["artifact"] != verdict["candidate_artifact"] for v in views):
                            raise ValueError("paged views have a different task or artifact")
                    write_rows(archive / "train.jsonl", views)
            elif (session / "teacher-result.json").exists():
                if read(session / "teacher-result.json")["passed"]:
                    raise ValueError("the sampler claims success without a sealed recorder result")
                state = "rejected"
            elif shell_route and (session / "state.json").exists() and read(session / "state.json")["events"]:
                state = "in_progress"
            elif not shell_route and (session / "state.json").exists():
                state = "in_progress"
            result.append({"task": job["task"], "state": state, "optional_paid_command_args": command})
        except Exception as exc:
            result.append({"task": job["task"], "state": "error", "reason": str(exc)[:800]})
    statuses = [job["state"] for job in result]
    report = {"accepted": statuses.count("accepted"), "attempted": attempted,
              "failed": statuses.count("error"), "jobs": result, "calls_made_by_launcher": 0}
    save(out / "status.json", report)
    return report


def replay(out):
    evidence = HERE.parent / "mustache"
    archive = evidence / "blind-teacher.json.gz"
    bundle = json.loads(gzip.decompress(archive.read_bytes()))
    known = read(evidence / "blind-observed.json")
    if digest(archive) != known["archive_sha256"]:
        raise ValueError("the existing native archive bytes changed")
    train, state = bundle["row"], bundle["state"]
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        restore_members(root, bundle)
        with episode(train, root) as env:
            (env._require_ws() / "src").rename(root / "src")
        if repo_snapshot.snapshot(root / "src") != state["source"]:
            raise ValueError("replay source tree changed")
        receipt, views = qualification(root, train, state)
    export = out / "replay-views.jsonl"
    write_rows(export, views)
    if not receipt["passed"] or receipt["artifact"] != known["replay"]["artifact"] or digest(export) != bundle["training_sha256"]:
        raise ValueError("the existing native teacher did not reproduce")
    report = {"archive_sha256": digest(archive), "qualified_views": len(views), "export_sha256": digest(export),
              "artifact": receipt["artifact"], "calls_made_by_launcher": 0, "fresh_attempts": 0}
    save(out / "replay.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "init", "collect", "replay"))
    parser.add_argument("--out", type=Path, default=ROOT / "runs/shell-teacher-campaign-final")
    parser.add_argument("--config", type=Path, default=HERE / "campaign-sources.json")
    parser.add_argument("--no-public-after-write", action="store_true",
                        help="Prepare a matched campaign with manual public checks.")
    parser.add_argument("--paged-shell", action="store_true",
                        help="Use the ordinary shell recorder with paged navigation for oversized jobs.")
    args = parser.parse_args()
    if args.no_public_after_write and args.action != "prepare":
        parser.error("set the feedback mode during prepare; later actions use the manifest")
    args.out.mkdir(exist_ok=True, parents=True)
    with (args.out / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.action == "prepare":
            if (args.out / "manifest.json").exists():
                parser.error("this campaign is frozen; choose a fresh --out")
            report = prepare(args.config, args.out, public_after_write=not args.no_public_after_write)
        elif args.action == "replay":
            report = replay(args.out)
        else:
            report = run_campaign(args.out, args.action, paged_shell=args.paged_shell)
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
