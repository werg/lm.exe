"""Orchestrate one checkpoint-bound specialist alternation or an offline rehearsal."""
from argparse import ArgumentParser
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

from alternating import HEX, ROOT, digest, file_digest, initial, rows, sampler, validate_public, write
from alternating_crossplay import frozen_sampler
from handoff import load_task, save_rows
from tinker_js.stage17b_unified_rl import _pinned_source_digest


HERE = Path(__file__).resolve().parent
TRAINER = [sys.executable, "-m", "tinker_js.stage17b_unified_rl"]
POOLS = ("bridge_sources", "single_turn_sources", "visual_loop_sources", "likelihood_rl_sources", "replay_sources")
PAIR_POOLS = ("likelihood_rl_sources", "replay_sources")


def pinned(reference):
    path = (ROOT / reference["path"]).resolve()
    sha = reference["sha256"]
    if not HEX.fullmatch(sha) or file_digest(path) != sha:
        raise ValueError(f"{path}: immutable input digest mismatch")
    return path


def read(path):
    return json.loads(path.read_bytes())


def original_source(entry):
    return pinned({"path": entry["path"], "sha256": entry["sha256"]})


def previous_sampler(checkpoint):
    result = frozen_sampler(checkpoint)
    if not result.startswith("tinker://"):
        raise ValueError("the previous specialist must name frozen sampler weights")
    return result


def pair(weights, sampling):
    if initial(weights) is None or previous_sampler(sampling).replace("/sampler_weights/", "/weights/") != weights:
        raise ValueError("training and sampler checkpoint IDs are from different saves")


def load_phase(spec, role, model):
    phase = spec[role]
    config_path = pinned(phase["config"])
    config = read(config_path)
    if config["model"] != model or config.get("operator_course_specialist"):
        raise ValueError(f"{role}: expected an explicit, same-model frozen config")
    pair(config.get("initial_checkpoint"), phase["previous_sampler"])
    frozen_sampler(phase["anchor_sampler"])
    if (phase["anchor_sampler"] == phase["previous_sampler"] or
            phase["anchor_sampler"].startswith("base:") and phase["anchor_sampler"] != "base:" + model):
        raise ValueError(f"{role}: use an independent same-model cross-play anchor")
    for option in ("rl_steps", "likelihood_rl_tasks_per_step", "replay_every_n_steps", "replay_batch_size"):
        if type(config.get(option)) is not int or config[option] < 1:
            raise ValueError(f"{role}: freeze a positive {option}")
    for pool in PAIR_POOLS:
        items = config.get(pool, [])
        if len(items) != 1:
            raise ValueError(f"{role}: expected one alternating source in {pool}")
        names = config.get("specialist_teacher_checkpoints", {})
        sampler(names["source:" + items[0]["name"]])
    for pool in POOLS:
        for entry in config.get(pool, []):
            path = original_source(entry)
            if pool in PAIR_POOLS:
                validate_public(rows(path), role)
            elif any(row.get("split") != "train" for row in rows(path)):
                raise ValueError(f"{role}: non-training row in {pool}")
    if role == "executor" and (any(config.get(pool) for pool in set(POOLS) - set(PAIR_POOLS)) or
                               any(config.get(key, 0) for key in ("bridge_tasks_per_step", "single_tasks_per_step",
                                                                  "vloop_tasks_per_step", "num_every_n_steps"))):
        raise ValueError("executor config must use only artifact-bound SFT and OPSD")
    return config


def prior_stage(snapshot, model):
    summary_path, state_path = pinned(snapshot["summary"]), pinned(snapshot["state"])
    summary, state = read(summary_path), read(state_path)
    training, sampling = summary["training_checkpoint"], summary["sampler_checkpoint"]
    pair(training, sampling)
    if (summary["model"] != model or state.get("completed") is not True
            or state["completed_step"] != summary["rl_steps"]
            or state["initial_checkpoint"] != summary["initial_checkpoint"]
            or state["recovery_training_checkpoint"] != training
            or state["recovery_sampler_checkpoint"] != sampling):
        raise ValueError("rehearsal needs a consistent completed prior Stage17 checkpoint")
    return {"training_checkpoint": training, "sampler_checkpoint": sampling,
            "model": model, "steps": state["completed_step"],
            "summary_sha256": file_digest(summary_path), "state_sha256": file_digest(state_path)}


def invoke_child(command, log, lock, *, offline=False):
    env = {**os.environ, "PYTHONPATH": str(ROOT / "training"), "OMP_NUM_THREADS": "1",
           "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    if offline:
        env.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    with log.open("ab") as output, log.with_suffix(log.suffix + ".stderr").open("ab") as diagnostic:
        child = subprocess.run(command, cwd=ROOT, env=env, stdout=output, stderr=diagnostic,
                               pass_fds=(lock,))
    if child.returncode:
        raise ValueError(f"{command[1]} exited {child.returncode}; see {log}")


def completed_phase(config, out):
    state_path = out / "state.json"
    if not state_path.exists():
        return None
    state = read(state_path)
    pinned_digest = _pinned_source_digest(SimpleNamespace(**{pool: config.get(pool, ()) for pool in POOLS}))
    if (not pinned_digest or state.get("pinned_source_digest") != pinned_digest or
            state.get("initial_checkpoint") != config["initial_checkpoint"]):
        raise ValueError("trainer recovery state does not belong to this immutable phase")
    step = state["completed_step"]
    if type(step) is not int or not 1 <= step <= config["rl_steps"]:
        raise ValueError("invalid trainer recovery step")
    weights, sampling = state["recovery_training_checkpoint"], state["recovery_sampler_checkpoint"]
    pair(weights, sampling)
    if state.get("completed") is not True:
        if step >= config["rl_steps"]:
            raise ValueError("trainer reached the target step without a completed checkpoint")
        return None
    if step != config["rl_steps"] or weights == config["initial_checkpoint"]:
        raise ValueError("trainer completion does not identify a new final checkpoint")
    receipt = {"training_checkpoint": weights, "sampler_checkpoint": sampling, "step": step,
               "pinned_source_digest": pinned_digest, "state_sha256": file_digest(state_path)}
    summary_path = out / "summary.json"
    if summary_path.exists():
        summary = read(summary_path)
        expected = {"training_checkpoint": weights, "sampler_checkpoint": sampling, "rl_steps": step,
                    "pinned_source_digest": pinned_digest, "initial_checkpoint": config["initial_checkpoint"],
                    "model": config["model"]}
        if any(summary.get(key) != value for key, value in expected.items()):
            raise ValueError("trainer summary and completed checkpoint state disagree")
    return receipt


def train_phase(role, raw, out, lock, execute):
    config = dict(raw)
    run = out / (role + "-run")
    config["output_dir"] = str(run)
    config.setdefault("checkpoint_every", 1)
    cfg = out / (role + ".json")
    write(cfg, config)
    config_sha = file_digest(cfg)
    if not execute:
        receipt = out / (role + "-dry-run.json")
        if not receipt.exists():
            log = out / (role + "-dry-run.log")
            # A failed dry run keeps its diagnostic log. A new attempt has a
            # separate log so the successful JSON result stays parseable.
            if log.exists():
                index = len(list(out.glob(role + "-dry-run-attempt-*.log")))
                log.rename(out / f"{role}-dry-run-attempt-{index}.log")
            invoke_child([*TRAINER, "--config", str(cfg), "--dry-run"], log, lock, offline=True)
            result = read(log)
            if not (result["mode"] == "dry_run" and result["checked_replay"] and result["checked_likelihood"]):
                raise ValueError(f"{role}: Stage17 did not verify both SFT and OPSD")
            write(receipt, {"config_sha256": config_sha, **result})
        saved = read(receipt)
        if saved["config_sha256"] != config_sha:
            raise ValueError("dry-run digest changed")
        return saved
    saved = completed_phase(config, run)
    if saved is None:
        invoke_child([*TRAINER, "--config", str(cfg), "--resume"], out / (role + "-train.log"), lock)
        saved = completed_phase(config, run)
    if saved is None:
        raise ValueError(f"{role}: trainer exited without a completed checkpoint")
    write(out / (role + "-checkpoint.json"), {"config_sha256": config_sha, **saved})
    return saved


def stage_producer(job, out, tasks, holdout, checkpoint, lock, *, execute, retry):
    attempts = sorted(out.glob("attempt-*"))
    dest = attempts[-1] if attempts else out / "attempt-0000"
    if ((dest / "rejected.json").exists() or (dest / "failed.json").exists()) and not (dest / "report.json").exists():
        if not retry:
            return None
        dest = out / f"attempt-{len(attempts):04d}"
    dest.mkdir(parents=True, exist_ok=True)
    job_checkpoint = checkpoint
    if not execute:
        capture = job["capture"]
        request, response = pinned(capture["request"]), pinned(capture["sample"])
        request_bytes = read(request)
        job_checkpoint = frozen_sampler(request_bytes["checkpoint"])
        write(dest / "request.json", request_bytes)
        write(dest / "sample.private.json", read(response))
    if not (dest / "report.json").exists():
        command = [sys.executable, str(HERE / "handoff.py"), "--tasks", str(tasks), "--holdout", str(holdout),
                   "--task", job["id"], "--model", job["model"], "--checkpoint", job_checkpoint,
                   "--max-output", str(job["max_output"]), "--sample-form", job["form"], "--out", str(dest)]
        if execute:
            command.append("--sample")
        try:
            invoke_child(command, dest / "handoff.log", lock, offline=not execute)
        except ValueError as error:
            write(dest / "failed.json", {"failed": True, "reason": str(error)})
            return None
    result = read(dest / "report.json")
    if (result["binding"]["task_file_sha256"] != file_digest(tasks) or
            result["binding"]["held_sha256"] != file_digest(holdout) or
            result["binding"]["task_sha256"] != job["task_sha256"] or
            result["binding"]["source_sha256"] != job["source_sha256"] or
            result["producer"]["checkpoint"] != job_checkpoint or result["producer"]["model"] != job["model"] or
            result["producer"]["form"] != job["form"] or
            not result["native_repeat_and_vm_verified"] or result["producer"]["scope"] != "full_package_sample"):
        raise ValueError("handoff receipt differs from the frozen producer contract")
    request = read(dest / "request.json")
    capture = read(dest / "sample.private.json")
    producer = result["producer"]
    if (request["checkpoint"] != job_checkpoint or digest(request) != producer["request_sha256"]
            or capture["request_sha256"] != producer["request_sha256"]
            or digest(capture["reply"]) != producer["response_sha256"]
            or capture["response_sha256"] != producer["response_sha256"]):
        raise ValueError("published producer no longer binds the exact sampler request and reply")
    if result["exports"].keys() != {"encoder", "executor"}:
        raise ValueError("handoff receipt must publish the two paired roles")
    for role, sha in result["exports"].items():
        if file_digest(dest / f"{role}.jsonl") != sha:
            raise ValueError("handoff row digest changed")
    return dest, result


def bind_executor(config, out, inputs, min_artifacts):
    artifacts, handoffs, executor_rows = set(), [], []
    for path, report in inputs:
        if report["producer"]["reference_ir_equal"]:
            continue
        if report["artifact_sha256"] in artifacts:
            continue
        artifacts.add(report["artifact_sha256"])
        handoffs.append({"path": str(path), "sha256": file_digest(path / "report.json"),
                         "artifact_sha256": report["artifact_sha256"], "producer": report["producer"]})
        encoder, executor = rows(path / "encoder.jsonl"), rows(path / "executor.jsonl")
        if validate_public(encoder, "encoder") != validate_public(executor, "executor"):
            raise ValueError("published producer and executor rows lost their exact native pairing")
        executor_rows.extend(executor)
    if len(artifacts) < min_artifacts:
        raise ValueError(f"qualified {len(artifacts)} distinct changed artifacts, need {min_artifacts}")
    validate_public(executor_rows, "executor")
    bound = out / "executor-verified.jsonl"
    save_rows(bound, executor_rows)
    sha = file_digest(bound)
    rebound = {**config, **{pool: [{**config[pool][0], "path": str(bound), "sha256": sha}]
                             for pool in PAIR_POOLS}}
    binding = {"path": str(bound), "sha256": sha, "rows": len(executor_rows), "handoffs": handoffs}
    write(out / "executor-binding.json", binding)
    return rebound, binding


def run_round(args, out, lock):
    spec_path = args.spec.resolve()
    spec = read(spec_path)
    model = spec["model"]
    encoder, executor = (load_phase(spec, role, model) for role in ("encoder", "executor"))
    if encoder.get("vloop_tasks_per_step", 0) and encoder.get("downstream_executor_checkpoint") != spec["executor"]["previous_sampler"]:
        raise ValueError("encoder workspace does not use this round's frozen old executor")
    tasks, holdout = (pinned(spec[key]) for key in ("tasks", "holdout"))
    requests = spec["producers"]
    minimum = spec["min_artifacts"]
    if type(minimum) is not int or not 1 <= minimum <= len(requests):
        raise ValueError("producer quorum must be attainable")
    available = rows(tasks)
    if any(row.get("split") != "train" for row in available):
        raise ValueError("producer manifest must contain training rows only")
    if len({job["id"] for job in requests}) != len(requests):
        raise ValueError("duplicate task in producer plan")
    sources = {}
    for job in requests:
        if job["form"] not in {"positional", "commonjs", "commonjs-guards"} or not 1 <= job["max_output"] <= 4096:
            raise ValueError("invalid producer sampling contract")
        task, source = load_task(tasks, job["id"], holdout)
        sources[job["id"]] = {"task_sha256": digest(task), "source_sha256": digest(source)}
        if not args.execute:
            pinned(job["capture"]["request"])
            pinned(job["capture"]["sample"])
    prior = None
    if not args.execute:
        prior = prior_stage(spec["rehearsal_checkpoint"], model)
        if any(raw["initial_checkpoint"] != prior["training_checkpoint"] for raw in (encoder, executor)):
            raise ValueError("both rehearsal phases must bind the inspected previous Stage17 training state")
    write(out / "round-plan.json", {"spec_sha256": file_digest(spec_path), "mode": "execute" if args.execute else "rehearsal",
                                   "model": model, "prior_stage17": prior,
                                   "trainer_sha256": file_digest(ROOT / "training/tinker_js/stage17b_unified_rl.py"),
                                   "handoff_sha256": file_digest(HERE / "handoff.py")})
    first = train_phase("encoder", encoder, out, lock, args.execute)
    producer_checkpoint = first["sampler_checkpoint"] if args.execute else None
    inputs = []
    for index, job in enumerate(requests):
        accepted = stage_producer({**job, **sources[job["id"]], "model": model}, out / "producers" / f"{index:04d}", tasks, holdout,
                                  producer_checkpoint, lock, execute=args.execute, retry=args.retry_failed)
        if accepted:
            inputs.append(accepted)
    config, binding = bind_executor(executor, out, inputs, minimum)
    second = train_phase("executor", config, out, lock, args.execute)
    checkpoint_ids = {}
    for role, receipt in (("encoder", first), ("executor", second)):
        checkpoint_ids[role + "s"] = {"previous": spec[role]["previous_sampler"],
                                       "current": receipt["sampler_checkpoint"] if args.execute else None,
                                       "anchor": spec[role]["anchor_sampler"]}
        if args.execute and len(set(checkpoint_ids[role + "s"].values())) != 3:
            raise ValueError(f"{role}: new, previous and anchor checkpoint IDs must be distinct")
    result = {"mode": "execute" if args.execute else "rehearsal", "weights_updated": args.execute,
              **checkpoint_ids, "executor_binding_sha256": digest(binding),
              "producer_checkpoints": sorted({item["producer"]["checkpoint"] for item in binding["handoffs"]}),
              "held_crossplay": "checkpoint_ids_available" if args.execute else "no_new_checkpoints"}
    write(out / ("crossplay-checkpoints.json" if args.execute else "rehearsal-result.json"), result)
    print(json.dumps(result, indent=2))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--execute", action="store_true", help="explicitly run both specialist weight-update phases")
    modes.add_argument("--rehearse", action="store_true", help="replay stored producers and only dry-run Stage17")
    parser.add_argument("--retry-failed", action="store_true", help="keep rejected attempts and start a fresh attempt")
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(exist_ok=True, parents=True)
    with (out / ".round.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error("this round already holds its execution lock")
        run_round(args, out, lock.fileno())


if __name__ == "__main__":
    main()
