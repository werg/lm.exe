"""Measure and replay matched repository-held repair attempts."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import gzip
import json
import os
from pathlib import Path
import tempfile

from panel import HERE, PINS, digest, dump, make_rows
from collect import write
from compare import attempt
from fit import gate_checkpoint
from tinker_multimodal.multi_env import create_interactive_env

ARMS = ("gated", "repair", "completion")
SETTINGS = dict(turns=6, tokens=2600, step_tokens=1750, seed=19, effort=0, reserve_calls=True)
ARCHIVE = HERE / "visible-responses.json.gz"
RECEIPT = HERE / "observed.json"
RESPONSE_FIELDS = ("visible", "stop_reason", "cap", "tokens", "prompt_sha256", "prompt_tokens")
RESULT_FIELDS = ("task", "row_sha256", "source_packet_sha256", "actions", "spent_tokens",
                 "submitted", "passed", "final_tree_sha256", "final_tree_passed", "final_reason",
                 "concealed_semantics_only")


def setup():
    from tinker_cookbook import model_info, renderers, tokenizer_utils

    gate = gate_checkpoint()
    renderer = renderers.get_renderer(model_info.get_recommended_renderer_name(gate["model"]),
                                      tokenizer_utils.get_tokenizer(gate["model"]))
    return gate, renderer


def row_hashes(rows):
    return {r["id"]: digest(dump(r).encode()) for r in rows}


def controls(rows):
    # Test the planted defect, a known localized repair, and true submission independently.
    receipts = {}
    for row in rows:
        with tempfile.TemporaryDirectory() as work, create_interactive_env(
                row, artifact_dir=Path(work), repo_store=Path(work) / "artifacts", max_turns=6,
        ) as env:
            before = env._tool_run_test({})
            if before["passed"] or before["reason"] != "semantic_mismatch":
                raise ValueError(f"{row['id']}: independent public caller did not reject starter")
            starter = row["verifier"]["target_starter_files"]["port.py"]
            if row["oss_repo"] == PINS["has-flag"]["repo"]:
                repaired = "import sys\n\n" + starter.replace(
                    "argv=()):", "argv=None):\n    if argv is None:\n        argv = sys.argv"
                )
            else:
                repaired = starter.replace("def parse(value):", "def parse(value=None):")
            edit = {"edits": [{"file": "dst://port.py", "content": repaired}]}
            if not env._apply_edits_atomic(edit)["ok"]:
                raise ValueError("Could not stage control repair")
            after = env._tool_run_test({})
            final = env.step("Submit the verified tree.")
            if not after["passed"] or not final.passed or not final.metrics.get("submitted_final"):
                raise ValueError(f"{row['id']}: localized control repair failed: {final.metrics}")
            receipts[row["id"]] = {
                "starter_public_reason": before["reason"], "repaired_public_passed": after["passed"],
                "submitted_passed": final.passed, "control_tree_sha256": final.metrics["candidate_sha256"],
            }
    return receipts


def sample(arm, directory, *, extend=False):
    import tinker
    from tinker_js.spec_to_exec import _read_tinker_api_key

    gate, renderer = setup()
    rows = make_rows()
    controls(rows)
    directory.mkdir(exist_ok=True, parents=True)
    checkpoint = gate["checkpoint"]
    if arm != "gated":
        checkpoint = json.loads((directory / "fit-result.json").read_bytes())["checkpoint"]
    settings = {**SETTINGS, "checkpoint": checkpoint, "model": gate["model"]}
    protocol = {**settings, "rows": row_hashes(rows)}
    protocol_path = directory / "protocol.json"
    if protocol_path.exists() and json.loads(protocol_path.read_bytes()) != protocol:
        raise ValueError("Held panel or checkpoint differs from the original protocol")
    write(protocol_path, dump(protocol).encode())

    key = _read_tinker_api_key()
    if not key:
        raise ValueError("No current Tinker credential")
    os.environ["TINKER_API_KEY"] = key
    client = tinker.ServiceClient().create_sampling_client(model_path=checkpoint).result(timeout=90)
    results, errors = {}, {}
    observations = "observed-extended.json" if extend else "observed.json"
    if extend:
        first = json.loads((directory / "observed.json").read_bytes())
        if first["errors"] or set(first["runs"]) != set(protocol["rows"]):
            raise ValueError("Continuation requires a complete initial six-turn measurement")
    with ThreadPoolExecutor(max_workers=2) as pool:
        pending = {pool.submit(attempt, row, "incremental", settings, client, renderer, directory,
                                     continuation_turn=extend): row["id"]
                   for row in rows}
        for future in as_completed(pending):
            task = pending[future]
            try:
                results[task] = future.result()
            except Exception as exc:
                errors[task] = f"{type(exc).__name__}: {exc}"
            write(directory / observations, dump({"runs": results, "errors": errors}).encode())
    if errors:
        raise ValueError(errors)
    print({k: (r["final_tree_passed"], r["submitted"], r["passed"]) for k, r in results.items()}, flush=True)


def capture(directory, *, allow_incomplete=False):
    data = {}
    for arm in ARMS:
        run = directory / arm
        if arm != "gated" and allow_incomplete and not (run / "observed-extended.json").exists():
            continue
        observed = json.loads((run / "observed.json").read_bytes())
        if observed["errors"] or len(observed["runs"]) != 2:
            raise ValueError(f"{arm}: incomplete measured pilot")
        extended = json.loads((run / "observed-extended.json").read_bytes())
        if extended["errors"] or set(extended["runs"]) != set(observed["runs"]):
            raise ValueError(f"{arm}: incomplete continuation")
        proto = json.loads((run / "protocol.json").read_bytes())
        responses, prefix_lengths = {}, {}
        for task, result in extended["runs"].items():
            prefix = observed["runs"][task]["actions"]
            prefix_lengths[task] = len(prefix)
            if result["actions"][:len(prefix)] != prefix or len(result["actions"]) > len(prefix) + 1:
                raise ValueError("Continuation changed original actions")
            folder = run / (task.replace("/", "_") + "-incremental")
            turns = []
            for n, action in enumerate(result["actions"]):
                record = json.loads((folder / f"{n:02d}.private.json").read_bytes())
                if digest(record["visible"].encode()) != action["output_sha256"]:
                    raise ValueError("Saved action digest changed")
                turns.append({k: record[k] for k in RESPONSE_FIELDS})
            responses[task] = turns
        fit = json.loads((run / "fit-result.json").read_bytes()) if arm != "gated" else None
        data[arm] = {"protocol": proto, "fit": fit, "responses": responses, "prefix_lengths": prefix_lengths}
    fit_protocols = {arm: json.loads((directory / arm / "fit-protocol.json").read_bytes())
                     for arm in ARMS if arm != "gated"}
    write(ARCHIVE, gzip.compress(dump({"arms": data, "fit_protocols": fit_protocols}).encode(), mtime=0))


def replay():
    gate, renderer = setup()
    archive = json.loads(gzip.decompress(ARCHIVE.read_bytes()))
    data = archive["arms"]
    fit_protocols = archive["fit_protocols"]
    rows = make_rows()
    report = {"scope": "Two repository-held direct-import repairs on independent upstream packages.",
              "archive_sha256": digest(ARCHIVE.read_bytes()), "held_sources": PINS,
              "native_controls": controls(rows), "fit_protocols": fit_protocols, "arms": {}}
    expected = row_hashes(rows)
    if "gated" not in data or (set(data) - set(ARMS)):
        raise ValueError("Archive must contain the gated baseline and only defined arms")
    for arm in ARMS:
        if arm not in data:
            continue
        details = data[arm]
        protocol = details["protocol"].copy()
        if protocol.pop("rows") != expected or {k: v for k, v in protocol.items() if k != "checkpoint"} != (
                {**SETTINGS, "model": gate["model"]}):
            raise ValueError("Evaluation budget or native panel changed")
        fit = details["fit"]
        if arm == "gated":
            if fit is not None or protocol["checkpoint"] != gate["checkpoint"]:
                raise ValueError("Unbound starting checkpoint")
        elif (fit["arm"] != arm or fit["checkpoint"] != protocol["checkpoint"] or fit["steps"] != 1
              or fit["parent"].replace("/weights/", "/sampler_weights/") != gate["checkpoint"]):
            raise ValueError("Unbound pilot checkpoint")
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            results = {}
            for row in rows:
                task = row["id"]
                sub = out / (task.replace("/", "_") + "-incremental")
                sub.mkdir()
                for n, record in enumerate(details["responses"][task]):
                    write(sub / f"{n:02d}.private.json", dump(record).encode())
                original = attempt(row, "incremental", protocol, None, renderer, out)
                extended = attempt(row, "incremental", protocol, None, renderer, out, continuation_turn=True)
                n = details["prefix_lengths"][task]
                if len(original["actions"]) != n or extended["actions"][:n] != original["actions"]:
                    raise ValueError("Continuation changed the six-turn measurement")
                results[task] = {}
                for name, result in (("six_turns", original), ("continuation", extended)):
                    record = {k: result[k] for k in RESULT_FIELDS}
                    record["submitted_passing"] = result["submitted"] and result["passed"]
                    record["last_action_was_passing_public_test"] = bool(
                        result["actions"] and result["actions"][-1].get("public_pass")
                    )
                    results[task][name] = record
        report["arms"][arm] = {"protocol": protocol, "fit": fit, "results": results}
    a, b = (fit_protocols[key] for key in ("repair", "completion"))
    for key in ("parent", "model", "steps", "lr", "shard_sha256", "task_ids", "sources",
                "artifacts", "prompts", "datum_count", "token_cap"):
        if a[key] != b[key]:
            raise ValueError("Training arms changed their matched condition: " + key)
    for arm, protocol in fit_protocols.items():
        fit = data.get(arm, {}).get("fit")
        if fit and {k: v for k, v in fit.items() if k != "checkpoint"} != protocol:
            raise ValueError("Fit result differs from its protocol")
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--arm", choices=ARMS)
    cli.add_argument("--out", type=Path)
    cli.add_argument("--capture", type=Path, help="Build and verify a visible-only sampler archive")
    cli.add_argument("--controls", action="store_true")
    cli.add_argument("--allow-incomplete", action="store_true", help="Capture the gated baseline and any measured arms")
    cli.add_argument("--extend", action="store_true", help="Continue the original attempt for one extra turn")
    args = cli.parse_args()
    if args.controls:
        print(dump(controls(make_rows())))
    elif args.arm:
        if not args.out:
            cli.error("--arm requires --out")
        sample(args.arm, args.out, extend=args.extend)
    else:
        if args.capture:
            capture(args.capture, allow_incomplete=args.allow_incomplete)
        result = replay()
        if args.capture:
            write(RECEIPT, (json.dumps(result, indent=2, sort_keys=True) + "\n").encode())
        elif result != json.loads(RECEIPT.read_bytes()):
            raise ValueError("Held writing pilot replay differs from the published receipt")
        print({a: [sum(r[k]["submitted_passing"] for r in s["results"].values())
                   for k in ("six_turns", "continuation")] for a, s in result["arms"].items()})
