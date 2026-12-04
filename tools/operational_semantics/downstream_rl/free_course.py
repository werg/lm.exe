"""Reproduce the native free-pseudocode encoder tasks and prepare an opt-in Stage17 phase."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import gzip
from functools import partial
import hashlib
import json
from pathlib import Path

from shared_vocabulary import ROOT, expansion_inputs, file_sha, fixture_inputs, frozen_write, wire, package_rows
from tinker_multimodal.free_pseudo import INTERFACE, LANGUAGE, validate
from tinker_multimodal.downstream_package import verify_downstream
from tinker_multimodal.pseudo_package import execute

HERE = Path(__file__).resolve().parent


def freeze(item):
    original, sources, _, entry, _ = item
    verifier = original["verifier"]
    contract = {"language": LANGUAGE, "entry": entry + ".pseudo", "build_cmd": [], "run_interface": INTERFACE}
    row = {**original, "id": original["id"] + "/free", "language": LANGUAGE, "lang": LANGUAGE,
           "track": "free_pseudocode_encoder", "source_entry": entry,
           "prompt": ("Translate the complete source package into concise free-form semantic pseudocode. "
                      "The downstream executors receive only the published target files, entry point, calls, and "
                      "initial world. Describe all exported operations, imports, errors, return values and effects. "
                      "Choose your own notation and module layout. Preserve data that affects behavior. "
                      "Public verification applies two frozen executors to the same candidate."),
           "verifier": {k: verifier[k] for k in ("kind", "workspace_files", "public_cases", "private_cases")} |
                       {"target_contract": contract}}
    validate(row)
    for case in [*verifier["public_cases"], *verifier["private_cases"]]:
        actual, _ = execute("native", sources, entry, case["fixture"])
        if not verify_downstream({"verifier": {"expected_json": json.dumps(case["observable"])}}, json.dumps(actual))["passed"]:
            raise ValueError("native observations changed")
    return row


def checked(item, *, cache):
    ident = hashlib.sha256(json.dumps(item[0], sort_keys=True, ensure_ascii=True).encode()).hexdigest()
    receipt = cache / (ident + ".json")
    try:
        if receipt.is_file():
            return json.loads(receipt.read_bytes()), None
        row = freeze(item)
        pending = receipt.with_suffix(".tmp")
        pending.write_text(json.dumps(row, ensure_ascii=True))
        pending.replace(receipt)
        return row, None
    except Exception as exc:
        return None, {"id": item[0]["id"], "reason": str(exc)[:300]}


def build(out):
    rows, failures, seen = [], [], set()
    from tinker_multimodal import pseudo_package
    identity = hashlib.sha256(Path(__file__).read_bytes() + Path(pseudo_package.__file__).read_bytes()
                              + (ROOT / "tools/lm_pseudo/worker.mjs").read_bytes()).hexdigest()
    cache = out / "qualified" / identity
    cache.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=2) as pool:
        for row, failure in pool.map(partial(checked, cache=cache), package_rows()):
            if failure:
                failures.append(failure)
            elif row["id"] not in seen:
                rows.append(row)
                seen.add(row["id"])
    if not rows:
        raise ValueError("no native-qualified packages")
    rows.sort(key=lambda r: r["id"])
    blob = "".join(json.dumps(r, ensure_ascii=True, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n" for r in rows).encode()
    file = out / "train.jsonl"
    file.write_bytes(blob)
    report = {"exports": {"train": hashlib.sha256(blob).hexdigest()}, "packages": len(rows),
              "root_projects": len({r["oss_repo"].lower().removeprefix("https://github.com/") for r in rows}),
              "private_native_worlds": sum(len(r["verifier"]["private_cases"]) for r in rows), "excluded": failures}
    (out / "observed.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def extend(out, paths, holdout, base_prefix):
    base = gzip.decompress((HERE / (base_prefix + "-train.jsonl.gz")).read_bytes())
    original = json.loads((HERE / (base_prefix + "-observed.json")).read_bytes())
    if hashlib.sha256(base).hexdigest() != original["exports"]["train"]:
        raise ValueError("base opt-in free dataset digest changed")
    items, held = expansion_inputs(paths, holdout)
    from tinker_multimodal import pseudo_package
    identity = hashlib.sha256(Path(__file__).read_bytes() + Path(pseudo_package.__file__).read_bytes()
                              + (ROOT / "tools/lm_pseudo/worker.mjs").read_bytes()).hexdigest()
    cache = out / "qualified" / identity
    cache.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(partial(checked, cache=cache), items))
    failures = [error for _, error in results if error]
    rows = [row for row, _ in results if row is not None]
    if not rows:
        print(json.dumps({"failures": failures}), flush=True)
        raise ValueError("no new native free tasks qualified")
    qualified = {row["id"] for row in rows}
    old = [json.loads(line) for line in base.splitlines()]
    if len({r["id"] for r in old + rows}) != len(old) + len(rows):
        raise ValueError("duplicate opt-in free objective")
    identities = []
    for item in items:
        row, source, _, entry, _ = item
        if row["id"] + "/free" not in qualified:
            continue
        for case in row["verifier"]["public_cases"] + row["verifier"]["private_cases"]:
            identities.append(wire([source, entry, fixture_inputs(case["fixture"])]))
    blob = base + "".join(wire(row) + "\n" for row in rows).encode()
    report = {
        "exports": {"train": hashlib.sha256(blob).hexdigest()},
        "base_exports": original["exports"],
        "packages": len(old + rows),
        "added_objectives": len(rows),
        "root_projects": len({r["oss_repo"].lower().removeprefix("https://github.com/") for r in old + rows}),
        "private_native_worlds": sum(len(r["verifier"]["private_cases"]) for r in old + rows),
        "added_native_worlds": len(identities),
        "distinct_added_source_worlds": len(set(identities)),
        "held_manifest_sha256": held,
        "sources": {str(path.relative_to(ROOT)): file_sha(path) for path in paths},
        "excluded": failures,
    }
    frozen_write(out / "train.jsonl", blob)
    frozen_write(out / "observed.json", (json.dumps(report, indent=2, sort_keys=True) + "\n").encode())
    return report


def config(out, baseline, executor, anchor, predictions=None):
    path = out / "train.jsonl"
    name = "free_pseudocode_producer"
    cfg = json.loads(baseline.read_text())
    cfg.update(output_dir=str(out / "experimental-run"), visual_loop_sources=[{"name": name, "required": True,
               "path": str(path.resolve()), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}],
               downstream_encoder_sources=[name], downstream_executor_checkpoint=executor,
               downstream_anchor_checkpoint=anchor, downstream_executor_max_tokens=1500,
               vloop_tasks_per_step=1, single_tasks_per_step=0, bridge_tasks_per_step=0,
               likelihood_rl_tasks_per_step=0, likelihood_rl_sources=[], replay_sources=[],
               replay_every_n_steps=0, opsd_coef=0, require_specialist_teachers=False,
               specialist_teacher_checkpoints={})
    if predictions:
        cfg["round1_predictions"] = str(predictions.resolve())
    (out / "stage17.json").write_text(json.dumps(cfg, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "runs/free-pseudo")
    parser.add_argument("--baseline", type=Path, default=HERE / "free-phase-defaults.json")
    parser.add_argument("--round1-predictions", type=Path, help="frozen executor predictions used for live training")
    parser.add_argument("--executor")
    parser.add_argument("--anchor", default="base")
    parser.add_argument("--restore", action="store_true", help="restore the frozen checked-in native task pool")
    parser.add_argument("--restore-expanded", action="store_true", help="restore the expanded opt-in release")
    parser.add_argument("--restore-control", action="store_true", help="restore the named-control opt-in release")
    parser.add_argument("--extend", type=Path, action="append", default=[])
    parser.add_argument("--base", choices=("free", "free-expanded"), default="free")
    parser.add_argument("--holdout", type=Path, default=ROOT / "runs/shared-vocabulary-holdout/cases.private.jsonl")
    args = parser.parse_args()
    if sum(map(bool, (args.restore, args.restore_expanded, args.restore_control, args.extend))) > 1:
        parser.error("choose one restore or extension mode")
    if (args.extend or args.restore_expanded or args.restore_control) and args.out.resolve() == ROOT / "runs/free-pseudo":
        parser.error("the expanded opt-in release requires a distinct --out directory")
    args.out.mkdir(exist_ok=True, parents=True)
    if args.restore or args.restore_expanded or args.restore_control:
        prefix = "free-control" if args.restore_control else "free-expanded" if args.restore_expanded else "free"
        raw = gzip.decompress((HERE / (prefix + "-train.jsonl.gz")).read_bytes())
        expected = json.loads((HERE / (prefix + "-observed.json")).read_bytes())["exports"]["train"]
        if hashlib.sha256(raw).hexdigest() != expected:
            raise ValueError("free-pseudocode pool digest mismatch")
        if args.restore_expanded or args.restore_control:
            frozen_write(args.out / "train.jsonl", raw)
        else:
            (args.out / "train.jsonl").write_bytes(raw)
    elif args.extend:
        print(json.dumps(extend(args.out, [path.resolve() for path in args.extend], args.holdout, args.base)), flush=True)
    else:
        print(json.dumps(build(args.out)), flush=True)
    executor = args.executor or json.loads(args.baseline.read_text())["downstream_executor_checkpoint"]
    config(args.out, args.baseline, executor, args.anchor, args.round1_predictions)


if __name__ == "__main__":
    main()
