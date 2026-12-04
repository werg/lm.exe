"""Publish source-faithful native port and repair exercises from the six released OLC packages."""
import argparse
from collections import Counter
import itertools
import json
from pathlib import Path
import tempfile

from native import (HERE, ROOT, OUT, HELD, PACKAGES, SOURCE, collect, contract, encode,
                    json_bytes, key, run_engine, save, sha256, sys)

sys.path.insert(0, str(HERE.parent / "shell_teacher"))
from project import checked_call
from record import episode
from tinker_multimodal import repo_snapshot
from tinker_multimodal.writing_packet import install_prompt

BASE = "location-code-ports/release/"
ID = "native-open-location-code-ports"
# Match the order of the upstream floating-point products. Reassociating them
# changes which grid cell owns points on an exact cell boundary.
ROUNDING = {
    "python": ("openlocationcode/openlocationcode.py", "latitude * FINAL_LAT_PRECISION_", "longitude * FINAL_LNG_PRECISION_"),
    "javascript": ("openlocationcode.js", "latitude * FINAL_LAT_PRECISION_", "longitude * FINAL_LNG_PRECISION_"),
    "go": ("olc/olc.go", "latDegrees * finalLatPrecision", "lngDegrees * finalLngPrecision"),
    "c": ("lib/olc.c", "degrees->lat * kGridLatPrecisionInverse", "degrees->lon * kGridLonPrecisionInverse"),
    "cpp": ("lib/openlocationcode.cc", "latitude * kGridLatPrecisionInverse", "longitude * kGridLngPrecisionInverse"),
    "ruby": ("lib/plus_codes/open_location_code.rb", "latitude * PAIR_CODE_PRECISION * LAT_GRID_PRECISION",
             "longitude * PAIR_CODE_PRECISION * LNG_GRID_PRECISION"),
}


def faithful_target(src, dst, original):
    target = original.copy()
    if "ruby" not in (src, dst):
        return target
    file, *expressions = ROUNDING[dst]
    for expr, scale in zip(expressions, (3125, 1024)):
        operand = expr.split(" * ")[0]
        if target[file].count(expr) != 1:
            raise ValueError(f"unrecognized upstream rounding statement in {file}")
        replacement = (f"{operand} * (8000 * {scale})" if dst == "ruby"
                       else f"({operand} * 8000) * {scale}")
        target[file] = target[file].replace(expr, replacement)
    return target


def batch(items, answers, world):
    return {"id": key([r["query"] for r in items])[:20], "argv": [],
            "stdin": encode(("\n".join(r["query"] for r in items) + "\n").encode()),
            "expected": {"exit": 0, "stderr": "", "world_sha256": world,
                         "stdout": encode(("\n".join(answers[r["query"]] for r in items) + "\n").encode())},
            "lineage": [origin for r in items for origin in r["origin"]]}


def split(official, answers, other, world):
    public = []
    for op in sorted({r["op"] for r in official}):
        public.append(next(r for r in official if r["op"] == op))
    edge = next((r for r in official if answers[r["query"]] != other[r["query"]] and r not in public), None)
    if edge:
        public.append(edge)
    private = [r for r in official if r not in public]
    return [batch(public, answers, world)], [batch(private[i:i+64], answers, world) for i in range(0, len(private), 64)]


def task(src, dst, tree, public, private, *, repair):
    entry = contract(src)["entry"]
    row_id = "location-code/" + src + "-to-" + dst + ("/rounding-repair" if repair else "/complete")
    prompt = (f"Translate the supplied {src} Open Location Code runtime package and its CLI to {dst}. "
              f"Start at src://{entry}. Ship a standalone target with entry dst://{contract(dst)['entry']} and copy "
              "src://LICENSE to dst://LICENSE. Match the source behavior, including the order of floating-point "
              "operations near cell boundaries. Input is a stream of tab-separated records, with one result line "
              "per record. Support encode LAT LNG LENGTH, decode CODE, validity CODE, shorten CODE LAT LNG, and "
              "recover CODE LAT LNG. Decode emits length plus south, west, north, east grid coordinates "
              "(25,000,000 latitude units and 8,192,000 longitude units per degree). Validity emits three 0/1 "
              "fields for valid, short, and full. Preserve stderr, exit, and the complete working directory.")
    if repair:
        prompt += " The target already contains the other upstream port. Identify its observed semantic difference and repair it."
    return {"id": row_id, "task_id": row_id, "schema": "repo-transform-cli/v1", "split": "train",
            "domain": "geospatial_location_codes", "track": "whole_package_port_repair" if repair else "whole_package_port",
            "source_language": src, "language": dst, "source_entry": entry, "source_files": sorted(tree),
            "oss_repo": SOURCE["repo"], "oss_commit": SOURCE["revision"], "oss_license": SOURCE["license"],
            "provenance": [SOURCE], "prompt": prompt,
            "verifier": {"kind": "repo_transform_cli", "workspace_files": tree, "target_contract": contract(dst),
                         "required_source_copies": {"LICENSE": "LICENSE"},
                         "public_cases": public, "private_cases": private}}


def teach(row, files, mode):
    with tempfile.TemporaryDirectory() as work, episode(row, Path(work)) as env:
        dst = env._require_ws() / "dst"
        starter = row["verifier"].get("target_starter_files", {})
        if {p.relative_to(dst).as_posix():p.read_text() for p in dst.rglob("*") if p.is_file()} != starter:
            raise ValueError("the learner received the wrong starting files")
        edits = [({"file": "dst://LICENSE", "copy_from": "src://LICENSE"} if p == "LICENSE"
                  else {"file": "dst://" + p, "content": body}) for p, body in sorted(files.items())
                 if starter.get(p) != body]
        if mode == "one_shot":
            install_prompt(env, row, mode)
            answer = json.dumps({"edits": edits}, ensure_ascii=False)
            messages = [*env.messages, {"role": "assistant", "content": answer}]
            verdict = env.step(answer)
        else:
            if starter:
                first = checked_call(env, "repo.run_test", {})
                if first.get("passed") or first.get("reason") != "semantic_mismatch":
                    raise ValueError(f"starter must have a genuine observable mismatch: {first}")
            checked_call(env, "repo.read", {"path": "src://" + row["source_entry"], "mode": "range",
                                            "start_line": 1, "end_line": 55, "maxBytes": 3200})
            for edit in edits:
                checked_call(env, "repo.edit", {"edits": [edit]})
            public = checked_call(env, "repo.run_test", {})
            if not public["passed"]:
                raise ValueError(f"reference public failure: {public}")
            env.messages[-1]["content"] = json.dumps({k:v for k,v in public.items() if k != "run_seconds"}, sort_keys=True)
            verdict = env.step("Submit the verified location-code application.")
            messages = env.messages
        if not verdict.passed or not verdict.metrics.get("submitted_final"):
            raise ValueError(f"reference failed native grading: {verdict.metrics}")
        artifact = verdict.metrics["artifact"]
        common = {k: row[k] for k in ("split", "language", "oss_repo", "oss_commit", "oss_license", "source_language", "provenance")}
        return {**common, "id": row["id"] + "/" + mode, "task_id": row["id"], "view": mode,
                "passed": True, "artifact": artifact, "artifact_id": artifact["artifact_id"], "messages": messages,
                "source": "native_verified_upstream_port_reconstruction",
                "mechanistic_trace": "The reference target uses the pinned implementation in the target language. "
                                     "The Ruby and other implementations multiply their grid scales in a different "
                                     "order. Cross-Ruby targets preserve the source multiplication order. Submitting "
                                     "these file writes passes the native public and concealed panels."}


def export():
    srcs, official, held, native, reports = collect()
    if set(native) != set(PACKAGES):
        raise ValueError("incomplete native census, see native-report.json")
    if len(set(r["query"] for r in held)) != len(held):
        raise ValueError("duplicate held query")
    adapters, demos, receipts, failures = [], [], [], {}
    repair_targets = set()
    for src, dst in itertools.permutations(native, 2):
        name = f"{src}-to-{dst}"
        tree = faithful_target(src, dst, srcs[dst])
        pair = [native[src], native[dst]]
        repaired = tree != srcs[dst]
        stamp = key([key(tree), key(srcs[src]), contract(dst), [key(x) for x in pair], key(held), key(official),
                     sha256(Path(__file__).read_bytes()).hexdigest()])
        cache = OUT / "routes" / (name + ".json")
        try:
            prior = json.loads(cache.read_bytes()) if cache.exists() else {}
            if prior.get("stamp") != stamp or key(prior.get("data")) != prior.get("data_sha256"):
                if repaired:
                    with tempfile.TemporaryDirectory() as work:
                        values, world = run_engine(dst, tree, official + held, Path(work))
                else:
                    values, world = native[dst], reports[dst]["world"]
                if native[src] != values or world != reports[src]["world"]:
                    raise ValueError("source and translated native target disagree")
                pub, priv = split(official, *pair, world)
                original = task(src, dst, srcs[src], pub, priv, repair=False)
                rows, views = [original], [teach(original, tree, "one_shot")]
                # One trace per distinct native target closure for incremental editing.
                if (list(native).index(src) + 1) % len(native) == list(native).index(dst):
                    views.append(teach(original, tree, "incremental"))
                if repaired and dst not in repair_targets:
                    rung = task(src, dst, srcs[src], pub, priv, repair=True)
                    rung["verifier"]["target_starter_files"] = srcs[dst]
                    rows.append(rung)
                    views.append(teach(rung, tree, "incremental"))
                actual_fs = {r.split(":")[0] for r in (v["origin"][0] for v in official)}
                receipt = {"source": src, "target": dst, "source_files": len(srcs[src]), "target_files": len(tree),
                           "upstream_fixture_files": sorted(actual_fs), "native_source_disagreements_with_csv": len(reports[src]["disagreements"]),
                           "differential_before_port": sum(a != native[dst][q] for q,a in native[src].items()),
                           "official_workloads": len(official), "held_zone_workloads": len(held),
                           "all_native_observations_sha256": key(values), "artifact": views[0]["artifact"],
                           "source_tree_sha256": key(srcs[src]), "target_tree_sha256": key(tree),
                           "assistance": "upstream_ref_with_source_rounding" if repaired else "upstream_reference"}
                data = {"rows": rows, "views": views, "receipt": receipt}
                prior = {"stamp": stamp, "data": data, "data_sha256": key(data)}
                save(cache, json_bytes(prior))
            data = prior["data"]
            if len(data["rows"]) > 1:
                repair_targets.add(dst)
            adapters.extend(data["rows"])
            demos.extend(data["views"])
            receipts.append(data["receipt"])
            print(name, "passed", flush=True)
        except (ValueError, KeyError, RuntimeError, OSError) as exc:
            failures[name] = str(exc)
            print(name, str(exc)[:600], flush=True)
    save(OUT / "attempts.json", json_bytes({"passed": len(receipts), "failures": failures}))
    if failures:
        raise ValueError("route verification incomplete, see attempts.json")
    dest = OUT / "release"
    exports = {}
    for kind, data in [("interactive", adapters), ("teacher", demos)]:
        raw = b"".join(json_bytes(r) for r in data)
        save(dest / (kind + ".jsonl"), raw)
        exports[kind] = sha256(raw).hexdigest()
    report = {"routes": receipts, "exports": exports, "native_programs": len(native), "upstream_projects_train": 1,
              "official_distinct_inputs": len(official), "operations": dict(Counter(r["op"] for r in official)),
              "held_distinct_inputs": len(held), "held_lineage": HELD, "held_query_sha256": key(held),
              "counts": {"interactive": len(adapters), "teacher": len(demos), "directions": len(receipts)}}
    save(dest / "report.json", json_bytes(report))
    save(HERE / "observed.json", json_bytes(report))
    notice = srcs["python"]["LICENSE"].encode()
    save(dest / "LICENSE", notice)
    registry = {"inventory_entry": {"id": ID, "operator": "transpile", "evidence": "native_reference",
                "path": BASE + "report.json", "rows": [BASE + k + ".jsonl" for k in exports],
                "row_sha256": {BASE+k+".jsonl": ["exports", k] for k in exports},
                "select": ["counts", "exports", "operations", "official_distinct_inputs", "native_programs"],
                "supporting_notices": [{**SOURCE, "path": "LICENSE", "runs_copy": BASE + "LICENSE", "sha256": sha256(notice).hexdigest()}]},
                "sources": [{"path": BASE + "interactive.jsonl", "inventory": ID, "pool": "visual_loop_sources"},
                            {"path": BASE + "teacher.jsonl", "inventory": ID, "pool": "likelihood_rl_sources",
                             "privileged_trace": True}]}
    save(dest / "registry.json", json_bytes(registry))
    print(report["counts"], flush=True)


if __name__ == "__main__":
    export()
