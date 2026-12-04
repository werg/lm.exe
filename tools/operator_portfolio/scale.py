"""Count comparable collection units for the transformation roadmap from the portable releases."""
import argparse
from collections import Counter
import json
from pathlib import Path

from data_bundle import payload
from ledger import repo_slug

HERE = Path(__file__).resolve().parent
TOOLS = HERE.parent


def load(path):
    return json.loads(path.read_bytes())


def package_inventory(bundle):
    roots, revisions, worlds = set(), set(), set()
    bands = Counter()
    cohorts = {}
    for path, spec in bundle["sources"].items():
        if (spec["specialist"], spec["pool"]) != ("pseudo", "visual_loop_sources"):
            continue
        rows = [json.loads(line) for line in payload(HERE / "data", bundle["entries"][path]).splitlines()]
        for row in rows:
            if row.get("track") != "whole_package_to_ir":
                continue
            repo = repo_slug(row["oss_repo"])
            entry = row["source_entry"]
            rev = row["oss_commit"]
            roots.add(repo)
            revisions.add((repo, rev))
            cohorts[path] = cohorts.get(path, 0) + 1
            size = len(row["source_files"])
            bands["one" if size == 1 else "2-8" if size <= 8 else "9-32" if size <= 32 else "33+"] += 1
            v = row["verifier"]
            for case in v["private_cases"] + v["public_cases"]:
                fixture = {k: val for k, val in case["fixture"].items() if k != "id"}
                worlds.add((repo, rev, entry, json.dumps(fixture, sort_keys=True, ensure_ascii=True)))
    return {"train_rows": sum(cohorts.values()), "root_projects": len(roots), "root_revisions": len(revisions),
            "source_module_counts": dict(sorted(bands.items())), "unique_project_revision_entry_fixtures": len(worlds),
            "cohorts": cohorts}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    opt = parser.parse_args()
    bundle = load(HERE / "data/manifest.json")
    course = load(HERE / "course-observed.json")
    verification = load(HERE / "data/verification.json")
    dry = load(HERE / "trainer-dry-runs.json")
    if (verification["bundle_id"] != bundle["bundle_id"] or course["policy_sha256"] != bundle["policy_sha256"]
            or dry["rows"] != course["total_rows"] or dry["sampled_rows"] != course["sampled_rows"]
            or course["total_rows"] != sum(v["rows"] for v in bundle["sources"].values())):
        raise ValueError("the course audit, trainer and portable source release differ")
    base = TOOLS / "transform_curriculum/bulk_ports"
    ports = load(base / "directed-observed.json")
    pins = load(base / "pins.json")
    pairs = {(repo_slug(pins[r["source_engine"]]["repository"]), repo_slug(pins[r["target_engine"]]["repository"]))
             for r in ports["routes"]}
    languages = load(TOOLS / "polyglot_farm/breadth/evidence/coverage.json")
    if (languages["registered_rows_checked"], languages["registered_shards_checked"]) != (
            course["total_rows"], len(bundle["sources"])):
        raise ValueError("language quarantine audit needs a current release scan")
    memo = load(TOOLS / "futamura/blind/evidence/memoized-shared-ir.json")["memoized_4096"]["matrix"]
    mix = load(TOOLS / "futamura/lm_mix/evidence/observed.json")["subjects"]
    mixwell = load(TOOLS / "futamura/lm_mix/evidence/mixwell-observed.json")["stats"]
    pointer = load(TOOLS / "futamura/lm_mix/evidence/pointer-observed.json")["subjects"]
    mix_effect = load(TOOLS / "futamura/lm_mix/effect/evidence/observed.json")["subjects"]
    scaffold = load(TOOLS / "futamura/scaffold/evidence/release.json")
    effect_course = load(TOOLS / "futamura/effect-course-observed.json")
    wasm = load(TOOLS / "futamura/weval/evidence/observed.json")
    temporal = load(HERE / "temporal/observed.json")
    round1 = load(TOOLS / "operational_semantics/downstream_rl/round1/observed.json")
    warm = load(TOOLS / "operational_semantics/downstream_rl/paged_warmup/observed.json")
    grand = load(TOOLS / "futamura/lm_mix/held/evidence/observed.json")
    large = load(TOOLS / "universal_ir/large_train/observed.json")
    python_packages = load(TOOLS / "universal_ir/python_packages/observed.json")
    independent = TOOLS / "polyglot_farm/breadth/independent"
    independent_receipts = [load(independent / name) for name in ("observed.json", "gap-observed.json")]
    diff = load(TOOLS / "transform_curriculum/unified_diff/evidence/observed.json")
    held = load(HERE / "hyperpolyglot/audited.json")
    if len(large["packages"]) != 2 or warm["upstream_source_sha256"] != large["exports"]["train"]:
        raise ValueError("paged warmup and its full packages come from different releases")
    result = {
        "bundle_id": bundle["bundle_id"],
        "train": {"shards": len(bundle["sources"]), "rows_by_specialist": course["rows_per_specialist"],
                  "distinct_upstream_repositories": course["distinct_upstream_repositories"],
                  "raw_rows": course["total_rows"], "recipe_rows": course["sampled_rows"],
                  "interactive_environment_resets": sum(s["materialized"] for s in verification["sources"].values()),
                  "trainer_modes": {k: v["mode"] for k, v in dry["specialists"].items()}},
        "document_port_panel": {"distinct_directed_repository_pairs": len(pairs),
                                "distinct_unordered_repository_pairs": len({tuple(sorted(x)) for x in pairs}),
                                "directed_language_pairs": len(ports["source_target_languages"]),
                                "implementation_repositories": ports["implementation_repositories"],
                                "distinct_document_inputs": ports["distinct_fixture_inputs"],
                                "pair_input_comparisons": ports["pair_fixture_instances"]},
        "whole_commonjs_package_train": package_inventory(bundle),
        "python_package_course": {
            name: {**{key: project[key] for key in ("split", "modules", "authored_calls", "fixtures",
                                                   "concealed_fixtures", "native_errors")},
                   "omitted_module_controls_rejected": len(project["module_omission_rejected"])}
            for name, project in python_packages["projects"].items()
        },
        "independent_language_tranche": {
            "training_rows_by_language": {
                language: rows for receipt in independent_receipts
                for language, rows in receipt["rows_per_language"].items()
            },
            "native_verified_cases": sum(receipt["native_verified"] for receipt in independent_receipts),
            "upstream_negative_controls": sum(runtime["controls"] for receipt in independent_receipts
                                              for runtime in receipt["runtimes"].values()),
            "world_changes": sum(runtime["world_changes"] for receipt in independent_receipts
                                 for runtime in receipt["runtimes"].values()),
        },
        "large_train_closures": {name: {k: item[k] for k in ("modules", "initialized_native", "initialized_ir",
                                                              "verified_cases", "unique_verified_methods")}
                                 for name, item in large["packages"].items()},
        "paged_executor_warmup": {k: warm[k] for k in ("rows", "episodes", "actions", "max_rendered_input_tokens")},
        "executor_development_panel": {k: round1[k] for k in ("cases", "root_projects", "initialized_module_bands")},
        "stateful_diff_port_panel": {"directed_routes": diff["released_routes"],
                                     "native_implementations": len(diff["native"]["implementations"]),
                                     "native_comparisons": sum(len(arm["checks"])
                                                               for arm in diff["native"]["implementations"].values())},
        "prospective_family_panel": {k: held[k] for k in ("target_languages", "native_verified_languages",
                                                         "public_native_witness_programs", "historically_unseen_families_established")},
        "end_to_end_pointer_composition": {k: grand[k] for k in ("distinct_static_references", "case_count",
                                                                 "target_executions", "encoded_interpreter_executions",
                                                                 "native_example_validation_passes", "native_example_validation_rejections")},
        "language_farm": {k: languages[k] for k in ("native_labels", "native_non_reserved_labels",
                                                     "registry_package_leads", "registry_ecosystems")},
        "projection_reference": {"similix_larceny_shared_ir": sum(r["passed"] for r in memo.values()),
                                 "lm_mix_cogen_shared_ir": sum(route["passed"] for s in mix.values()
                                                              for route in s["routes"].values()),
                                 "lm_mix_mixwell_shared_ir": sum(mixwell[k]["passed"] for k in ("f1", "f2", "f3")),
                                 "lm_mix_model_written_pointer_shared_ir": sum(
                                     v["observations"][k]["passed"] for v in pointer.values() for k in ("f1", "f2", "f3")),
                                 "lm_mix_effectful_shared_ir": sum(len(route) for subject in mix_effect.values()
                                                                   for route in subject["routes"].values()),
                                 "scaffold_native_worlds": scaffold["qualified_native_worlds"],
                                 "weval_lua_wasm_f1": sum(r["cases"] for r in wasm["subjects"].values()
                                                         if r["status"] == "verified")},
        "effectful_projection_course": {
            name: {"rows": record["rows"], "substitution_effect_loss": record["substitution_effect_loss"]}
            for name, record in effect_course.items()
        },
        "release_change_development": {k: temporal[k] for k in ("distinct_inputs", "version_sensitive", "matched_native_ir")},
    }
    text = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if opt.out:
        opt.out.write_text(text)
    else:
        print(text, end="")


if __name__ == "__main__":
    main()
