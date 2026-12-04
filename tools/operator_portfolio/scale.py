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
    m4_course = load(TOOLS / "futamura/m4_frozen/evidence/course.json")
    wasm = load(TOOLS / "futamura/weval/evidence/observed.json")
    temporal = load(HERE / "temporal/observed.json")
    round1 = load(TOOLS / "operational_semantics/downstream_rl/round1/observed.json")
    warm = load(TOOLS / "operational_semantics/downstream_rl/paged_warmup/observed.json")
    grand = load(TOOLS / "futamura/lm_mix/held/evidence/observed.json")
    large = load(TOOLS / "universal_ir/large_train/observed.json")
    python_packages = load(TOOLS / "universal_ir/python_packages/observed.json")
    python_io_packages = [load(TOOLS / "universal_ir" / folder / "observed.json")
                          for folder in ("python_ini", "python_toml")]
    independent = TOOLS / "polyglot_farm/breadth/independent"
    independent_receipts = [load(independent / name) for name in ("observed.json", "gap-observed.json")]
    catseye = load(TOOLS / "polyglot_farm/breadth/catseye/expanded-observed.json")
    catseye_host = load(TOOLS / "polyglot_farm/breadth/catseye/host-course-observed.json")
    guest_campaign = TOOLS / "polyglot_farm/breadth/encoder_campaign"
    guest_receipts = [load(guest_campaign / name) for name in ("observed.json", "register-observed.json")]
    sampled_package = load(TOOLS / "operational_semantics/downstream_rl/handoff-observed.json")["is-plain-object-guards"]
    js_guests = load(TOOLS / "polyglot_farm/breadth/native_host_packages/observed.json")
    sqlite_ports = load(TOOLS / "transform_curriculum/sqlite_diffable/observed.json")
    mustache = load(TOOLS / "transform_curriculum/mustache/observed.json")
    mustache_teacher = load(TOOLS / "transform_curriculum/mustache/blind-observed.json")
    mustache_blind_tasks = load(TOOLS / "transform_curriculum/mustache/blind-interactive-observed.json")
    hogan = load(TOOLS / "transform_curriculum/mustache/f1-observed.json")
    hogan_perf = {task: record["performance"] for task, record in hogan["observed"].items()
                  if record["performance"] is not None}
    jed_receipt = bundle["inventory"]["native-jed-gettext-specialization"]["bundled"]
    jed = json.loads(payload(HERE / "data", bundle["entries"][jed_receipt]))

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
        "python_package_io_course": {
            name: {"modules": len(project["modules"]), "fixture_groups": project["cases"],
                   "concealed_fixture_groups": project["concealed_cases"], "native_calls": project["native_calls"],
                   "filesystem_fixture_groups": len(project["filesystem_cases"]),
                   "omitted_module_controls_rejected": len(project["module_omission_rejected"]),
                   "encoder_rows": receipt["counts"]["encoder"], "apply_rows": receipt["counts"]["executor"]}
            for receipt in python_io_packages for name, project in receipt["projects"].items()
        },
        "catseye_guest_course": {
            "rows_by_split": catseye["rows"],
            "languages_by_split": dict(Counter(result["split"] for result in catseye["languages"].values())),
            "native_verified_cases": catseye["native_verified"],
        },
        "catseye_python_host_course": {
            "rows_by_split_and_role": catseye_host["rows"],
            "projects": {
                name: {"split": record["split"], "upstream_python_modules": record["upstream_python_modules"],
                       "support_programs": len(record["support_programs"]),
                       "concealed_programs": len(record["concealed_programs"]),
                       "apply_programs": len(record["apply_programs"])}
                for name, record in catseye_host["projects"].items()
            },
            "portable_recheckout": catseye_host["portable_recheckout"],
        },
        "paired_guest_campaign": {
            "training_rows": sum(receipt["train_rows"] for receipt in guest_receipts),
            "encode_rows": sum(receipt["rows_per_mode"]["interpreter_encode"] for receipt in guest_receipts),
            "answer_free_dev_prompts": sum(receipt["dev_prompts"] for receipt in guest_receipts),
            "verified_families": sum(family["qualified"] for receipt in guest_receipts
                                     for family in receipt["families"].values()),
            "behavior_changing_substitutions": sum(len(family["substitutions"]) for receipt in guest_receipts
                                                  for family in receipt["families"].values()),
        },
        "native_js_interpreter_suite": {
            "train_rows_by_task": js_guests["train_counts"],
            "native_languages": len(js_guests["native_languages"]),
            "native_cases": sum(row["verified_cases"] for row in js_guests["native_languages"].values()),
            "independent_upstream_suites": 1,
            "starter_boundary": course["host_starter_boundary"],
            "rendered_context_tokens": {
                key.rsplit("/", 1)[-1]: {
                    field: source[field] for field in ("maximum_rendered_tokens", "maximum_privileged_tokens")
                    if field in source
                }
                for key, source in course["sources"].items() if key.startswith("esolang-native-units/release/")
            },
        },
        "sqlite_diffable_port": {
            "public_training_worlds": sqlite_ports["teacher"]["public_fixture_count"],
            "concealed_training_worlds": sqlite_ports["teacher"]["private_fixture_count"],
            "held_worlds": len(sqlite_ports["held"]),
            "omitted_module_controls": len(sqlite_ports["removed_module_controls"]),
        },
        "mustache_course": {
            "raw_native_queries_by_project": mustache["native_programs"],
            "native_stable_queries_by_implementation": mustache["native_stable"],
            "authored_output_matches_by_implementation": mustache["authored_output_matches"],
            "shared_train_rows": mustache["training"],
            "blind_interactive_rows": mustache_blind_tasks["training"],
            "blind_teacher_rows": mustache_teacher["training"],
            "blind_held_project_queries": sum(item["queries"] for name, item in mustache_teacher["held"].items()
                                              if not name.endswith("/public")),
            "blind_removed_module_controls": len(mustache_teacher["removed_module_controls"]),
        },
        "hogan_f1": {
            "verified_targets": len(hogan["observed"]),
            "native_worlds": sum(len(target["worlds"]) for target in hogan["observed"].values()),
            "held_targets": len(hogan["observed"]) - hogan["training"]["train"],
            "wrong_residual_rejections": sum(bool(target["wrong_residual"]["mismatch"])
                                             for target in hogan["observed"].values()),
            "training_rows": hogan["training"],
            "paired_measurements": {
                task: {key: item[key] for key in ("source_deployed_bytes", "target_deployed_bytes",
                                                  "speed_bonus", "size_bonus")}
                for task, item in hogan_perf.items()
            },
        },
        "jed_gettext_futamura": {
            "native_catalogs": jed["native_catalogs"],
            "wrong_residual_controls": jed["wrong_residual_controls"],
            "training_rows": {kind: item["rows"] for kind, item in jed["exports"].items()},
            "maximum_supervised_context_tokens": max(jed["stage17_context_tokens"].values()),
        },
        "sampled_package_handoff": {
            key: sampled_package[key] for key in ("public_rows_per_role", "concealed_cases_verified",
                                                  "native_repeat_and_vm_verified")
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
        "frozen_m4_course": {k: m4_course[k] for k in (
            "rows", "snapshot_bytes", "shell_worlds", "native_macros", "wrong_snapshot_rejections", "wrong_guest_control"
        )},
        "release_change_development": {k: temporal[k] for k in ("distinct_inputs", "version_sensitive", "matched_native_ir")},
    }
    text = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if opt.out:
        opt.out.write_text(text)
    else:
        print(text, end="")


if __name__ == "__main__":
    main()
