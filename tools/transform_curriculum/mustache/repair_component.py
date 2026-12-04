"""Qualify an offline repair of the sampled Hogan scanner and parser."""
import json
from pathlib import Path
import re
import sys
import tempfile

from sampled_component import MODULE_SHA, NODE, PYTHON, SESSION, execute, fixtures_for, score
from suite import HERE, OUT, blob, dump, encode, paths, ref, samples, save, sha

sys.path.insert(0, str(HERE.parent / "shell_teacher"))
from project import checked_call
from record import episode
from tinker_multimodal import repo_snapshot
from tinker_multimodal.transform_cli import verify

DEST = OUT / "repaired-component"
MODULE = "modules/hogan.py"
NOTICE = "source-notices/LICENSE"
TASK = "mustache/hogan.js-to-python/offline-sampled-scanner-parser-repair/train"
REPAIRED_SHA = "6edcfdbdb3695addf3fe6076734a11e36688bc853c52f88b03c2b73dd62088e1"
ADAPTER = PYTHON.replace('"/input/module.py"', '__file__.replace("main.py", "modules/hogan.py")')


def repaired(starter):
    if sha(starter) != MODULE_SHA:
        raise ValueError("the historical sampled module changed")
    source = starter.decode()
    replacements = [
        # ECMAScript whitespace is used by both trim and the standalone-line scan.
        (r"R_IS_WHITESPACE = re.compile(r'\S')",
         r"JS_WHITESPACE = '\t\n\v\f\r \xa0\u1680\u2000\u2001\u2002\u2003\u2004\u2005\u2006\u2007\u2008\u2009\u200a\u2028\u2029\u202f\u205f\u3000\ufeff'"),
        ("return s.strip()", "return s.strip(JS_WHITESPACE)"),
        ("    len_ = len(text)\n", """    len_ = len(text)
    # Native string indexes count UTF-16 code units.
    offsets = [0]
    for character in text:
        offsets.append(offsets[-1] + (2 if ord(character) > 0xffff else 1))
"""),
        ("R_IS_WHITESPACE.search(t['text']) is None", "not t['text'].strip(JS_WHITESPACE)"),
        ("""                    del tokens[j]
                else:
                    j += 1""", """                    del tokens[j]
                j += 1"""),
        ("tag_type = tag if tag else '_v'", "tag_type = text[i+1] if tag else '_v'"),
        ("'i': (seen_tag - len(otag)) if tag_type == '/' else (i + len(ctag))",
         "'i': offsets[seen_tag - len(otag) if tag_type == '/' else i + len(ctag)]"),
        ("TAGS.get(token['tag'], 0)", "TAGS.get(token['tag'], TAGS['_t'])"),
    ]
    for before, after in replacements:
        if source.count(before) != 1:
            raise ValueError(f"repair anchor changed: {before}")
        source = source.replace(before, after, 1)
    return source.encode()


def train_fixtures():
    workload = []
    for path in paths("spec"):
        if re.fullmatch(r"specs/[a-z]+\.json", path):
            for item in json.loads(blob("spec", path))["tests"]:
                if isinstance(item.get("data"), dict):
                    workload.append({"project": "spec", "id": path + "/" + item["name"],
                                     "template": item["template"], "partials": item.get("partials", {})})
    return fixtures_for(workload)


def native_panels(starter, fixed, compiler):
    train = train_fixtures()
    reference = execute(compiler, NODE, train, "reference")
    baseline, _ = score(train, reference, execute(starter, PYTHON, train, "sampled"))
    train_score, errors = score(train, reference, execute(fixed, PYTHON, train, "sampled"))
    if errors or {kind: stats["both"] for kind, stats in train_score.items()} != {
            "spec/template": 130, "spec/partial": 14}:
        raise ValueError(f"public training panel failed: {train_score}")
    return train, reference, baseline, train_score


def panel_cases(fixtures, reference, world, split):
    pairs = list(zip(fixtures, reference["rows"], strict=True))
    for start in range(0, len(pairs), 12):
        batch, answers = zip(*pairs[start:start + 12])
        yield {
            "id": f"{split}/{start}", "stdin": encode(dump(batch)), "stdout_codec": "json",
            "lineage": [ref(batch[0]["project"])], "authored_queries": [item["id"] for item in batch],
            "expected": {"exit": 0, "stdout": encode(dump({"imported": True, "rows": answers})),
                         "stderr": "", "world_sha256": world},
        }


def public_check(env):
    observed = checked_call(env, "repo.run_test", {})
    feedback = {key: value for key, value in observed.items() if key != "run_seconds"}
    env.messages[-1]["content"] = json.dumps(feedback, sort_keys=True)
    return feedback


def publish(starter, fixed, compiler, train, reference, train_score, baseline, held, held_ref, held_score):
    hogan = ref("hogan.js")
    notice = blob("hogan.js", "LICENSE")
    historical = json.loads((SESSION / "teacher-result.json").read_bytes())
    if historical["passed"]:
        raise ValueError("expected the historical failed whole-model trajectory")
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        world = root / "world"
        world.mkdir()
        empty = repo_snapshot.snapshot(world)
        public, *private = panel_cases(train, reference, empty, "official-spec")
        row = {
            "id": TASK, "task_id": TASK, "parent_task_id": historical["task"],
            "track": "offline_agent_assisted_component_repair", "domain": "mustache",
            "split": "train", "language": "python", "source_language": "javascript",
            "oss_repo": hogan["repo"], "oss_commit": hogan["revision"], "oss_license": hogan["license"],
            "provenance": [hogan, ref("spec")], "source_entry": "lib/compiler.js",
            "prompt": (
                "Repair the sampled Python scanner and parser in modules/hogan.py using the supplied Hogan "
                "compiler. Preserve native token keys, section trees, and UTF-16 offsets. Preserve the adapter "
                "and Apache source notice. main.py receives a JSON array of records with a text field on stdin, "
                "then returns JSON containing imported and rows. Each row has scan and parse, each containing "
                "either value or error. The adapter runs scan(text) and parse(scan(text), text, {}). "
                "The task concerns scan and parse; renderer behavior is outside the component contract."
            ),
            "verifier": {
                "kind": "repo_transform_cli",
                "workspace_files": {"lib/compiler.js": compiler.decode(), "LICENSE": notice.decode()},
                "target_contract": {"language": "python", "entry": "main.py", "build_cmd": [],
                                    "run_interface": {"kind": "cli", "exports": ["program"]}},
                "target_starter_files": {MODULE: starter.decode(), "main.py": ADAPTER, NOTICE: notice.decode()},
                "target_edit_files": [MODULE],
                "required_source_copies": {NOTICE: "LICENSE"},
                "public_cases": [public], "private_cases": private, "expose_public_cli_worlds": True,
            },
        }
        with episode(row, root) as env:
            for start, end in ((32, 89), (91, 145), (171, 230)):
                checked_call(env, "repo.read", {"path": "src://lib/compiler.js", "mode": "range",
                                               "start_line": start, "end_line": end})
            failed = public_check(env)
            if failed["passed"] or "stdout" not in failed.get("mismatch", []):
                raise ValueError("the sampled starter did not fail the public semantic comparator")
            checked_call(env, "repo.edit", {"edits": [{"file": "dst://" + MODULE, "content": fixed.decode()}]})
            if not public_check(env)["passed"]:
                raise ValueError("repaired public comparison failed")
            result = env.step("Submit the verified scanner and parser.")
            if not result.passed or not result.metrics.get("submitted_final"):
                raise ValueError("concealed official spec qualification failed")
            artifact = result.metrics["artifact"]
            held_verdict = verify(env.store, artifact, list(panel_cases(held, held_ref, empty, "held-mustache.js")))
            if not held_verdict["passed"]:
                raise ValueError(f"published component failed the independent held panel: {held_verdict}")
            teacher = {
                **{key: row[key] for key in ("split", "language", "source_language", "oss_repo", "oss_commit",
                                            "oss_license", "parent_task_id", "provenance", "track")},
                "id": TASK + "/verified-incremental", "task_id": TASK, "passed": True, "view": "incremental",
                "source": "offline_agent_assisted_component_repair", "artifact": artifact,
                "artifact_id": artifact["artifact_id"], "messages": env.messages,
                "mechanistic_trace": (
                    "The unchanged sampled module failed the official public batch's semantic stdout comparison. "
                    "Scanner tokens used numeric ranks where callers need the native tag characters. The repair "
                    "kept ranks for classification, restored original tag characters and UTF-16 offsets, and "
                    "matched native standalone whitespace and splice behavior. The parser now treats an unranked "
                    "newline as a leaf with its native last flag. The edited module passed the official public "
                    "batch, the concealed official spec batches, and the independent Mustache.js held batches."
                ),
            }
    data = {"interactive": dump(row) + b"\n", "teacher": dump(teacher) + b"\n"}
    exports = {key: sha(value) for key, value in data.items()}
    prefix = DEST.relative_to(OUT.parent).as_posix()
    names = {f"{prefix}/{key}.jsonl": key for key in data}
    inventory = "native-offline-sampled-hogan-component"
    report = {
        "training": {key: 1 for key in data}, "exports": exports, "artifact": artifact,
        "scope": "offline agent-assisted scanner and parser repair",
        "source": {**hogan, "path": "lib/compiler.js", "sha256": sha(compiler)},
        "sample": {"task": historical["task"], "checkpoint": historical["checkpoint"],
                   "submitted": historical["submitted"], "whole_model_passed": historical["passed"],
                   "starter_sha256": sha(starter), "repair_sha256": sha(fixed)},
        "panels": {"starter_train": baseline, "official_spec_train": train_score, "independent_held": held_score},
        "fixtures_sha256": {"train": sha(dump(train)), "held": sha(dump(held))},
    }
    registry = {
        "inventory_entry": {
            "id": inventory, "operator": "transpile", "evidence": "native_reference",
            "path": f"{prefix}/report.json", "rows": list(names),
            "select": ["training", "exports", "scope", "source", "sample", "panels", "artifact"],
            "row_sha256": {name: ["exports", key] for name, key in names.items()},
            "supporting_notices": [{**hogan, "path": "LICENSE", "sha256": sha(notice),
                                    "runs_copy": f"{prefix}/{NOTICE}"}],
        },
        "sources": [{"path": name, "inventory": inventory,
                     "pool": "visual_loop_sources" if key == "interactive" else "likelihood_rl_sources",
                     **({"privileged_trace": True} if key == "teacher" else {})}
                    for name, key in names.items()],
    }
    for key, value in data.items():
        save(DEST / (key + ".jsonl"), value)
    save(DEST / "artifact" / MODULE, fixed)
    save(DEST / "artifact/main.py", ADAPTER.encode())
    save(DEST / "artifact" / NOTICE, notice)
    save(DEST / NOTICE, notice)
    save(DEST / "report.json", dump(report) + b"\n")
    save(DEST / "registry.json", dump(registry) + b"\n")
    print(json.dumps(report, indent=2, sort_keys=True))


def main():
    starter = (SESSION / "work" / MODULE).read_bytes()
    compiler = blob("hogan.js", "lib/compiler.js")
    if compiler != (SESSION / "src/lib/compiler.js").read_bytes():
        raise ValueError("sampled source differs from the pinned compiler")
    fixed = repaired(starter)
    train, reference, baseline, train_score = native_panels(starter, fixed, compiler)
    print(json.dumps({"fixed_sha256": sha(fixed), "train": train_score, "starter": baseline}, sort_keys=True))
    if sha(fixed) != REPAIRED_SHA:
        raise ValueError("the frozen repair digest changed")
    held = fixtures_for(row for row in samples() if row["project"] == "mustache.js")
    held_ref = execute(compiler, NODE, held, "reference")
    held_score, errors = score(held, held_ref, execute(fixed, PYTHON, held, "sampled"))
    if errors or {kind: stats["both"] for kind, stats in held_score.items()} != {
            "mustache.js/template": 39, "mustache.js/partial": 4}:
        raise ValueError(f"independent held panel failed: {held_score}")
    publish(starter, fixed, compiler, train, reference, train_score, baseline, held, held_ref, held_score)


if __name__ == "__main__":
    main()
