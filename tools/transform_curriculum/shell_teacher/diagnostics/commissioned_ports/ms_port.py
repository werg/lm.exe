"""Generate and freeze a commissioned Go port of vercel/ms."""
import argparse
import gzip
import json
from pathlib import Path
import re
import shutil
import tempfile

from prepare import (HERE, ROOT, contract, digest, native, operation_case,
                     pinned, write)
from release import ARCHIVES, Renderer, capture, replay, save, write_rows
from tinker_multimodal import repo_snapshot, transform_script
from tinker_multimodal.repo_artifact import publish
from tinker_multimodal.transform_cli import observe, verify

BASE = "stage5-commissioned-ms"
NAME = "ms"
INVENTORY = "native-commissioned-ms-go"
CONF = {
    "repo": "vercel/ms", "rev": "1c6264b795492e8fdecbc82cb8802fcfbfc08d26",
    "license": "MIT", "notice": "license.md", "entry": "index.js",
    "paths": ("index.js", "package.json", "readme.md"),
    "prompt": (
        "Port the supplied ms runtime package to Go. Supply main.go and reusable parsing "
        "and formatting functions without third-party dependencies. Read one JSON object "
        "with an input file path under 'input' on stdin. The file is a JSON array of operations. "
        "Each operation is an array containing a value and optionally an object with the 'long' "
        "option. Strings request parsing into milliseconds and numbers request short or long "
        "formatting. Map invalid values and unparseable strings to null. Print the result "
        "array as JSON. Preserve fixture files. Copy src://license.md to dst://SOURCE-LICENSE."
    ),
}
SEND = {
    "repo": "pillarjs/send", "rev": "4d246b3429f3ea44bb3a3193ef30d4497400f8ef",
    "license": "MIT", "notice": "LICENSE",
}
PUBLIC = {
    "ms(string)": ("should convert from m to ms", "should work with decimals"),
    "ms(number)": ("should support milliseconds",),
    "ms(number, { long: true })": ("should support seconds",),
}


def prepare(out):
    checkout = pinned(out, NAME, CONF)
    send = pinned(out, "send", SEND)
    notice = out / "external" / SEND["repo"] / SEND["notice"]
    notice.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(send / SEND["notice"], notice)
    with tempfile.TemporaryDirectory() as work:
        root = Path(work)
        for path in (*CONF["paths"], "tests.js"):
            shutil.copyfile(checkout / path, root / path)
        for path in ("ms.cjs", "ms-capture.cjs"):
            shutil.copyfile(HERE / path, root / path)
        items = json.loads(native(root, "ms-capture.cjs"))
        program = transform_script.prepare(root, contract("javascript", "ms.cjs"))
        groups = {"public-parse": [], "public-format": [], "concealed-parse": [], "concealed-format": []}
        seen = set()
        for item in items:
            key = json.dumps(item["args"], sort_keys=True)
            if key in seen:
                continue
            seen.add(key)
            kind = "format" if item["suite"].startswith("ms(number") else "parse"
            visibility = "public" if item["title"] in PUBLIC.get(item["suite"], ()) else "concealed"
            item["origin"] = "tests.js"
            item["title"] = f"{item['suite']} {item['title']}"
            groups[f"{visibility}-{kind}"].append(item)
        panels = {}
        for ident, records in groups.items():
            panels[ident] = operation_case(checkout, CONF, ident, records)
        downstream = (send / "test/send.js").read_text()
        names = re.findall(r"maxAge: '([^']+)'", downstream)
        held = [operation_case(send, SEND, "held/send/maxAge", [
            {"origin": "test/send.js", "title": "Original string maxAge parameter", "args": [value]}
            for value in dict.fromkeys(names) if json.dumps([value]) not in seen
        ])]
        doc_examples = re.findall(r"^ms\('([^']+)'\)\s+//", (checkout / "readme.md").read_text(), re.M)
        held.append(operation_case(checkout, CONF, "held/readme", [
            {"origin": "readme.md", "title": "Original parsing example", "args": [value]}
            for value in doc_examples if value not in names and json.dumps([value]) not in seen
        ]))
        for case in [*panels.values(), *held]:
            if not case["lineage"]:
                raise ValueError(f"{case['id']}: no fixture operations")
            manifest = [] if case["id"].startswith("public-") else None
            expected, _ = observe(case, program, manifest_out=manifest)
            if expected["exit"] or expected["stderr"]:
                raise ValueError(f"{case['id']}: upstream ms failed")
            case["expected"] = expected
            if manifest is not None:
                case["public_world_manifest"] = manifest

    task = "commissioned-package/ms/javascript-to-go"
    source = {"repo": "https://github.com/" + CONF["repo"], "revision": CONF["rev"], "license": CONF["license"]}
    target = contract("go", "main.go")
    target["build_cmd"] = ["/tool/go/bin/go", "build", "-o", "/out/program", "."]
    row = {
        "id": task, "task_id": task, "split": "train", "language": "go",
        "track": "commissioned_whole_package_translation",
        "source_language": "javascript", "source_entry": CONF["entry"], "oss_repo": source["repo"],
        "oss_commit": CONF["rev"], "oss_license": CONF["license"], "provenance": [source],
        "prompt": CONF["prompt"],
        "verifier": {"kind": "repo_transform_cli",
                     "workspace_files": {path: (checkout / path).read_text()
                                         for path in (*CONF["paths"], CONF["notice"])},
                     "target_contract": target, "required_source_copies": {"SOURCE-LICENSE": CONF["notice"]},
                     "expose_public_cli_worlds": True,
                     "public_cases": [panels["public-parse"], panels["public-format"]],
                     "private_cases": [panels["concealed-parse"], panels["concealed-format"]]},
    }
    write(out / NAME / "task.jsonl", row)
    write(out / NAME / "held.json", held)
    print({case["id"]: len(case["lineage"]) for case in [*panels.values(), *held]})


def prefix(out, renderer, full):
    history = json.loads(gzip.decompress((ARCHIVES / "ms-shell.json.gz").read_bytes()))
    packet = json.loads(gzip.decompress((ARCHIVES / "ms-cases.json.gz").read_bytes()))
    first, _ = [e for e in history["state"]["events"] if e["kind"] == "shell" and e["before"] != e["after"]]
    if first["public"]["passed"] or first["public"]["case_index"] != 1:
        raise ValueError("the first runnable checkpoint must pass parsing and fail formatting")
    from evidence import restore_members

    with tempfile.TemporaryDirectory() as work:
        root = Path(work)
        restore_members(root, history)
        target = root / "target"
        repo_snapshot.restore(target, root / "trees", first["after"])
        ver = packet["row"]["verifier"]
        artifact = publish(target, root / "artifacts", **ver["target_contract"])
        parse = verify(root / "artifacts", artifact, [ver["public_cases"][0], ver["private_cases"][0]])
        fmt = verify(root / "artifacts", artifact, [ver["public_cases"][1]])
        if not parse["passed"] or fmt["passed"]:
            raise ValueError("the prefix fixture boundary changed")

    tests = [i for i, msg in enumerate(full["messages"]) if msg["role"] == "assistant"
             and '"repo.run_test"' in msg["content"]]
    if len(tests) != 2:
        raise ValueError("expected one failed checkpoint and one passing final public test")
    row = {key: value for key, value in full.items()
           if key not in {"artifact", "artifact_id", "passed", "messages", "mechanistic_trace"}}
    row.update(id=full["task_id"] + "/public-parse-prefix", view="writing_prefix",
               source="verified_public_prefix",
               evidence="native_partial_behavior", verified_behavior="duration_parsing",
               prefix_tree_sha256=first["after"], messages=full["messages"][:tests[0] + 2],
               mechanistic_trace="The recorded first target accepts the native parsing panel. "
               "The public formatting panel fails. The prefix shows the runnable parsing checkpoint.")
    loader = renderer.verify(row)
    loader["opsd_action_tokens"] = list(loader["opsd_action_tokens"].values())
    return row, {"tree_sha256": first["after"], "verified_parse_batches": parse["verified_cases"],
                 "verified_parse_operations": len(ver["public_cases"][0]["lineage"]) +
                                              len(ver["private_cases"][0]["lineage"]),
                 "formatting_passed": False, "loaders": loader}


def release(out, *, record):
    if record:
        capture(out, NAME, CONF)
        archive = ARCHIVES / "ms-cases.json.gz"
        packet = json.loads(gzip.decompress(archive.read_bytes()))
        notice = (out / "external" / SEND["repo"] / SEND["notice"]).read_text()
        packet["external_notices"].append({
            "repo": "https://github.com/" + SEND["repo"], "revision": SEND["rev"],
            "license": SEND["license"], "path": SEND["notice"], "text": notice,
        })
        archive.write_bytes(gzip.compress(json.dumps(packet, sort_keys=True, ensure_ascii=True).encode(), mtime=0))
    renderer = Renderer()
    row, receipt, pin = replay(NAME, CONF, out, renderer, base=BASE)
    part, partial_receipt = prefix(out, renderer, row)
    train = out / "train.jsonl"
    partial = out / "prefix.jsonl"
    write_rows(train, [row])
    write_rows(partial, [part])
    digest_full, digest_partial = digest(train.read_bytes()), digest(partial.read_bytes())
    report = {"exports": {"teacher": digest_full, "prefix": digest_partial},
              "complete": receipt, "partial": partial_receipt, "rows": {"complete": 1, "prefix": 1}}
    reference = HERE / "ms-observed.json"
    if record:
        save(reference, report)
    elif json.loads(reference.read_bytes()) != report:
        raise ValueError("the portable ms replay differs from the frozen receipt")
    save(out / "report.json", report)
    inventory, sources = [], []
    for path, key, evidence, inv in (
        (train, "teacher", "native_reference", INVENTORY),
        (partial, "prefix", "structural", INVENTORY + "-prefix"),
    ):
        name = f"{BASE}/{path.name}"
        inventory.append({"id": inv, "operator": "transpile", "evidence": evidence,
                          "path": f"{BASE}/report.json", "rows": [name],
                          "row_sha256": {name: ["exports", key]},
                          "select": ["exports", "rows", "complete" if key == "teacher" else "partial"],
                          "supporting_notices": [pin]})
        sources.append({"path": name, "inventory": inv, "pool": "likelihood_rl_sources",
                        "privileged_trace": True, "dedup_group": "shell-writing-view" if key == "teacher" else "shell-writing-prefix",
                        "dedup_fields": ["task_id", "artifact_id"] if key == "teacher" else ["id"]})
    save(out / "registry.json", {"inventory": inventory[:1], "sources": sources[:1]})
    save(out / "prefix-registry.json", {"inventory": inventory[1:], "sources": sources[1:]})
    print(json.dumps(report["exports"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "capture", "replay"))
    parser.add_argument("--out", type=Path, default=ROOT / "runs" / BASE)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.action == "prepare":
        prepare(args.out)
    else:
        release(args.out, record=args.action == "capture")


if __name__ == "__main__":
    main()
