"""Collect executable interpreter Encode and Apply rows for the URI Template language."""

from collections import Counter
import json
from pathlib import Path
import subprocess
import sys
import tempfile

from consumer import fixtures as consumer_tests

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "encoder_campaign"))
from build import (
    ROOT,
    artifact_digest,
    digest,
    dump,
    guest_prompt,
    invoke,
    mounts_for,
    native_process_limit,
    parse,
    qualify_trainer,
    reference,
    render,
    require_train_language,
    route,
    run,
    wire,
    write,
)
from manifest import release
from tinker_js.multimodal_stage17 import dispatch_unified_verifier

OUT = ROOT / "runs/uri-guest"
PINS = {
    "fixtures": (
        "uri-templates/uritemplate-test",
        "4171dac22aa67fc710b3f6df308a50bd08552986",
        "Apache-2.0",
    ),
    "strict": (
        "std-uritemplate/std-uritemplate",
        "e03fc305f2d3ae56529c513d541cad216d582bf6",
        "Apache-2.0",
    ),
    "consumer": (
        "octokit/endpoint.js",
        "24dc94a1eec582fcfd8fa6d59cd37144bfdd4023",
        "MIT",
    ),
}
RULES = (
    "Expand URI Template expressions against JSON bindings, returning the exact URI string or JSON false "
    "for a rejected expression. Copy literal text, percent-encoding non-ASCII in UTF-8. Omit undefined "
    "variables. + and # preserve reserved characters and valid percent triplets. #, ., /, ;, ? and & "
    "set expansion prefixes. Segment and label separators follow their operators. ;, ? and & name "
    "fields. A prefix counts Unicode characters. Explode spreads lists across fields and maps into "
    "key/value pairs. Traverse map keys in sorted order. Skip null members. Keep a bare parameter name "
    "for an empty scalar after a semicolon. Reject malformed variable specifications."
)


def checkout(key):
    slug, rev, _ = PINS[key]
    dest = OUT / "cache" / key
    if not dest.exists():
        subprocess.run(["git", "init", "-q", str(dest)], check=True)
        subprocess.run(
            [
                "git",
                "-C",
                dest,
                "fetch",
                "-q",
                "--depth=1",
                f"https://github.com/{slug}",
                rev,
            ],
            check=True,
        )
        subprocess.run(
            ["git", "-C", dest, "checkout", "-q", "--detach", rev], check=True
        )
    if (
        subprocess.check_output(["git", "-C", dest, "rev-parse", "HEAD"])
        .decode()
        .strip()
        != rev
    ):
        raise ValueError(f"{slug} revision changed")
    if subprocess.check_output(
        ["git", "-C", dest, "status", "--porcelain", "--untracked-files=all"]
    ):
        raise ValueError(f"{slug} checkout modified")
    return dest


def lineage(key):
    repo, rev, license_name = PINS[key]
    return {
        "oss_repo": "https://github.com/" + repo,
        "oss_commit": rev,
        "oss_license": license_name,
    }


def corpus(roots):
    rows = []

    def add(key, file, group, index, guest, env, expected, split):
        rows.append(
            dict(
                key=key,
                source=file,
                family=group,
                index=index,
                program=guest,
                input=env,
                authored=expected,
                split=split,
            )
        )

    source = "test/endpoint.test.ts"
    for i, (guest, env, result) in enumerate(
        consumer_tests(roots["consumer"] / source)
    ):
        add("consumer", source, "endpoint", i, guest, env, result, "dev")
    held = {r["program"] for r in rows}
    seen = set()
    for key, pattern in (
        ("fixtures", "*.json"),
        ("strict", "uritemplate-test-additional/*.json"),
    ):
        for path in sorted(roots[key].glob(pattern)):
            for group, spec in json.loads(path.read_bytes()).items():
                for i, (guest, expected) in enumerate(spec["testcases"]):
                    env = spec["variables"]
                    identity = wire([guest, env])
                    if guest in held or identity in seen:
                        continue
                    seen.add(identity)
                    add(
                        key,
                        str(path.relative_to(roots[key])),
                        group,
                        i,
                        guest,
                        env,
                        expected,
                        "train",
                    )
    return rows


def native(root, cases):
    script = """import json,sys
from stduritemplate import StdUriTemplate
results=[]
for template, env in json.load(sys.stdin):
    try: result=StdUriTemplate.expand(template,env)
    except ValueError: result=False
    results.append(result)
print(json.dumps(results))
"""
    with tempfile.TemporaryDirectory() as work:
        mounts = mounts_for(Path(work), {}) + [
            "--ro-bind",
            str(root / "python"),
            "/reference",
        ]
        code, stdout, stderr, _ = invoke(
            mounts,
            ["/usr/bin/python3", "-B", "-c", script],
            cwd="/work",
            stdin=wire([[r["program"], r["input"]] for r in cases]).encode(),
            seconds=20,
            memory_mb=512,
            env={"PYTHONPATH": "/reference"},
            process_limit=native_process_limit(),
        )
        if code or stderr or any(Path(work).iterdir()):
            raise ValueError(stderr.decode()[-350:])
        return json.loads(stdout)


def qualify_batch(root, variants, batch, fingerprint):
    """Retry a failed batch in smaller pieces and preserve every qualified input."""
    saved = (
        OUT / "checkpoints" / (digest(wire([fingerprint, batch]).encode()) + ".json")
    )
    if saved.is_file():
        return json.loads(saved.read_bytes())
    try:
        native_values = native(root, batch)
        repeat = native(root, batch)
        routes = [route(variant, batch) for variant in variants]
        results = []
        for value, repeated, host, ir, alternate in zip(
            native_values, repeat, *routes, strict=True
        ):
            if value != repeated:
                results.append({"failure": "native repeats disagree"})
            else:
                results.append(
                    {"value": value, "host": host, "ir": ir, "alternate": alternate}
                )
        if len(results) != len(batch):
            raise ValueError("observer returned a different number of cases")
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as error:
        if len(batch) == 1:
            return [{"failure": str(error)[:350]}]
        mid = len(batch) // 2
        return qualify_batch(root, variants, batch[:mid], fingerprint) + qualify_batch(
            root, variants, batch[mid:], fingerprint
        )
    if not any("failure" in result for result in results):
        write(saved, results)
    return results


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    roots = {key: checkout(key) for key in PINS}
    source = (HERE / "expand.js").read_text()
    tree = run("compile", source=source)
    surface = render(tree)
    assert parse(surface) == tree
    artifact = {
        "format": "lm.pseudo/1",
        "text": surface,
        "sha256": artifact_digest(tree),
    }
    host = {"format": "host-js", "source": source}
    positional = {"format": "lm.pseudo/1", "ir": tree}
    original = "const explode = match[2] === '*';"
    assert source.count(original) == 1
    alternate = {
        "format": "lm.pseudo/1",
        "ir": run("compile", source=source.replace(original, "const explode = false;")),
    }
    write(OUT / "artifacts.json", {"host": host, "pseudo": artifact})
    items = corpus(roots)
    variants = [host, positional, alternate]
    fingerprint = digest(
        wire(
            [
                PINS,
                variants,
                *[
                    digest(path.read_bytes())
                    for path in (
                        Path(__file__),
                        HERE.parent / "encoder_campaign/observe.mjs",
                        ROOT / "tools/lm_pseudo/core.mjs",
                        Path("/usr/bin/node"),
                        Path("/usr/bin/python3"),
                    )
                ],
            ]
        ).encode()
    )
    admissions, held, oracles, audit, contrasts, omissions = (
        [],
        [],
        [],
        [],
        Counter(),
        Counter(),
    )
    witnesses = []
    for start in range(0, len(items), 28):
        batch = items[start : start + 28]
        results = qualify_batch(roots["strict"], variants, batch, fingerprint)
        for r, result in zip(batch, results, strict=True):
            if "failure" in result:
                audit.append(
                    {**r, "decision": "worker failed", "failure": result["failure"]}
                )
                omissions["worker failed"] += 1
                continue
            expected, h, p, n = (
                result[k] for k in ("value", "host", "ir", "alternate")
            )
            allowed = (
                r["authored"] if isinstance(r["authored"], list) else [r["authored"]]
            )
            truth = {"value": expected}
            reason = "accepted"
            if expected not in allowed:
                reason = "native disagrees with authored expectation"
            elif h != truth or p != truth:
                reason = "portable artifact differs from native"
            audit.append(
                {
                    **r,
                    "native": expected,
                    "host": h,
                    "ir": p,
                    "substitution": n,
                    "decision": reason,
                }
            )
            if reason != "accepted":
                omissions[reason] += 1
                continue
            guest = {"program": r["program"], "input": r["input"]}
            binding = {"artifact": artifact, "guest": guest}
            split = r["split"]
            changed = "value" in n and n != truth
            contrasts[split] += changed
            signature = digest(
                wire([r["key"], r["source"], r["family"], r["index"]]).encode()
            )[:20]
            for form in ("host", "pseudo"):
                pseudo = form == "pseudo"
                mode = "neural_guest_apply" if pseudo else "neural_interpreter_apply"
                prompt = (
                    guest_prompt(binding)
                    if pseudo
                    else "Apply this interpreter to the guest arguments and return one JSON value.\n"
                    + source
                    + "\nArguments\n"
                    + wire(list(guest.values()))
                )
                row = {
                    "id": f"uri-template/{signature}/{form}",
                    "split": split,
                    **lineage(r["key"]),
                    "language": "URI Template",
                    "guest_language": "URI Template",
                    "language_family": "URI Template",
                    "family": r["family"],
                    "source_path": r["source"],
                    "source_sha256": digest(r["program"].encode()),
                    "provenance": [lineage("strict")],
                    "form": form,
                    "track": mode,
                    "task_mode": mode,
                    "messages": [{"role": "user", "content": prompt}],
                }
                if pseudo:
                    row["guest_execution"] = binding
                verify = {"kind": mode, "expected_json": wire(expected)}
                instance = {**row, "verifier": verify}
                assert dispatch_unified_verifier(instance, wire(expected))["passed"]
                if changed:
                    assert not dispatch_unified_verifier(instance, wire(n["value"]))[
                        "passed"
                    ]
                if split == "train":
                    row["verifier"] = verify
                    row["messages"].append(
                        {"role": "assistant", "content": wire(expected), "train": True}
                    )
                    require_train_language(row)
                    admissions.append(row)
                else:
                    held.append(row)
                    oracles.append({"id": row["id"], "expected_json": wire(expected)})
            if (
                split == "train"
                and expected is not False
                and (changed or not witnesses)
                and len(witnesses) < 4
            ):
                witnesses.append(
                    {
                        "template": guest["program"],
                        "bindings": guest["input"],
                        "result": expected,
                    }
                )
        dump(OUT / "native.jsonl", audit)
    assert len(held) == 10 and all(contrasts[k] > 0 for k in ("dev", "train"))
    for form, answer in (("host", source), ("pseudo", surface)):
        prompt = RULES + "\nPublic native examples\n" + wire(witnesses)
        prompt += (
            "\n" + reference() + "\nReturn only the positional lm.pseudo/1 module."
            if form == "pseudo"
            else "\nReturn only a JavaScript module assigning module.exports."
        )
        admissions.append(
            {
                "id": "uri-template/encode/" + form,
                "split": "train",
                **lineage("strict"),
                "provenance": [lineage("fixtures")],
                "language": "URI Template",
                "guest_language": "URI Template",
                "language_family": "URI Template",
                "family": "URI Template",
                "track": "encode",
                "task_mode": "interpreter_encode",
                "form": form,
                "artifact_sha256": (
                    artifact["sha256"] if form == "pseudo" else digest(source.encode())
                ),
                "messages": [
                    {
                        "role": "user",
                        "content": "Write a reusable function (template, bindings). "
                        + prompt,
                    },
                    {"role": "assistant", "content": answer, "train": True},
                ],
            }
        )
    exports = {
        "train": dump(OUT / "train.jsonl", admissions),
        "dev": dump(OUT / "dev.jsonl", held),
        "dev_private": dump(OUT / "dev.private.jsonl", oracles),
        "artifacts": digest((OUT / "artifacts.json").read_bytes()),
    }
    notices = OUT / "notices"
    notices.mkdir(exist_ok=True)
    pins = {}
    for key in ("strict", "fixtures"):
        notice = (roots[key] / "LICENSE").read_bytes()
        (notices / key).write_bytes(notice)
        repo, rev, lic = PINS[key]
        pins[key] = {
            "repo": repo,
            "revision": rev,
            "license": lic,
            "sha256": digest(notice),
        }
    report = {
        "exports": exports,
        "train_rows": len(admissions),
        "dev_prompts": len(held),
        "rows_per_language": {"URI Template": len(admissions)},
        "pins": pins,
        "held_repo": lineage("consumer"),
        "native_candidates": len(items),
        "omissions": omissions,
        "outcome_changing_explode_controls": contrasts,
        "rows_per_mode": Counter(r["task_mode"] for r in admissions),
        "rows_per_form": Counter(r["form"] for r in admissions),
        "families": dict(Counter(r["family"] for r in admissions)),
        "trainer": qualify_trainer(admissions),
    }
    write(OUT / "report.json", report)
    write(OUT / "source-manifest.json", release(OUT, "uri-guest"))
    subprocess.run(
        [
            sys.executable,
            HERE.parent / "encoder_campaign/course_views.py",
            "--manifest",
            OUT / "source-manifest.json",
        ],
        check=True,
    )
    registry = OUT / "course-views/registry-entries.json"
    plan = json.loads(registry.read_bytes())
    for item in plan["auxiliary_sources"]:
        if item["pool"] == "single_turn_sources":
            item.update(max_rows=128, balance_by=["family", "form"])
    write(registry, plan)
    print(
        json.dumps(
            {k: v for k, v in report.items() if k not in ("pins", "families")}, indent=2
        )
    )


if __name__ == "__main__":
    main()
