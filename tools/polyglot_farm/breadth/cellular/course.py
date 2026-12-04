"""Compile ALPACA language descriptions and teach their resulting grid interpreters."""

from collections import Counter
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile

from translate import transitions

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

OUT = ROOT / "runs/cellular-guests"
CAT = ROOT / "runs/catseye-breadth/sources"
PINS = {
    "ALPACA": (
        "catseye/ALPACA",
        "4a2fd5ff09df1c0160f212da9223f8cfe97bcbdb",
        "upstream BSD-compatible licenses",
        "LICENSE",
        CAT / "ALPACA",
    ),
    "Circute": (
        "catseye/Circute",
        "162adcd67e220626d3a37d1bdade92103577db31",
        "BSD-3-Clause",
        "LICENSE",
        CAT / "Circute",
    ),
    "REDGREEN": (
        "catseye/REDGREEN",
        "1b9a6f29d94d413fb598ccea67cf851613f22e0a",
        "BSD-3-Clause",
        "LICENSE",
        CAT / "REDGREEN",
    ),
    "exercism": (
        "exercism/problem-specifications",
        "81954f93026566a011560c8ae3a9a58f18c6b0fd",
        "MIT",
        "LICENSE",
        OUT / "exercism",
    ),
    "wire": (
        "yackx/wireworld",
        "308df4af1b7f33f6a1bef9f704361a0b356e18ed",
        "GPL-3.0",
        "LICENSE.txt",
        OUT / "wire",
    ),
    "golly": (
        "AlephAlpha/golly",
        "53bdb74e48cd0792f87a2e3e6a5bb0c5d7d5af0e",
        "GPL-2.0-or-later",
        "docs/License.html",
        OUT / "golly",
    ),
}
SPECS = {
    "Circute": ("Circute", "src/circute.alp"),
    "REDGREEN": ("REDGREEN", "src/redgreen.alp"),
    "Conway Life": ("ALPACA", "eg/life/src/life.alp"),
    "Wireworld": ("ALPACA", "eg/wireworld/src/wireworld.alp"),
}
TASK = (
    "Execute synchronous generations on an unbounded square lattice. Start the supplied drawing at (0,0), "
    "use spaces for the background, and take every 'guess' as the supplied Boolean. Return origin [minX,minY] "
    "and frame containing the entire final occupied bounding rectangle with LF after every row. An empty plane "
    "returns null origin and the empty string."
)


def git(key, *args):
    return subprocess.check_output(["git", "-C", PINS[key][4], *args], timeout=45)


def blob(key, path):
    return git(key, "show", PINS[key][1] + ":" + path).decode()


def lineage(key):
    repo, rev, license_name, _, _ = PINS[key]
    return {
        "oss_repo": "https://github.com/" + repo,
        "oss_commit": rev,
        "oss_license": license_name,
    }


def patterns():
    cases = []

    def add(lang, key, path, program, split, tag="", expected=None):
        for ticks in (1, 3):
            cases.append(
                {
                    "language": lang,
                    "key": key,
                    "source_path": path,
                    "program": program,
                    "split": split,
                    "tag": tag,
                    "authored_first": expected,
                    "input": {"generations": ticks, "guess": False},
                }
            )

    for lang, suffix, held in (
        ("Circute", "cir", {"xor.cir", "xor2.cir"}),
        ("REDGREEN", "red", {"steam.red"}),
    ):
        for path in sorted(PINS[lang][4].glob(f"eg/*.{suffix}")):
            file = "eg/" + path.name
            add(
                lang,
                lang,
                file,
                blob(lang, file),
                "dev" if path.name in held else "train",
            )
    filename = "exercises/game-of-life/canonical-data.json"
    for case in json.loads(blob("exercism", filename))["cases"]:
        board = "".join(
            "".join("*" if cell else " " for cell in row) + "\n"
            for row in case["input"]["matrix"]
        )
        add(
            "Conway Life",
            "exercism",
            filename,
            board,
            "train",
            case["uuid"],
            case["expected"],
        )
    for filename in ("eg/life_initial1.alp", "eg/life_initial2.alp"):
        source = blob("ALPACA", filename)
        board = re.split(r"\bbegin[^\n]*\n", source)[1]
        add("Conway Life", "ALPACA", filename, board, "dev")
    for path in sorted(PINS["wire"][4].glob("circuits/*.txt")):
        filename = "circuits/" + path.name
        board = blob("wire", filename).translate(
            str.maketrans({".": "=", "t": "-", "H": "#", "b": " "})
        )
        add("Wireworld", "wire", filename, board, "train")
    for gate in ("NOT", "OR"):
        filename = f"Patterns/WireWorld/gate-{gate}.mcl"
        encoded = blob("golly", filename)
        assert "#GOLLY WireWorld" in encoded
        data = "".join(re.findall(r"^#L (.*)$", encoded, re.M))
        fragments = re.findall(r"(\d*)([.ABC$])", data)
        assert "".join(n + s for n, s in fragments) == data
        chars = {".": " ", "A": "#", "B": "-", "C": "=", "$": "\n"}
        board = "".join(chars[c] * int(n or 1) for n, c in fragments)
        add("Wireworld", "golly", filename, board, "dev")
    return cases


def native(jobs):
    with tempfile.TemporaryDirectory() as work:
        mounts = mounts_for(Path(work), {}) + [
            "--ro-bind",
            str(CAT / "ALPACA/src"),
            "/src",
            "--ro-bind",
            str(HERE / "native.py"),
            "/observe.py",
        ]
        status, stdout, stderr, _ = invoke(
            mounts,
            ["/usr/bin/python3", "-B", "/observe.py"],
            cwd="/work",
            stdin=wire(jobs).encode(),
            seconds=80,
            memory_mb=512,
            env={"PYTHONPATH": "/src"},
            process_limit=native_process_limit(),
        )
        if status or stderr or any(Path(work).iterdir()):
            raise ValueError(f"native status={status}: {stderr.decode()[-350:]}")
        return json.loads(stdout)


def verify_authored(case, result):
    expected = case["authored_first"]
    if case["input"]["generations"] != 1 or expected is None:
        return
    frame = result["frame"].splitlines()
    left, top = result["origin"] or (0, 0)
    for y, row in enumerate(expected):
        for x, cell in enumerate(row):
            a, b = x - left, y - top
            live = 0 <= b < len(frame) and 0 <= a < len(frame[b]) and frame[b][a] == "*"
            assert live == bool(cell), case["tag"]


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    for key, (repo, rev, _, _, path) in PINS.items():
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run(["git", "init", "-q", path], check=True)
            subprocess.run(
                [
                    "git",
                    "-C",
                    path,
                    "fetch",
                    "--depth=1",
                    f"https://github.com/{repo}",
                    rev,
                ],
                check=True,
            )
            subprocess.run(
                ["git", "-C", path, "checkout", "-q", "--detach", rev], check=True
            )
        assert git(key, "rev-parse", "HEAD").decode().strip() == rev
    assert not git("ALPACA", "status", "--porcelain", "--untracked-files=no")
    sys.path.insert(0, str(CAT / "ALPACA/src"))
    from alpaca.parser import Parser

    cases = patterns()
    train, dev, oracles, audit, bank = [], [], [], [], {}
    for lang, (rules_key, path) in SPECS.items():
        specification = blob(rules_key, path)
        host = (
            (HERE / "board.js")
            .read_text()
            .replace("TRANSITIONS", transitions(Parser(specification).alpaca()))
        )
        tree = run("compile", source=host)
        ps = render(tree)
        assert parse(ps) == tree
        bound = {"format": "lm.pseudo/1", "text": ps, "sha256": artifact_digest(tree)}
        machine = {"format": "lm.pseudo/1", "ir": tree}
        original = "return board[pos + dx + dy*width];"
        assert host.count(original) == 1
        wrong = {
            "format": "lm.pseudo/1",
            "ir": run(
                "compile",
                source=host.replace(original, original.replace("board[", "next[")),
            ),
        }
        host_art = {"format": "host-js", "source": host}
        bank[lang] = {"host": host_art, "pseudo": bound}
        checked = []
        cache = OUT / "checkpoints"
        cache.mkdir(exist_ok=True)
        for case in (c for c in cases if c["language"] == lang):
            signature = digest(
                wire(
                    [
                        lang,
                        rules_key,
                        path,
                        case,
                        host,
                        PINS[case["key"]][1],
                        PINS["ALPACA"][1],
                        digest((HERE / "native.py").read_bytes()),
                        digest((ROOT / "tools/lm_pseudo/core.mjs").read_bytes()),
                        digest(
                            (HERE.parent / "encoder_campaign/observe.mjs").read_bytes()
                        ),
                    ]
                ).encode()
            )
            saved = cache / (signature + ".json")
            try:
                if saved.is_file():
                    result = json.loads(saved.read_bytes())
                else:
                    job = {**case, "spec": specification}
                    (n,) = native([job])
                    (repeat,) = native([job])
                    (h,) = route(host_art, [case])
                    (p,) = route(machine, [case])
                    (w,) = route(wrong, [case])
                    assert n == repeat and h == p == {"value": n}, (
                        n == repeat,
                        h == p,
                        h.get("error"),
                        p.get("error"),
                    )
                    assert "value" in w
                    verify_authored(case, n)
                    result = {"expected": n, "wrong": w["value"]}
                    write(saved, result)
                checked.append((case, result, signature))
            except (
                subprocess.SubprocessError,
                ValueError,
                RuntimeError,
                AssertionError,
            ) as exc:
                audit.append(
                    {
                        "language": lang,
                        "file": case["source_path"],
                        "generations": case["input"]["generations"],
                        "decision": "excluded",
                        "reason": str(exc)[:300],
                    }
                )
        assert all(
            any(c["split"] == s and r["expected"] != r["wrong"] for c, r, _ in checked)
            for s in ("train", "dev")
        ), (lang, audit)
        held_sources = {
            digest(c["program"].encode()) for c, r, s in checked if c["split"] == "dev"
        }
        for case, res, signature in checked:
            split = case["split"]
            ident = digest(case["program"].encode())
            assert split == "dev" or ident not in held_sources
            guest = {"program": case["program"], "input": case["input"]}
            binding = {"artifact": bound, "guest": guest}
            expected = wire(res["expected"])
            change = res["expected"] != res["wrong"]
            audit.append(
                {
                    "language": lang,
                    "file": case["source_path"],
                    "guest_sha256": ident,
                    "signature": signature,
                    "split": split,
                    "changed_by_wrong_grid": change,
                    "decision": "admitted",
                }
            )
            for form in ("host", "pseudo"):
                pseudo = form == "pseudo"
                mode = "neural_guest_apply" if pseudo else "neural_interpreter_apply"
                prompt = (
                    guest_prompt(binding)
                    if pseudo
                    else TASK
                    + "\n"
                    + host
                    + "\nGuest arguments\n"
                    + wire([guest["program"], guest["input"]])
                )
                row = {
                    "id": f"cellular/{signature[:20]}/{form}",
                    "split": split,
                    **lineage(case["key"]),
                    "language": lang,
                    "guest_language": lang,
                    "family": lang,
                    "form": form,
                    "task_mode": mode,
                    "track": mode,
                    "source_path": case["source_path"],
                    "source_sha256": ident,
                    "provenance": [lineage("ALPACA"), lineage(rules_key)],
                    "messages": [{"role": "user", "content": prompt}],
                }
                if pseudo:
                    row["guest_execution"] = binding
                verify = {"kind": mode, "expected_json": expected}
                instance = {**row, "verifier": verify}
                assert dispatch_unified_verifier(instance, expected)["passed"]
                if change:
                    assert not dispatch_unified_verifier(instance, wire(res["wrong"]))[
                        "passed"
                    ]
                if split == "train":
                    row.update(verifier=verify)
                    row["messages"].append(
                        {"role": "assistant", "content": expected, "train": True}
                    )
                    require_train_language(row)
                    train.append(row)
                else:
                    dev.append(row)
                    oracles.append({"id": row["id"], "expected_json": expected})
        examples = sorted(
            [
                (c, r)
                for c, r, _ in checked
                if c["split"] == "train" and r["expected"] != r["wrong"]
            ],
            key=lambda cr: len(cr[0]["program"]),
        )
        c, r = examples[0]
        observation = wire(
            {"board": c["program"], "input": c["input"], "output": r["expected"]}
        )
        for form, answer in (("pseudo", ps), ("host", host)):
            prompt = (
                TASK
                + "\nWrite (program,input) for the following language. Numeric adjacency means at least that many "
                "neighbors. Try state rules in order and then inherited class rules. Use the first match; otherwise "
                "preserve the state.\n"
                + specification
                + "\nNative example\n"
                + observation
            )
            prompt += (
                "\n" + reference() + "\nReturn only the positional module."
                if form == "pseudo"
                else "\nReturn only a JavaScript module assigning module.exports."
            )
            train.append(
                {
                    "id": f"cellular/encode/{lang}/{form}",
                    "split": "train",
                    **lineage(rules_key),
                    "provenance": [lineage(c["key"]), lineage("ALPACA")],
                    "language": lang,
                    "guest_language": lang,
                    "family": lang,
                    "form": form,
                    "track": "encode",
                    "task_mode": "interpreter_encode",
                    "messages": [
                        {"role": "user", "content": prompt},
                        {"role": "assistant", "content": answer, "train": True},
                    ],
                }
            )
        print(
            lang,
            len(checked),
            sum(c["split"] == "dev" for c, r, s in checked),
            "held",
            flush=True,
        )
    write(OUT / "artifacts.json", bank)
    dump(OUT / "qualification.jsonl", audit)
    exports = {
        "train": dump(OUT / "train.jsonl", train),
        "dev": dump(OUT / "dev.jsonl", dev),
        "dev_private": dump(OUT / "dev.private.jsonl", oracles),
        "artifacts": digest((OUT / "artifacts.json").read_bytes()),
    }
    notices = OUT / "notices"
    notices.mkdir(exist_ok=True)
    pins = {}
    for key, (repo, rev, license_name, path, _) in PINS.items():
        if key == "golly":
            continue
        raw = git(key, "show", rev + ":" + path)
        (notices / key).write_bytes(raw)
        pins[key] = {
            "repo": repo,
            "revision": rev,
            "license": license_name,
            "sha256": digest(raw),
        }
    report = {
        "exports": exports,
        "train_rows": len(train),
        "dev_prompts": len(dev),
        "pins": pins,
        "rows_per_language": Counter(r["language"] for r in train),
        "rows_per_mode": Counter(r["task_mode"] for r in train),
        "rows_per_form": Counter(r["form"] for r in train),
        "families": list(SPECS),
        "trainer": qualify_trainer(train),
        "distinct_programs": {
            s: len(
                {
                    (r["language"], r["guest_sha256"])
                    for r in audit
                    if r.get("split") == s
                }
            )
            for s in ("train", "dev")
        },
        "wrong_grid_changes": {
            s: sum(r["changed_by_wrong_grid"] for r in audit if r.get("split") == s)
            for s in ("train", "dev")
        },
        "excluded": [r for r in audit if r["decision"] == "excluded"],
    }
    write(OUT / "report.json", report)
    manifest = release(OUT, "cellular-guests")
    for spec in manifest["inventory_entry"]["supporting_notices"]:
        spec["path"] = next(v[3] for v in PINS.values() if v[0] == spec["repo"])
    write(OUT / "source-manifest.json", manifest)
    subprocess.run(
        [
            sys.executable,
            HERE.parent / "encoder_campaign/course_views.py",
            "--manifest",
            OUT / "source-manifest.json",
        ],
        check=True,
    )


if __name__ == "__main__":
    main()
