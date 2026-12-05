"""Train interpreter construction with artifact-dependent end-to-end execution reward."""

from pathlib import Path
import json
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "cellular"))
from course import (
    CAT,
    PINS,
    ROOT,
    blob,
    digest,
    dump,
    invoke,
    mounts_for,
    native_process_limit,
    parse,
    patterns,
    wire,
    write,
)
from course import lineage as cell_lineage
from crossplay import independent
from tinker_multimodal.encoder_downstream import (
    ExecutorReply,
    evaluate_encoder,
    executor_prompt,
    validate_encoder_row,
)
from tinker_multimodal.large_repo_env import format_tool_call
from tinker_multimodal.multi_env import create_interactive_env
from tinker_multimodal.pseudo_notation import module_document, restore_module
from tinker_multimodal.pseudo_package import execute
from tinker_multimodal.pseudo_runner import run
from tinker_multimodal.repo_artifact import publish, checkout
from tinker_multimodal.repo_source_pages import read_source

OUT = ROOT / "runs/guest-encoder-worlds"
URI = ROOT / "runs/uri-guest"
CELL = ROOT / "runs/cellular-guests"
EXTRA = {
    "python-hyper": (
        "python-hyper/uritemplate",
        "8e46228e5a1ad3f688b21c6b3917d15dd0f7c581",
        "Apache-2.0",
        "LICENSE.APACHE",
        URI / "cache/native",
    ),
    "nst": (
        "nst/Wireworld",
        "4cf75abe2c412e724351a0fa5073595ec4262d71",
        "MIT",
        "LICENSE",
        CELL / "swift",
    ),
}
ENTRY = "interpreter.js"


def git(path, *args):
    return subprocess.check_output(["git", "-C", path, *args], timeout=45)


def extra_pin(key):
    repo, rev, lic, _, _ = EXTRA[key]
    return {
        "oss_repo": "https://github.com/" + repo,
        "oss_commit": rev,
        "oss_license": lic,
    }


def setup():
    OUT.mkdir(exist_ok=True, parents=True)
    for repo, rev, _, _, path in EXTRA.values():
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run(["git", "init", "-q", path], check=True)
            git(path, "fetch", "--depth=1", "https://github.com/" + repo, rev)
            git(path, "checkout", "--detach", rev)
        assert git(path, "rev-parse", "HEAD").decode().strip() == rev
        assert not git(path, "status", "--porcelain", "--untracked-files=no")
    (OUT / "notices").mkdir(exist_ok=True)
    notices = []
    for key, (repo, rev, lic, notice, path) in EXTRA.items():
        raw = git(path, "show", rev + ":" + notice)
        (OUT / "notices" / key).write_bytes(raw)
        notices.append(
            {
                "repo": repo,
                "revision": rev,
                "license": lic,
                "path": notice,
                "sha256": digest(raw),
                "runs_copy": "guest-encoder-worlds/notices/" + key,
            }
        )
    return notices


def fixture(ident, program, bindings, value):
    return {
        "fixture": {
            "id": ident,
            "calls": [{"method": None, "args": [program, bindings]}],
        },
        "observable": {"calls": [{"return": value}], "world": [], "root_mode": 448},
    }


def uri():
    with tempfile.TemporaryDirectory() as work:
        mounts = mounts_for(Path(work), {}) + [
            "--ro-bind",
            str(EXTRA["python-hyper"][4]),
            "/source",
            "--ro-bind",
            str(HERE / "uri_cases.py"),
            "/capture.py",
        ]

        def capture():
            code, stdout, stderr, _ = invoke(
                mounts,
                ["/usr/bin/python3", "-B", "/capture.py"],
                cwd="/work",
                memory_mb=512,
                env={"PYTHONPATH": "/source"},
                seconds=15,
                process_limit=native_process_limit(),
            )
            if code or stderr or any(Path(work).iterdir()):
                raise ValueError(stderr.decode()[-350:])
            return json.loads(stdout)

        triples = capture()
        assert triples == capture()
    prior = [
        json.loads(line) for line in (URI / "native.jsonl").read_bytes().splitlines()
    ]
    exposed = {r["program"] for r in prior}
    private = [
        fixture(f"numeric-{i}", program, env, value)
        for i, (program, env, value) in enumerate(triples)
        if program not in exposed
    ]
    real = [r for r in prior if r["split"] == "train" and r["decision"] == "accepted"]
    example = next(
        r for r in real if r["program"] == "{/id*}" and r["native"] == "/person/albums"
    )
    public = [
        fixture(
            "collection-expansion",
            example["program"],
            example["input"],
            example["native"],
        )
    ]
    artifact = json.loads((URI / "artifacts.json").read_bytes())
    wrong = run(
        "compile",
        source=artifact["host"]["source"].replace(
            "const explode = match[2] === '*';", "const explode = false;"
        ),
    )
    repo, rev, lic = (
        "std-uritemplate/std-uritemplate",
        "e03fc305f2d3ae56529c513d541cad216d582bf6",
        "Apache-2.0",
    )
    src = {
        "oss_repo": "https://github.com/" + repo,
        "oss_commit": rev,
        "oss_license": lic,
    }
    enc = json.loads(next((URI / "course-views/encode.jsonl").open()))
    rules = enc["messages"][0]["content"].split("\nPublic native examples")[0]
    return {
        "name": "URI Template",
        "src": src,
        "related": [
            extra_pin("python-hyper"),
            {
                "oss_repo": "https://github.com/uri-templates/uritemplate-test",
                "oss_commit": "4171dac22aa67fc710b3f6df308a50bd08552986",
                "oss_license": "Apache-2.0",
            },
        ],
        "workspace": {"semantics.txt": rules},
        "public": public,
        "private": private,
        "ref": parse(artifact["pseudo"]["text"]),
        "wrong": wrong,
    }


def cellular():
    bank = json.loads((CELL / "artifacts.json").read_bytes())
    boards = []
    for path in sorted(EXTRA["nst"][4].glob("SampleFiles/*.wwd")):
        raw = git(
            EXTRA["nst"][4], "show", EXTRA["nst"][1] + ":SampleFiles/" + path.name
        ).decode()
        assert set(raw) <= set(" .=*\r\n")
        boards.append(
            (path.name, raw.translate(str.maketrans({".": "=", "=": "-", "*": "#"})))
        )
    prior_boards = {c["program"].strip() for c in patterns()}
    assert len({p for _, p in boards}) == 5 and not any(
        p.strip() in prior_boards for _, p in boards
    )
    previous = next(c for c in patterns() if c["source_path"] == "circuits/squares.txt")
    programs = [previous["program"]] + [b for _, b in boards]
    cases = {}
    for lang in ("Wireworld", "Circute"):
        observed = independent(lang, programs)
        assert observed == independent(lang, programs)
        cases[lang] = [
            fixture(label, p, {"generations": 2, "guess": False}, frames[1])
            for label, p, frames in zip(
                ["public-squares"] + [n for n, _ in boards],
                programs,
                observed,
                strict=True,
            )
        ]
    assert cases["Wireworld"][0]["observable"] != cases["Circute"][0]["observable"]
    for lang, other, key, path in (
        ("Wireworld", "Circute", "ALPACA", "eg/wireworld/src/wireworld.alp"),
        ("Circute", "Wireworld", "Circute", "src/circute.alp"),
    ):
        yield {
            "name": lang,
            "src": cell_lineage(key),
            "related": [extra_pin("nst"), cell_lineage("wire"), cell_lineage("ALPACA")],
            "workspace": {
                "rules.alp": blob(key, path),
                "semantics.txt": "Apply the public state and class rules synchronously on an infinite blank background. "
                "The input object specifies generations and a fixed Boolean guess. Return origin and frame, including a newline after every row of the complete occupied bounding rectangle.",
            },
            "public": cases[lang][:1],
            "private": cases[lang][1:],
            "ref": parse(bank[lang]["pseudo"]["text"]),
            "wrong": parse(bank[other]["pseudo"]["text"]),
        }


def check_and_publish(spec, out=OUT):
    store = out / "objects"
    ref = {ENTRY: spec["ref"]}
    wrong = {ENTRY: spec["wrong"]}
    name = spec["name"]
    row = {
        "id": "encode-live-interpreter/" + name,
        "schema": "repo-transform-cli/v1",
        "split": "train",
        "track": "interpreter_encode_world",
        "source_language": name,
        "guest_language": name,
        "language": "lm.pseudo/1",
        "source_entry": ENTRY,
        "source_files": list(spec["workspace"]),
        **spec["src"],
        "provenance": spec["related"],
        "prompt": "Write a reusable interpreter for "
        + name
        + " from its operational description and public example. Write interpreter.js.ir.json to dst:// "
        "with the shared IR module notation. Its CommonJS export accepts (guestProgram,input). Publish the working interpreter after checking it.",
        "verifier": {
            "kind": "repo_transform_cli",
            "workspace_files": spec["workspace"],
            "public_cases": spec["public"],
            "private_cases": spec["private"],
            "target_contract": {
                "language": "lm.pseudo/1",
                "entry": ENTRY + ".ir.json",
                "build_cmd": [],
                "run_interface": {"kind": "pseudo_apply", "exports": ["commonjs"]},
            },
        },
    }
    contract = row["verifier"]["target_contract"]
    validate_encoder_row(row)
    mismatch = 0
    for c in spec["public"] + spec["private"]:
        observed, _ = execute("pseudo", ref, ENTRY, c["fixture"])
        assert observed == c["observable"], name
        alternate, _ = execute("pseudo", wrong, ENTRY, c["fixture"])
        if c in spec["private"]:
            mismatch += alternate != observed
    assert mismatch > 0
    with create_interactive_env(
        row, repo_store=store, max_turns=32, obs_role="tool"
    ) as env:

        def tool(action, **args):
            result = env.step(format_tool_call(action, args)).tool_result
            if not result["ok"]:
                raise ValueError(str(result)[:600])
            return result

        for path, contents in spec["workspace"].items():
            read_source(env, path, contents)

        def edit(tree):
            return tool(
                "repo.edit",
                edits=[
                    {
                        "file": "dst://" + ENTRY + ".ir.json",
                        "content": wire(module_document(tree)),
                    }
                ],
            )

        failure_prefix = len(env.messages)
        edit(spec["wrong"])
        assert not tool("repo.run_test")["passed"]
        repair_start = len(env.messages)
        edit(spec["ref"])
        assert tool("repo.run_test")["passed"]
        result = env.step("Publish the reusable interpreter.")
        assert result.passed, result.metrics
        handle = result.metrics["artifact"]
        messages = []
        for i, original in enumerate(env.messages):
            message = dict(original)
            if message["role"] == "assistant":
                message["trainable"] = not (failure_prefix <= i < repair_start)
            elif message["role"] == "tool":
                feedback = json.loads(message["content"])
                if "run_seconds" in feedback:
                    del feedback["run_seconds"]
                    message["content"] = json.dumps(feedback)
            messages.append(message)
    with checkout(store, handle["artifact_id"]) as (_, tree):
        submitted = {
            ENTRY: restore_module(
                json.loads((tree / (ENTRY + ".ir.json")).read_bytes())
            )
        }
    assert submitted == ref
    suppliers = {
        executor_prompt(submitted, ENTRY, c["fixture"]): wire(c["observable"])
        for c in spec["private"]
    }
    assert len(suppliers) == len(spec["private"])

    def grade(fn):
        return evaluate_encoder(row, store, handle, fn)

    positive = grade(lambda prompt: ExecutorReply(suppliers[prompt]))
    assert positive["score"] == 1 and positive["status"] == "ok"
    negative = grade(lambda prompt: ExecutorReply("null"))
    assert negative["score"] == 0 and negative["status"] == "executor_mismatch"
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        (root / (ENTRY + ".ir.json")).write_text(wire(module_document(spec["wrong"])))
        alternative = publish(root, store, **contract)

    def unexpected(_):
        raise AssertionError(
            "an invalid machine result reached the downstream executor"
        )

    machine = evaluate_encoder(row, store, alternative, unexpected)
    assert machine["score"] == 0 and machine["status"] == "machine_mismatch"
    teacher = {
        **{
            k: row[k]
            for k in (
                "oss_repo",
                "oss_commit",
                "oss_license",
                "provenance",
                "split",
                "language",
                "guest_language",
            )
        },
        "id": row["id"] + "/reference-repair",
        "task_id": row["id"],
        "track": "interpreter_encode_world_repair",
        "passed": True,
        "messages": messages,
        "artifact": handle,
    }
    return (
        row,
        teacher,
        {
            "public": len(spec["public"]),
            "concealed": len(spec["private"]),
            "concealed_substitution_failures": mismatch,
            "correct_reference_reply": positive["status"],
            "wrong_downstream_reply": negative["status"],
            "wrong_artifact": machine["status"],
            "artifact": handle["artifact_id"],
        },
    )


def main():
    notices = setup()
    train, teachers, evidence = [], [], {}
    for spec in (uri(), *cellular()):
        name = spec["name"]
        # The complete verified response and original trajectory stay recoverable across attempts.
        fingerprint = digest(
            wire(
                [
                    spec,
                    digest(Path(__file__).read_bytes()),
                    *[
                        digest((ROOT / p).read_bytes())
                        for p in (
                            "tools/lm_pseudo/core.mjs",
                            "tools/lm_pseudo/worker.mjs",
                            "training/tinker_multimodal/encoder_downstream.py",
                            "training/tinker_multimodal/pseudo_package.py",
                            "training/tinker_multimodal/free_pseudo.py",
                            "training/tinker_multimodal/transform_cli.py",
                        )
                    ],
                ]
            ).encode()
        )
        saved = OUT / "checkpoints" / (fingerprint + ".json")
        try:
            if saved.exists():
                row, teacher, report = json.loads(saved.read_bytes())
                with checkout(OUT / "objects", report["artifact"]) as (_, tree):
                    assert (tree / (ENTRY + ".ir.json")).is_file()
            else:
                row, teacher, report = check_and_publish(spec)
                write(saved, [row, teacher, report])
        except (
            ValueError,
            RuntimeError,
            AssertionError,
            KeyError,
            subprocess.SubprocessError,
            OSError,
        ) as exc:
            write(
                OUT / "errors" / (fingerprint + ".json"),
                {"name": name, "error": str(exc)[:700]},
            )
            continue
        train.append(row)
        teachers.append(teacher)
        evidence[spec["name"]] = report
        print(spec["name"], report, flush=True)
    if len(train) != 3:
        raise RuntimeError(
            "Incomplete interpreter panel, see runs/guest-encoder-worlds/errors; qualified captures were retained."
        )
    exports = {
        kind: dump(OUT / (kind + ".jsonl"), rows)
        for kind, rows in (("train", train), ("teacher", teachers))
    }
    write(
        OUT / "report.json",
        {
            "exports": exports,
            "languages": evidence,
            "scope": "Native fixtures and deterministic downstream response controls; no model inference.",
        },
    )
    ident = "native-generated-guest-interpreter-worlds"
    sources = {k: "guest-encoder-worlds/" + k + ".jsonl" for k in exports}
    write(
        OUT / "registry-entries.json",
        {
            "inventory": [
                {
                    "id": ident,
                    "evidence": "native_reference",
                    "operator": "interpreter",
                    "path": "guest-encoder-worlds/report.json",
                    "rows": list(sources.values()),
                    "select": ["exports", "languages", "scope"],
                    "row_sha256": {p: ["exports", k] for k, p in sources.items()},
                    "supporting_notices": notices,
                    "workload": "interpreter_emission_and_downstream_execution",
                }
            ],
            "auxiliary_sources": [
                {
                    "inventory": ident,
                    "path": path,
                    "pool": (
                        "visual_loop_sources"
                        if k == "train"
                        else "likelihood_rl_sources"
                    ),
                }
                for k, path in sources.items()
            ],
        },
    )


if __name__ == "__main__":
    main()
