"""Replay published template programs and their authored outputs through five independent native engines."""

import base64
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess
import tempfile
import json5

from tinker_multimodal import transform_script, repo_snapshot
from tinker_multimodal.transform_cli import invoke, observe

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OUT = ROOT / "runs/mustache-course"
PINS = json.loads((HERE / "pins.json").read_bytes())
ENGINES = tuple(k for k in PINS if k != "spec")
ADAPTER = {
    "chevron": "import chevron\ndef render(t, d, p):\n    return chevron.render(t, data=d, partials_path=None, partials_dict=p)",
    "pystache": "import pystache\ndef render(t, d, p):\n    return pystache.Renderer(partials=p).render(t, d)",
    "mustache.js": "import M from './mustache.mjs';\nconst render = (t,d,p) => M.render(t,d,p);",
    "hogan.js": "import H from './lib/hogan.js';\nconst render = (t,d,p) => H.compile(t).render(d,p);",
}


def dump(obj):
    return json.dumps(
        obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode()


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(path)


def sha(data):
    return sha256(data).hexdigest()


def encode(data):
    return base64.b64encode(data).decode()


def ref(name):
    return {k: PINS[name][k] for k in ("repo", "revision", "license")}


def git(name, *args):
    return subprocess.check_output(["git", "-C", str(OUT / name), *args], timeout=45)


def prepare(name):
    checkout = OUT / name
    if not (checkout / ".git").exists():
        checkout.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "init", "-q", str(checkout)], check=True)
    if subprocess.run(
        ["git", "-C", str(checkout), "cat-file", "-e", PINS[name]["revision"]],
        capture_output=True,
    ).returncode:
        git(name, "fetch", "--depth=1", PINS[name]["repo"], PINS[name]["revision"])


def blob(name, path):
    return git(name, "show", PINS[name]["revision"] + ":" + path)


def paths(name):
    return (
        git(name, "ls-tree", "-r", "--name-only", PINS[name]["revision"])
        .decode()
        .splitlines()
    )


def contract(name):
    lang = PINS[name]["language"]
    return dict(
        language=lang,
        entry={"python": "main.py", "javascript": "main.mjs", "ruby": "main.rb"}[lang],
        build_cmd=[],
        run_interface={"kind": "cli", "exports": ["program"]},
    )


def files(name):
    lang = PINS[name]["language"]
    found = {"LICENSE": blob(name, "LICENSE").decode()}
    for path in paths(name):
        parts = Path(path).parts
        if name == "mustache.js" and path == "mustache.js":
            found["mustache.mjs"] = blob(name, path).decode()
        elif (
            name == "hogan.js"
            and path.startswith("lib/")
            and path.endswith(".js")
            or (
                name == "mustache-ruby"
                and path.startswith("lib/")
                and path.endswith(".rb")
            )
            or (
                lang == "python"
                and path.startswith(name + "/")
                and path.endswith(".py")
                and "tests" not in parts
            )
        ):
            found[path] = blob(name, path).decode()
    if name == "pystache" and "pystache/_version.py" not in found:
        found["pystache/_version.py"] = (
            "__version__ = '0+git." + PINS[name]["revision"][:12] + "'\n"
        )
    entry = contract(name)["entry"]
    found[entry] = (
        (HERE / "main.rb").read_text()
        if lang == "ruby"
        else (HERE / (lang + ".tmpl")).read_text().replace("LOAD_ENGINE", ADAPTER[name])
    )
    return found


def samples():
    rows = []
    for f in paths("spec"):
        if not re.fullmatch(r"specs/[a-z]+\.json", f):
            continue
        d = json.loads(blob("spec", f))
        for test in d["tests"]:
            if not isinstance(test.get("data"), dict):
                continue
            rows.append(
                dict(
                    project="spec",
                    group=Path(f).stem,
                    id=f + "/" + test["name"],
                    template=test["template"],
                    data=test["data"],
                    partials=test.get("partials", {}),
                    expected=test["expected"],
                )
            )
    available = set(paths("mustache.js"))
    for f in sorted(available):
        if not f.startswith("test/_files/") or not f.endswith(".mustache"):
            continue
        base = f[:-9]
        if any(
            s in base.lower()
            for s in ("prototype", "injection", "exploit", "vuln", "malicious")
        ):
            continue
        view = next(
            (base + ext for ext in (".js", ".cjs") if base + ext in available), None
        )
        if not view or base + ".txt" not in available:
            continue
        raw = blob("mustache.js", view).decode().strip().removesuffix(";").strip()
        if raw.startswith("(") and raw.endswith(")"):
            raw = raw[1:-1]
        try:
            data = json5.loads(raw)
        except ValueError:
            continue
        if not isinstance(data, dict):
            continue
        parts = (
            {"partial": blob("mustache.js", base + ".partial").decode()}
            if base + ".partial" in available
            else {}
        )
        rows.append(
            dict(
                project="mustache.js",
                group="library-tests",
                id=f,
                template=blob("mustache.js", f).decode(),
                data=data,
                partials=parts,
                expected=blob("mustache.js", base + ".txt").decode(),
            )
        )
    seen = set()
    unique = []
    for r in rows:
        key = sha(dump([r["template"], r["data"], r["partials"]]))
        if key not in seen:
            unique.append(r)
            seen.add(key)
    return unique


def case_for(rows, ident, *, public_manifest=False):
    jobs = []
    initial = {}
    outputs = {}
    for i, r in enumerate(rows):
        prefix = f"source/{i}/"
        tpl = prefix + "template.mustache"
        data = prefix + "context.json"
        out = f"generated/{i}/result"
        parts = {
            n: prefix + "partial-" + str(j) + ".mustache"
            for j, n in enumerate(r["partials"])
        }
        initial[tpl] = r["template"].encode()
        initial[data] = dump(r["data"])
        initial.update({p: r["partials"][n].encode() for n, p in parts.items()})
        outputs[out] = r["expected"].encode()
        jobs.append(dict(template=tpl, context=data, output=out, partials=parts))
    with tempfile.TemporaryDirectory() as work:
        for path, body in {**initial, **outputs}.items():
            f = Path(work) / path
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_bytes(body)
        manifest = [] if public_manifest else None
        state = repo_snapshot.snapshot(Path(work), manifest_out=manifest)
    return {
        **({"public_world_manifest": manifest} if public_manifest else {}),
        "id": ident,
        "stdin": encode(dump(jobs)),
        "files": {p: encode(v) for p, v in initial.items()},
        "authored_queries": [r["id"] for r in rows],
        "lineage": [ref(n) for n in sorted({r["project"] for r in rows})],
        "expected": {"world_sha256": state, "exit": 0, "stderr": "", "stdout": ""},
    }


def check_batch(selected, engine):
    c = case_for(selected, "native")
    with tempfile.TemporaryDirectory() as tmp:
        world = Path(tmp)
        for f, b64 in c["files"].items():
            f = world / f
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_bytes(base64.b64decode(b64))
        code, stdout, stderr, _ = invoke(
            [
                *engine.mounts,
                "--bind",
                tmp,
                "/world",
                "--tmpfs",
                "/tmp",
                "--dev",
                "/dev",
            ],
            engine.argv,
            cwd="/world",
            stdin=base64.b64decode(c["stdin"]),
            seconds=8,
            memory_mb=1792,
        )
        if code or stdout or stderr:
            raise ValueError(
                f"{code}: {(stdout+stderr).decode(errors='replace')[-350:]}"
            )
        return {
            r["id"]: (world / f"generated/{i}/result").read_bytes()
            for i, r in enumerate(selected)
        }


def main():
    for name in PINS:
        prepare(name)
    suite = samples()
    print("native guests", len(suite), flush=True)
    outputs = {}
    for name in ENGINES:
        f = files(name)
        root = OUT / "implementations" / name
        for p, text in f.items():
            save(root / p, text.encode())
        engine = transform_script.prepare(root, contract(name))
        cache = OUT / "checks" / (name + ".json")
        key = sha(
            dump(
                [
                    f,
                    suite,
                    PINS[name],
                    sha(Path(__file__).read_bytes()),
                    sha(Path(engine.argv[0]).read_bytes()),
                ]
            )
        )
        if cache.exists() and (stored := json.loads(cache.read_bytes()))["key"] == key:
            outputs[name] = stored["outputs"]
            continue
        results = {}
        failed = {}

        def check(batch):
            try:
                a = check_batch(batch, engine)
                b = check_batch(batch[::-1], engine)
                if a != b:
                    raise ValueError("two native worlds diverged")
                results.update({i: encode(data) for i, data in a.items()})
            except (OSError, ValueError) as err:
                if len(batch) > 1:
                    half = len(batch) // 2
                    check(batch[:half])
                    check(batch[half:])
                else:
                    failed[batch[0]["id"]] = str(err)

        # Detect a missing runtime before dividing expensive batches.
        try:
            check_batch(suite[:1], engine)
        except (ValueError, OSError) as exc:
            print(name, "unavailable", exc, flush=True)
            continue
        for i in range(0, len(suite), 24):
            check(suite[i : i + 24])
        outputs[name] = results
        save(cache, dump({"key": key, "outputs": results, "failed": failed}))
        print(name, len(results), "stable programs", len(failed), "omitted", flush=True)
    save(OUT / "native.json", dump({"samples": suite, "outputs": outputs}))


if __name__ == "__main__":
    main()
