"""Specialize real Cookiecutter projects and compare their native filesystem worlds."""

import argparse
from base64 import b64encode
from fnmatch import fnmatchcase
from hashlib import sha256
import importlib.metadata
import json
from pathlib import Path
import shutil
import stat
from statistics import median
import subprocess
import sys
from tempfile import TemporaryDirectory
from textwrap import indent
from time import perf_counter_ns

from binaryornot.check import is_binary
from cookiecutter.prompt import prompt_for_config
from cookiecutter.utils import create_env_with_context
from jinja2 import meta

HERE = Path(__file__).resolve().parent
TRAIN = {"pypackage", "django"}
MODEL = "thinkingmachines/Inkling-2-Mini:peft:65536:free"


def dump(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def digest(data):
    return sha256(data).hexdigest()


def checkout(source, entry):
    if not (source / ".git").exists():
        source.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "-C", source, "init", "-q"], check=True, timeout=30)
    head = subprocess.run(["git", "-C", source, "rev-parse", "--verify", "HEAD"], capture_output=True)
    if head.returncode:
        for command in (
            ["fetch", "-q", "--depth", "1", entry["repository"], entry["revision"]],
            ["checkout", "-q", "--detach", "FETCH_HEAD"],
        ):
            subprocess.run(["git", "-C", source, *command], check=True, timeout=90)
    revision = subprocess.check_output(["git", "-C", source, "rev-parse", "HEAD"], text=True).strip()
    if revision != entry["revision"]:
        raise ValueError(f"unwanted source revision {revision}")
    if subprocess.check_output(["git", "-C", source, "status", "--porcelain"]):
        raise ValueError("workload checkout is dirty")
    roots = [path for path in source.iterdir() if path.is_dir() and "{{cookiecutter." in path.name]
    [root] = roots
    return root


def read_context(source, overrides):
    config = json.loads((source / "cookiecutter.json").read_bytes())
    for key, value in overrides.items():
        if isinstance(config[key], list):
            assert value in config[key], (key, value)
            config[key] = [value, *(option for option in config[key] if option != value)]
        else:
            config[key] = value
    return {"cookiecutter": prompt_for_config({"cookiecutter": config}, no_input=True)}


def compile_plan(root_name, files):
    start = perf_counter_ns()
    env = create_env_with_context({"cookiecutter": {}})
    modules = {}

    def template(source, name=None):
        normalized = source.replace("\r\n", "\n").replace("\r", "\n")
        if not any(delimiter in normalized for delimiter in ("{{", "{%", "{#")):
            return repr(normalized if env.keep_trailing_newline else normalized.removesuffix("\n"))
        if any(True for _ in meta.find_referenced_templates(env.parse(source))):
            raise ValueError(f"template dependencies are outside the selected source set: {name}")
        code = env.compile(source, name=name, raw=True)
        function = f"template_{len(modules)}"
        modules[function] = (
            f"def {function}(environment):\n"
            '    __file__ = "compiled-scaffold"\n'
            f"{indent(code, '    ')}\n"
            "    return locals()\n"
        )
        return function

    root = template(root_name)
    directories = set()
    file_plan = []
    inputs = []
    for name, file in files.items():
        directories.update(str(parent) for parent in Path(name).parents if str(parent) != ".")
        mode = stat.S_IMODE(file.stat().st_mode)
        raw = file.read_bytes()
        path = template(name)
        if is_binary(str(file)):
            body = repr(raw)
            newline = None
            inputs.append({"path": name, "mode": mode, "base64": b64encode(raw).decode()})
        else:
            with file.open(encoding="utf-8") as incoming:
                incoming.readline()
                newline = incoming.newlines
            if isinstance(newline, tuple):
                newline = newline[0]
            text = raw.decode("utf-8")
            body = template(text, name)
            inputs.append({"path": name, "mode": mode, "text": text})
        file_plan.append(f"        ({path}, {mode:#o}, {body}, {newline!r}),")
    dir_plan = [f"        {template(name)}," for name in sorted(directories)]
    source = "\n".join([
        "from cookiecutter.utils import create_env_with_context",
        "from runtime import generate", "", *modules.values(),
        "PLAN = (", f"    {root},", "    (", *dir_plan, "    ),",
        "    (", *file_plan, "    ),", ")", "",
        "def apply(context, output):",
        "    return generate(PLAN, create_env_with_context(context), context, output)", "",
    ])
    return source, inputs, {
        "residual_bytes": len(source.encode()),
        "static_source_bytes": len(root_name.encode()) + sum(
            len(name.encode()) + file.stat().st_size for name, file in files.items()
        ),
        "compiled_templates": len(modules),
        "specialization_ns": perf_counter_ns() - start,
    }


def observe(route, source, context, repeat, work, focus=None):
    result = subprocess.run(
        [sys.executable, "-B", "observe.py", route, str(source), str(repeat), focus or ""],
        cwd=work, input=dump(context), capture_output=True, text=True, timeout=80,
    )
    if result.returncode:
        raise RuntimeError(result.stderr.strip())
    return json.loads(result.stdout)


def make_row(key, split, kind, prompt, completion, provenance, renderer):
    messages = [{"role": "user", "content": prompt}]
    full_messages = [*messages, {"role": "assistant", "content": completion}]
    from tinker_cookbook.renderers import TrainOnWhat

    supervision = renderer.build_supervised_examples(
        [{**message, "trainable": message["role"] == "assistant"} for message in full_messages],
        train_on_what=TrainOnWhat.CUSTOMIZED,
        effort=0.0,
    )
    tokens = max(int(model_input.length) for model_input, _ in supervision)
    if tokens > 65536:
        raise ValueError(f"Rendered sequence exceeds context limit: {tokens}")
    return {
        "id": key, "split": split, "track": "futamura", "language": "python",
        "passed": True, "messages": full_messages if split == "train" else messages,
        "metadata": {
            **provenance, "projection": "F1", "task": kind,
            "tokenizer_model": MODEL, "context_tokens": tokens,
            "supervised_tokens": sum(sum(bool(weight) for weight in weights) for _, weights in supervision),
            "prompt_tokens": int(renderer.build_generation_prompt(messages, effort=0.0).length),
        },
    }


def collect_group(project, group, patterns, repo, root, contexts, repeat, output, renderer):
    tracked = subprocess.check_output([
        "git", "-C", root.parent, "ls-files", "-z", "--", root.name,
    ]).decode().split("\0")
    paths = sorted(Path(name).relative_to(root.name).as_posix() for name in tracked if name)
    files = {name: root / name for name in paths if any(fnmatchcase(name, pattern) for pattern in patterns)}
    if not files or any(path.is_symlink() for path in files.values()):
        raise ValueError(f"empty or unsupported source selection: {patterns}")
    key = f"scaffold/{project}/{group}"
    split = "train" if project in TRAIN else "dev"
    source, inputs, cost = compile_plan(root.name, files)
    evidence = output / project / group
    evidence.mkdir(parents=True, exist_ok=True)
    focus = next((
        entry["path"] for entry in inputs
        if entry.get("text") and "{{" in entry["text"]
        and not any(delimiter in entry["path"] for delimiter in ("{{", "{%"))
        and len(entry["text"]) <= 2300
    ), None)
    artifact = evidence / "residual.py"
    artifact.write_text(source)
    receipt = {
        "id": key, "split": split, **cost,
        "oss_url": repo["repository"], "oss_commit": repo["revision"], "oss_license": repo["license"],
        "oss_files": [f"{root.name}/{name}" for name in files],
        "residual_sha256": digest(source.encode()), "focus": focus, "cases": [], "failures": [],
    }
    rows = []
    with TemporaryDirectory() as work_path, TemporaryDirectory() as project_path:
        work = Path(work_path)
        project_copy = Path(project_path)
        for name, path in files.items():
            copy = project_copy / root.name / name
            copy.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, copy)
        for file in ("runtime.py", "observe.py"):
            shutil.copyfile(HERE / file, work / file)
        shutil.copyfile(artifact, work / "residual.py")
        wrong_source, _, _ = compile_plan(root.name, dict(list(files.items())[:-1]))
        (work / "wrong.py").write_text(wrong_source)
        for index, context in enumerate(contexts):
            try:
                native = observe("native", project_copy, context, repeat, work, focus)
                target = observe("target", "residual.py", context, repeat, work, focus)
                wrong = observe("target", "wrong.py", context, 1, work)
                native_world = native["world"]
                target_world = target["world"]
                if native_world != target_world:
                    differences = sorted(
                        path for path in native_world["tree"].keys() | target_world["tree"].keys()
                        if native_world["tree"].get(path) != target_world["tree"].get(path)
                    )
                    raise ValueError(f"target changed native world: {differences}")
                if native_world["tree"] == wrong["world"]["tree"]:
                    raise ValueError("omission control reached the same native tree")
                case = {
                    "case": index, "context": context, "native": native, "target": target,
                    "omission_control_rejected": True,
                }
                receipt["cases"].append(case)
            except Exception as error:
                receipt["failures"].append({"case": index, "error": str(error)})
    basename = {"root": root.name, "files": inputs}
    (evidence / "static-input.json").write_text(dump(basename) + "\n")
    for route in ("native", "target"):
        times = [elapsed for case in receipt["cases"] for elapsed in case[route]["elapsed_ns"]]
        if times:
            receipt[f"{route}_median_ns"] = median(times)
    (evidence / "receipt.json").write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n")
    if len(receipt["cases"]) != len(contexts):
        return receipt, []
    provenance = {
        field: receipt[field] for field in ("oss_url", "oss_commit", "oss_license", "oss_files", "residual_sha256")
    }
    provenance["native_receipt"] = str((evidence / "receipt.json").relative_to(output))
    provenance["native_receipt_sha256"] = digest((evidence / "receipt.json").read_bytes())
    compile_prompt = (
        "Specialize this Cookiecutter project template slice into one Python module. "
        "Return a complete Python module with apply(context, output), no Markdown. "
        "Context contains the resolved cookiecutter dictionary. Use Cookiecutter 2.6.0 and "
        "Jinja 3.1.6 runtime objects. Import generate(plan, environment, context, output) "
        "from the supplied runtime module. A plan is (root, directories, files); each file "
        "record is (path, permission_bits, body, newline). A path or text body is a constant "
        "string or precompiled Jinja namespace factory accepting environment. A binary body "
        "is bytes. Apply must create the complete project and return its root name. "
        "Jinja template compilation is unavailable at Apply time.\n\n"
        f"Runtime:\n{(HERE / 'runtime.py').read_text()}\nStatic input:\n{dump(basename)}"
    )
    rows.append(make_row(key + "/compile", split, "compile", compile_prompt, source, provenance, renderer))
    dynamic_worlds = set()
    for case in receipt["cases"]:
        world = case["native"]["world"]
        rendered_names = list(world["tree"])
        # Keep Apply labels semantic and flat. Byte digests stay in native receipts.
        observation = {"return": world["return"], "paths": rendered_names}
        focus_instruction = ""
        if focus:
            observation["text"] = world["text"]
            focus_instruction = (
                f" Include the exact generated UTF-8 contents of {focus} relative to "
                "the project root in text."
            )
        if dump(observation) in dynamic_worlds:
            continue
        dynamic_worlds.add(dump(observation))
        apply_prompt = (
            "Given this compiled Cookiecutter residual and resolved runtime context, apply it "
            "to an empty directory. Return only JSON with the relative project root name in "
            "return and the sorted relative paths of every created file and directory in paths."
            f"{focus_instruction}\n\n"
            f"Residual:\n{source}\nContext:\n{dump(case['context'])}"
        )
        rows.append(make_row(key + f"/apply-{case['case']}", split, "apply", apply_prompt, dump(observation),
                             {**provenance, "native_case": case["case"]}, renderer))
    return receipt, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/futamura-scaffold"))
    parser.add_argument("--panel", type=Path, default=HERE / "panel.json")
    parser.add_argument("--repeat", type=int, default=5)
    parser.add_argument("--resume", action="store_true", help="reuse complete, matching groups")
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("--repeat must be positive")
    output = args.out.resolve()
    output.mkdir(parents=True, exist_ok=True)
    from tinker_cookbook import model_info
    from tinker_cookbook.renderers import get_renderer
    from tinker_cookbook.tokenizer_utils import get_tokenizer

    renderer = get_renderer(model_info.get_recommended_renderer_name(MODEL), get_tokenizer(MODEL))
    panel = json.loads(args.panel.read_bytes())
    report = {
        "python": sys.version, "cookiecutter": importlib.metadata.version("cookiecutter"),
        "jinja2": importlib.metadata.version("jinja2"), "repeat": args.repeat, "groups": {}, "errors": {},
    }
    toolchain = {
        file: digest((HERE / file).read_bytes())
        for file in ("collect.py", "observe.py", "runtime.py")
    }
    datasets = {split: output / f".{split}.jsonl.tmp" for split in ("train", "dev")}
    for dataset in datasets.values():
        dataset.write_text("")
    for project, repo in panel.items():
        try:
            root = checkout(output / "source" / project, repo)
            contexts = [read_context(root.parent, variant) for variant in repo["variants"]]
            license_path = output / "licenses" / project
            license_path.parent.mkdir(exist_ok=True)
            shutil.copyfile(root.parent / "LICENSE", license_path)
        except Exception as error:
            report["errors"][project] = str(error)
            print(f"{project}: {error}", file=sys.stderr, flush=True)
            continue
        for group, patterns in repo["groups"].items():
            try:
                evidence = output / project / group
                marker = evidence / "qualified.json"
                receipt_path = evidence / "receipt.json"
                residual = evidence / "residual.py"
                key = digest(dump([
                    repo, group, toolchain, args.repeat, sys.version, MODEL,
                    report["cookiecutter"], report["jinja2"],
                ]).encode())
                cached = json.loads(marker.read_bytes()) if args.resume and marker.exists() else {}
                if (
                    cached.get("key") == key and receipt_path.exists() and residual.exists()
                    and cached["receipt_sha256"] == digest(receipt_path.read_bytes())
                    and cached["residual_sha256"] == digest(residual.read_bytes())
                ):
                    receipt = json.loads(receipt_path.read_bytes())
                    rows = cached["rows"]
                else:
                    receipt, rows = collect_group(
                        project, group, patterns, repo, root, contexts, args.repeat, output, renderer
                    )
                    if rows:
                        staged = marker.with_suffix(".tmp")
                        staged.write_text(dump({
                            "key": key, "receipt_sha256": digest(receipt_path.read_bytes()),
                            "residual_sha256": receipt["residual_sha256"], "rows": rows,
                        }))
                        staged.replace(marker)
                report["groups"][f"{project}/{group}"] = {
                    key: value for key, value in receipt.items() if key != "cases"
                }
                report["groups"][f"{project}/{group}"].update(cases=len(receipt["cases"]), rows=len(rows))
                for row in rows:
                    with datasets[row["split"]].open("a") as stream:
                        print(dump(row), file=stream)
            except Exception as error:
                report["errors"][f"{project}/{group}"] = str(error)
            group_id = f"{project}/{group}"
            summary = report["groups"].get(group_id)
            if summary:
                print(f"{group_id}: {summary['cases']} qualified cases, {summary['rows']} rows", flush=True)
                for failure in summary["failures"]:
                    print(f"{group_id}: {failure}", file=sys.stderr, flush=True)
            else:
                print(f"{group_id}: {report['errors'][group_id]}", file=sys.stderr, flush=True)
    for split, dataset in datasets.items():
        dataset.replace(output / f"{split}.jsonl")
    (output / "observed.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    if report["errors"] or any(group["failures"] for group in report["groups"].values()):
        sys.exit(1)


if __name__ == "__main__":
    main()
