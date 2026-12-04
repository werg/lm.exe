"""Reobserve literal pinned Toybox fixtures with BusyBox and Rust uutils."""
import argparse
import base64
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
from io import BytesIO
import json
from pathlib import Path
import re
import stat
import subprocess
import tarfile
import tempfile

from tinker_js.multimodal_stage17 import build_multimodal_sft_datums, dispatch_unified_verifier
from tinker_multimodal.transform_cli import VerificationError, compiler_mounts, invoke

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PIN = "6a0c0ef5eeb2c43e4feef9781398c1718b8bddcb"
ARCHIVE_SHA256 = "509706331d6df6e6756a8819a82934bcc801398a8d33a4335a5123ce5921a30a"
REPO = "https://github.com/landley/toybox"
APPLETS = ("basename", "base64", "cksum", "cmp", "comm", "cut", "dirname", "expand", "fold", "head",
           "md5sum", "nl", "paste", "sha1sum", "sha256sum", "sort", "tail", "tee", "tr", "wc")
TOOLS = {
    "busybox": ("/usr/bin/busybox", "busybox-static", "1:1.37.0-7ubuntu1", "https://git.busybox.net/busybox/", "GPL-2.0-only"),
    "uutils": ("/usr/bin/coreutils", "rust-coreutils", "0.10.0-1ubuntu2~26.04.1", "https://github.com/uutils/coreutils", "MIT"),
}
SINGLE = r"'[^']*'"
DOUBLE = r'"(?:[^"\\$`]|\\[\s\S])*"'
OUTER = r"(?:%s|%s)" % (SINGLE, DOUBLE)
FIELDS = re.compile(r"^(?P<kind>testing|testcmd)[ \t]+"
                    + r"[ \t\\\n]+".join(f"(?P<f{i}>{OUTER})" for i in range(5))
                    + r"[ \t]*(?:#[^\n]*)?$", re.MULTILINE)
WORD = re.compile(r'(?:' + OUTER + r"|\\[^\n]|[A-Za-z0-9_.,:/+=@%\-])+")
DOUBLE_ESCAPE = re.compile(r'\\([\\"$`\n])')
SIMPLE_PATH = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,40}")


def wire(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def write(path, raw):
    data = raw.encode() if isinstance(raw, str) else raw
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as pending:
        pending.write(data)
    Path(pending.name).replace(path)


def shell_literal(quoted):
    if quoted.startswith("'"):
        return quoted[1:-1]
    return DOUBLE_ESCAPE.sub(lambda match: match[1] if match[1] != "\n" else "", quoted[1:-1])


def argv_literal(command):
    position = 0
    args = []
    while position < len(command):
        if command[position] in " \t":
            position += 1
            continue
        match = WORD.match(command, position)
        if not match:
            raise ValueError("unsupported shell token")
        token = match[0]
        if match.end() < len(command) and command[match.end()] not in " \t":
            raise ValueError("shell control or expansion")
        parts = re.findall(OUTER + r"|\\[^\n]|[A-Za-z0-9_.,:/+=@%\-]+", token)
        args.append("".join(shell_literal(p) if p.startswith(("'", '"')) else
                            p[1:] if p.startswith("\\") else p for p in parts))
        position = match.end()
    return args


def echo_bytes(value):
    # The pinned Toybox harness is Bash and uses this exact builtin call.
    return subprocess.check_output(["/usr/bin/bash", "--noprofile", "--norc", "-c",
                                    'echo -ne "$1"', "fixture-echo", value],
                                   env={"LANG": "C", "PATH": "/usr/bin:/bin"}, timeout=2)


def archive(path):
    raw = path.read_bytes()
    if sha(raw) != ARCHIVE_SHA256:
        raise ValueError("Toybox source hash changed")
    with tarfile.open(fileobj=BytesIO(raw), mode="r:gz") as source:
        prefix = "toybox-" + PIN + "/"
        wanted = ["LICENSE", "scripts/runtest.sh", *[f"tests/{a}.test" for a in APPLETS]]
        return {name: source.extractfile(prefix + name).read() for name in wanted}


def cases(sources):
    skipped = Counter()
    seen = set()
    rows = []
    for applet in APPLETS:
        path = f"tests/{applet}.test"
        source = sources[path].decode()
        literals = list(FIELDS.finditer(source))
        skipped["non_literal_or_harness_specific"] += (
            len(re.findall(r"^\s*(?:toyonly\s+|NOSPACE=\d+\s+)?(?:testing|testcmd)\b", source, re.MULTILINE))
            - len(literals)
        )
        for match in literals:
            title, command, expected, infile, stdin = (shell_literal(match[f"f{i}"]) for i in range(5))
            command = (applet + " " if match["kind"] == "testcmd" else "") + command
            projection = None
            try:
                # The rest of each original shell assertion only checks the observed file.
                sort = re.fullmatch(r"sort (input -o (input|output)) && cat \2", command)
                if sort:
                    projection = {"kind": "checked_file", "path": sort[2]}
                    command = "sort " + sort[1]
                elif command == "tee one > two && cmp one two && echo that" and expected == r"that\n":
                    projection = {"kind": "tee_stdout_and_file", "path": "one"}
                    command = "tee one"
                argv = argv_literal(command)
                if not argv or argv[0] != applet or any("\0" in a or "\n" in a for a in argv):
                    raise ValueError("different command or nonportable argv")
                if applet not in ("basename", "dirname") and any("/" in a for a in argv[1:]):
                    raise ValueError("non-local path operand")
            except ValueError:
                skipped["unsupported_shell_or_operand"] += 1
                continue
            initial = {"input": echo_bytes(infile)} if infile else {}
            data = echo_bytes(stdin)
            expected_bytes = echo_bytes(expected)
            identity = sha(wire([argv, {k: v.hex() for k, v in initial.items()}, data.hex()]).encode())
            if identity in seen:
                skipped["duplicate_invocation"] += 1
                continue
            seen.add(identity)
            rows.append({"id": identity, "argv": argv, "initial": initial, "stdin": data, "expected": expected_bytes,
                         "fixture": {"title": title, "path": path, "line": source.count("\n", 0, match.start()) + 1,
                                     "sha256": sha(sources[path]), "projection": projection}})
    return rows, skipped


def content(raw):
    try:
        return raw.decode("utf-8")
    except UnicodeError:
        return {"base64": base64.b64encode(raw).decode()}


def capture(binary, task):
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for name, raw in task["initial"].items():
            (root / name).write_bytes(raw)
            (root / name).chmod(0o644)
        status, stdout, stderr, _ = invoke(
            [*compiler_mounts(), "--bind", tmp, "/work"], [binary, *task["argv"]],
            cwd="/work", stdin=task["stdin"], env={"LC_ALL": "C"}, seconds=3,
        )
        files = {}
        for file in sorted(root.iterdir()):
            info = file.lstat()
            if not stat.S_ISREG(info.st_mode):
                raise ValueError("unapproved world entry")
            files[file.name] = {"mode": stat.S_IMODE(info.st_mode), "content": content(file.read_bytes())}
        return {"status": status, "stdout": content(stdout), "stderr": content(stderr), "files": files}


def expected_observation(task):
    files = {path: {"mode": 0o644, "content": content(raw)} for path, raw in task["initial"].items()}
    output = content(task["expected"])
    action = task["fixture"]["projection"]
    if action:
        if action["kind"] == "checked_file":
            files[action["path"]] = {"mode": 0o644, "content": output}
            output = ""
        else:
            output = content(task["stdin"])
            files[action["path"]] = {"mode": 0o644, "content": output}
    return {"status": 0, "stdout": output, "stderr": "", "files": files}


def prompt(task):
    return (
        "Execute the specified utility contract in a new working directory. Commands receive the listed argv "
        "and standard input. The listed initial files are regular files with mode 0644. The locale is C. "
        "Return a single JSON object with status, stdout, stderr and files. stdout, stderr and file contents "
        "are UTF-8 strings when decodable and objects with a base64 string otherwise. files maps each final "
        "path to an object containing integer mode and content. Preserve exact bytes and include unchanged files.\n"
        + wire({"argv": task["argv"], "stdin": content(task["stdin"]),
                "initial_files": {path: content(raw) for path, raw in task["initial"].items()}})
    )


def tool_pins(out):
    result = {}
    for name, (path, package, version, repo, license_id) in TOOLS.items():
        current = subprocess.check_output(["dpkg-query", "-W", "-f=${Version}", package], text=True)
        if current != version:
            raise ValueError(f"{package}: installed version {current} differs from {version}")
        notice = Path("/usr/share/doc") / package / "copyright"
        raw = notice.read_bytes()
        write(out / f"{package}-copyright", raw)
        result[name] = {"package": package, "version": version, "repository": repo, "license": license_id,
                        "binary_sha256": sha(Path(path).read_bytes()), "notice_sha256": sha(raw)}
    return result


def renderer_check(rows):
    from tinker_cookbook import model_info, renderers, tokenizer_utils
    from tinker_cookbook.renderers import TrainOnWhat

    model = json.loads((ROOT / "runs/eval-v17-tier3c-final-canary-gate/canary_gate.json").read_text())["model"]
    renderer = renderers.get_renderer(model_info.get_recommended_renderer_name(model), tokenizer_utils.get_tokenizer(model))
    longest = 0
    for row in rows:
        target = row["verifier"]["expected_json"]
        if not dispatch_unified_verifier(row, target)["passed"]:
            raise ValueError("Normal Stage17 rejected the native observation")
        changed = json.loads(target)
        changed["status"] = 1
        if dispatch_unified_verifier(row, wire(changed))["passed"]:
            raise ValueError("Stage17 accepted wrong exit status")
        for path in changed["files"]:
            changed = json.loads(target)
            changed["files"][path]["mode"] = 0o600
            if dispatch_unified_verifier(row, wire(changed))["passed"]:
                raise ValueError("Stage17 accepted changed world")
        datums, count = build_multimodal_sft_datums(renderer, TrainOnWhat.CUSTOMIZED,
                                                      row, max_ctx=16384, repo_root=ROOT)
        if len(datums) != 1 or not any(w > 0 for w in datums[0].loss_fn_inputs["weights"].data):
            raise ValueError("No learning signal on a native target")
        longest = max(longest, count)
    return {"model": model, "datums": len(rows), "max_context_tokens": longest}


def collect(args):
    out = args.out
    out.mkdir(exist_ok=True, parents=True)
    records = out / "receipts"
    records.mkdir(exist_ok=True)
    sources = archive(args.archive)
    write(out / "Toybox-LICENSE", sources["LICENSE"])
    pins = tool_pins(out)
    tasks, omitted = cases(sources)
    protocol = sha(wire([pins, sha(Path(__file__).read_bytes()), sha(sources["scripts/runtest.sh"]),
                          sha((ROOT / "training/tinker_multimodal/transform_cli.py").read_bytes()),
                          sha(Path("/usr/bin/bash").read_bytes())]).encode())

    def qualify(task):
        path = records / (task["id"] + ".json")
        if path.is_file():
            known = json.loads(path.read_text())
            if known["protocol"] == protocol:
                return known
        result = {"protocol": protocol, "fixture": task["fixture"], "argv": task["argv"]}
        try:
            expected = expected_observation(task)
            first = {key: capture(value[0], task) for key, value in TOOLS.items()}
            repeat = {key: capture(value[0], task) for key, value in TOOLS.items()}
            result["observations_sha256"] = {key: sha(wire(value).encode()) for key, value in first.items()}
            result["expected_sha256"] = sha(wire(expected).encode())
            if first != repeat:
                result["reason"] = "native_repeat_disagrees"
            elif first["busybox"] != first["uutils"]:
                result["reason"] = "cross_implementation_disagrees"
            elif first["busybox"] != expected:
                result["reason"] = "toybox_expected_bytes_or_scope_disagrees"
            else:
                result["observation"] = expected
        except (OSError, ValueError, VerificationError) as err:
            result["reason"] = "worker_" + type(err).__name__
            result["details"] = str(err)[:200]
        write(path, wire(result) + "\n")
        return result

    rows, counts, qualifiers = [], Counter(), []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for task, result in zip(tasks, pool.map(qualify, tasks), strict=True):
            if "observation" not in result:
                omitted[result["reason"]] += 1
                continue
            applet = task["argv"][0]
            answer = wire(result["observation"])
            counts[applet] += 1
            row = {
                "id": f"coreutils-native/{applet}/{task['id'][:20]}", "split": "train", "language": "POSIX utility",
                "task_mode": "neural_interpreter_apply", "track": "native_cli_port_semantics",
                "oss_repo": REPO, "oss_commit": PIN, "oss_license": "0BSD", "source_path": task["fixture"]["path"],
                "source_line": task["fixture"]["line"], "native_evidence_sha256": sha(wire(result).encode()),
                "messages": [{"role": "user", "content": prompt(task)},
                             {"role": "assistant", "content": answer, "train": True}],
                "verifier": {"kind": "neural_interpreter_apply", "expected_json": answer},
            }
            rows.append(row)
            qualifiers.append({"id": row["id"], "source": task["fixture"], **{
                k: result[k] for k in ("observations_sha256", "expected_sha256")
            }})
    if not rows:
        raise ValueError("No cross-implementation fixtures qualified")
    raw = "".join(wire(row) + "\n" for row in rows)
    write(out / "train.jsonl", raw)
    report = {
        "train_rows": len(rows), "fixtures_attempted": len(tasks), "applets": dict(counts), "omissions": dict(omitted),
        "world_changing_fixtures": sum(bool(r["source"]["projection"]) for r in qualifiers),
        "exports": {"train": sha(raw.encode())}, "native_implementations": pins,
        "fixture_repository": REPO, "fixture_commit": PIN, "fixture_archive_sha256": ARCHIVE_SHA256,
        "fixture_notice_sha256": sha(sources["LICENSE"]), "harness_sha256": sha(sources["scripts/runtest.sh"]),
        "protocol": protocol, "trainer": renderer_check(rows), "qualified": qualifiers,
    }
    write(out / "report.json", json.dumps(report, indent=2, sort_keys=True) + "\n")
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--archive", type=Path, default=ROOT / "runs/utility-ports/toybox.tgz")
    cli.add_argument("--out", type=Path, default=ROOT / "runs/utility-ports/coreutils")
    cli.add_argument("--workers", type=int, default=8)
    args = cli.parse_args()
    result = collect(args)
    print(json.dumps({k: v for k, v in result.items() if k != "qualified"}, indent=2))
