"""Grade substitutions in a real Similix F1/F2/F3 chain using Larceny Scheme kernels."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import random
import secrets
import shutil
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "cross_cogen"))
from build import COGEN, ROOT, SIM, ensure_pin, extra_declarations, invoke, object_at, sha, write

LARCENY = "b3dd3b78cc2d55dc4a4b7087044b5538f4d57ab7"
REPO = "larcenists/larceny"
UPSTREAM = "test/Benchmarking/R7RS/src"
DEFINITIONS = {"ack": ("ack",), "fib": ("fib",), "tak": ("tak",), "takl": ("mas", "shorterp")}
STAGES = {
    "generate-cogen": "cogen-derived.sim",
    "annotate-interpreter": "annotated.scm",
    "direct-compiler": "f2-compiler.sim",
    "derived-compiler": "f3-compiler.sim",
    "direct-target": "f1.sim",
    "compile-f2": "f2.sim",
    "compile-f3": "f3.sim",
}
FULL = {"generate-cogen", "direct-compiler", "direct-target"}


def scheme(value):
    if isinstance(value, int):
        return str(value)
    return "(" + " ".join(map(scheme, value)) + ")"


def panel(name, seed):
    rng = random.Random(f"{seed}:{name}")
    if name == "ack":
        return [(0, 0), (1, 0), (3, 0), *rng.sample([(m, n) for m in range(4) for n in range(1, 8)], 12)]
    if name == "fib":
        return [(0,), (1,), (2,), *((n,) for n in rng.sample(range(3, 26), 12))]
    if name == "takl":
        # A recursive list TAK call executes cdr on each counter.
        lengths = [(0, 0, 0), (1, 2, 3), (3, 2, 1),
                   *rng.sample([(x, y, z) for x in range(4, 12) for y in range(2, x)
                                for z in range(1, y)], 12)]
        return [tuple(rng.sample(range(-1000, 1000), n) for n in args) for args in lengths]
    return [(0, 0, 0), (2, 1, 0), (1, 2, 3),
            *rng.sample([(x, y, z) for x in range(1, 12) for y in range(x) for z in range(y)], 12)]


class Sandbox:
    def __init__(self, source, output):
        self.binary = Path(shutil.which("racket")).resolve(strict=True)
        distribution = self.binary.parents[1]
        paths = [distribution, Path("/lib"), Path("/lib64"), Path("/etc/racket"),
                 Path.home() / ".local/share/racket"]
        if distribution == Path("/usr"):
            paths = [self.binary, Path("/usr/lib/racket"), Path("/usr/share/racket"),
                     Path("/usr/lib/x86_64-linux-gnu"), *paths[1:]]
        self.mounts = ["--tmpfs", "/tmp", "--dev", "/dev", "--proc", "/proc"]
        for path in paths:
            if path.exists():
                self.mounts.extend(["--ro-bind", str(path), str(path)])
        self.runtime = output / "runtime"
        self.runtime.mkdir(parents=True, exist_ok=True)
        self.harness = {
            "similix.scm": (HERE.parent / "similix.scm").read_bytes(),
            "stages.scm": (HERE / "stages.scm").read_bytes(),
        }
        self.version = subprocess.check_output([self.binary, "--version"], text=True).strip()
        names = subprocess.check_output(
            ["git", "-C", str(source), "ls-tree", "--name-only", SIM + ":system"], text=True
        ).splitlines()
        for profile in ("full", "residual"):
            for name in names:
                if name == "cogen.sim" or (profile == "residual" and name == "spec.sim"):
                    continue
                write(self.runtime / profile / name, object_at(source, SIM, "system/" + name))

    def execute(self, args, files, outputs=(), *, profile=None, stdin=b""):
        with tempfile.TemporaryDirectory() as work:
            folder = Path(work)
            for name, body in files.items():
                (folder / name).write_bytes(body)
            mounts = [*self.mounts, "--bind", work, "/work"]
            if profile:
                mounts.extend(["--ro-bind", str(self.runtime / profile), "/runtime"])
            code, stdout, stderr, seconds = invoke(
                mounts, [str(self.binary), *args], cwd="/work", stdin=stdin,
                env={"HOME": str(Path.home())}, seconds=60, memory_mb=2048,
            )
            if code or stderr:
                raise ValueError(f"{args[0]} exited {code}: {stderr[-800:].decode(errors='replace')}")
            results = {}
            for name in outputs:
                artifact = folder / name
                if artifact.is_symlink() or not artifact.is_file() or not 0 < artifact.stat().st_size <= 1024**2:
                    raise ValueError(f"invalid artifact {name}")
                results[name] = artifact.read_bytes()
            return results, stdout, round(seconds, 3)

    def stage(self, stage, files, destination, log):
        output = STAGES[stage]
        profile = "full" if stage in FULL else "residual"
        mounted = {**files, **self.harness}
        signature = sha(json.dumps([stage, self.version, SIM, {k: sha(v) for k, v in mounted.items()}],
                                   sort_keys=True).encode())
        receipt = destination / "logs" / (stage + ".json")
        artifact_path = destination / output
        if receipt.is_file() and artifact_path.is_file():
            saved = json.loads(receipt.read_bytes())
            artifact = artifact_path.read_bytes()
            if saved["signature"] == signature and saved["stage"]["sha256"] == sha(artifact):
                log[stage] = saved["stage"]
                return artifact
        results, stdout, seconds = self.execute(
            ["-I", "r5rs", "-f", "similix.scm", "--", "/runtime/", stage, "stages.scm"],
            mounted, [output], profile=profile,
        )
        artifact = results[output]
        write(artifact_path, artifact)
        write(destination / "logs" / (stage + ".log"), stdout)
        log[stage] = {"mounted_inputs": sorted(files), "runtime": profile,
                      "sha256": sha(artifact), "bytes": len(artifact), "seconds": seconds}
        write(receipt, json.dumps({"signature": signature, "stage": log[stage]}).encode())
        return artifact

    def observe(self, kind, entry, files, inputs):
        _, stdout, _ = self.execute(
            ["-I", "r5rs", "-f", "observe.scm", "--", kind, entry],
            {"observe.scm": (HERE / "observe.scm").read_bytes(), **files}, stdin=inputs,
        )
        return stdout


def run_guest(box, args, name, interpreter, compile_inputs, compilers):
    dest = args.out / name
    trace = {}
    item = {"guest_path": f"{UPSTREAM}/{name}.scm", "stages": trace}
    try:
        raw = object_at(args.larceny, LARCENY, item["guest_path"])
        definitions = DEFINITIONS[name]
        prepared, _, _ = box.execute(
            ["prepare.rkt", *definitions],
            {"prepare.rkt": (HERE / "prepare.rkt").read_bytes(), "upstream.scm": raw},
            ("native.scm", "program.scm"),
        )
        entry = definitions[0]
        static = {"program.scm": prepared["program.scm"], "entry.scm": entry.encode()}
        for file, body in prepared.items():
            write(dest / file, body)
        item.update(upstream_sha256=sha(raw), guest_sha256=sha(static["program.scm"]))
        if args.target:
            targets = {"submitted": args.target.read_bytes()}
        else:
            targets = {}
            if not (args.generator or args.compiler or args.interpreter):
                targets["f1"] = box.stage("direct-target", {**compile_inputs, **static}, dest, trace)
            for route, artifact in compilers.items():
                targets[route] = box.stage(
                    "compile-" + route, {route + "-compiler.sim": artifact,
                                         "extra.adt": compile_inputs["extra.adt"], **static}, dest, trace,
                )
        # The panel is generated only after all artifacts for this guest are frozen.
        seed = args.seed if args.seed is not None else secrets.randbits(128)
        cases = panel(name, seed)
        inputs = (scheme(cases) + "\n").encode()
        native = box.observe("native", entry, {"native.scm": prepared["native.scm"]}, inputs)
        interpreted = box.observe("interpreted", entry,
                                  {"terp.scm": interpreter, "program.scm": static["program.scm"]}, inputs)
        if interpreted != native:
            raise ValueError("the first-order interpreter disagrees with direct Scheme")
        write(dest / "private" / "inputs.scm", inputs)
        write(dest / "private" / "native.scm", native)
        item.update(cases=len(cases), input_sha256=sha(inputs), native_sha256=sha(native))
        for route, artifact in targets.items():
            actual = box.observe("target", "compiled-entry", {"subject.sim": artifact}, inputs)
            if actual != native:
                raise ValueError(f"{route} disagrees with direct Scheme")
        if not (args.generator or args.compiler or args.target or args.interpreter):
            control = b"(define (compiled-entry args) (car args))\n"
            actual = box.observe("target", "compiled-entry", {"subject.sim": control}, inputs)
            if actual == native:
                raise ValueError("wrong-result control was accepted")
            item.update(valid_wrong_target_rejected=True, all_routes_byte_identical=len(set(targets.values())) == 1)
        return {**item, "status": "verified"}, (entry, static["program.scm"], targets)
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        return {**item, "status": "failed", "error": str(error)}, None


def train_row(name, item, artifacts):
    entry, program, targets = artifacts
    task = (
        "Specialize the first-order Scheme interpreter to this guest program. "
        "Return a complete executable R5RS target defining (compiled-entry args). "
        "The single argument is the positional list of dynamic guest arguments. "
        'The target may declare the host primitives with (loadt "extra.adt"). '
        "Do not retain a source interpreter. Return Scheme source only.\n\n"
        f"Guest entry: {entry}\nGuest definitions:\n{program.decode()}"
    )
    return {"id": f"larceny-similix/{name}/f1", "task": "futamura-f1",
            "language": "scheme", "split": "train", "oss_repo": "https://github.com/" + REPO,
            "oss_commit": LARCENY, "oss_license": "LicenseRef-Larceny",
            "source": item["guest_path"], "specializer_repo": "https://github.com/shih-liang/Similix",
            "specializer_commit": SIM, "specializer_license": "GPL-2.0-or-later", "messages": [
                {"role": "user", "content": task},
                {"role": "assistant", "content": targets["f1"].decode(), "train": True},
            ]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "runs/futamura-blind")
    parser.add_argument("--cogen", type=Path, default=ROOT / "runs/transform-sources/cogen")
    parser.add_argument("--similix", type=Path, default=ROOT / "runs/futamura-similix-verified/upstream")
    parser.add_argument("--larceny", type=Path, default=ROOT / "runs/transform-sources/larceny")
    parser.add_argument("--guest", choices=DEFINITIONS)
    parser.add_argument("--seed", type=int, help="Override fresh private randomness for local replay")
    replacement = parser.add_mutually_exclusive_group()
    replacement.add_argument("--generator", type=Path)
    replacement.add_argument("--compiler", type=Path)
    replacement.add_argument("--target", type=Path)
    replacement.add_argument("--interpreter", type=Path)
    args = parser.parse_args()
    if args.target and not args.guest:
        parser.error("--target requires --guest")
    args.out = args.out.resolve()
    ensure_pin(args.cogen, "darius/cogen", COGEN)
    ensure_pin(args.similix, "shih-liang/Similix", SIM)
    ensure_pin(args.larceny, REPO, LARCENY)
    box = Sandbox(args.similix, args.out)
    for project, repo, commit, notice in [
        ("Similix", args.similix, SIM, "COPYING"), ("cogen", args.cogen, COGEN, "LICENSE"),
        ("Larceny", args.larceny, LARCENY, "COPYRIGHT"),
    ]:
        write(args.out / "licenses" / project, object_at(repo, commit, notice))
    upstream = object_at(args.cogen, COGEN, "terp.scm")
    interpreter = (args.interpreter.read_bytes() if args.interpreter else upstream)
    extras = extra_declarations(upstream.decode(), (box.runtime / "full/scheme.adt").read_text())
    compile_inputs = {"terp.sim": b'(loadt "extra.adt")\n' + interpreter, "extra.adt": extras}
    trace = {}
    route = "reference"
    compilers = {}
    report = {"pinned_sources": {"Similix": SIM, "cogen": COGEN, REPO: LARCENY},
              "racket": box.version, "stages": trace}
    for role in ("generator", "compiler", "target", "interpreter"):
        candidate = getattr(args, role)
        if candidate:
            route = role
            report["submitted_sha256"] = sha(candidate.read_bytes())
    report["route"] = route
    try:
        if route == "compiler":
            compilers["f3"] = args.compiler.read_bytes()
        elif route in {"generator", "interpreter", "reference"}:
            generator = (args.generator.read_bytes() if args.generator else
                         box.stage("generate-cogen", {}, args.out, trace))
            annotated = box.stage("annotate-interpreter", compile_inputs, args.out, trace)
            if route == "reference":
                compilers["f2"] = box.stage(
                    "direct-compiler", {"annotated.scm": annotated}, args.out, trace,
                )
            compilers["f3"] = box.stage("derived-compiler", {
                "cogen-derived.sim": generator, "annotated.scm": annotated,
            }, args.out, trace)
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        report["error"] = str(error)
        write(args.out / "report.json", (json.dumps(report, indent=2) + "\n").encode())
        print(str(error), file=sys.stderr)
        return 1
    names = (args.guest,) if args.guest else tuple(DEFINITIONS)
    with ThreadPoolExecutor(max_workers=len(names)) as workers:
        outcomes = list(workers.map(lambda name: run_guest(box, args, name, interpreter, compile_inputs, compilers),
                                    names))
    subjects = dict(zip(names, (item for item, _ in outcomes), strict=True))
    report["subjects"] = subjects
    write(args.out / "report.json", (json.dumps(report, indent=2) + "\n").encode())
    if route == "reference":
        rows = [train_row(name, item, artifacts) for name, (item, artifacts) in zip(names, outcomes, strict=True)
                if artifacts is not None]
        write(args.out / "train.jsonl", "".join(json.dumps(row) + "\n" for row in rows).encode())
    print(json.dumps({name: row.get("error", row["status"]) for name, row in subjects.items()}))
    return any(item["status"] != "verified" for item in subjects.values())


if __name__ == "__main__":
    raise SystemExit(main())
