"""Recover C-Mix/II and run its published interpreter and generated residuals."""
import argparse
from hashlib import sha256
from io import BytesIO
import json
from math import gcd
from pathlib import Path
import shutil
import sys
import tarfile
from tempfile import TemporaryDirectory
from urllib.request import urlopen

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "training"))
from tinker_multimodal.transform_cli import compiler_mounts, invoke

ARCHIVES = {
    "src": "852c2b6283361d479aaa4c856615f619d4b6f8d9e0628dc7e0819ad8a3b90983",
    "doc": "a9be106ac3782b3aff60d00b93810a8559e0071a6b33a025e4c749601fd446cb",
}
URL = "https://www.ibiblio.org/pub/linux/devel/lang/c/cmix-2.0.12-{}.tar.gz"
NIX_STORE = Path("/nix/store")
DEFAULT_BISON = NIX_STORE / "163r2zlkcqqmpa5px4c9q2qrjw9ffq8j-bison-3.8.2/bin/bison"
DEFAULT_FLEX = NIX_STORE / "lmhw9mikcaxl59abvm3zhj13kkm4swfl-flex-2.6.4/bin/flex"
FLAGS = ("-std=gnu89", "-fcommon", "-Wno-int-conversion", "-O2")
PAIRS = ((2, 15), (3, 5), (7, 1), (12, 3), (6, 8), (9, 2), (25, 4), (13, 5))
GCD_PAIRS = ((455, 429), (144, 60), (21, 21), (55, 89), (12, 3), (6, 8), (9, 2), (25, 4))


def digest(raw):
    return sha256(raw).hexdigest()


def archive(out, kind, expected):
    path = out / f"cmix-2.0.12-{kind}.tar.gz"
    if path.exists():
        data = path.read_bytes()
    else:
        with urlopen(URL.format(kind), timeout=25) as response:
            data = response.read(2_000_000)
    if digest(data) != expected:
        raise ValueError(f"Pinned C-Mix {kind} archive changed")
    if not path.exists():
        path.write_bytes(data)
    return data


def replace(file, old, new):
    text = file.read_text(encoding="latin-1")
    if text.count(old) != 1:
        raise ValueError(f"Unexpected compatibility patch context in {file.name}")
    file.chmod(0o644)
    file.write_text(text.replace(old, new), encoding="latin-1")


def stage(root, executable, *args, cwd="/work", data=b"", env=None, extra=(), seconds=30):
    ret, stdout, stderr, _ = invoke([*compiler_mounts(), "--bind", str(root), "/work", *extra],
                                    [str(executable), *map(str, args)], cwd=cwd, stdin=data,
                                    env=env, seconds=seconds, memory_mb=1792)
    if ret:
        raise ValueError(f"{executable} exited {ret}: {stderr.decode(errors='replace')[-1000:]}")
    return stdout


def recover(out, root, bison, flex):
    src = root / "cmix-2.0.12"
    with tarfile.open(fileobj=BytesIO(archive(out, "src", ARCHIVES["src"]))) as bundle:
        bundle.extractall(root, filter="data")
    for script in ("config.guess", "config.sub"):
        (src / script).chmod(0o755)
        shutil.copyfile(Path("/usr/share/misc") / script, src / script)
    headers = root / "legacy-headers"
    headers.mkdir()
    for name in ("iostream", "iomanip", "fstream", "strstream"):
        (headers / (name + ".h")).write_text(f"#include <{name}>\nusing namespace std;\n")
    replace(src / "src/analyzer/gegen.h", "class GegenStream {",
            "\n".join(f"void {name}(GegenStream*);" for name in ("enter", "exit", "alwayscode", "poptype", "userhole"))
            + "\nclass GegenStream {")
    replace(src / "src/analyzer/gg-memo.cc", "  IdNumber[d] = ++IdCount ;",
            "  IdNumber[d] = ++IdCount ;\n  MemoNumber[d] = 0 ;")
    env = {"CC": "gcc", "CFLAGS": "-std=gnu89 -O1 -Wno-int-conversion",
           "CXXFLAGS": "-std=gnu++98 -fpermissive -O1 -include cstring -include cstdlib -I/work/legacy-headers"}
    stage(root, "/bin/sh", "./configure", "--cache-file=/dev/null", "--prefix=/work/install",
          cwd="/work/cmix-2.0.12", env=env)
    (root / "install").mkdir()
    stage(root, "/usr/bin/make", "-j3", "-C", "/work/cmix-2.0.12/src", "all", seconds=120)
    stage(root, "/usr/bin/make", "-C", "/work/cmix-2.0.12/src", "install")
    with tarfile.open(fileobj=BytesIO(archive(out, "doc", ARCHIVES["doc"]))) as bundle:
        bundle.extractall(root, filter="data")
    fixture = src / "examples/cint"
    shutil.copyfile(fixture / "construct.c", out / "construct.c")
    replace(fixture / "construct.c", "malloc(strlen(name + 1))", "malloc(strlen(name) + 1)")
    cwd = "/work/cmix-2.0.12/examples/cint"
    store = ("--ro-bind", "/nix/store", "/nix/store") if any(str(tool).startswith("/nix/store/") for tool in (bison, flex)) else ()
    stage(root, bison, "-d", "-o", "cint-par-tab.c", "cint-par.y", cwd=cwd, extra=store)
    stage(root, flex, "-o", "cint-lex.c", "cint-lex.l", cwd=cwd, extra=store)
    stage(root, "/work/install/bin/cmix", "-s", "-q", "answr2.cmx", cwd=cwd)
    shutil.copyfile(HERE / "driver.c", fixture / "driver.c")
    parser = ("cint-par-tab.c", "construct.c", "cint-lex.c")
    stage(root, "/usr/bin/gcc", *FLAGS, "-I/work/install/include", "answr2-gen.c", *parser,
          "spectimeerror.c", "-L/work/install/lib", "-lcmix", "-lm", "-o", "compiler", cwd=cwd)
    stage(root, "/usr/bin/gcc", *FLAGS, "driver.c", "answr2.c", *parser, "nospectimeerror.c", "-o", "native", cwd=cwd)
    return src, fixture, cwd


def execute(program, args, data, *inputs):
    with TemporaryDirectory(prefix="cmix-stage-") as temp:
        directory = Path(temp)
        shutil.copy2(program, directory / "entry")
        for file in inputs:
            shutil.copyfile(file, directory / file.name)
        return stage(directory, "/work/entry", *args, data=data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "runs/futamura-cmix")
    parser.add_argument("--bison", type=Path, default=DEFAULT_BISON)
    parser.add_argument("--flex", type=Path, default=DEFAULT_FLEX)
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    observations = {}
    failures = {}

    def inputs(pairs):
        return "".join(f"{a} {b}\n" for a, b in pairs).encode()

    with TemporaryDirectory(prefix="cmix-native-") as temp:
        root = Path(temp)
        src, fixture, cwd = recover(out, root, args.bison, args.flex)
        shutil.copyfile(src / "COPYING.cmix", out / "COPYING.cmix")
        shutil.copyfile(fixture / "answr2-gen.c", out / "generated-compiler.c")
        for name in ("answr2.c", "answr2.cmx", "cint.h", "power.c", "gcd.c", "Makefile.in"):
            shutil.copyfile(fixture / name, out / name)
        compiler = fixture / "compiler"
        targets = {}
        for name, pairs, oracle in (("power", PAIRS, pow), ("gcd", GCD_PAIRS, gcd)):
            try:
                guest = fixture / (name + ".c")
                residual = execute(compiler, [guest.name], b"", guest)
                if residual != execute(compiler, [guest.name], b"", guest):
                    raise ValueError("Repeated guest compilation changed residual bytes")
                if b"evalProg_res(" not in residual or b"readProg(" in residual or b"yyparse(" in residual:
                    raise ValueError("Residual retained interpreter parsing or lacks its native entry")
                compiled = fixture / (name + "-residual.c")
                compiled.write_bytes(residual)
                (out / compiled.name).write_bytes(residual)
                stage(root, "/usr/bin/gcc", *FLAGS, "-DRESIDUAL", "-ffunction-sections", "-Wl,--gc-sections",
                      "driver.c", compiled.name, "construct.c", "-o", name, cwd=cwd)
                target = fixture / name
                targets[name] = target
                expected = [oracle(a, b) for a, b in pairs]
                native = list(map(int, execute(fixture / "native", [guest.name], inputs(pairs), guest).split()))
                actual = list(map(int, execute(target, [], inputs(pairs)).split()))
                if not actual == native == expected:
                    raise ValueError(f"Different native results: {actual} {native} {expected}")
                observations[name] = {"guest_sha256": digest(guest.read_bytes()), "residual_sha256": digest(residual),
                                      "residual_bytes": len(residual), "cases": len(actual), "inputs": pairs,
                                      "returns": actual}
            except (OSError, ValueError, RuntimeError) as error:
                failures[name] = str(error)
        if set(targets) == {"power", "gcd"} and not failures:
            actual = list(map(int, execute(targets["gcd"], [], inputs(PAIRS)).split()))
            mismatches = sum(value != pow(a, b) for value, (a, b) in zip(actual, PAIRS, strict=True))
            if mismatches == 0:
                raise ValueError("A runnable wrong guest passed the native control")
        else:
            mismatches = None
        receipt = {"archives": {kind: {"url": URL.format(kind), "sha256": pin} for kind, pin in ARCHIVES.items()},
                   "interpreter_sha256": digest((fixture / "answr2.c").read_bytes()),
                   "generated_compiler_source_sha256": digest((fixture / "answr2-gen.c").read_bytes()),
                   "source_files": {name: digest((out / name).read_bytes())
                                    for name in ("answr2.c", "answr2.cmx", "cint.h", "construct.c", "Makefile.in")},
                   "license_sha256": digest((out / "COPYING.cmix").read_bytes()), "projection": "F1",
                   "routes": "direct generating extension construction, followed by separate guest compilation",
                   "observations": observations, "failures": failures, "wrong_guest_mismatches": mismatches}
    (out / "report.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt, indent=2))
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
