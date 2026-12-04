"""Reproduce the upstream CLI with its source-only dependencies in an isolated namespace."""
from hashlib import sha1
import io
from pathlib import Path
import subprocess
import tarfile
import urllib.parse
import urllib.request

from tinker_multimodal.transform_script import runtime, ScriptTarget

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OUT = ROOT / "runs/sqlite-diffable-ports"
SOURCE = {"repo": "https://github.com/simonw/sqlite-diffable", "revision": "dfe290c982bfc5a94bb1df199badde5a931606a1", "license": "Apache-2.0"}
UTILS = {"repo": "https://github.com/simonw/sqlite-utils", "revision": "74c0b6cdce3e9234cdbcc0e3fcb339d950f04f19", "license": "Apache-2.0"}


def fetch(pin, name):
    key = pin["repo"].removeprefix("https://github.com/")
    path = OUT / "cache" / key / pin["revision"] / name
    if not path.exists():
        url = f'https://raw.githubusercontent.com/{key}/{pin["revision"]}/{urllib.parse.quote(name)}'
        data = urllib.request.urlopen(url, timeout=30).read()
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".partial")
        tmp.write_bytes(data)
        tmp.replace(path)
    return path


def sources():
    blobs = {"LICENSE": "261eeb9e9f8b2b4b0d119366dda99c6fd7d35c64",
             "sqlite_diffable/__init__.py": "e69de29bb2d1d6434b8b29ae775ad8c2e48c5391",
             "sqlite_diffable/cli.py": "980e54e1c182382fc14e8391045184a9b2f0bec1"}
    files = {}
    for path, oid in blobs.items():
        raw = fetch(SOURCE, path).read_bytes()
        if sha1(b"blob " + str(len(raw)).encode() + b"\0" + raw).hexdigest() != oid:
            raise ValueError(f"{path}: cached source differs from pinned Git blob")
        files[path] = raw.decode()
    files["main.py"] = (HERE / "main.py").read_text()
    return files


def prepare():
    vend = ROOT / "runs/operational-sqlite/vendor"
    if not (vend / "click").exists():
        vend = OUT / "vendor"
        subprocess.run(["uv", "pip", "install", "--target", str(vend), "-r",
                        str(ROOT / "tools/operational_semantics/sqlite/requirements.txt")], check=True)
    pkgs = OUT / "sqlite-utils" / UTILS["revision"]
    if not pkgs.is_dir():
        git = ROOT / "runs/operational-sqlite/cache/sqlite-utils"
        if subprocess.run(["git", "-C", str(git), "cat-file", "-e", UTILS["revision"]], capture_output=True).returncode:
            git = OUT / "upstream-utils"
            git.mkdir(parents=True, exist_ok=True)
            subprocess.run(["git", "init", "-q", str(git)], check=True)
            subprocess.run(["git", "-C", str(git), "fetch", "--depth=1", UTILS["repo"], UTILS["revision"]], check=True)
        raw = subprocess.check_output(["git", "-C", str(git), "archive", UTILS["revision"], "sqlite_utils"])
        pkgs.parent.mkdir(parents=True, exist_ok=True)
        staging = pkgs.with_suffix(".partial")
        with tarfile.open(fileobj=io.BytesIO(raw)) as archive:
            archive.extractall(staging, filter="data")
        staging.rename(pkgs)
    tree = OUT / "oracle"
    for name, body in sources().items():
        dest = tree / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(body)
    mounts, argv = runtime("python")
    return ScriptTarget((*mounts, "--ro-bind", str(tree), "/target", "--ro-bind", str(pkgs), "/dependency",
                         "--ro-bind", str(vend), "/vendor"), (*argv, "-c",
        "import sys;sys.path[:0]=['/target','/dependency','/vendor'];from main import cli"), tree)
