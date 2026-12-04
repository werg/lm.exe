"""Qualify actual submitted JavaScript language packages against their pinned upstream guest vectors."""
import base64
from hashlib import sha256
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
OUT = ROOT / "runs/esolang-native-units"
ENGINE = OUT / "engine"
PIN = "ea6474c39be47e9aa20e82841f081a5e454865f2"
REPO = "https://github.com/Hakerh400/esolangs"
sys.path.insert(0, str(ROOT / "training"))
sys.path.insert(0, str(ROOT / "tools/operator_portfolio/hyperpolyglot"))
from registry import excluded_family
from tinker_multimodal.transform_cli import invoke
from tinker_multimodal.transform_script import runtime


def digest(b):
    return sha256(b).hexdigest()


def dump(value):
    return json.dumps(value, separators=(",", ":"), sort_keys=True, ensure_ascii=True).encode()


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(path)


def prepare():
    if not (ENGINE / ".git").exists():
        ENGINE.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "init", "-q", str(ENGINE)], check=True)
        subprocess.run(["git", "-C", str(ENGINE), "fetch", "--depth=1", REPO, PIN], check=True)
        subprocess.run(["git", "-C", str(ENGINE), "checkout", "--detach", PIN], check=True)
    if subprocess.check_output(["git", "-C", str(ENGINE), "rev-parse", "HEAD"], text=True).strip() != PIN:
        raise ValueError("unexpected upstream revision")
    subprocess.run(["git", "-C", str(ENGINE), "diff", "--exit-code", "HEAD", "--", "src", "test",
                    "index.js", "esolangs.json", "package.json"], check=True, stdout=subprocess.DEVNULL)
    lock = HERE / "package-lock.json"
    if not (ENGINE / "node_modules/omikron").is_dir() or not (ENGINE / "package-lock.json").is_file() or (ENGINE / "package-lock.json").read_bytes() != lock.read_bytes():
        shutil.copyfile(lock, ENGINE / "package-lock.json")
        subprocess.run(["npm", "ci", "--prefix", str(ENGINE), "--omit=dev", "--ignore-scripts", "--no-audit", "--no-fund"], check=True)


def call(file, mounts, args=(), data=b"", seconds=8):
    base, argv = runtime("javascript")
    status, stdout, stderr, _ = invoke([*base, "--tmpfs", "/tmp", "--dev", "/dev", *mounts,
                                        "--ro-bind", str(HERE / file), "/run.cjs"],
                                       [*argv, "--no-experimental-global-navigator", "/run.cjs", *args], cwd="/tmp", stdin=data,
                                       env={"NODE_NO_WARNINGS":"1"}, seconds=seconds, memory_mb=1792)
    if status:
        raise ValueError(stderr.decode(errors="replace")[-500:])
    return json.loads(stdout)


def bindings(source, dest):
    return ["--ro-bind", str(source), str(dest)]


def execute(language, candidate, cases):
    base = []
    for path in ["index.js", "package.json", "esolangs.json", "node_modules"]:
        base += bindings(ENGINE / path, "/engine/" + path)
    for path in sorted((ENGINE / "src").iterdir()):
        if path.name not in {"langs", "hw-progs"}:
            base += bindings(path, "/engine/src/" + path.name)
    base += bindings(candidate, "/engine/src/langs/" + language["id"])
    payload = [{"program": c["program"], "stdin": c["stdin"], "adapters": c["adapters"]} for c in cases]
    return call("run.cjs", base, data=dump({"language": language["name"], "cases": payload}))


def admitted(language):
    if language.get("interactive") or language.get("wip") or language.get("tests") is False:
        return False
    if language["id"] in {"javascript", "nodejs", "text", "hq9-plus", "hq9-plus-plus"}:
        return False
    # The prospective promotion families and AlienLangBench languages stay outside these exports.
    alien = {"snobol4","icon","uiua","unison","uxntal","rexx","stackflux","termrule","gridflow"}
    return (language["name"].lower() not in alien and
            not excluded_family({"source_language":language["name"]}, set()))


def capture(language):
    cases = call("fixtures.cjs", bindings(ENGINE, "/engine"), [language["id"]])
    bank = [c for c in cases if len(c["program"]) <= 14000 and len(c["expected"])+len(c["stdin"]) <= 6000]
    # The upstream hello test strips whitespace. Require the exact bytes for curriculum admission.
    if not bank:
        return {"cases": [], "excluded": "no bounded authored guest vectors"}
    source = ENGINE / "src/langs" / language["id"]
    package = {p.relative_to(source).as_posix():p.read_bytes().decode() for p in sorted(source.rglob("*")) if p.is_file()}
    if not package or sum(len(s) for s in package.values()) > 80000:
        return {"cases": [], "excluded":"source exceeds package budget"}
    with tempfile.TemporaryDirectory() as temp:
        candidate = Path(temp)
        for name, body in package.items():
            dest = candidate / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(body.encode())
        accepted, failed = [], {}
        groups = {}
        for case in bank:
            groups.setdefault(case["path"], []).append(case)
        def run(batch):
            result = execute(language, candidate, batch)
            replay = execute(language, candidate, batch[::-1])[::-1]
            for c, a, b in zip(batch, result, replay, strict=True):
                if a == b == {"stdout":c["expected"]}:
                    accepted.append(c)
                else:
                    failed[c["path"]] = "native mismatch or error"
        try:
            run(bank)
        except (ValueError, OSError) as exc:
            if "timeout" not in str(exc):
                raise
            for path, group in groups.items():
                try: run(group)
                except (ValueError, OSError) as err: failed[path] = str(err)[:180]
    return {"package_sha256":digest(dump(package)), "cases":accepted, "failed":failed}


def main():
    prepare()
    key = digest(b"".join(p.read_bytes() for p in [Path(__file__), HERE/"run.cjs", HERE/"fixtures.cjs", HERE/"package-lock.json", Path("/usr/bin/node")]) + PIN.encode())
    for lang in json.loads((ENGINE/"esolangs.json").read_bytes()):
        if not admitted(lang):
            continue
        path = OUT / "native" / (lang["id"] + ".json")
        if path.exists():
            stored = json.loads(path.read_bytes())
            if stored["protocol"] == key and stored.get("result") is not None:
                continue
        try:
            result = capture(lang)
            save(path, dump({"protocol":key,"language":lang,"result":result}))
            print(lang["id"],len(result["cases"]),flush=True)
        except (OSError, ValueError, subprocess.SubprocessError) as err:
            save(path, dump({"protocol":key,"language":lang,"error":str(err)[:450]}))
            print(lang["id"],str(err)[:160],flush=True)


if __name__ == "__main__":
    main()
