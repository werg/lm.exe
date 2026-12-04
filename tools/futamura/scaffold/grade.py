"""Grade a candidate scaffold residual against a trusted native receipt."""

import argparse
import json
from pathlib import Path
import shutil
import site
import subprocess
import sys
import tempfile

from observe import tree

HERE = Path(__file__).resolve().parent


def grade(candidate, receipt):
    # The candidate is unable to read the trusted source or observation.
    with tempfile.TemporaryDirectory() as temporary:
        work = Path(temporary)
        shutil.copyfile(candidate, work / "residual.py")
        for file in ("runtime.py", "observe.py"):
            shutil.copyfile(HERE / file, work / file)
        site_packages = site.getsitepackages()[0]
        python = Path(sys.base_prefix) / "bin" / f"python{sys.version_info.major}.{sys.version_info.minor}"
        ro_bindings = [
            arg for path in ("/usr", "/lib", "/lib64") if Path(path).exists()
            for arg in ("--ro-bind", path, path)
        ]
        rows = []
        for case in receipt["cases"]:
            expected = case["native"]["world"]
            base_mode = expected["tree"][expected["return"]]["mode"]
            with tempfile.TemporaryDirectory() as output:
                command = [
                    "bwrap", "--unshare-all", "--die-with-parent", "--clearenv", *ro_bindings,
                    "--ro-bind", site_packages, "/deps",
                    "--ro-bind", str(work), "/work", "--bind", output, "/output",
                    "--tmpfs", "/tmp", "--dev", "/dev", "--chdir", "/work",
                    "--setenv", "PYTHONPATH", "/deps",
                    str(python), "-B", "-c",
                    "import json, os, sys; from jinja2 import Environment; "
                    "from observe import no_compiler; "
                    "Environment.compile = Environment.from_string = no_compiler; "
                    "from residual import apply; "
                    "os.umask(int(sys.argv[1])); "
                    "print(json.dumps(apply(json.load(sys.stdin), '/output')))",
                    str(0o777 & ~base_mode),
                ]
                try:
                    result = subprocess.run(
                        command, input=json.dumps(case["context"]), capture_output=True,
                        text=True, timeout=15, check=True,
                    )
                    actual = {"return": json.loads(result.stdout), "tree": tree(Path(output))}
                    paths = sorted(expected["tree"].keys() | actual["tree"].keys())
                    differences = [
                        path for path in paths if actual["tree"].get(path) != expected["tree"].get(path)
                    ]
                    rows.append({
                        "case": case["case"],
                        "pass": actual["return"] == expected["return"] and not differences,
                        "return_matches": actual["return"] == expected["return"],
                        "world_differences": differences,
                    })
                except (subprocess.SubprocessError, ValueError, OSError) as error:
                    rows.append({"case": case["case"], "pass": False, "error": str(error)})
        return {"cases": rows, "passed": bool(rows) and all(case["pass"] for case in rows)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    receipt = json.loads(args.receipt.read_bytes())
    report = grade(args.candidate, receipt)
    print(json.dumps(report, indent=2))
    sys.exit(0 if report["passed"] else 1)


if __name__ == "__main__":
    main()
