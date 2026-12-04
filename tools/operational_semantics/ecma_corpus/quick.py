"""One independent QuickJS process for each projected conformance program."""

import json
from pathlib import Path
import subprocess
import sys

observer = Path("/app/observer.js").read_text()
results = []
for r in json.load(sys.stdin):
    # Evaluate in separate global scripts so the upstream strict directive still applies.
    try:
        p = subprocess.run(
            [
                "/bin/qjs",
                "--memory-limit",
                "33554432",
                "--stack-size",
                "524288",
                "-I",
                "/app/observer.js",
                "-e",
                r["program"] + "\n;print(JSON.stringify(__records));",
            ],
            capture_output=True,
            timeout=1,
        )
        if p.returncode or len(p.stdout) > 20000:
            raise ValueError("outside QuickJS ABI")
        results.append({"file": r["file"], "output": json.loads(p.stdout)})
    except (ValueError, subprocess.TimeoutExpired, OSError):
        results.append({"file": r["file"], "error": "peer_execution"})
json.dump(results, sys.stdout)
