"""Run native liblouis forward translations with the exact upstream table tree."""
import json
import sys
import louis

jobs = json.load(sys.stdin)
out = []
for job in jobs:
    try:
        table = ["/tables/" + name for name in job["tables"]]
        louis.checkTable(table)
        values = []
        for value in job["inputs"]:
            try:
                values.append(louis.translateString(table, value))
            except (RuntimeError, ValueError, UnicodeError):
                values.append(None)
        out.append(values)
    except (RuntimeError, ValueError):
        out.append(None)
print(json.dumps({"liblouis": louis.version(), "observations": out}))
