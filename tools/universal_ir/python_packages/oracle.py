"""Call the exact upstream Python package in the isolated native oracle."""

from datetime import timedelta
import importlib
import json
import sys


sys.path.insert(0, "/source")
request = json.load(sys.stdin)
package = importlib.import_module(request["package"])
outcomes = []
for step in request["calls"]:
    arguments = step["args"]
    if request["package"] == "durationpy" and step["method"] == "to_str":
        arguments = [timedelta(**arguments[0]), *arguments[1:]]
    try:
        value = getattr(package, step["method"])(*arguments)
        if isinstance(value, timedelta):
            value = {"days": value.days, "seconds": value.seconds, "microseconds": value.microseconds}
        outcomes.append({"return": value})
    except (ValueError, TypeError, OverflowError) as error:
        outcomes.append({"error": {"name": type(error).__name__, "message": str(error)}})
print(json.dumps(outcomes, allow_nan=False, ensure_ascii=True))
