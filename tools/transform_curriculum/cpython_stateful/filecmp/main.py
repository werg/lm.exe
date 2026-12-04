"""Expose CPython file and recursive directory comparisons to a JSON client."""
import contextlib
import io
import json
import os
import sys

import upstream_filecmp as filecmp


def tree(comp):
    return {**{k: getattr(comp, k) for k in ("left_list", "right_list", "left_only", "right_only",
            "common", "common_dirs", "common_files", "common_funny", "same_files", "diff_files", "funny_files")},
            "subdirs": {name: tree(child) for name, child in comp.subdirs.items()}}


def execute(request):
    for path, timestamp in request.get("mtimes", {}).items():
        os.utime(path, (timestamp, timestamp))
    op = request["op"]
    shallow = request.get("shallow", True)
    if op == "cmp":
        return filecmp.cmp(request["left"], request["right"], shallow)
    if op == "cmpfiles":
        return filecmp.cmpfiles(request["left"], request["right"], request["names"], shallow)
    if op == "cache":
        if request.get("clear"):
            filecmp.clear_cache()
        return len(filecmp._cache)
    comp = filecmp.dircmp(request["left"], request["right"], request.get("ignore"), request.get("hide"), shallow=shallow)
    if op == "tree":
        return tree(comp)
    report = io.StringIO()
    with contextlib.redirect_stdout(report):
        {"report": comp.report, "partial": comp.report_partial_closure, "full": comp.report_full_closure}[op]()
    return report.getvalue()


print(json.dumps([execute(request) for request in json.load(sys.stdin)]))
