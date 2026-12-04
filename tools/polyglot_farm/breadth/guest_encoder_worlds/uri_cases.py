"""Instrument the upstream numeric-binding regression without altering its assertions."""

import json
import runpy

scope = runpy.run_path("/source/tests/test_uritemplate.py")
method = scope["TestNativeTypeSupport"].test_expand
original = method.__globals__["expand"]
observed = []


def capture(template, bindings):
    value = original(template, bindings)
    observed.append([template, bindings, value])
    return value


method.__globals__["expand"] = capture
scope["TestNativeTypeSupport"]("test_expand").test_expand()
print(json.dumps(observed))
