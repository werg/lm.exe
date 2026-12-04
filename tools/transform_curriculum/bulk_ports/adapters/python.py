"""Call the pinned upstream implementations on stdin JSON requests."""
import json
import sys


def fixture(operation):
    if operation == "patch":
        import jsonpatch
        return lambda request: jsonpatch.apply_patch(request["doc"], request["patch"])
    if operation == "yaml":
        import yaml
        return lambda document: list(yaml.safe_load_all(document))
    if operation == "toml":
        import tomli
        from burntsushi import convert
        return lambda document: convert(tomli.loads(document))
    raise ValueError("unknown fixture family")


def result(apply, request):
    try:
        # Validate serialization at the same boundary as the other adapters.
        value = json.loads(json.dumps(apply(request), allow_nan=False))
        return {"ok": True, "value": value}
    except Exception as error:
        return {"ok": False, "error": type(error).__name__}


apply = fixture(sys.argv[1])
print(json.dumps([result(apply, request) for request in json.load(sys.stdin)]))
