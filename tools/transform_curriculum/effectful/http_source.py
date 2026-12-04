"""Invoke the pinned upstream HTTP client through its public API."""
import importlib.util
import json
import os
import sys

if sys.argv[1] == "urllib3":
    sys.path.insert(0, "/source/src")
    from urllib3 import PoolManager

    transport = PoolManager(retries=False, timeout=2)

    def transfer(url, method, headers, body):
        result = transport.request(method, url, headers=headers, body=body, redirect=False)
        return result.status, result.data.decode()
else:
    spec = importlib.util.spec_from_file_location("pinned_urllib_request", "/source/Lib/urllib/request.py")
    urllib_request = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(urllib_request)
    transport = urllib_request.build_opener(urllib_request.ProxyHandler({}))

    def transfer(url, method, headers, body):
        request = urllib_request.Request(url, method=method, headers=headers, data=body)
        with transport.open(request, timeout=2) as result:
            return result.status, result.read().decode()


def run():
    work = json.load(sys.stdin)
    answers = {}
    for step in work["steps"]:
        body = json.dumps(step["value"]).encode() if "value" in step else None
        headers = {"Accept": "application/json"}
        if body is not None:
            headers["Content-Type"] = "application/json"
        status, response = transfer(os.environ["EFFECT_URL"] + step["path"], step["method"], headers, body)
        answers[step["id"]] = {"status": status, "response": json.loads(response)}
    print(json.dumps(answers, sort_keys=True))


if __name__ == "__main__":
    run()
