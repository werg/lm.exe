"""Read the RFC 6570 arguments from Octokit's pinned endpoint tests."""

import json
import re


def fixtures(path):
    source = path.read_text()
    markers = (
        '"Query parameter template"',
        '"Omitted query parameters and exploded values"',
    )
    for marker in markers:
        start = source.index(marker)
        block = source[start : source.index("\n  });", start)]
        calls = list(re.finditer(r'endpoint\(\s*"(?:GET|DELETE|POST) ([^"]+)"', block))
        for index, call in enumerate(calls):
            part = block[
                call.end() : (
                    calls[index + 1].start() if index + 1 < len(calls) else len(block)
                )
            ]
            variables = dict(
                (k, json.loads(v))
                for k, v in re.findall(
                    r'^\s*(\w+): ("[^"]*"|[0-9]+|\[[^\]\n]+\]),',
                    part.split("headers:")[0],
                    re.M,
                )
            )
            template = call[1]
            expected = re.search(r'(?:url:\s*|toEqual\(\s*)"(https://[^"]+)"', part)[1]
            if template.startswith("/"):
                expected = expected.removeprefix("https://api.github.com")
            yield template, variables, expected
