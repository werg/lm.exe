import json
import sys

import jmespath

answers = []
for query, data in json.load(sys.stdin):
    try:
        compiled = jmespath.compile(query)
        answers.append({"value": compiled.search(data), "syntax": compiled.parsed})
    except (ValueError, TypeError, jmespath.exceptions.JMESPathError) as error:
        answers.append({"error": type(error).__name__})
print(json.dumps(answers, allow_nan=False))
