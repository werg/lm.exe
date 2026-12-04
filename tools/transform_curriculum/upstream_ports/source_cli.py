"""Bridge Tomli's test representation to the shared offline CLI boundary."""
import json
import math
import struct
import sys

import tomli
from burntsushi import convert, normalize


def canonical(node):
    if isinstance(node, list):
        return [canonical(child) for child in node]
    if node.keys() == {"type", "value"} and isinstance(node["type"], str):
        tag, value = node["type"], node["value"]
        if tag == "float":
            number = float(value)
            if math.isfinite(number):
                value = struct.pack(">d", 0.0 if number == 0 else number).hex()
        return {"type": tag, "value": value}
    return {key: canonical(child) for key, child in node.items()}


if __name__ == "__main__":
    try:
        document = tomli.loads(sys.stdin.buffer.read().decode("utf-8"))
    except (UnicodeError, tomli.TOMLDecodeError):
        sys.exit(2)
    json.dump(canonical(normalize(convert(document))), sys.stdout)
    print()
