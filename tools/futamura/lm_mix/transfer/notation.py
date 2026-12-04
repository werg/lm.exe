"""Lossless sharing of repeated literal and instruction trees in projection artifacts."""
from collections import Counter
import json

from tinker_multimodal.pseudo_notation import module_document, pack, restore_module, unpack


def compact(value):
    return json.dumps(value, separators=(",", ":"), ensure_ascii=False)


def expose_data(value):
    if isinstance(value, dict):
        return {key: expose_data(item) for key, item in value.items()}
    if isinstance(value, list):
        if len(value) == 2 and value[0] == "jsonData" and isinstance(value[1], str):
            data = json.loads(value[1])
            if compact(data) == value[1]:
                return {"json": expose_data(pack(data))}
        return [expose_data(item) for item in value]
    return value


def hide_data(value):
    if isinstance(value, dict):
        if set(value) == {"json"}:
            return ["jsonData", compact(unpack(hide_data(value["json"])))]
        return {key: hide_data(item) for key, item in value.items()}
    if isinstance(value, list):
        return [hide_data(item) for item in value]
    return value


def children(value):
    return value.values() if isinstance(value, dict) else value if isinstance(value, list) else ()


def encode(module):
    positional = module_document({key: module[key] for key in ("format", "body")})
    body = expose_data(positional["body"])
    counts = Counter()

    def count(value):
        if isinstance(value, (dict, list)):
            counts[compact(value)] += 1
            for item in children(value):
                count(item)

    count(body)
    table, ids = [], {}

    def collapse(value):
        if not isinstance(value, (dict, list)):
            return value
        key = compact(value)
        shared = counts[key] > 1 and len(key) > 36
        if key in ids:
            return {"@": ids[key]}
        result = ({name: collapse(child) for name, child in value.items()} if isinstance(value, dict)
                  else [collapse(child) for child in value])
        if shared:
            ids[key] = len(table)
            table.append(result)
            return {"@": ids[key]}
        return result

    body = collapse(body)
    return {"format": module["format"], "notation": "shared positional",
            "entry": module["entry"], "table": table, "body": body}


def decode(document):
    if document.get("notation") != "shared positional":
        module = restore_module({key: value for key, value in document.items() if key != "entry"})
        return {**module, "entry": document["entry"]}
    table = []

    def expand(value):
        if isinstance(value, dict):
            if set(value) == {"@"}:
                index = value["@"]
                if type(index) is not int or not 0 <= index < len(table):
                    raise ValueError("invalid forward or out-of-range shared-node index")
                return table[index]
            return {key: expand(item) for key, item in value.items()}
        if isinstance(value, list):
            return [expand(item) for item in value]
        return value

    for item in document["table"]:
        table.append(expand(item))
    body = hide_data(expand(document["body"]))
    module = restore_module({"format": document["format"], "notation": "positional", "body": body})
    return {**module, "entry": document["entry"]}


REFERENCE = (
    "Artifact compression. The module envelope uses notation \"shared positional\", an entry string, "
    "a table of JSON nodes, and a positional body. Within table items and body, "
    'the object {"@":N} expands to table item N (zero-based). Table items may refer only to earlier items. '
    'After expansion, {"json":VALUE} becomes the positional instruction '
    '["jsonData",STRING] where STRING is VALUE decoded from positional notation and serialized as compact JSON. This is a storage convention. '
    "The expanded module runs without the input artifact or any table shared across modules."
)
