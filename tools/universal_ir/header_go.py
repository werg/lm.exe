"""Emit a standalone Go reader from a validated fixed-layout record IR module."""
import json
import re

from tinker_multimodal.pseudo_runner import run


def extract(ir):
    # Compare against a canonical module with a hole for the field expressions.
    # This rejects a module containing state, effects, or extra instructions.
    shell = run("compile", source="module.exports = function(hex) { const bytes = Buffer.from(hex, 'hex'); return {}; };")
    import copy
    stripped = copy.deepcopy(ir)
    result = stripped["body"][0]["value"]["value"]["body"]["body"][1]["value"]
    properties = result["properties"]
    result["properties"] = []
    if shell != stripped:
        raise ValueError("unsupported fixed-header module")
    fields = {}
    for prop in properties:
        key = prop["key"]["value"]
        if not isinstance(key,str) or not re.fullmatch(r"[a-z][a-z_0-9.]*",key) or key in fields:
            raise ValueError("invalid or duplicate output field")
        value = prop["value"]
        args = [p["value"] for p in value["args"]]
        method = value["callee"]["property"]["value"]
        canonical = {"op":"call","callee":{"op":"member","object":{"op":"get","name":"bytes"},
            "property":{"op":"literal","value":method}},"args":[{"op":"literal","value":a} for a in args]}
        if prop != {"key":{"op":"literal","value":key},"value":canonical}:
            raise ValueError("unsupported field expression")
        if method == "toString" and len(args)==3 and args[0] in ("hex","utf8"):
            encoding, start, end = args
            if type(start) is not int or type(end) is not int:
                raise ValueError("noninteger slice bound")
            expression = ("hex.EncodeToString" if encoding=="hex" else "string")+f"(b[{start}:{end}])"
        else:
            match = re.fullmatch(r"read(UInt|Int|Float|Double)(BE|LE)",method)
            if not match:
                raise ValueError("unsupported binary read")
            kind, order = match.groups()
            if kind in ("Float","Double"):
                start, = args
                width = 4 if kind=="Float" else 8
            else:
                start, width = args
            if type(start) is not int or type(width) is not int or width not in (1,2,4,8):
                raise ValueError("unsupported scalar width")
            end = start+width
            byte_order = "LittleEndian" if order=="LE" else "BigEndian"
            expression = f"b[{start}]" if width==1 else f"binary.{byte_order}.Uint{8*width}(b[{start}:{end}])"
            if kind=="Int":
                expression = f"int{8*width}({expression})"
            elif kind in ("Float","Double"):
                expression = f"math.Float{8*width}frombits({expression})"
        if not 0 <= start < end <= 4*1024*1024:
            raise ValueError("invalid field bounds")
        fields[key] = (end,expression)
    if not fields:
        raise ValueError("empty record")
    return fields


def emit(ir):
    fields = extract(ir)
    expressions = "\n".join(f"        {json.dumps(key)}: {expression}," for key,(_,expression) in fields.items())
    imports = ["bufio","encoding/hex","encoding/json","os"]
    if "binary." in expressions:
        imports.append("encoding/binary")
    if "math." in expressions:
        imports.append("math")
    names = "\n".join("    "+json.dumps(name) for name in sorted(imports))
    size = max(end for end,_ in fields.values())
    return f'''package main

import (
{names}
)

func main() {{
    input := bufio.NewScanner(os.Stdin)
    if !input.Scan() {{ os.Exit(2) }}
    b, err := hex.DecodeString(input.Text())
    if err != nil || len(b) < {size} {{ os.Exit(2) }}
    record := map[string]any{{
{expressions}
    }}
    if json.NewEncoder(os.Stdout).Encode(record) != nil {{ os.Exit(1) }}
}}
'''
