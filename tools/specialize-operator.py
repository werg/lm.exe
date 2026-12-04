#!/usr/bin/env python3
"""Emit standalone Python for a qualified static query or Natvis template."""

import json
import re
import sys

QUERY = re.compile(
    r"\.\[\] \| select\(\.(\w+) == ([0-9]+)\) \| \{([\w:, .|()]+)\}"
)
IDENTIFIER = r"[A-Za-z_][A-Za-z0-9_]*"
FIELD = re.compile(rf"({IDENTIFIER})(?:: \(\.({IDENTIFIER}) \| length\))?")
JINJA_OPTIONS = {
    "autoescape": True, "trim_blocks": True, "lstrip_blocks": True, "keep_trailing_newline": True,
}


def specialize_query(query):
    match = QUERY.fullmatch(query.strip())
    if not match:
        raise ValueError("Unsupported jq query")
    key, numeric_value, projection = match.groups()
    if not re.fullmatch(IDENTIFIER, key):
        raise ValueError("Invalid predicate key")
    fields = []
    for expression in projection.split(", "):
        field = FIELD.fullmatch(expression)
        if not field:
            raise ValueError("Unsupported jq projection")
        name, length_key = field.groups()
        value = f"len(record[{length_key!r}])" if length_key else f"record.get({name!r})"
        fields.append(f"{name!r}: {value}")
    return (
        "import json\nimport sys\n\n"
        "def apply(records):\n"
        f"    return [{{{', '.join(fields)}}} for record in records\n"
        f"            if type(record.get({key!r})) in (int, float) and record[{key!r}] == {int(numeric_value)}]\n\n"
        "for line in sys.stdin:\n"
        "    print(json.dumps(apply(json.loads(line)), ensure_ascii=False), flush=True)\n"
    )


def append_fragment(fragments, value, dynamic=False):
    if not dynamic and fragments and not fragments[-1][1]:
        previous, _ = fragments.pop()
        value = previous + value
    fragments.append((value, dynamic))


def specialize_natvis(template):
    import jinja2
    from jinja2 import nodes
    from markupsafe import escape

    tree = jinja2.Environment(**JINJA_OPTIONS).parse(template)
    macros = {node.name: node for node in tree.body if isinstance(node, nodes.Macro)}

    def static(expression, scope):
        if isinstance(expression, nodes.Const):
            return expression.value
        if isinstance(expression, nodes.Name) and expression.name in scope:
            return scope[expression.name]
        raise ValueError(f"Unsupported static {type(expression).__name__}")

    def emit(body, scope, dynamic_name, fragments):
        for node in body:
            if isinstance(node, nodes.Output):
                for part in node.nodes:
                    if isinstance(part, nodes.TemplateData):
                        append_fragment(fragments, part.data)
                    elif isinstance(part, nodes.Name) and part.name == dynamic_name:
                        append_fragment(fragments, part.name, dynamic=True)
                    elif isinstance(part, nodes.Call) and isinstance(part.node, nodes.Name):
                        macro = macros[part.node.name]
                        if part.kwargs or part.dyn_args or part.dyn_kwargs:
                            raise ValueError("Unsupported macro argument")
                        args = [static(arg, scope) for arg in part.args]
                        args += [static(default, scope) for i, default in enumerate(
                            macro.defaults, len(macro.args) - len(macro.defaults)) if i >= len(args)]
                        macro_scope = {name.name: value for name, value in zip(macro.args, args, strict=True)}
                        emit(macro.body, macro_scope, None, fragments)
                    else:
                        append_fragment(fragments, str(escape(static(part, scope))))
            elif isinstance(node, nodes.If) and not node.elif_:
                choice = node.body if static(node.test, scope) else node.else_
                emit(choice, scope, dynamic_name, fragments)
            elif isinstance(node, nodes.For) and isinstance(node.iter, nodes.List):
                if node.else_ or node.test or node.recursive or not isinstance(node.target, nodes.Name):
                    raise ValueError("Unsupported static loop")
                for value in node.iter.items:
                    emit(node.body, {**scope, node.target.name: static(value, scope)}, dynamic_name, fragments)
            else:
                raise ValueError(f"Unsupported template node {type(node).__name__}")

    loops = [node for node in tree.body if isinstance(node, nodes.For)]
    if len(loops) != 1:
        raise ValueError("Expected one dynamic namespace loop")
    loop = loops[0]
    if (not isinstance(loop.target, nodes.Name) or not isinstance(loop.iter, nodes.Name)
            or loop.iter.name != "namespaces" or loop.else_ or loop.test or loop.recursive):
        raise ValueError("Unsupported dynamic loop")
    position = tree.body.index(loop)
    before, during, after = [], [], []
    emit([node for node in tree.body[:position] if not isinstance(node, nodes.Macro)], {}, None, before)
    emit(loop.body, {}, loop.target.name, during)
    emit(tree.body[position + 1:], {}, None, after)
    # The inlined macro bodies and static loops are strings now. Only the
    # dynamic namespace loop and Jinja-compatible XML escaping remain.
    def recipe(fragments, binding=None):
        items = [binding if dynamic else repr(value) for value, dynamic in fragments]
        return " + ".join(items) or "''"

    return (
        "import hashlib\nimport json\nimport sys\n\n"
        "def escape(value):\n"
        "    return (value.replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')\n"
        "            .replace(chr(39), '&#39;').replace(chr(34), '&#34;'))\n\n"
        "def render(namespaces):\n"
        f"    parts = [{recipe(before)}]\n"
        "    for ns in namespaces:\n"
        "        name = escape(ns)\n"
        f"        parts.append({recipe(during, 'name')})\n"
        f"    parts.append({recipe(after)})\n"
        "    return ''.join(parts)\n\n"
        "for line in sys.stdin:\n"
        "    value = render(json.loads(line))\n"
        "    with open('result.natvis', 'w', encoding='utf-8') as output:\n"
        "        output.write(value)\n"
        "    print(json.dumps(hashlib.sha256(value.encode()).hexdigest()), flush=True)\n"
    )


def main():
    request = json.load(sys.stdin)
    specialize = {"jq": specialize_query, "natvis": specialize_natvis}[request["kind"]]
    sys.stdout.write(specialize(request["static"]))


if __name__ == "__main__":
    main()
