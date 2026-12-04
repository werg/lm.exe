"""Structural reads and compare-and-replace edits on the shared pseudocode module tree."""
import hashlib
import json

from tinker_py.repo_pages import page_view, wire_bytes
from .pseudo_notation import module_document, restore_module
from .pseudo_text import parse, render


def location(tree, path):
    if not isinstance(path, list):
        raise ValueError("node must be a list of object fields or list indices")
    for step in path:
        if isinstance(tree, list) and type(step) is int and 0 <= step < len(tree):
            tree = tree[step]
        elif isinstance(tree, dict) and isinstance(step, str) and step in tree:
            tree = tree[step]
        else:
            raise ValueError("node path does not exist in this IR")
    return tree


def digest(node):
    raw = json.dumps(node, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(raw.encode()).hexdigest()


def outline(node):
    if isinstance(node, dict):
        children = node.items()
    elif isinstance(node, list):
        children = enumerate(node)
    else:
        return render(node)
    rows = []
    for key, child in children:
        if isinstance(child, list):
            desc = {"list": len(child)}
        elif isinstance(child, dict):
            desc = {k: child[k] for k in ("op", "name", "kind", "operator")
                    if k in child and isinstance(child[k], (str, type(None)))}
            if not desc:
                desc = {"keys": list(child)}
        else:
            desc = child
        rows.append(json.dumps([key, desc], separators=(",", ":")))
    return "\n".join(rows)


def symbols(node, path=(), bound_name=None):
    if isinstance(node, dict):
        if node.get("op") in ("define", "function"):
            yield {"name": node.get("name") or bound_name, "params": node.get("params"), "node": list(path)}
        binding = node.get("binding")
        for field, child in node.items():
            name = binding.get("name") if field == "value" and isinstance(binding, dict) else None
            yield from symbols(child, (*path,field), name)
    elif isinstance(node, list):
        for index, child in enumerate(node):
            yield from symbols(child, (*path,index))


def read(source, path, request, budget):
    coords = request.get("node", [])
    node = location(restore_module(json.loads(source)), coords)
    view = request.get("view", "outline")
    if view == "symbols":
        content = "\n".join(json.dumps(s, separators=(",",":")) for s in symbols(node, tuple(coords)))
    elif view == "outline":
        content = outline(node)
    elif view == "text":
        content = render(node)
    else:
        raise ValueError("IR view must be symbols, outline or text")
    stamp = {"node": coords, "nodeSha256": digest(node), "view": view}
    page = page_view({"path": path, "mode":"ir", "content": content},
                     request, source+"\0"+json.dumps([view,coords]), budget-wire_bytes(stamp)-20)
    if not page:
        raise ValueError("response budget too small for this IR node")
    return {**page, **stamp}


def replace(source, edit):
    document = json.loads(source)
    tree = restore_module(document)
    if not isinstance(edit, dict) or set(edit) != {"node", "nodeSha256", "text"} or not isinstance(edit["text"], str):
        raise ValueError("ir_replace requires node, nodeSha256 and shared IR text")
    path = edit["node"]
    if digest(location(tree, path)) != edit["nodeSha256"]:
        raise ValueError("IR node changed; read its current value before editing")
    value = parse(edit["text"])
    if path:
        location(tree, path[:-1])[path[-1]] = value
    else:
        tree = value
    compact = module_document(tree)
    result = compact if "notation" in document else tree
    return json.dumps(result, ensure_ascii=True, separators=(",",":"), allow_nan=False)
