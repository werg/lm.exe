"""Static repository components and per-file interfaces for bounded model navigation."""
from __future__ import annotations

import json
from pathlib import Path
import posixpath
import subprocess

import networkx as nx

from .pseudo_notation import restore_module

from tinker_multilang.codebase import build_multilang_imports, build_multilang_outline
from tinker_py.codebase import build_python_imports, build_python_outline

JS = {".js", ".cjs", ".mjs", ".jsx", ".ts", ".cts", ".mts", ".tsx"}
MULTI = {".c", ".h", ".cc", ".cpp", ".hpp", ".go", ".rs", ".sh", ".awk", ".lua", ".java", ".pl",
         ".rb", ".php", ".sql", ".tcl", ".jq", ".zig", ".rkt", ".hs", ".lean", ".dfy"}
JS_INDEX = Path(__file__).resolve().parents[2]/"tools/index-repo-js-interfaces.mjs"


def ir_view(source, rel, paths):
    module = json.loads(source)
    if not isinstance(module, dict) or module.get("format") != "lm.pseudo/1":
        return {}
    module = restore_module(module)
    imports, signatures = [], []
    def walk(node):
        if isinstance(node, dict):
            if node.get("op") == "call" and node.get("callee") == {"op":"get","name":"require"}:
                args = node.get("args", [])
                if len(args) == 1 and isinstance(args[0], dict) and args[0].get("op") == "literal":
                    name = args[0].get("value")
                    if isinstance(name, str):
                        key = posixpath.normpath(posixpath.join(posixpath.dirname(rel), name)) if name.startswith(".") else name
                        candidates = [module + ".ir.json" for module in (key, key + ".js", key + "/index.js")]
                        imports.append({"target":name, "resolved_path":next((k for k in candidates if k in paths), None)})
            if node.get("op") in ("define", "function"):
                params = [p.get("name", "{…}") for p in node.get("params", [])]
                signatures.append({"signature":f"{node.get('name') or '(anonymous)'}({', '.join(params)})"})
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for value in node:
                walk(value)
    walk(module["body"])
    return {"imports":imports, "signatures":signatures}


def build(files, include_dirs=()):
    paths = dict.fromkeys((path for path, _ in files), "")
    cards, sources, js = {}, {}, {}
    total = 0
    for name, path in files:
        size = path.stat().st_size
        cards[name] = {"path":name, "bytes":size, "status":"asset"}
        suffix = path.suffix.lower()
        if suffix not in JS | MULTI | {".py"} and not name.endswith(".ir.json"):
            continue
        if size > 4*1024*1024 or total + size > 48*1024*1024:
            cards[name]["status"] = "structural index budget exceeded"
            continue
        try:
            source = path.read_bytes().decode("utf-8")
        except UnicodeDecodeError:
            cards[name]["status"] = "non-UTF8"
            continue
        total += size
        sources[name] = source
        if suffix in JS:
            js[name] = source
    js_views = {}
    if js:
        try:
            proc = subprocess.run(["node", str(JS_INDEX)], input=json.dumps({"paths":list(paths),"sources":js}),
                                  text=True, capture_output=True, timeout=30, check=True)
            js_views = json.loads(proc.stdout)
        except (OSError, ValueError, subprocess.SubprocessError):
            for name in js:
                cards[name]["status"] = "JS index unavailable"

    graph = nx.DiGraph()
    graph.add_nodes_from(sources)
    for name, source in sources.items():
        try:
            if name in js:
                if name not in js_views:
                    continue
                view = js_views[name]
            elif name.endswith(".ir.json"):
                view = ir_view(source, name, paths)
            elif name.endswith(".py"):
                view = build_python_imports(paths, source, name)
                view["signatures"] = build_python_outline(source, name)["entries"]
            else:
                view = build_multilang_imports(paths, source, name)
                view["signatures"] = build_multilang_outline(source, name)["entries"]
            deps, external = set(), set()
            for item in view.get("imports", []):
                resolved = set(item.get("resolvedPaths") or [])
                target = item.get("resolvedPath") or item.get("resolved_path")
                if target:
                    resolved.add(target)
                spec = item.get("specifier") or item.get("target") or item.get("module") or " ".join(item.get("names", []))
                if not resolved and spec and Path(name).suffix in {".c", ".h", ".cc", ".cpp", ".hpp"}:
                    for directory in include_dirs:
                        candidate = posixpath.normpath(posixpath.join(directory, spec))
                        if candidate in paths:
                            resolved.add(candidate)
                            break
                deps.update(dep for dep in resolved if dep in paths)
                if not resolved and spec:
                    external.add(spec)
            signatures = [e.get("signature") or e.get("name") for e in view.get("signatures", [])]
            cards[name].update(status="static", imports=sorted(deps), external_or_unresolved=sorted(external),
                               signatures=[s for s in signatures if s])
            graph.add_edges_from((name, dep) for dep in deps)
        except (ValueError, SyntaxError, KeyError, TypeError, RecursionError, AttributeError) as err:
            cards[name]["status"] = "index error: " + type(err).__name__

    condensed = nx.condensation(graph)
    nodes = list(nx.lexicographical_topological_sort(condensed.reverse(copy=False),
                 key=lambda n: min(condensed.nodes[n]["members"])))
    ids = {n:i for i,n in enumerate(nodes)}
    components = [{"id":ids[n], "files":sorted(condensed.nodes[n]["members"]),
                   "requires":sorted(ids[d] for d in condensed.successors(n))} for n in nodes]
    for part in components:
        for name in part["files"]:
            cards[name]["component"] = part["id"]
            cards[name]["imported_by"] = sorted(graph.predecessors(name))
    return {"components":components, "cards":cards}
