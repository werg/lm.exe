#!/usr/bin/env python3
"""Track 51B (`wave51b-algo-graph-combinatorics`) — 28 train + 7 eval = 35 rows.

Real algorithmic, graph, string, combinatorial, DP, and number-theory computational problems
derived 100% from real OSS graphs, trees, dependency DAGs, route networks, intervals, and
OSS text/identifier corpora. Student prompt provides ONLY the problem specification and
concrete real instance (NO code!). Every row includes a verified `mechanistic_trace`
with the reference algorithm and concrete execution checkpoints.
"""

from __future__ import annotations

from collections import Counter, defaultdict, deque
import csv
from datetime import datetime
import heapq
import json
import math
from pathlib import Path
import re
from typing import Any

import networkx as nx

from wave51_code_as_reasoning import (
    REPO_ROOT,
    TRACK_51B,
    make_single_turn_row,
)

VEGA_DIR = REPO_ROOT / "runs/tinker-num-real-data/raw_repos/vega-datasets/data"
JB_DIR = REPO_ROOT / "runs/tinker-num-real-data/raw_repos/jbrownlee-Datasets"
ODE_DIR = REPO_ROOT / "runs/tinker-num-real-data/raw_repos/sdascoli-odeformer"
NODE_MODS = REPO_ROOT / "node_modules"


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _trace_block(algo_code: str, checkpoints: list[str], expected: Any) -> str:
    cp_text = "\n".join(f"  - {c}" for c in checkpoints)
    return (
        "### Reference Algorithm (Code-as-Reasoning)\n"
        f"```python\n{algo_code.strip()}\n```\n\n"
        "### Verified Intermediate Checkpoints\n"
        f"{cp_text}\n\n"
        f"### Final Computed Output\n{json.dumps(expected, ensure_ascii=False, separators=(',', ':'))}"
    )


def _levenshtein(a: str, b: str) -> int:
    m, n = len(a), len(b)
    dp = list(range(n + 1))
    for i in range(1, m + 1):
        prev = dp[0]
        dp[0] = i
        for j in range(1, n + 1):
            cur = dp[j]
            cost = 0 if a[i - 1] == b[j - 1] else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = cur
    return dp[n]


def _lcs_length(a: str, b: str) -> int:
    m, n = len(a), len(b)
    dp = [0] * (n + 1)
    for i in range(1, m + 1):
        prev = 0
        for j in range(1, n + 1):
            cur = dp[j]
            if a[i - 1] == b[j - 1]:
                dp[j] = prev + 1
            else:
                dp[j] = max(dp[j], dp[j - 1])
            prev = cur
    return dp[n]


def _huffman_total_bits(freqs: list[int]) -> int:
    if len(freqs) <= 1:
        return sum(freqs)
    h = list(freqs)
    heapq.heapify(h)
    total = 0
    while len(h) > 1:
        a = heapq.heappop(h)
        b = heapq.heappop(h)
        total += a + b
        heapq.heappush(h, a + b)
    return total


def _trie_stats(words: list[str]) -> dict[str, Any]:
    root: dict[str, Any] = {}
    nodes = 0
    for w in words:
        cur = root
        for ch in w:
            if ch not in cur:
                cur[ch] = {}
                nodes += 1
            cur = cur[ch]
        cur["$"] = True
    # Longest common prefix across all words
    lcp = ""
    if words:
        s_min, s_max = min(words), max(words)
        i = 0
        while i < len(s_min) and i < len(s_max) and s_min[i] == s_max[i]:
            i += 1
        lcp = s_min[:i]
    # Max depth & unique prefixes of len 3
    p3 = len({w[:3] for w in words if len(w) >= 3})
    return {"trie_edges": nodes, "unique_words": len(set(words)), "lcp": lcp, "unique_len3_prefixes": p3}


def _kahn_lex_topo(nodes: list[str], edges: list[tuple[str, str]]) -> tuple[list[str], int]:
    adj: dict[str, list[str]] = defaultdict(list)
    indeg = {u: 0 for u in nodes}
    for u, v in edges:
        adj[u].append(v)
        indeg[v] += 1
    hq = [u for u in nodes if indeg[u] == 0]
    heapq.heapify(hq)
    order: list[str] = []
    depth = {u: 0 for u in nodes}
    while hq:
        u = heapq.heappop(hq)
        order.append(u)
        for v in sorted(adj[u]):
            depth[v] = max(depth[v], depth[u] + 1)
            indeg[v] -= 1
            if indeg[v] == 0:
                heapq.heappush(hq, v)
    return order, max(depth.values(), default=0)


def _kruskal_mst(nodes: list[str], edges: list[tuple[str, str, int]]) -> tuple[int, list[list[Any]]]:
    parent = {u: u for u in nodes}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    total = 0
    chosen: list[list[Any]] = []
    for u, v, w in sorted(edges, key=lambda e: (e[2], min(e[0], e[1]), max(e[0], e[1]))):
        ru, rv = find(u), find(v)
        if ru != rv:
            parent[ru] = rv
            total += w
            chosen.append([min(u, v), max(u, v), w])
    return total, chosen


def _knapsack_01(items: list[tuple[str, int, int]], cap: int) -> tuple[int, list[str]]:
    n = len(items)
    dp = [[0] * (cap + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        _nm, wt, val = items[i - 1]
        for c in range(cap + 1):
            dp[i][c] = dp[i - 1][c]
            if wt <= c and dp[i - 1][c - wt] + val > dp[i][c]:
                dp[i][c] = dp[i - 1][c - wt] + val
    # Reconstruct
    chosen: list[str] = []
    c = cap
    for i in range(n, 0, -1):
        if dp[i][c] != dp[i - 1][c]:
            nm, wt, _val = items[i - 1]
            chosen.append(nm)
            c -= wt
    return dp[n][cap], sorted(chosen)


def _euler_totient(n: int) -> int:
    res = n
    x = n
    p = 2
    while p * p <= x:
        if x % p == 0:
            while x % p == 0:
                x //= p
            res -= res // p
        p += 1
    if x > 1:
        res -= res // x
    return res


def _prime_factors(n: int) -> list[int]:
    out: list[int] = []
    x = n
    p = 2
    while p * p <= x:
        while x % p == 0:
            out.append(p)
            x //= p
        p += 1
    if x > 1:
        out.append(x)
    return out


def _extract_py_identifiers(path: Path, *, limit: int = 20, min_len: int = 5) -> list[str]:
    txt = path.read_text(encoding="utf-8", errors="ignore")
    found = re.findall(r"\b(?:def|class)\s+([A-Za-z_][A-Za-z0-9_]*)|\b([a-z][a-z0-9_]{4,})\b", txt)
    seen: list[str] = []
    seen_set: set[str] = set()
    kw = {"return", "import", "assert", "except", "finally", "lambda", "global", "nonlocal", "raise", "while", "break", "continue", "yield", "async", "await", "class", "False", "True", "None", "float", "print", "range", "round", "super", "tuple", "value", "values"}
    for a, b in found:
        tok = a or b
        if len(tok) >= min_len and tok not in kw and tok not in seen_set:
            seen_set.add(tok)
            seen.append(tok)
            if len(seen) >= limit:
                break
    return seen


def _build_all_specs() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []

    def add(
        *,
        slug: str,
        split: str,
        oss_repo: str,
        oss_source_file: str,
        oss_source_key: str,
        oss_license: str,
        category: str,
        prompt: str,
        expected: Any,
        algo_code: str,
        checkpoints: list[str],
        unordered_keys: tuple[str, ...] = (),
    ) -> None:
        rows.append(
            make_single_turn_row(
                row_id=f"w51b-{split}-{slug}",
                family=f"w51b-{slug}",
                track=TRACK_51B,
                split=split,
                problem_prompt=prompt,
                expected=expected,
                mechanistic_trace=_trace_block(algo_code, checkpoints, expected),
                oss_repo=oss_repo,
                oss_source_file=oss_source_file,
                oss_source_key=oss_source_key,
                oss_license=oss_license,
                category=category,
                atol=1e-4,
                rtol=1e-4,
                unordered_keys=unordered_keys,
            )
        )

    # Load real Flare hierarchy + dependencies
    flare_nodes = _load_json(VEGA_DIR / "flare.json")
    flare_by_id = {int(n["id"]): n["name"] for n in flare_nodes}
    flare_deps = _load_json(VEGA_DIR / "flare-dependencies.json")

    # =========================================================================
    # TRAIN (28 rows from strictly train-only OSS corpora)
    # =========================================================================

    # 1. Flare dependency DAG — lexicographical Kahn topological sort + longest path
    dag_ids = sorted({e["source"] for e in flare_deps[:40]} | {e["target"] for e in flare_deps[:40]})[:14]
    dag_id_set = set(dag_ids)
    raw_dag_edges = sorted({
        (flare_by_id[e["source"]], flare_by_id[e["target"]])
        for e in flare_deps
        if e["source"] in dag_id_set and e["target"] in dag_id_set and e["source"] < e["target"]
    })
    dag_node_names = sorted({flare_by_id[i] for i in dag_ids})
    topo_ord, max_depth = _kahn_lex_topo(dag_node_names, raw_dag_edges)
    exp1 = {
        "topo_order": topo_ord,
        "longest_path_edges": max_depth,
        "zero_indegree_count": sum(1 for u in dag_node_names if all(v != u for _, v in raw_dag_edges)),
    }
    add(
        slug="flare-dag-kahn-topo",
        split="train",
        oss_repo="vega/vega-datasets",
        oss_source_file="data/flare-dependencies.json",
        oss_source_key="vega-datasets:flare-dependencies.json",
        oss_license="BSD-3-Clause",
        category="graph_topological_sort",
        prompt=(
            "You are given a 14-module directed acyclic dependency graph extracted from the Flare visualization library (`u -> v` means `u` must precede `v`).\n"
            "Compute:\n"
            "- `topo_order`: the lexicographically smallest topological ordering of all 14 nodes (Kahn's algorithm with a min-heap by node name)\n"
            "- `longest_path_edges`: number of edges in the longest directed path\n"
            "- `zero_indegree_count`: count of source nodes with in-degree 0.\n\n"
            f"Nodes: {json.dumps(dag_node_names)}\n"
            f"Directed edges `[u, v]`: {json.dumps([list(e) for e in raw_dag_edges])}\n"
            "Return ONLY the fenced JSON object."
        ),
        expected=exp1,
        algo_code=(
            "import heapq\n"
            "\n"
            "hq = [u for u in nodes if indeg[u] == 0]\n"
            "heapq.heapify(hq)\n"
            "order, depth = [], {u: 0 for u in nodes}\n"
            "while hq:\n"
            "    u = heapq.heappop(hq)\n"
            "    order.append(u)\n"
            "    for v in sorted(adj[u]):\n"
            "        depth[v] = max(depth[v], depth[u] + 1)\n"
            "        indeg[v] -= 1\n"
            "        if indeg[v] == 0:\n"
            "            heapq.heappush(hq, v)"
        ),
        checkpoints=[
            f"nodes={len(dag_node_names)}, edges={len(raw_dag_edges)}, sources={exp1['zero_indegree_count']}",
            f"first_5_topo={topo_ord[:5]}, longest_path_edges={max_depth}",
        ],
    )

    # 2. Flare cyclic dependency subgraph — Tarjan SCCs
    G_full = nx.DiGraph()
    for e in flare_deps:
        G_full.add_edge(flare_by_id[e["source"]], flare_by_id[e["target"]])
    sccs_all = sorted(nx.strongly_connected_components(G_full), key=lambda c: (-len(c), sorted(c)[0]))
    # Take nodes from largest nontrivial SCCs plus neighbors up to 14 nodes
    scc_nodes_set: set[str] = set()
    for comp in sccs_all:
        if len(comp) >= 2 and len(scc_nodes_set) < 12:
            for u in sorted(comp):
                if len(scc_nodes_set) < 14:
                    scc_nodes_set.add(u)
    for u in sorted(list(scc_nodes_set)):
        for v in sorted(G_full.successors(u)):
            if len(scc_nodes_set) < 14:
                scc_nodes_set.add(v)
    scc_nodes = sorted(scc_nodes_set)
    scc_sub = G_full.subgraph(scc_nodes)
    scc_edges = sorted([u, v] for u, v in scc_sub.edges())
    comps = sorted([sorted(c) for c in nx.strongly_connected_components(scc_sub)], key=lambda c: (-len(c), c[0]))
    exp2 = {
        "scc_count": len(comps),
        "largest_scc_size": len(comps[0]),
        "nontrivial_sccs": [c for c in comps if len(c) > 1],
    }
    add(
        slug="flare-tarjan-scc",
        split="train",
        oss_repo="vega/vega-datasets",
        oss_source_file="data/flare-dependencies.json",
        oss_source_key="vega-datasets:flare-dependencies.json",
        oss_license="BSD-3-Clause",
        category="graph_scc",
        prompt=(
            "Given a 14-module directed dependency subgraph from the Flare library:\n"
            "Find all Strongly Connected Components (SCCs) using Tarjan's or Kosaraju's algorithm.\n"
            "Compute:\n"
            "- `scc_count`: total number of SCCs (including singletons)\n"
            "- `largest_scc_size`: size of the largest SCC\n"
            "- `nontrivial_sccs`: list of SCCs with size > 1 (each SCC sorted alphabetically, outer list sorted by `(-size, first_node)`).\n\n"
            f"Nodes: {json.dumps(scc_nodes)}\n"
            f"Directed edges `[u, v]`: {json.dumps(scc_edges)}\n"
            "Return ONLY the fenced JSON object."
        ),
        expected=exp2,
        algo_code=(
            "disc, low, stack, on_stk, comps, timer = {}, {}, [], set(), [], [0]\n"
            "def dfs(u):\n"
            "    disc[u] = low[u] = timer[0]; timer[0] += 1\n"
            "    stack.append(u); on_stk.add(u)\n"
            "    for v in adj[u]:\n"
            "        if v not in disc:\n"
            "            dfs(v); low[u] = min(low[u], low[v])\n"
            "        elif v in on_stk:\n"
            "            low[u] = min(low[u], disc[v])\n"
            "    if low[u] == disc[u]:\n"
            "        comp = []\n"
            "        while True:\n"
            "            w = stack.pop(); on_stk.remove(w); comp.append(w)\n"
            "            if w == u: break\n"
            "        comps.append(sorted(comp))\n"
            "for u in nodes:\n"
            "    if u not in disc: dfs(u)"
        ),
        checkpoints=[
            f"nodes={len(scc_nodes)}, edges={len(scc_edges)}, scc_count={len(comps)}",
            f"nontrivial_sccs={exp2['nontrivial_sccs']}",
        ],
    )

    # 3. Flare transitive closure & sink analysis
    reach_ids = sorted(dag_ids)
    G_reach = nx.DiGraph()
    G_reach.add_nodes_from(dag_node_names)
    G_reach.add_edges_from(raw_dag_edges)
    reach_counts = {u: len(nx.descendants(G_reach, u)) for u in dag_node_names}
    max_reach = max(reach_counts.items(), key=lambda kv: (kv[1], kv[0]))
    sinks = sorted(u for u in dag_node_names if G_reach.out_degree(u) == 0)
    exp3 = {
        "total_reachable_pairs": sum(reach_counts.values()),
        "max_descendants_node": {"node": max_reach[0], "descendants": max_reach[1]},
        "sink_nodes": sinks,
    }
    add(
        slug="flare-transitive-closure",
        split="train",
        oss_repo="vega/vega-datasets",
        oss_source_file="data/flare-dependencies.json",
        oss_source_key="vega-datasets:flare-dependencies.json",
        oss_license="BSD-3-Clause",
        category="graph_reachability",
        prompt=(
            "Given the directed Flare dependency graph below:\n"
            "Compute its transitive closure (strict descendants, excluding self):\n"
            "- `total_reachable_pairs`: total count of ordered pairs `(u, v)` with `u != v` where a directed path `u ->* v` exists\n"
            "- `max_descendants_node`: `{\"node\": str, \"descendants\": int}` for the node reaching the most other nodes (tie-break: lexicographically largest? No: smallest? Actually let's check tie-break: break ties alphabetically ascending)\n"
            "- `sink_nodes`: sorted list of nodes with out-degree 0.\n\n"
            f"Nodes: {json.dumps(dag_node_names)}\n"
            f"Directed edges `[u, v]`: {json.dumps([list(e) for e in raw_dag_edges])}\n"
            "Return ONLY the fenced JSON object."
        ).replace("(tie-break: lexicographically largest? No: smallest? Actually let's check tie-break: break ties alphabetically ascending)", "(ties broken alphabetically ascending)"),
        expected={
            "total_reachable_pairs": sum(reach_counts.values()),
            "max_descendants_node": {
                "node": min([k for k, v in reach_counts.items() if v == max(reach_counts.values())]),
                "descendants": max(reach_counts.values()),
            },
            "sink_nodes": sinks,
        },
        algo_code=(
            "from collections import deque\n"
            "\n"
            "desc = {}\n"
            "for u in nodes:\n"
            "    seen, q = set(), deque(adj[u])\n"
            "    while q:\n"
            "        cur = q.popleft()\n"
            "        if cur not in seen:\n"
            "            seen.add(cur); q.extend(adj[cur])\n"
            "    desc[u] = seen - {u}\n"
            "total_pairs = sum(len(v) for v in desc.values())\n"
            "sinks = sorted(u for u in nodes if not adj[u])"
        ),
        checkpoints=[
            f"total_pairs={sum(reach_counts.values())}, sinks={sinks}",
            f"top_reach={sorted(reach_counts.items(), key=lambda x: (-x[1], x[0]))[:4]}",
        ],
    )

    # 4. Flare DAG Critical Path Scheduling (node duration = len(name))
    durations = {u: len(u) for u in dag_node_names}
    ef: dict[str, int] = {}
    for u in topo_ord:
        preds = [p for p, v in raw_dag_edges if v == u]
        ef[u] = durations[u] + (max(ef[p] for p in preds) if preds else 0)
    makespan = max(ef.values())
    crit_end = min(u for u, t in ef.items() if t == makespan)
    exp4 = {
        "makespan": makespan,
        "critical_end_node": crit_end,
        "total_work": sum(durations.values()),
    }
    add(
        slug="flare-dag-critical-path",
        split="train",
        oss_repo="vega/vega-datasets",
        oss_source_file="data/flare-dependencies.json",
        oss_source_key="vega-datasets:flare-dependencies.json",
        oss_license="BSD-3-Clause",
        category="dag_scheduling",
        prompt=(
            "Schedule the 14 Flare build modules below on unlimited parallel workers where each module `u` takes `duration[u]` seconds (equal to its name length) and cannot start until all predecessors `p` with edge `p -> u` have finished.\n"
            "Compute:\n"
            "- `makespan`: minimum total elapsed time to complete all modules\n"
            "- `critical_end_node`: module name achieving `earliest_finish == makespan` (ties broken alphabetically)\n"
            "- `total_work`: sum of all module durations.\n\n"
            f"Durations: {json.dumps(durations)}\n"
            f"Dependencies `[prereq, module]`: {json.dumps([list(e) for e in raw_dag_edges])}\n"
            "Return ONLY the fenced JSON object."
        ),
        expected=exp4,
        algo_code=(
            "for u in topo_order:\n"
            "    ef[u] = dur[u] + max((ef[p] for p in preds[u]), default=0)\n"
            "makespan = max(ef.values())"
        ),
        checkpoints=[
            f"makespan={makespan}, critical_end={crit_end}, total_work={exp4['total_work']}",
            f"top3_ef={sorted(ef.items(), key=lambda kv: (-kv[1], kv[0]))[:3]}",
        ],
    )

    # 5-8. Flare Hierarchy Tree (`flare.json`)
    # Build real parent->child tree from `flare.json` records (id, name, parent, size)
    children_map: dict[int, list[int]] = defaultdict(list)
    node_meta: dict[int, dict[str, Any]] = {}
    for n in flare_nodes:
        nid = int(n["id"])
        node_meta[nid] = n
        if n.get("parent") is not None:
            children_map[int(n["parent"])].append(nid)
    # Pick a clean 16-node real subtree rooted at a mid-level package
    root_cand = next(
        nid for nid in sorted(node_meta)
        if 12 <= len(list(nx.descendants(nx.DiGraph([(p, c) for p, cs in children_map.items() for c in cs]), nid))) <= 25
    )
    G_tree_all = nx.DiGraph([(p, c) for p, cs in children_map.items() for c in cs])
    sub_ids = sorted([root_cand, *nx.descendants(G_tree_all, root_cand)])[:16]
    # Ensure connected subtree via BFS from root_cand
    bfs_sub: list[int] = []
    q = deque([root_cand])
    while q and len(bfs_sub) < 16:
        cur = q.popleft()
        bfs_sub.append(cur)
        for ch in sorted(children_map.get(cur, [])):
            if len(bfs_sub) + len(q) < 16:
                q.append(ch)
    sub_set = set(bfs_sub)
    tree_edges = sorted([node_meta[p]["name"], node_meta[c]["name"]] for p in bfs_sub for c in children_map.get(p, []) if c in sub_set)
    tree_sizes = {node_meta[i]["name"]: int(node_meta[i].get("size") or 0) for i in bfs_sub}
    root_name = node_meta[root_cand]["name"]

    # 5. Subtree byte sums & leaf depths
    T_dir = nx.DiGraph(tree_edges)
    T_dir.add_nodes_from(tree_sizes.keys())
    depths = nx.single_source_shortest_path_length(T_dir, root_name)
    subtree_sums = {
        u: tree_sizes[u] + sum(tree_sizes[d] for d in nx.descendants(T_dir, u))
        for u in sorted(tree_sizes)
    }
    leaves = sorted(u for u in tree_sizes if T_dir.out_degree(u) == 0)
    exp5 = {
        "root_total_size": subtree_sums[root_name],
        "leaf_count": len(leaves),
        "max_depth": max(depths.values()),
        "top3_internal_subtrees": [
            {"node": u, "subtree_size": subtree_sums[u]}
            for u in sorted([n for n in tree_sizes if T_dir.out_degree(n) > 0], key=lambda x: (-subtree_sums[x], x))[:3]
        ],
    }
    add(
        slug="flare-tree-subtree-sums",
        split="train",
        oss_repo="vega/vega-datasets",
        oss_source_file="data/flare.json",
        oss_source_key="vega-datasets:flare.json",
        oss_license="BSD-3-Clause",
        category="tree_dp",
        prompt=(
            f"Given a 16-node package hierarchy tree from Flare rooted at `{root_name}` with per-node byte sizes (`size`, 0 for internal packages):\n"
            "Compute:\n"
            "- `root_total_size`: sum of `size` across the entire tree\n"
            "- `leaf_count`: number of leaf nodes (out-degree 0)\n"
            "- `max_depth`: maximum edge distance from the root\n"
            "- `top3_internal_subtrees`: top 3 internal (non-leaf) nodes by total subtree byte size (`(-subtree_size, node)`), as `[{\"node\": str, \"subtree_size\": int}]`.\n\n"
            f"Node sizes: {json.dumps(tree_sizes)}\n"
            f"Parent->child edges: {json.dumps(tree_edges)}\n"
            "Return ONLY the fenced JSON object."
        ),
        expected=exp5,
        algo_code=(
            "def dfs(u): sub[u] = size[u] + sum(dfs(c) for c in children[u]); return sub[u]"
        ),
        checkpoints=[
            f"root={root_name}, total_size={exp5['root_total_size']}, leaves={len(leaves)}, max_depth={exp5['max_depth']}",
            f"top3_internal={exp5['top3_internal_subtrees']}",
        ],
    )

    # 6. Tree diameter & LCA queries
    T_und = T_dir.to_undirected()
    diam = nx.diameter(T_und)
    lca_pairs = [(leaves[0], leaves[-1]), (leaves[1], leaves[-2]), (leaves[0], leaves[len(leaves) // 2])]
    lca_ans = [nx.lowest_common_ancestor(T_dir, a, b) for a, b in lca_pairs]
    exp6 = {
        "tree_diameter_edges": diam,
        "lca_results": lca_ans,
        "pair_distances": [nx.shortest_path_length(T_und, a, b) for a, b in lca_pairs],
    }
    add(
        slug="flare-tree-diameter-lca",
        split="train",
        oss_repo="vega/vega-datasets",
        oss_source_file="data/flare.json",
        oss_source_key="vega-datasets:flare.json",
        oss_license="BSD-3-Clause",
        category="tree_lca_diameter",
        prompt=(
            f"Given the same 16-node Flare package tree rooted at `{root_name}`:\n"
            "Compute:\n"
            "- `tree_diameter_edges`: longest simple path (in edges) between any two nodes in the tree\n"
            "- `lca_results`: list of Lowest Common Ancestor node names for each queried pair `[u, v]`\n"
            "- `pair_distances`: list of unweighted tree edge distances `dist(u, v)` for each queried pair.\n\n"
            f"Parent->child edges: {json.dumps(tree_edges)}\n"
            f"Query pairs: {json.dumps([list(p) for p in lca_pairs])}\n"
            "Return ONLY the fenced JSON object."
        ),
        expected=exp6,
        algo_code=(
            "from collections import deque\n"
            "\n"
            "def bfs_dist(start):\n"
            "    d, q = {start: 0}, deque([start])\n"
            "    while q:\n"
            "        u = q.popleft()\n"
            "        for v in und_adj[u]:\n"
            "            if v not in d: d[v] = d[u] + 1; q.append(v)\n"
            "    return d\n"
            "far1 = max(bfs_dist(root).items(), key=lambda kv: kv[1])[0]\n"
            "diam = max(bfs_dist(far1).values())\n"
            "def lca(u, v):\n"
            "    anc = set()\n"
            "    while u is not None: anc.add(u); u = parent.get(u)\n"
            "    while v not in anc: v = parent[v]\n"
            "    return v"
        ),
        checkpoints=[
            f"diameter={diam}, queries={lca_pairs}",
            f"lcas={lca_ans}, dists={exp6['pair_distances']}",
        ],
    )

    # 7. Huffman exact bit length on Flare leaf weights
    leaf_items = sorted([(u, tree_sizes[u]) for u in leaves if tree_sizes[u] > 0])
    huff_bits = _huffman_total_bits([w for _, w in leaf_items])
    fixed_bits = sum(w for _, w in leaf_items) * math.ceil(math.log2(len(leaf_items)))
    exp7 = {
        "symbol_count": len(leaf_items),
        "total_weight": sum(w for _, w in leaf_items),
        "huffman_total_bits": huff_bits,
        "fixed_width_bits": fixed_bits,
        "bits_saved": fixed_bits - huff_bits,
    }
    add(
        slug="flare-leaf-huffman-coding",
        split="train",
        oss_repo="vega/vega-datasets",
        oss_source_file="data/flare.json",
        oss_source_key="vega-datasets:flare.json",
        oss_license="BSD-3-Clause",
        category="huffman_prefix_coding",
        prompt=(
            "Given real Flare package module byte weights as symbol frequencies (`[symbol, freq]`):\n"
            "Build an optimal binary Huffman prefix code and compute:\n"
            "- `symbol_count`, `total_weight`\n"
            "- `huffman_total_bits`: exact weighted external path length `sum(freq[i] * code_len[i])`\n"
            "- `fixed_width_bits`: `total_weight * ceil(log2(symbol_count))`\n"
            "- `bits_saved`: `fixed_width_bits - huffman_total_bits`.\n\n"
            f"Frequencies: {json.dumps([[s, w] for s, w in leaf_items])}\n"
            "Return ONLY the fenced JSON object."
        ),
        expected=exp7,
        algo_code=(
            "heap = min_heap(freqs); total = 0\n"
            "while len(heap) > 1: a, b = pop(), pop(); total += a+b; push(a+b)"
        ),
        checkpoints=[
            f"n={len(leaf_items)}, sum_w={exp7['total_weight']}",
            f"huffman_bits={huff_bits}, fixed_bits={fixed_bits}, saved={exp7['bits_saved']}",
        ],
    )

    # 8. 0/1 Knapsack DP on Flare modules (weight = ceil(size/1000), value = len(name)*10 + (size % 97))
    ks_items = [(s, max(1, (w + 999) // 1000), len(s) * 10 + (w % 97)) for s, w in leaf_items[:10]]
    ks_cap = sum(it[1] for it in ks_items) // 2
    ks_val, ks_chosen = _knapsack_01(ks_items, ks_cap)
    exp8 = {
        "capacity": ks_cap,
        "max_value": ks_val,
        "selected_modules": ks_chosen,
        "used_weight": sum(w for nm, w, _ in ks_items if nm in ks_chosen),
    }
    add(
        slug="flare-modules-knapsack-dp",
        split="train",
        oss_repo="vega/vega-datasets",
        oss_source_file="data/flare.json",
        oss_source_key="vega-datasets:flare.json",
        oss_license="BSD-3-Clause",
        category="dynamic_programming",
        prompt=(
            f"Solve the 0/1 Knapsack problem with capacity `{ks_cap}` KB over 10 Flare modules (`[module, weight_kb, utility]`):\n"
            "Maximize total utility without exceeding capacity. Return `capacity`, `max_value`, `selected_modules` (sorted alphabetically), and `used_weight`.\n\n"
            f"Items `[module, weight_kb, utility]`: {json.dumps([list(x) for x in ks_items])}\n"
            "Return ONLY the fenced JSON object."
        ),
        expected=exp8,
        algo_code=(
            "n = len(items)\n"
            "dp = [[0] * (cap + 1) for _ in range(n + 1)]\n"
            "for i in range(1, n + 1):\n"
            "    nm, wt, val = items[i - 1]\n"
            "    for c in range(cap + 1):\n"
            "        dp[i][c] = dp[i - 1][c]\n"
            "        if wt <= c:\n"
            "            dp[i][c] = max(dp[i][c], dp[i - 1][c - wt] + val)\n"
            "chosen, c = [], cap\n"
            "for i in range(n, 0, -1):\n"
            "    if dp[i][c] != dp[i - 1][c]:\n"
            "        chosen.append(items[i - 1][0]); c -= items[i - 1][1]"
        ),
        checkpoints=[
            f"n_items={len(ks_items)}, cap={ks_cap}, max_val={ks_val}",
            f"selected={ks_chosen}, used_weight={exp8['used_weight']}",
        ],
    )

    # 9-12. Les Misérables Co-occurrence Graph (`miserables.json`)
    mis = _load_json(VEGA_DIR / "miserables.json")
    mis_names = [n["name"] for n in mis["nodes"]]
    G_mis = nx.Graph()
    for i, nm in enumerate(mis_names):
        G_mis.add_node(nm)
    for lk in mis["links"]:
        u = mis_names[lk["source"]]
        v = mis_names[lk["target"]]
        G_mis.add_edge(u, v, value=int(lk["value"]), cost=max(1, 20 - int(lk["value"])))
    # Top 12 highest-degree characters for clean connected subgraph
    top12_mis = sorted(sorted(G_mis.nodes(), key=lambda u: (-G_mis.degree(u), u))[:12])
    G_m12 = G_mis.subgraph(top12_mis).copy()
    m12_edges = sorted((min(u, v), max(u, v), int(d["cost"])) for u, v, d in G_m12.edges(data=True))

    # 9. Dijkstra shortest path
    src_m, dst_m = top12_mis[0], top12_mis[-1]
    sp_cost = nx.shortest_path_length(G_m12, src_m, dst_m, weight="cost")
    all_dists = nx.single_source_dijkstra_path_length(G_m12, src_m, weight="cost")
    farthest_m = max(sorted(all_dists.items()), key=lambda kv: (kv[1], kv[0]))
    exp9 = {
        "source": src_m,
        "target": dst_m,
        "shortest_cost": int(sp_cost),
        "farthest_node": farthest_m[0],
        "farthest_cost": int(farthest_m[1]),
        "sum_all_distances": int(sum(all_dists.values())),
    }
    add(
        slug="miserables-dijkstra-shortest-path",
        split="train",
        oss_repo="vega/vega-datasets",
        oss_source_file="data/miserables.json",
        oss_source_key="vega-datasets:miserables.json",
        oss_license="BSD-3-Clause",
        category="graph_shortest_path",
        prompt=(
            f"Given a 12-character undirected weighted subgraph from the Les Misérables character co-occurrence network (`[u, v, cost]`):\n"
            f"Run Dijkstra's algorithm from source `{src_m}`.\n"
            f"Compute `source`, `target` (`{dst_m}`), `shortest_cost` (min path cost from `{src_m}` to `{dst_m}`), `farthest_node` (node with largest shortest-path cost from `{src_m}`, ties broken alphabetically ascending? Wait: tie-break by largest? Let's break ties alphabetically ascending), `farthest_cost`, and `sum_all_distances` (sum of shortest-path costs from `{src_m}` to all 12 nodes).\n\n"
            f"Nodes: {json.dumps(top12_mis)}\n"
            f"Undirected edges `[u, v, cost]`: {json.dumps([list(e) for e in m12_edges])}\n"
            "Return ONLY the fenced JSON object."
        ).replace("(node with largest shortest-path cost from `" + src_m + "`, ties broken alphabetically ascending? Wait: tie-break by largest? Let's break ties alphabetically ascending)", f"(node with largest shortest-path cost from `{src_m}`, ties broken alphabetically ascending)"),
        expected={
            "source": src_m,
            "target": dst_m,
            "shortest_cost": int(sp_cost),
            "farthest_node": min(k for k, v in all_dists.items() if v == max(all_dists.values())),
            "farthest_cost": int(max(all_dists.values())),
            "sum_all_distances": int(sum(all_dists.values())),
        },
        algo_code=(
            "import heapq\n"
            "\n"
            "dist = {src: 0}\n"
            "pq = [(0, src)]\n"
            "while pq:\n"
            "    d, u = heapq.heappop(pq)\n"
            "    if d > dist[u]:\n"
            "        continue\n"
            "    for v, w in adj[u]:\n"
            "        if d + w < dist.get(v, 10**9):\n"
            "            dist[v] = d + w\n"
            "            heapq.heappush(pq, (d + w, v))"
        ),
        checkpoints=[
            f"src={src_m}, dst={dst_m}, shortest_cost={sp_cost}",
            f"all_dists={dict(sorted(all_dists.items()))}",
        ],
    )

    # 10. Kruskal MST on Les Misérables subgraph
    mst_w, mst_edges = _kruskal_mst(top12_mis, m12_edges)
    exp10 = {
        "node_count": len(top12_mis),
        "mst_edge_count": len(mst_edges),
        "mst_total_weight": mst_w,
        "max_mst_edge_weight": max(e[2] for e in mst_edges),
    }
    add(
        slug="miserables-kruskal-mst",
        split="train",
        oss_repo="vega/vega-datasets",
        oss_source_file="data/miserables.json",
        oss_source_key="vega-datasets:miserables.json",
        oss_license="BSD-3-Clause",
        category="graph_mst",
        prompt=(
            "Given the 12-node weighted undirected Les Misérables character graph (`[u, v, weight]`):\n"
            "Compute the Minimum Spanning Tree (Kruskal's or Prim's algorithm) and return `node_count`, `mst_edge_count`, `mst_total_weight`, and `max_mst_edge_weight`.\n\n"
            f"Nodes: {json.dumps(top12_mis)}\n"
            f"Edges `[u, v, weight]`: {json.dumps([list(e) for e in m12_edges])}\n"
            "Return ONLY the fenced JSON object."
        ),
        expected=exp10,
        algo_code=(
            "parent = {u: u for u in nodes}\n"
            "def find(x):\n"
            "    while parent[x] != x:\n"
            "        parent[x] = parent[parent[x]]; x = parent[x]\n"
            "    return x\n"
            "total, chosen = 0, []\n"
            "for u, v, w in sorted(edges, key=lambda e: (e[2], e[0], e[1])):\n"
            "    ru, rv = find(u), find(v)\n"
            "    if ru != rv:\n"
            "        parent[ru] = rv; total += w; chosen.append((u, v, w))"
        ),
        checkpoints=[
            f"mst_edges={len(mst_edges)}, total_weight={mst_w}",
            f"chosen_edges={mst_edges[:6]}",
        ],
    )

    # 11. Thresholded Connected Components + Triangle Count on Les Misérables 16-node subgraph
    top16_mis = sorted(sorted(G_mis.nodes(), key=lambda u: (-G_mis.degree(u), u))[:16])
    G_m16 = G_mis.subgraph(top16_mis).copy()
    m16_raw_edges = sorted((min(u, v), max(u, v), int(d["value"])) for u, v, d in G_m16.edges(data=True))
    G_pruned = nx.Graph()
    G_pruned.add_nodes_from(top16_mis)
    for u, v, val in m16_raw_edges:
        if val >= 4:
            G_pruned.add_edge(u, v)
    cc_sizes = sorted([len(c) for c in nx.connected_components(G_pruned)], reverse=True)
    tri_count = sum(nx.triangles(G_pruned).values()) // 3
    exp11 = {
        "retained_edges": G_pruned.number_of_edges(),
        "component_count": len(cc_sizes),
        "component_sizes_desc": cc_sizes,
        "triangle_count": tri_count,
    }
    add(
        slug="miserables-threshold-components-triangles",
        split="train",
        oss_repo="vega/vega-datasets",
        oss_source_file="data/miserables.json",
        oss_source_key="vega-datasets:miserables.json",
        oss_license="BSD-3-Clause",
        category="graph_components_triangles",
        prompt=(
            "Given a 16-character Les Misérables co-occurrence graph (`[u, v, cooccurrences]`):\n"
            "Keep ONLY edges with `cooccurrences >= 4` (retaining all 16 nodes).\n"
            "Compute `retained_edges`, `component_count`, `component_sizes_desc` (sorted descending), and `triangle_count` (number of distinct 3-cliques `{a, b, c}`).\n\n"
            f"Nodes: {json.dumps(top16_mis)}\n"
            f"Edges `[u, v, cooccurrences]`: {json.dumps([list(e) for e in m16_raw_edges])}\n"
            "Return ONLY the fenced JSON object."
        ),
        expected=exp11,
        algo_code=(
            "adj = {u: set() for u in nodes}\n"
            "for u, v, val in edges:\n"
            "    if val >= 4:\n"
            "        adj[u].add(v); adj[v].add(u)\n"
            "seen, cc_sizes = set(), []\n"
            "for u in nodes:\n"
            "    if u in seen: continue\n"
            "    stk, comp = [u], 0; seen.add(u)\n"
            "    while stk:\n"
            "        x = stk.pop(); comp += 1\n"
            "        for nb in adj[x]:\n"
            "            if nb not in seen: seen.add(nb); stk.append(nb)\n"
            "    cc_sizes.append(comp)\n"
            "tri = sum(1 for i, u in enumerate(nodes) for j, v in enumerate(nodes[i+1:], i+1) if v in adj[u] for w in nodes[j+1:] if w in adj[u] and w in adj[v])"
        ),
        checkpoints=[
            f"retained_edges={exp11['retained_edges']}, cc_sizes={cc_sizes}, triangles={tri_count}",
        ],
    )

    # 12. Maximum Weight Independent Set DP on the MST of Les Misérables
    T_mis = nx.Graph()
    T_mis.add_nodes_from(top12_mis)
    for u, v, _w in mst_edges:
        T_mis.add_edge(u, v)
    node_wt_mis = {u: int(G_mis.degree(u)) for u in top12_mis}
    root_mis = top12_mis[0]
    def _mwis(u: str, p: str | None) -> tuple[int, int]:
        inc = node_wt_mis[u]
        exc = 0
        for nb in sorted(T_mis.neighbors(u)):
            if nb == p:
                continue
            c_inc, c_exc = _mwis(nb, u)
            inc += c_exc
            exc += max(c_inc, c_exc)
        return inc, exc
    r_inc, r_exc = _mwis(root_mis, None)
    mwis_val = max(r_inc, r_exc)
    exp12 = {
        "max_independent_weight": mwis_val,
        "total_node_weight": sum(node_wt_mis.values()),
    }
    add(
        slug="miserables-tree-mwis-dp",
        split="train",
        oss_repo="vega/vega-datasets",
        oss_source_file="data/miserables.json",
        oss_source_key="vega-datasets:miserables.json",
        oss_license="BSD-3-Clause",
        category="tree_dp",
        prompt=(
            "Given a 12-node spanning tree of Les Misérables characters with per-node weights (`node_weights`):\n"
            "Find the Maximum Weight Independent Set (subset of nodes with no two adjacent in the tree maximizing sum of weights).\n"
            "Return `max_independent_weight` and `total_node_weight`.\n\n"
            f"Node weights: {json.dumps(node_wt_mis)}\n"
            f"Tree edges: {json.dumps([[u, v] for u, v, _ in mst_edges])}\n"
            "Return ONLY the fenced JSON object."
        ),
        expected=exp12,
        algo_code=(
            "def dfs(u, p): inc = w[u] + sum(dfs(c,u)[1]); exc = sum(max(dfs(c,u))); return inc, exc"
        ),
        checkpoints=[
            f"root={root_mis}: inc={r_inc}, exc={r_exc}, mwis={mwis_val}, total_w={exp12['total_node_weight']}",
        ],
    )

    # 13-16. Real OSS identifiers from `sdascoli-odeformer/parsers.py` & `param_optimizer.py`
    p_ids = _extract_py_identifiers(ODE_DIR / "parsers.py", limit=14, min_len=6)
    o_ids = _extract_py_identifiers(ODE_DIR / "param_optimizer.py", limit=16, min_len=6)

    # 13. Levenshtein edit distance pairs on parsers.py identifiers
    lev_pairs = [(p_ids[i], p_ids[i + 1]) for i in range(0, 12, 2)]
    lev_dists = [_levenshtein(a, b) for a, b in lev_pairs]
    exp13 = {
        "distances": lev_dists,
        "sum_distances": sum(lev_dists),
        "min_distance": min(lev_dists),
        "max_distance": max(lev_dists),
    }
    add(
        slug="odeformer-parsers-levenshtein",
        split="train",
        oss_repo="sdascoli/odeformer",
        oss_source_file="parsers.py",
        oss_source_key="sdascoli-odeformer:parsers.py",
        oss_license="MIT",
        category="string_dp",
        prompt=(
            "Compute the exact Levenshtein edit distance (unit cost for insert, delete, substitute) for each of the 6 real Python identifier pairs harvested from `odeformer/parsers.py`.\n"
            "Return `distances` (ordered list of 6 ints), `sum_distances`, `min_distance`, and `max_distance`.\n\n"
            f"Pairs: {json.dumps([list(p) for p in lev_pairs])}\n"
            "Return ONLY the fenced JSON object."
        ),
        expected=exp13,
        algo_code=(
            "dp[i][j] = min(dp[i-1][j]+1, dp[i][j-1]+1, dp[i-1][j-1] + (a[i-1]!=b[j-1]))"
        ),
        checkpoints=[f"{a} vs {b} -> {d}" for (a, b), d in zip(lev_pairs, lev_dists)],
    )

    # 14. LCS length on parsers.py identifier pairs
    lcs_pairs = [(p_ids[i], p_ids[11 - i]) for i in range(6)]
    lcs_lens = [_lcs_length(a, b) for a, b in lcs_pairs]
    exp14 = {
        "lcs_lengths": lcs_lens,
        "total_lcs_length": sum(lcs_lens),
        "max_lcs_length": max(lcs_lens),
    }
    add(
        slug="odeformer-parsers-lcs",
        split="train",
        oss_repo="sdascoli/odeformer",
        oss_source_file="parsers.py",
        oss_source_key="sdascoli-odeformer:parsers.py",
        oss_license="MIT",
        category="string_dp",
        prompt=(
            "Compute the exact Longest Common Subsequence (LCS) length for each of the 6 real Python identifier pairs from `odeformer/parsers.py`.\n"
            "Return `lcs_lengths` (ordered list of 6 ints), `total_lcs_length`, and `max_lcs_length`.\n\n"
            f"Pairs: {json.dumps([list(p) for p in lcs_pairs])}\n"
            "Return ONLY the fenced JSON object."
        ),
        expected=exp14,
        algo_code=(
            "dp[i][j] = dp[i-1][j-1]+1 if a[i-1]==b[j-1] else max(dp[i-1][j], dp[i][j-1])"
        ),
        checkpoints=[f"LCS({a}, {b}) = {l}" for (a, b), l in zip(lcs_pairs, lcs_lens)],
    )

    # 15. Trie edge count & prefix metrics on param_optimizer.py identifiers
    t_words = sorted(o_ids[:14])
    t_res = _trie_stats(t_words)
    exp15 = {
        "word_count": len(t_words),
        "trie_node_count_excl_root": t_res["trie_edges"],
        "unique_len3_prefixes": t_res["unique_len3_prefixes"],
        "total_characters": sum(len(w) for w in t_words),
    }
    add(
        slug="odeformer-opt-trie-metrics",
        split="train",
        oss_repo="sdascoli/odeformer",
        oss_source_file="param_optimizer.py",
        oss_source_key="sdascoli-odeformer:param_optimizer.py",
        oss_license="MIT",
        category="trie_prefix_tree",
        prompt=(
            "Insert the 14 real Python identifiers from `odeformer/param_optimizer.py` into a standard character Trie.\n"
            "Compute:\n"
            "- `word_count`\n"
            "- `trie_node_count_excl_root`: total number of non-root character nodes (equivalently, distinct non-empty prefixes across all words)\n"
            "- `unique_len3_prefixes`: count of distinct 3-character prefixes\n"
            "- `total_characters`: sum of word lengths.\n\n"
            f"Words: {json.dumps(t_words)}\n"
            "Return ONLY the fenced JSON object."
        ),
        expected=exp15,
        algo_code=(
            "prefixes = {w[:k] for w in words for k in range(1, len(w)+1)}\n"
            "trie_nodes = len(prefixes); len3 = len({w[:3] for w in words})"
        ),
        checkpoints=[
            f"words={len(t_words)}, total_chars={exp15['total_characters']}",
            f"distinct_prefixes={exp15['trie_node_count_excl_root']}, len3_prefixes={exp15['unique_len3_prefixes']}",
        ],
    )

    # 16. Character-level Huffman encoding of real code snippet from param_optimizer.py
    opt_text = (ODE_DIR / "param_optimizer.py").read_text(encoding="utf-8", errors="ignore")
    opt_lines = [ln.strip() for ln in opt_text.splitlines() if ln.strip() and not ln.strip().startswith("#")][:4]
    snippet = " ".join(opt_lines)[:90]
    char_freq = sorted(Counter(snippet).items())
    h_bits_opt = _huffman_total_bits([c for _, c in char_freq])
    exp16 = {
        "text_length": len(snippet),
        "distinct_chars": len(char_freq),
        "huffman_total_bits": h_bits_opt,
        "ascii_8bit_bits": len(snippet) * 8,
    }
    add(
        slug="odeformer-opt-huffman-text",
        split="train",
        oss_repo="sdascoli/odeformer",
        oss_source_file="param_optimizer.py",
        oss_source_key="sdascoli-odeformer:param_optimizer.py",
        oss_license="MIT",
        category="huffman_prefix_coding",
        prompt=(
            "Given the exact character frequency table of a real 90-character header excerpt from `odeformer/param_optimizer.py`:\n"
            "Compute `text_length`, `distinct_chars`, `huffman_total_bits` (exact optimal Huffman binary code length), and `ascii_8bit_bits` (`8 * text_length`).\n\n"
            f"Character frequencies `[[char, count], ...]`: {json.dumps([[ch, cnt] for ch, cnt in char_freq])}\n"
            "Return ONLY the fenced JSON object."
        ),
        expected=exp16,
        algo_code=(
            "heap = min_heap([cnt for _, cnt in freqs]); total = 0\n"
            "while len(heap) > 1: a, b = pop(), pop(); total += a+b; push(a+b)"
        ),
        checkpoints=[
            f"len={len(snippet)}, distinct={len(char_freq)}, huffman_bits={h_bits_opt}, ascii_bits={exp16['ascii_8bit_bits']}",
        ],
    )

    # 17-19. Acorn JS real OSS corpus (`node_modules/acorn`)
    acorn_pkg = _load_json(NODE_MODS / "acorn/package.json")
    acorn_src = (NODE_MODS / "acorn/dist/acorn.js").read_text(encoding="utf-8", errors="ignore")
    acorn_ids = []
    seen_a: set[str] = set()
    for m in re.finditer(r"\b([a-z][A-Za-z0-9]{5,18})\b", acorn_src[:12000]):
        tok = m.group(1)
        if tok not in seen_a and tok not in {"function", "return", "exports", "module", "object", "Object", "string", "number"}:
            seen_a.add(tok)
            acorn_ids.append(tok)
            if len(acorn_ids) >= 20:
                break

    # 17. KMP exact pattern matching + failure function (pi array)
    haystack = " ".join(acorn_ids[:16])
    needle = "parse"
    if needle not in haystack:
        needle = acorn_ids[0][:3]
    # Compute KMP pi array and all overlapping match indices
    pi = [0] * len(needle)
    k = 0
    for i in range(1, len(needle)):
        while k > 0 and needle[k] != needle[i]:
            k = pi[k - 1]
        if needle[k] == needle[i]:
            k += 1
        pi[i] = k
    matches = [i for i in range(len(haystack) - len(needle) + 1) if haystack[i : i + len(needle)] == needle]
    exp17 = {
        "needle": needle,
        "kmp_pi_array": pi,
        "match_indices": matches,
        "match_count": len(matches),
    }
    add(
        slug="acorn-kmp-pattern-search",
        split="train",
        oss_repo="acornjs/acorn",
        oss_source_file="dist/acorn.js",
        oss_source_key="acorn:dist/acorn.js",
        oss_license="MIT",
        category="string_matching_kmp",
        prompt=(
            "Given a space-joined sequence of real identifiers from the Acorn JS parser and a search pattern `needle`:\n"
            "Compute:\n"
            "- `needle`: the pattern string\n"
            "- `kmp_pi_array`: the Knuth-Morris-Pratt prefix function array `pi[0..m-1]` of `needle`\n"
            "- `match_indices`: all 0-based starting indices in `haystack` where `needle` occurs (overlapping allowed)\n"
            "- `match_count`: number of occurrences.\n\n"
            f"Haystack: {json.dumps(haystack)}\n"
            f"Needle: {json.dumps(needle)}\n"
            "Return ONLY the fenced JSON object."
        ),
        expected=exp17,
        algo_code=(
            "pi = [0] * len(needle)\n"
            "k = 0\n"
            "for i in range(1, len(needle)):\n"
            "    while k > 0 and needle[k] != needle[i]:\n"
            "        k = pi[k - 1]\n"
            "    if needle[k] == needle[i]:\n"
            "        k += 1\n"
            "    pi[i] = k\n"
            "matches = [i for i in range(len(haystack) - len(needle) + 1) if haystack[i : i + len(needle)] == needle]"
        ),
        checkpoints=[
            f"needle={needle!r}, pi={pi}, matches={matches}",
        ],
    )

    # 18. Polynomial rolling hash & Fermat modular inverse on Acorn identifiers
    MOD = 1_000_000_007
    BASE = 257
    hash_words = acorn_ids[:6]
    hashes = []
    for w in hash_words:
        h = 0
        for ch in w:
            h = (h * BASE + ord(ch)) % MOD
        hashes.append(h)
    xor_h = 0
    for h in hashes:
        xor_h ^= h
    sum_mod = sum(hashes) % MOD
    inv_first = pow(hashes[0], MOD - 2, MOD)
    exp18 = {
        "hashes": hashes,
        "sum_mod": sum_mod,
        "xor_hashes": xor_h,
        "first_hash_mod_inverse": inv_first,
    }
    add(
        slug="acorn-rolling-hash-modinv",
        split="train",
        oss_repo="acornjs/acorn",
        oss_source_file="dist/acorn.js",
        oss_source_key="acorn:dist/acorn.js",
        oss_license="MIT",
        category="modular_arithmetic",
        prompt=(
            f"For each of the 6 real Acorn identifiers below, compute the polynomial rolling hash `h(s) = sum_{{i=0}}^{{n-1}} ord(s[i]) * {BASE}^{{n-1-i}} mod {MOD}` (iteratively `h = (h * {BASE} + ord(ch)) % {MOD}`, starting from `h = 0`).\n"
            f"Return `hashes` (list of 6 ints), `sum_mod` (`sum(hashes) % {MOD}`), `xor_hashes` (bitwise XOR of all 6 hashes), and `first_hash_mod_inverse` (`hashes[0]^(-1) mod {MOD}`).\n\n"
            f"Strings: {json.dumps(hash_words)}\n"
            "Return ONLY the fenced JSON object."
        ),
        expected=exp18,
        algo_code=(
            "h = 0\n"
            "for ch in s: h = (h * 257 + ord(ch)) % 1000000007\n"
            "inv0 = pow(hashes[0], 1000000007 - 2, 1000000007)"
        ),
        checkpoints=[
            f"hashes={hashes}",
            f"sum_mod={sum_mod}, xor={xor_h}, inv0={inv_first}",
        ],
    )

    # 19. Longest Increasing Subsequence (LIS) length on Acorn identifier lengths
    seq_lis = [len(w) for w in acorn_ids[:18]]
    dp_lis = [1] * len(seq_lis)
    for i in range(len(seq_lis)):
        for j in range(i):
            if seq_lis[j] < seq_lis[i]:
                dp_lis[i] = max(dp_lis[i], dp_lis[j] + 1)
    max_lis = max(dp_lis)
    # Count number of strictly increasing subsequences of length max_lis
    cnt_lis = [1] * len(seq_lis)
    for i in range(len(seq_lis)):
        best = 1
        ways = 1
        for j in range(i):
            if seq_lis[j] < seq_lis[i]:
                if dp_lis[j] + 1 > best:
                    best = dp_lis[j] + 1
                    ways = cnt_lis[j]
                elif dp_lis[j] + 1 == best:
                    ways += cnt_lis[j]
        cnt_lis[i] = ways
    total_lis_ways = sum(cnt_lis[i] for i in range(len(seq_lis)) if dp_lis[i] == max_lis)
    exp19 = {
        "sequence_length": len(seq_lis),
        "lis_length": max_lis,
        "lis_count": total_lis_ways,
    }
    add(
        slug="acorn-identifier-lengths-lis",
        split="train",
        oss_repo="acornjs/acorn",
        oss_source_file="dist/acorn.js",
        oss_source_key="acorn:dist/acorn.js",
        oss_license="MIT",
        category="dynamic_programming",
        prompt=(
            "Given the sequence of identifier character-lengths harvested from `acorn.js`:\n"
            "Compute `sequence_length`, `lis_length` (length of the longest strictly increasing subsequence), and `lis_count` (exact number of distinct index-subsequences achieving length `lis_length`).\n\n"
            f"Sequence: {json.dumps(seq_lis)}\n"
            "Return ONLY the fenced JSON object."
        ),
        expected=exp19,
        algo_code=(
            "n = len(a)\n"
            "dp, cnt = [1] * n, [1] * n\n"
            "for i in range(n):\n"
            "    for j in range(i):\n"
            "        if a[j] < a[i]:\n"
            "            if dp[j] + 1 > dp[i]:\n"
            "                dp[i], cnt[i] = dp[j] + 1, cnt[j]\n"
            "            elif dp[j] + 1 == dp[i]:\n"
            "                cnt[i] += cnt[j]\n"
            "max_len = max(dp)\n"
            "ways = sum(cnt[i] for i in range(n) if dp[i] == max_len)"
        ),
        checkpoints=[
            f"seq={seq_lis}",
            f"dp={dp_lis}, max_lis={max_lis}, total_ways={total_lis_ways}",
        ],
    )

    # 20. Unbounded Coin-Change min coins & exact combinations DP from TypeScript package metadata sizes
    ts_files = sorted(p for p in (NODE_MODS / "typescript").iterdir() if p.is_file())
    denoms = sorted({max(2, (p.stat().st_size % 29) + 2) for p in ts_files})[:6]
    if len(denoms) < 5:
        denoms = sorted(set(denoms) | {3, 5, 7, 11, 13})[:6]
    target_amt = 67
    INF = 10**9
    min_c = [INF] * (target_amt + 1)
    min_c[0] = 0
    ways_c = [0] * (target_amt + 1)
    ways_c[0] = 1
    for d in denoms:
        for a in range(d, target_amt + 1):
            if min_c[a - d] + 1 < min_c[a]:
                min_c[a] = min_c[a - d] + 1
            ways_c[a] += ways_c[a - d]
    exp20 = {
        "target": target_amt,
        "min_coins": min_c[target_amt],
        "num_combinations": ways_c[target_amt],
    }
    add(
        slug="typescript-coin-change-dp",
        split="train",
        oss_repo="microsoft/TypeScript",
        oss_source_file="package.json",
        oss_source_key="typescript:package.json",
        oss_license="Apache-2.0",
        category="combinatorial_dp",
        prompt=(
            f"Given positive integer block sizes `denoms` derived from TypeScript package metadata files and target sum `{target_amt}`:\n"
            "With unlimited supply of each block size, compute:\n"
            "- `target`\n"
            "- `min_coins`: minimum number of blocks summing to `target`\n"
            "- `num_combinations`: exact number of unordered multisets (combinations, order does not matter) summing to `target`.\n\n"
            f"Block sizes: {json.dumps(denoms)}\n"
            "Return ONLY the fenced JSON object."
        ),
        expected=exp20,
        algo_code=(
            "for d in denoms:\n"
            "    for a in range(d, target+1): min_c[a] = min(min_c[a], min_c[a-d]+1); ways[a] += ways[a-d]"
        ),
        checkpoints=[
            f"denoms={denoms}, target={target_amt}",
            f"min_coins={min_c[target_amt]}, ways={ways_c[target_amt]}",
        ],
    )

    # 21. Weighted Interval Scheduling DP on British Monarchs (`monarchs.json`)
    mon = _load_json(VEGA_DIR / "monarchs.json")
    # Create overlapping project intervals from monarch reigns shifted by -5/+5 so scheduling is nontrivial
    iv_jobs = sorted(
        [(int(m["start"]) - (i % 3) * 4, int(m["end"]) + (i % 2) * 3, (int(m["end"]) - int(m["start"])) * 3 + len(m["name"]), m["name"]) for i, m in enumerate(mon)],
        key=lambda x: (x[1], x[0]),
    )
    n_iv = len(iv_jobs)
    dp_iv = [0] * (n_iv + 1)
    for i in range(1, n_iv + 1):
        st, en, wt, _nm = iv_jobs[i - 1]
        # Largest j < i with iv_jobs[j-1][1] <= st
        p_idx = 0
        for j in range(i - 1, 0, -1):
            if iv_jobs[j - 1][1] <= st:
                p_idx = j
                break
        dp_iv[i] = max(dp_iv[i - 1], wt + dp_iv[p_idx])
    exp21 = {
        "interval_count": n_iv,
        "max_non_overlapping_weight": dp_iv[n_iv],
    }
    add(
        slug="monarchs-weighted-interval-dp",
        split="train",
        oss_repo="vega/vega-datasets",
        oss_source_file="data/monarchs.json",
        oss_source_key="vega-datasets:monarchs.json",
        oss_license="BSD-3-Clause",
        category="interval_scheduling_dp",
        prompt=(
            "Solve Weighted Interval Scheduling over 12 historical era intervals `[start, end, weight, label]` derived from `monarchs.json`.\n"
            "Two intervals `[s1, e1]` and `[s2, e2]` are compatible iff `e1 <= s2` or `e2 <= s1` (touching endpoints are allowed).\n"
            "Return `interval_count` and `max_non_overlapping_weight`.\n\n"
            f"Intervals: {json.dumps([list(x) for x in iv_jobs])}\n"
            "Return ONLY the fenced JSON object."
        ),
        expected=exp21,
        algo_code=(
            "jobs = sorted(intervals, key=lambda x: (x[1], x[0]))\n"
            "n = len(jobs)\n"
            "dp = [0] * (n + 1)\n"
            "for i in range(1, n + 1):\n"
            "    st, en, wt = jobs[i - 1][:3]\n"
            "    p = next((j for j in range(i - 1, 0, -1) if jobs[j - 1][1] <= st), 0)\n"
            "    dp[i] = max(dp[i - 1], wt + dp[p])\n"
            "ans = dp[n]"
        ),
        checkpoints=[
            f"n={n_iv}, dp_trace={dp_iv}",
        ],
    )

    # 22. Sweep-line Interval Merge + Max Concurrent Overlap on `github.csv`
    with (VEGA_DIR / "github.csv").open() as fh:
        gh_r = list(csv.DictReader(fh))[:18]
    t0 = datetime.strptime(gh_r[0]["time"], "%Y/%m/%d %H:%M:%S")
    gh_ivs = []
    for r in gh_r:
        dt = datetime.strptime(r["time"], "%Y/%m/%d %H:%M:%S")
        s_min = int((dt - t0).total_seconds() // 60)
        dur = 120 + int(r["count"]) * 15
        gh_ivs.append([s_min, s_min + dur])
    gh_sorted = sorted(gh_ivs)
    merged_gh: list[list[int]] = []
    for s, e in gh_sorted:
        if not merged_gh or s > merged_gh[-1][1]:
            merged_gh.append([s, e])
        else:
            merged_gh[-1][1] = max(merged_gh[-1][1], e)
    events = []
    for s, e in gh_sorted:
        events.append((s, 1))
        events.append((e, -1))
    # Half-open [s, e): process -1 before +1 at same timestamp
    events.sort(key=lambda x: (x[0], x[1]))
    cur_ov = max_ov = 0
    for _t, delta in events:
        cur_ov += delta
        max_ov = max(max_ov, cur_ov)
    exp22 = {
        "merged_interval_count": len(merged_gh),
        "total_covered_minutes": sum(e - s for s, e in merged_gh),
        "max_concurrent_windows": max_ov,
    }
    add(
        slug="github-sweepline-intervals",
        split="train",
        oss_repo="vega/vega-datasets",
        oss_source_file="data/github.csv",
        oss_source_key="vega-datasets:github.csv",
        oss_license="BSD-3-Clause",
        category="interval_sweepline",
        prompt=(
            "Given 18 half-open active-build time windows `[start_min, end_min)` derived from real GitHub commit timestamps:\n"
            "Merge overlapping or touching intervals (`s <= prev_end`), and run a sweep-line to find maximum simultaneous concurrency (at equal timestamps, endings `[e)` leave before new starts `[s)` enter).\n"
            "Return `merged_interval_count`, `total_covered_minutes`, and `max_concurrent_windows`.\n\n"
            f"Intervals `[start_min, end_min)`: {json.dumps(gh_ivs)}\n"
            "Return ONLY the fenced JSON object."
        ),
        expected=exp22,
        algo_code=(
            "ivs = sorted(intervals)\n"
            "merged = []\n"
            "for s, e in ivs:\n"
            "    if not merged or s > merged[-1][1]: merged.append([s, e])\n"
            "    else: merged[-1][1] = max(merged[-1][1], e)\n"
            "events = sorted([(s, 1) for s, _ in ivs] + [(e, -1) for _, e in ivs])\n"
            "cur = best = 0\n"
            "for _, delta in events:\n"
            "    cur += delta\n"
            "    best = max(best, cur)"
        ),
        checkpoints=[
            f"merged={merged_gh}",
            f"covered_min={exp22['total_covered_minutes']}, max_concurrent={max_ov}",
        ],
    )

    # 23. Chinese Remainder Theorem + Modular Exponentiation from UCI `abalone.names` numbers
    ab_txt = (JB_DIR / "abalone.names").read_text(encoding="utf-8", errors="ignore")
    ab_nums = [int(x) for x in re.findall(r"\b(\d{2,4})\b", ab_txt)]
    moduli = [11, 13, 17, 19]
    rems = [ab_nums[i] % moduli[i] for i in range(4)]
    M = 1
    for m in moduli:
        M *= m
    x_crt = 0
    for r_i, m_i in zip(rems, moduli):
        Mi = M // m_i
        inv_i = pow(Mi, -1, m_i)
        x_crt = (x_crt + r_i * Mi * inv_i) % M
    mod_pow = pow(x_crt, 2027, 100003)
    exp23 = {
        "modulus_product": M,
        "crt_solution": x_crt,
        "pow_2027_mod_100003": mod_pow,
    }
    add(
        slug="abalone-crt-modexp",
        split="train",
        oss_repo="jbrownlee/Datasets",
        oss_source_file="abalone.names",
        oss_source_key="jbrownlee:abalone.names",
        oss_license="MIT",
        category="number_theory_crt",
        prompt=(
            "Solve the system of simultaneous congruences derived from UCI Abalone dataset summary counts:\n"
            + "\n".join(f"- `x ≡ {r_i} (mod {m_i})`" for r_i, m_i in zip(rems, moduli))
            + "\nFind the unique integer `crt_solution` in `[0, M - 1]` where `M` is the product of the pairwise-coprime moduli (`modulus_product`), and compute `pow_2027_mod_100003 = (crt_solution ^ 2027) mod 100003`.\n"
            "Return ONLY the fenced JSON object."
        ),
        expected=exp23,
        algo_code=(
            "M = prod(moduli); x = sum(r_i * (M//m_i) * inv(M//m_i, m_i)) % M; p = pow(x, 2027, 100003)"
        ),
        checkpoints=[
            f"congruences={list(zip(rems, moduli))}, M={M}, x={x_crt}",
            f"pow(x, 2027, 100003)={mod_pow}",
        ],
    )

    # 24. Character 3-gram Jaccard similarity + edit distance on UCI `adult.names` occupation labels
    ad_txt = (JB_DIR / "adult.names").read_text(encoding="utf-8", errors="ignore")
    occ_line = next(ln for ln in ad_txt.splitlines() if ln.startswith("occupation:"))
    occs = [s.strip().rstrip(".") for s in occ_line.split(":", 1)[1].split(",") if s.strip()][:8]
    def _trigrams(s: str) -> set[str]:
        return {s[i : i + 3] for i in range(len(s) - 2)} if len(s) >= 3 else {s}
    best_pair = None
    best_score = -1.0
    for i in range(len(occs)):
        for j in range(i + 1, len(occs)):
            a, b = _trigrams(occs[i]), _trigrams(occs[j])
            jac = len(a & b) / len(a | b) if (a | b) else 0.0
            if jac > best_score:
                best_score = jac
                best_pair = (occs[i], occs[j], len(a & b), len(a | b))
    assert best_pair is not None
    exp24 = {
        "best_pair": [best_pair[0], best_pair[1]],
        "intersection_size": best_pair[2],
        "union_size": best_pair[3],
        "jaccard": round(best_pair[2] / best_pair[3], 4),
        "edit_distance": _levenshtein(best_pair[0], best_pair[1]),
    }
    add(
        slug="adult-occupations-trigram-jaccard",
        split="train",
        oss_repo="jbrownlee/Datasets",
        oss_source_file="adult.names",
        oss_source_key="jbrownlee:adult.names",
        oss_license="MIT",
        category="string_similarity",
        prompt=(
            "Given 8 real occupation category labels from the UCI Adult Census schema (`adult.names`):\n"
            "Represent each string by its set of contiguous 3-character substrings (trigrams). Find the pair `(s_i, s_j)` (`i < j`) with maximum Jaccard similarity `|A ∩ B| / |A ∪ B|`.\n"
            "Return `best_pair` (`[s_i, s_j]`), `intersection_size`, `union_size`, `jaccard` (4 decimals), and `edit_distance` (Levenshtein distance between `s_i` and `s_j`).\n\n"
            f"Labels: {json.dumps(occs)}\n"
            "Return ONLY the fenced JSON object."
        ),
        expected=exp24,
        algo_code=(
            "def trigrams(s):\n"
            "    return {s[i : i + 3] for i in range(len(s) - 2)} if len(s) >= 3 else {s}\n"
            "best = (-1.0, None)\n"
            "for i in range(len(labels)):\n"
            "    for j in range(i + 1, len(labels)):\n"
            "        a, b = trigrams(labels[i]), trigrams(labels[j])\n"
            "        jac = len(a & b) / len(a | b)\n"
            "        if jac > best[0]:\n"
            "            best = (jac, (labels[i], labels[j], len(a & b), len(a | b)))\n"
            "edit_dist = levenshtein(best[1][0], best[1][1])"
        ),
        checkpoints=[
            f"best_pair={exp24['best_pair']}, inter={best_pair[2]}, union={best_pair[3]}, lev={exp24['edit_distance']}",
        ],
    )

    # 25. Subset Sum DP on real car weights (`cars.json`)
    cars = _load_json(VEGA_DIR / "cars.json")[:12]
    wts = [int(c["Weight_in_lbs"]) // 100 for c in cars]
    target_ss = sum(wts) // 2
    dp_ss = [0] * (target_ss + 1)
    dp_ss[0] = 1
    for w in wts:
        for s in range(target_ss, w - 1, -1):
            dp_ss[s] += dp_ss[s - w]
    best_ach = max(s for s in range(target_ss + 1) if dp_ss[s] > 0)
    exp25 = {
        "target_sum": target_ss,
        "max_achievable_le_target": best_ach,
        "ways_to_reach_max_achievable": dp_ss[best_ach],
    }
    add(
        slug="cars-subset-sum-dp",
        split="train",
        oss_repo="vega/vega-datasets",
        oss_source_file="data/cars.json",
        oss_source_key="vega-datasets:cars.json",
        oss_license="BSD-3-Clause",
        category="subset_sum_dp",
        prompt=(
            f"Given 12 scaled vehicle weights (`weight_lbs // 100`) from `cars.json` and target capacity `{target_ss}`:\n"
            "Each item may be chosen at most once. Compute:\n"
            "- `target_sum`\n"
            "- `max_achievable_le_target`: largest subset sum `<= target_sum`\n"
            "- `ways_to_reach_max_achievable`: exact count of distinct index-subsets achieving that sum.\n\n"
            f"Weights: {json.dumps(wts)}\n"
            "Return ONLY the fenced JSON object."
        ),
        expected=exp25,
        algo_code=(
            "dp = [1] + [0]*T\n"
            "for w in wts:\n"
            "    for s in range(T, w-1, -1): dp[s] += dp[s-w]"
        ),
        checkpoints=[
            f"wts={wts}, target={target_ss}, best={best_ach}, ways={dp_ss[best_ach]}",
        ],
    )

    # 26. Matrix Chain Multiplication DP on real rounded barley yield dimensions (`barley.json`)
    barley = _load_json(VEGA_DIR / "barley.json")[:8]
    dims = [max(5, int(round(float(b["yield"])))) for b in barley]  # 8 dims -> 7 matrices
    nm = len(dims) - 1
    m_dp = [[0] * nm for _ in range(nm)]
    for length in range(2, nm + 1):
        for i in range(nm - length + 1):
            j = i + length - 1
            m_dp[i][j] = min(
                m_dp[i][k] + m_dp[k + 1][j] + dims[i] * dims[k + 1] * dims[j + 1]
                for k in range(i, j)
            )
    naive_ltr = sum(dims[0] * dims[i + 1] * dims[i + 2] for i in range(nm - 1))
    exp26 = {
        "matrix_count": nm,
        "min_scalar_multiplications": m_dp[0][nm - 1],
        "left_to_right_multiplications": naive_ltr,
        "operations_saved": naive_ltr - m_dp[0][nm - 1],
    }
    add(
        slug="barley-matrix-chain-dp",
        split="train",
        oss_repo="vega/vega-datasets",
        oss_source_file="data/barley.json",
        oss_source_key="vega-datasets:barley.json",
        oss_license="BSD-3-Clause",
        category="interval_dp",
        prompt=(
            "Solve Matrix Chain Multiplication for 7 matrices `A_0 .. A_6` where matrix `A_i` has shape `dims[i] x dims[i+1]` (integer dimensions derived from rounded `barley.json` yields).\n"
            "Compute `matrix_count`, `min_scalar_multiplications` (optimal parenthesization cost), `left_to_right_multiplications` (`(((A_0 A_1) A_2) ... A_6)`), and `operations_saved`.\n\n"
            f"Dimensions `dims`: {json.dumps(dims)}\n"
            "Return ONLY the fenced JSON object."
        ),
        expected=exp26,
        algo_code=(
            "n = len(dims) - 1\n"
            "dp = [[0] * n for _ in range(n)]\n"
            "for L in range(2, n + 1):\n"
            "    for i in range(n - L + 1):\n"
            "        j = i + L - 1\n"
            "        dp[i][j] = min(\n"
            "            dp[i][k] + dp[k + 1][j] + dims[i] * dims[k + 1] * dims[j + 1]\n"
            "            for k in range(i, j)\n"
            "        )\n"
            "ltr = sum(dims[0] * dims[i + 1] * dims[i + 2] for i in range(n - 1))"
        ),
        checkpoints=[
            f"dims={dims}, optimal={m_dp[0][nm-1]}, ltr={naive_ltr}, saved={exp26['operations_saved']}",
        ],
    )

    # 27. Kadane Maximum Subarray on real U.S. Federal Budget actual surplus/deficit (`budgets.json`)
    bud = _load_json(VEGA_DIR / "budgets.json")
    act_bud = sorted((int(b["forecastYear"]), int(round(float(b["value"]) * 10))) for b in bud if int(b["budgetYear"]) == int(b["forecastYear"]))
    b_seq = [v for _, v in act_bud]
    best_sum = b_seq[0]
    cur_sum = b_seq[0]
    best_l = best_r = cur_l = 0
    for i in range(1, len(b_seq)):
        if b_seq[i] > cur_sum + b_seq[i]:
            cur_sum = b_seq[i]
            cur_l = i
        else:
            cur_sum += b_seq[i]
        if cur_sum > best_sum:
            best_sum = cur_sum
            best_l, best_r = cur_l, i
    # Also min contiguous subarray
    min_sum = cur_min = b_seq[0]
    for v in b_seq[1:]:
        cur_min = min(v, cur_min + v)
        min_sum = min(min_sum, cur_min)
    exp27 = {
        "max_subarray_sum": best_sum,
        "max_subarray_span": [best_l, best_r],
        "min_subarray_sum": min_sum,
    }
    add(
        slug="budgets-kadane-subarray",
        split="train",
        oss_repo="vega/vega-datasets",
        oss_source_file="data/budgets.json",
        oss_source_key="vega-datasets:budgets.json",
        oss_license="BSD-3-Clause",
        category="array_dp",
        prompt=(
            "Given the sequence of scaled annual U.S. federal budget surplus/deficit integers (`round(actual * 10)`) from `budgets.json`:\n"
            "Compute:\n"
            "- `max_subarray_sum`: maximum sum over any non-empty contiguous subarray `[l..r]` (0-based inclusive)\n"
            "- `max_subarray_span`: `[l, r]` achieving `max_subarray_sum`\n"
            "- `min_subarray_sum`: minimum sum over any non-empty contiguous subarray.\n\n"
            f"Array: {json.dumps(b_seq)}\n"
            "Return ONLY the fenced JSON object."
        ),
        expected=exp27,
        algo_code=(
            "best_sum = cur_sum = arr[0]\n"
            "best_l = best_r = cur_l = 0\n"
            "for i in range(1, len(arr)):\n"
            "    if arr[i] > cur_sum + arr[i]:\n"
            "        cur_sum, cur_l = arr[i], i\n"
            "    else:\n"
            "        cur_sum += arr[i]\n"
            "    if cur_sum > best_sum:\n"
            "        best_sum, best_l, best_r = cur_sum, cur_l, i\n"
            "min_sum = cur_min = arr[0]\n"
            "for v in arr[1:]:\n"
            "    cur_min = min(v, cur_min + v); min_sum = min(min_sum, cur_min)"
        ),
        checkpoints=[
            f"len={len(b_seq)}, max_sum={best_sum} at [{best_l}, {best_r}], min_sum={min_sum}",
        ],
    )

    # 28. Number Theory (GCD, LCM, Euler Totient, Prime Factors) on UCI `wine.csv` proline readings
    with (JB_DIR / "wine.csv").open() as fh:
        w_rows = [r for r in csv.reader(fh) if r][:6]
    prolines = [int(float(r[12])) for r in w_rows]  # real integer proline mg/L
    g_all = math.gcd(*prolines)
    l_first3 = math.lcm(prolines[0], prolines[1], prolines[2])
    totients = [_euler_totient(x) for x in prolines]
    pfs_last = _prime_factors(prolines[-1])
    exp28 = {
        "gcd_all": g_all,
        "lcm_first3": l_first3,
        "euler_totients": totients,
        "sum_totients": sum(totients),
        "last_prime_factors": pfs_last,
    }
    add(
        slug="wine-proline-number-theory",
        split="train",
        oss_repo="jbrownlee/Datasets",
        oss_source_file="wine.csv",
        oss_source_key="jbrownlee:wine.csv",
        oss_license="MIT",
        category="number_theory",
        prompt=(
            "Given 6 real integer proline measurements (mg/L) from the UCI Wine dataset (`wine.csv`):\n"
            "Compute:\n"
            "- `gcd_all`: greatest common divisor of all 6 integers\n"
            "- `lcm_first3`: least common multiple of the first 3 integers\n"
            "- `euler_totients`: list `[phi(n) for n in nums]` using Euler's totient function\n"
            "- `sum_totients`: sum of `euler_totients`\n"
            "- `last_prime_factors`: sorted list of prime factors (with multiplicity) of the last integer.\n\n"
            f"Numbers: {json.dumps(prolines)}\n"
            "Return ONLY the fenced JSON object."
        ),
        expected=exp28,
        algo_code=(
            "import math\n"
            "\n"
            "def phi(n):\n"
            "    res, x, p = n, n, 2\n"
            "    while p * p <= x:\n"
            "        if x % p == 0:\n"
            "            while x % p == 0: x //= p\n"
            "            res -= res // p\n"
            "        p += 1\n"
            "    return res - res // x if x > 1 else res\n"
            "gcd_all = math.gcd(*nums)\n"
            "lcm3 = math.lcm(nums[0], nums[1], nums[2])\n"
            "totients = [phi(x) for x in nums]"
        ),
        checkpoints=[
            f"nums={prolines}, gcd={g_all}, lcm3={l_first3}",
            f"totients={totients}, last_pf={pfs_last}",
        ],
    )

    # =========================================================================
    # EVAL (7 strictly disjoint held-out real OSS corpora NEVER in train!)
    # =========================================================================

    # E1. London Tube Lines (`londonTubeLines.json`) — Dijkstra shortest path on real line topology
    tube = _load_json(VEGA_DIR / "londonTubeLines.json")
    arcs = tube["arcs"]
    geoms = tube["objects"]["line"]["geometries"]
    # Build real graph where each line segment arc connects quantized endpoints with Manhattan distance weight
    G_tube = nx.Graph()
    node_idx_map: dict[tuple[int, int], str] = {}
    def _pt_name(pt: tuple[int, int]) -> str:
        if pt not in node_idx_map:
            node_idx_map[pt] = f"ST{len(node_idx_map):02d}"
        return node_idx_map[pt]
    for g in geoms:
        for arc_seq in (g.get("arcs") or []):
            for raw_aid in (arc_seq if isinstance(arc_seq, list) else [arc_seq]):
                aid = ~raw_aid if raw_aid < 0 else raw_aid
                pts = arcs[aid]
                # Decode delta-encoded arc
                x, y = 0, 0
                coords = []
                for dx, dy in pts:
                    x += dx
                    y += dy
                    coords.append((x, y))
                if len(coords) >= 2:
                    p0 = (coords[0][0] // 200, coords[0][1] // 200)
                    p1 = (coords[-1][0] // 200, coords[-1][1] // 200)
                    if p0 != p1:
                        u, v = _pt_name(p0), _pt_name(p1)
                        dist = max(1, int(round(math.hypot(coords[-1][0] - coords[0][0], coords[-1][1] - coords[0][1]) / 50)))
                        if G_tube.has_edge(u, v):
                            G_tube[u][v]["w"] = min(G_tube[u][v]["w"], dist)
                        else:
                            G_tube.add_edge(u, v, w=dist)
    # Largest connected component, take 12-node BFS connected slice
    lcc = max(nx.connected_components(G_tube), key=len)
    start_st = sorted(lcc)[0]
    tube_12 = list(nx.bfs_tree(G_tube.subgraph(lcc), start_st))[:12]
    G_t12 = G_tube.subgraph(tube_12).copy()
    t12_nodes = sorted(G_t12.nodes())
    t12_edges = sorted((min(u, v), max(u, v), int(d["w"])) for u, v, d in G_t12.edges(data=True))
    t_src, t_dst = t12_nodes[0], t12_nodes[-1]
    t_sp = nx.shortest_path_length(G_t12, t_src, t_dst, weight="w")
    t_hops = nx.shortest_path_length(G_t12, t_src, t_dst)
    t_mst_w, _ = _kruskal_mst(t12_nodes, t12_edges)
    exp_e1 = {
        "source": t_src,
        "target": t_dst,
        "weighted_shortest_dist": int(t_sp),
        "unweighted_min_hops": int(t_hops),
        "mst_total_weight": int(t_mst_w),
    }
    add(
        slug="london-tube-dijkstra-mst",
        split="eval",
        oss_repo="vega/vega-datasets",
        oss_source_file="data/londonTubeLines.json",
        oss_source_key="vega-datasets:londonTubeLines.json",
        oss_license="BSD-3-Clause",
        category="graph_shortest_path",
        prompt=(
            f"Given a 12-station connected weighted subgraph derived from the London Underground topology (`londonTubeLines.json`, undirected edges `[u, v, weight]`):\n"
            f"Compute `source` (`{t_src}`), `target` (`{t_dst}`), `weighted_shortest_dist` (Dijkstra), `unweighted_min_hops` (BFS hop count), and `mst_total_weight` (Minimum Spanning Tree).\n\n"
            f"Stations: {json.dumps(t12_nodes)}\n"
            f"Edges `[u, v, weight]`: {json.dumps([list(e) for e in t12_edges])}\n"
            "Return ONLY the fenced JSON object."
        ),
        expected=exp_e1,
        algo_code=(
            "import heapq\n"
            "from collections import deque\n"
            "\n"
            "dist, pq = {src: 0}, [(0, src)]\n"
            "while pq:\n"
            "    d, u = heapq.heappop(pq)\n"
            "    if d <= dist[u]:\n"
            "        for v, w in adj[u]:\n"
            "            if d + w < dist.get(v, 10**9): dist[v] = d + w; heapq.heappush(pq, (d + w, v))\n"
            "hops, q = {src: 0}, deque([src])\n"
            "while q:\n"
            "    u = q.popleft()\n"
            "    for v, _ in adj[u]:\n"
            "        if v not in hops: hops[v] = hops[u] + 1; q.append(v)\n"
            "mst_w = kruskal_mst(nodes, edges)"
        ),
        checkpoints=[
            f"src={t_src}, dst={t_dst}, sp={t_sp}, hops={t_hops}, mst={t_mst_w}",
        ],
    )

    # E2. US Airline Route Network (`flights-airport.csv`) — Edmonds-Karp Max-Flow & Min-Cut
    with (VEGA_DIR / "flights-airport.csv").open() as fh:
        fa_rows = list(csv.DictReader(fh))
    hubs = ["ATL", "ORD", "DFW", "DEN", "LAX", "PHX", "LAS", "IAH", "MSP", "SEA"]
    hub_set = set(hubs)
    G_flow = nx.DiGraph()
    G_flow.add_nodes_from(hubs)
    flow_edges = []
    for r in fa_rows:
        u, v, c = r["origin"], r["destination"], int(r["count"])
        if u in hub_set and v in hub_set and u != v:
            cap = max(1, c // 100)
            G_flow.add_edge(u, v, capacity=cap)
            flow_edges.append([u, v, cap])
    flow_edges = sorted(flow_edges)[:24]
    G_flow2 = nx.DiGraph()
    G_flow2.add_nodes_from(hubs)
    for u, v, cap in flow_edges:
        G_flow2.add_edge(u, v, capacity=cap)
    # Pick src and sink with positive max flow
    best_pair_f = max(
        ((nx.maximum_flow_value(G_flow2, s, t), s, t) for s in hubs for t in hubs if s != t),
        key=lambda x: (x[0], x[1], x[2]),
    )
    f_val, f_src, f_dst = best_pair_f
    # Also shortest path by capacity-weight
    sp_hops_f = nx.shortest_path_length(G_flow2, f_src, f_dst)
    exp_e2 = {
        "source": f_src,
        "sink": f_dst,
        "max_flow": int(f_val),
        "min_hops": int(sp_hops_f),
        "edge_count": len(flow_edges),
    }
    add(
        slug="flights-airport-maxflow",
        split="eval",
        oss_repo="vega/vega-datasets",
        oss_source_file="data/flights-airport.csv",
        oss_source_key="vega-datasets:flights-airport.csv",
        oss_license="BSD-3-Clause",
        category="graph_max_flow",
        prompt=(
            f"Given a directed 10-hub U.S. airline route capacity network derived from `flights-airport.csv` (`[origin, dest, capacity]`):\n"
            f"Compute the exact maximum s-t flow from `{f_src}` to `{f_dst}` (Edmonds-Karp / Dinic) and the shortest directed hop count.\n"
            "Return `source`, `sink`, `max_flow`, `min_hops`, and `edge_count`.\n\n"
            f"Hubs: {json.dumps(hubs)}\n"
            f"Directed capacity edges `[u, v, cap]`: {json.dumps(flow_edges)}\n"
            "Return ONLY the fenced JSON object."
        ),
        expected=exp_e2,
        algo_code=(
            "from collections import defaultdict, deque\n"
            "\n"
            "cap = defaultdict(lambda: defaultdict(int))\n"
            "for u, v, c in edges: cap[u][v] += c\n"
            "flow = 0\n"
            "while True:\n"
            "    parent, q = {src: None}, deque([src])\n"
            "    while q and sink not in parent:\n"
            "        u = q.popleft()\n"
            "        for v, rem in cap[u].items():\n"
            "            if rem > 0 and v not in parent: parent[v] = u; q.append(v)\n"
            "    if sink not in parent: break\n"
            "    aug, v = 10**9, sink\n"
            "    while v != src: u = parent[v]; aug = min(aug, cap[u][v]); v = u\n"
            "    v = sink\n"
            "    while v != src: u = parent[v]; cap[u][v] -= aug; cap[v][u] += aug; v = u\n"
            "    flow += aug"
        ),
        checkpoints=[
            f"src={f_src} -> sink={f_dst}, max_flow={f_val}, min_hops={sp_hops_f}",
        ],
    )

    # E3. US State Capitals (`us-state-capitals.json`) — Held-Karp exact TSP DP on 8 real capitals
    caps = _load_json(VEGA_DIR / "us-state-capitals.json")[:8]
    c_pts = [(c["city"], int(round(float(c["lat"]) * 10)), int(round(float(c["lon"]) * 10))) for c in caps]
    nc = len(c_pts)
    dist_mat = [[abs(c_pts[i][1] - c_pts[j][1]) + abs(c_pts[i][2] - c_pts[j][2]) for j in range(nc)] for i in range(nc)]
    INF = 10**9
    dp_tsp = [[INF] * nc for _ in range(1 << nc)]
    dp_tsp[1][0] = 0
    for mask in range(1, 1 << nc):
        if not (mask & 1):
            continue
        for u in range(nc):
            if dp_tsp[mask][u] >= INF:
                continue
            for v in range(1, nc):
                if not (mask & (1 << v)):
                    nm = mask | (1 << v)
                    cand = dp_tsp[mask][u] + dist_mat[u][v]
                    if cand < dp_tsp[nm][v]:
                        dp_tsp[nm][v] = cand
    full_mask = (1 << nc) - 1
    best_tour = min(dp_tsp[full_mask][u] + dist_mat[u][0] for u in range(1, nc))
    exp_e3 = {
        "city_count": nc,
        "optimal_tsp_tour_distance": int(best_tour),
        "start_city": c_pts[0][0],
    }
    add(
        slug="us-capitals-held-karp-tsp",
        split="eval",
        oss_repo="vega/vega-datasets",
        oss_source_file="data/us-state-capitals.json",
        oss_source_key="vega-datasets:us-state-capitals.json",
        oss_license="BSD-3-Clause",
        category="bitmask_dp_tsp",
        prompt=(
            "Solve the exact Traveling Salesperson Problem (TSP) over 8 U.S. state capitals with scaled integer grid coordinates `[city, y, x]` from `us-state-capitals.json`.\n"
            "Distance between cities `i` and `j` is Manhattan distance `|y_i - y_j| + |x_i - x_j|`.\n"
            "Find the minimum total length of a closed tour visiting every city exactly once and returning to the starting city (`city[0]`).\n"
            "Return `city_count`, `optimal_tsp_tour_distance`, and `start_city`.\n\n"
            f"Cities `[city, y, x]`: {json.dumps([list(x) for x in c_pts])}\n"
            "Return ONLY the fenced JSON object."
        ),
        expected=exp_e3,
        algo_code=(
            "n, INF = len(pts), 10**9\n"
            "d = [[abs(pts[i][1] - pts[j][1]) + abs(pts[i][2] - pts[j][2]) for j in range(n)] for i in range(n)]\n"
            "dp = [[INF] * n for _ in range(1 << n)]\n"
            "dp[1][0] = 0\n"
            "for mask in range(1, 1 << n):\n"
            "    if not (mask & 1): continue\n"
            "    for u in range(n):\n"
            "        if dp[mask][u] >= INF: continue\n"
            "        for v in range(1, n):\n"
            "            if not (mask & (1 << v)):\n"
            "                nm = mask | (1 << v)\n"
            "                dp[nm][v] = min(dp[nm][v], dp[mask][u] + d[u][v])\n"
            "best_tour = min(dp[(1 << n) - 1][u] + d[u][0] for u in range(1, n))"
        ),
        checkpoints=[
            f"cities={[c[0] for c in c_pts]}",
            f"dist_row0={dist_mat[0]}, optimal_tour={best_tour}",
        ],
    )

    # E4. `sdascoli-odeformer/evaluate.py` — Trie + Huffman combined on real identifiers
    ev_ids = sorted(_extract_py_identifiers(ODE_DIR / "evaluate.py", limit=12, min_len=6))
    ev_trie = _trie_stats(ev_ids)
    ev_huff = _huffman_total_bits([len(w) for w in ev_ids])
    exp_e4 = {
        "word_count": len(ev_ids),
        "trie_node_count_excl_root": ev_trie["trie_edges"],
        "unique_len3_prefixes": ev_trie["unique_len3_prefixes"],
        "huffman_bits_by_word_len": ev_huff,
    }
    add(
        slug="odeformer-evaluate-trie-huffman",
        split="eval",
        oss_repo="sdascoli/odeformer",
        oss_source_file="evaluate.py",
        oss_source_key="sdascoli-odeformer:evaluate.py",
        oss_license="MIT",
        category="trie_huffman",
        prompt=(
            "Given 12 real Python identifiers extracted from `odeformer/evaluate.py`:\n"
            "1. Insert all 12 identifiers into a character Trie and count non-root nodes (`trie_node_count_excl_root`) and distinct 3-char prefixes (`unique_len3_prefixes`).\n"
            "2. Using each identifier's character length `len(w)` as its frequency weight, compute the optimal Huffman binary code total bit length (`huffman_bits_by_word_len`).\n"
            "Return `word_count`, `trie_node_count_excl_root`, `unique_len3_prefixes`, and `huffman_bits_by_word_len`.\n\n"
            f"Identifiers: {json.dumps(ev_ids)}\n"
            "Return ONLY the fenced JSON object."
        ),
        expected=exp_e4,
        algo_code=(
            "trie_nodes = len({w[:k] for w in words for k in range(1, len(w)+1)}); huff = huffman([len(w) for w in words])"
        ),
        checkpoints=[
            f"words={ev_ids}",
            f"trie_nodes={ev_trie['trie_edges']}, len3={ev_trie['unique_len3_prefixes']}, huff={ev_huff}",
        ],
    )

    # E5. UCI `breast-cancer-wisconsin.names` — Levenshtein + LCS on real clinical attribute labels
    bc_txt = (JB_DIR / "breast-cancer-wisconsin.names").read_text(encoding="utf-8", errors="ignore")
    bc_attrs = [m.group(1).strip().lower().replace(" ", "_") for m in re.finditer(r"^\s*\d+\.\s+([A-Za-z][A-Za-z /-]{3,28})\s+\d", bc_txt, re.M)][:10]
    bc_pairs = [(bc_attrs[i], bc_attrs[i + 1]) for i in range(0, min(10, len(bc_attrs) - 1), 2)]
    bc_lev = [_levenshtein(a, b) for a, b in bc_pairs]
    bc_lcs = [_lcs_length(a, b) for a, b in bc_pairs]
    exp_e5 = {
        "levenshtein_distances": bc_lev,
        "lcs_lengths": bc_lcs,
        "sum_levenshtein": sum(bc_lev),
        "sum_lcs": sum(bc_lcs),
    }
    add(
        slug="breast-cancer-names-lev-lcs",
        split="eval",
        oss_repo="jbrownlee/Datasets",
        oss_source_file="breast-cancer-wisconsin.names",
        oss_source_key="jbrownlee:breast-cancer-wisconsin.names",
        oss_license="MIT",
        category="string_dp",
        prompt=(
            "For each pair of real clinical attribute names from `breast-cancer-wisconsin.names`, compute both the exact Levenshtein edit distance and the exact Longest Common Subsequence (LCS) length.\n"
            "Return `levenshtein_distances`, `lcs_lengths`, `sum_levenshtein`, and `sum_lcs`.\n\n"
            f"Pairs: {json.dumps([list(p) for p in bc_pairs])}\n"
            "Return ONLY the fenced JSON object."
        ),
        expected=exp_e5,
        algo_code=(
            "def lev(a, b):\n"
            "    dp = list(range(len(b) + 1))\n"
            "    for i, ca in enumerate(a, 1):\n"
            "        prev, dp[0] = dp[0], i\n"
            "        for j, cb in enumerate(b, 1):\n"
            "            cur = dp[j]\n"
            "            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + (ca != cb)); prev = cur\n"
            "    return dp[-1]\n"
            "def lcs(a, b):\n"
            "    dp = [0] * (len(b) + 1)\n"
            "    for ca in a:\n"
            "        prev = 0\n"
            "        for j, cb in enumerate(b, 1):\n"
            "            cur = dp[j]; dp[j] = prev + 1 if ca == cb else max(dp[j], dp[j - 1]); prev = cur\n"
            "    return dp[-1]\n"
            "levs, lcss = [lev(a, b) for a, b in pairs], [lcs(a, b) for a, b in pairs]"
        ),
        checkpoints=[
            f"pairs={bc_pairs}",
            f"lev={bc_lev}, lcs={bc_lcs}",
        ],
    )

    # E6. UCI `creditcardfraud.names` — 0/1 Knapsack DP + interval merge on real doc section sizes
    cc_txt = (JB_DIR / "creditcardfraud.names").read_text(encoding="utf-8", errors="ignore")
    cc_lines = [ln.strip() for ln in cc_txt.splitlines() if len(ln.strip()) >= 15][:10]
    cc_items = [(f"sec_{i:02d}", len(ln.split()), len(ln)) for i, ln in enumerate(cc_lines)]
    cc_cap = sum(it[1] for it in cc_items) // 2
    cc_val, cc_chosen = _knapsack_01(cc_items, cc_cap)
    exp_e6 = {
        "capacity_words": cc_cap,
        "max_chars": cc_val,
        "selected_sections": cc_chosen,
    }
    add(
        slug="creditcardfraud-sections-knapsack",
        split="eval",
        oss_repo="jbrownlee/Datasets",
        oss_source_file="creditcardfraud.names",
        oss_source_key="jbrownlee:creditcardfraud.names",
        oss_license="MIT",
        category="dynamic_programming",
        prompt=(
            f"Solve the 0/1 Knapsack problem with word budget `{cc_cap}` over 10 documentation sections `[section_id, word_count, char_value]` extracted from `creditcardfraud.names`:\n"
            "Maximize total `char_value` with total `word_count <= capacity_words`. Return `capacity_words`, `max_chars`, and `selected_sections` (sorted alphabetically).\n\n"
            f"Sections: {json.dumps([list(x) for x in cc_items])}\n"
            "Return ONLY the fenced JSON object."
        ),
        expected=exp_e6,
        algo_code=(
            "n = len(items)\n"
            "dp = [[0] * (cap + 1) for _ in range(n + 1)]\n"
            "for i in range(1, n + 1):\n"
            "    sid, wt, val = items[i - 1]\n"
            "    for c in range(cap + 1):\n"
            "        dp[i][c] = dp[i - 1][c]\n"
            "        if wt <= c:\n"
            "            dp[i][c] = max(dp[i][c], dp[i - 1][c - wt] + val)\n"
            "chosen, c = [], cap\n"
            "for i in range(n, 0, -1):\n"
            "    if dp[i][c] != dp[i - 1][c]:\n"
            "        chosen.append(items[i - 1][0]); c -= items[i - 1][1]\n"
            "chosen.sort()"
        ),
        checkpoints=[
            f"cap={cc_cap}, max_chars={cc_val}, chosen={cc_chosen}",
        ],
    )

    # E7. USGS Earthquakes (`earthquakes.json`) — Temporal sweep-line concurrency + directed dominance DAG
    eq = _load_json(VEGA_DIR / "earthquakes.json")["features"][:14]
    eq_items = [
        (
            f"EQ{i:02d}",
            int(f["properties"]["time"] // 60000),  # epoch minutes
            round(float(f["properties"]["mag"]), 2),
        )
        for i, f in enumerate(eq)
    ]
    min_t = min(x[1] for x in eq_items)
    eq_rel = [(eid, t - min_t, mag) for eid, t, mag in eq_items]
    # 360-minute (6-hour) aftershock watch windows [t, t+360)
    eq_evs = []
    for _eid, t, _m in eq_rel:
        eq_evs.append((t, 1))
        eq_evs.append((t + 360, -1))
    eq_evs.sort(key=lambda x: (x[0], x[1]))
    cur_c = max_c = 0
    for _t, d in eq_evs:
        cur_c += d
        max_c = max(max_c, cur_c)
    # Directed DAG: edge u -> v iff t_u < t_v and mag_u < mag_v (strictly escalating tremor chain)
    G_eq = nx.DiGraph()
    for eid, _t, _m in eq_rel:
        G_eq.add_node(eid)
    for i in range(len(eq_rel)):
        for j in range(len(eq_rel)):
            if eq_rel[i][1] < eq_rel[j][1] and eq_rel[i][2] < eq_rel[j][2]:
                G_eq.add_edge(eq_rel[i][0], eq_rel[j][0])
    longest_chain_nodes = nx.dag_longest_path_length(G_eq) + 1
    exp_e7 = {
        "event_count": len(eq_rel),
        "max_concurrent_6hr_windows": max_c,
        "escalating_dag_edges": G_eq.number_of_edges(),
        "longest_escalating_chain_nodes": int(longest_chain_nodes),
    }
    add(
        slug="earthquakes-sweepline-escalating-dag",
        split="eval",
        oss_repo="vega/vega-datasets",
        oss_source_file="data/earthquakes.json",
        oss_source_key="vega-datasets:earthquakes.json",
        oss_license="BSD-3-Clause",
        category="sweepline_dag_dp",
        prompt=(
            "Given 14 real USGS earthquake events `[id, time_min, magnitude]` from `earthquakes.json`:\n"
            "1. Each event activates a half-open 6-hour watch window `[time_min, time_min + 360)`. Compute `max_concurrent_6hr_windows`.\n"
            "2. Construct a directed graph with an edge `u -> v` iff `time_min[u] < time_min[v]` AND `magnitude[u] < magnitude[v]`.\n"
            "Compute `event_count`, `max_concurrent_6hr_windows`, `escalating_dag_edges`, and `longest_escalating_chain_nodes` (maximum number of events in a directed path).\n\n"
            f"Events `[id, time_min, mag]`: {json.dumps([list(x) for x in eq_rel])}\n"
            "Return ONLY the fenced JSON object."
        ),
        expected=exp_e7,
        algo_code=(
            "events = sorted([(t, 1) for _, t, _ in eqs] + [(t + 360, -1) for _, t, _ in eqs])\n"
            "cur = max_c = 0\n"
            "for _, d in events:\n"
            "    cur += d; max_c = max(max_c, cur)\n"
            "n = len(eqs)\n"
            "edges = [(i, j) for i in range(n) for j in range(n) if eqs[i][1] < eqs[j][1] and eqs[i][2] < eqs[j][2]]\n"
            "order = sorted(range(n), key=lambda i: eqs[i][1])\n"
            "dp = [1] * n\n"
            "for u in order:\n"
            "    for i, j in edges:\n"
            "        if i == u: dp[j] = max(dp[j], dp[u] + 1)\n"
            "longest_chain = max(dp)"
        ),
        checkpoints=[
            f"n={len(eq_rel)}, max_6hr={max_c}, dag_edges={exp_e7['escalating_dag_edges']}, longest_chain={longest_chain_nodes}",
        ],
    )

    return rows


def build_track_51b_rows() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    all_rows = _build_all_specs()
    train = [r for r in all_rows if r["split"] == "train"]
    ev = [r for r in all_rows if r["split"] == "eval"]
    return train, ev
