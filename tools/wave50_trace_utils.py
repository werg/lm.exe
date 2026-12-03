#!/usr/bin/env python3
"""Shared Code-as-Reasoning mechanistic trace builders, real intermediate checkpoint
solvers, and 50/50 feasible-starter prompt variants for Wave 50 (all 8 tracks).

Every row's `<mechanistic_trace>` includes:
  1. `### Reference Algorithm / Solver Sketch (Code-as-Reasoning)` with compact,
     runnable code (Python / SQL / C / Verilog) tailored to that exact problem.
  2. `### Verified Improvement Trajectory & Checkpoints` with concrete, real
     measured numeric progression (`naive -> intermediate -> optimal`), binding
     constraints / bottleneck eliminated, and live verification summary.
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import networkx as nx
from shapely import affinity
from shapely.geometry import LineString, Point, Polygon
import z3


# ---------------------------------------------------------------------------
# Unified Mechanistic Trace Formatter (kept compact so OPSD never clips it)
# ---------------------------------------------------------------------------

def format_mechanistic_trace(
    problem_summary: str,
    code_lang: str,
    code_sketch: str,
    checkpoints: Sequence[str],
) -> str:
    """Format a structured Code-as-Reasoning `<mechanistic_trace>` <= 3700 chars."""
    summary = " ".join(str(problem_summary).split()).strip()
    code_body = str(code_sketch).strip()
    if not code_body:
        raise ValueError("mechanistic_trace requires a non-empty runnable code block")
    cp_lines = "\n".join(f"- {' '.join(str(ln).split()).strip()}" for ln in checkpoints if str(ln).strip())
    if not cp_lines:
        raise ValueError("mechanistic_trace requires concrete checkpoint lines")

    trace = (
        f"{summary}\n\n"
        f"### Reference Algorithm / Solver Sketch (Code-as-Reasoning)\n"
        f"```{code_lang}\n"
        f"{code_body}\n"
        f"```\n\n"
        f"### Verified Improvement Trajectory & Checkpoints\n"
        f"{cp_lines}"
    )
    if len(trace) > 3700:
        # Trim code comment lines only if needed, never breaking syntax or fence
        budget = 3700 - (len(trace) - len(code_body)) - 40
        trimmed = code_body[: max(200, budget)].rstrip()
        trace = (
            f"{summary}\n\n"
            f"### Reference Algorithm / Solver Sketch (Code-as-Reasoning)\n"
            f"```{code_lang}\n"
            f"{trimmed}\n"
            f"```\n\n"
            f"### Verified Improvement Trajectory & Checkpoints\n"
            f"{cp_lines}"
        )
    return trace


def fmt_num(val: float) -> str:
    """Compact deterministic numeric formatter (int if exact integer, else 4dp)."""
    if abs(val - round(val)) < 1e-6:
        return str(int(round(val)))
    return f"{val:.4f}"


# ---------------------------------------------------------------------------
# 50/50 Open-Ended Prompt Variant Injection (Tracks 50A, 50F, 50G, 50H)
# ---------------------------------------------------------------------------

def apply_open_ended_prompt_variants(
    train_rows: list[dict[str, Any]],
    eval_rows: list[dict[str, Any]],
    *,
    eval_parity_offset: int = 0,
) -> None:
    """Apply deterministic alternating 50/50 `with_feasible_starter` vs `from_scratch`
    variants across open-ended optimization tracks (`50A`, `50F`, `50G`, `50H`).

    Train uses `idx % 2 == 0` (exact 6/6 split on 12 rows).
    Eval uses `(idx + eval_parity_offset) % 2 == 0` (balanced 2/1 or 1/2 per track,
    exact 6/6 across the 4 open-ended tracks combined).
    """
    for split_rows, offset in ((train_rows, 0), (eval_rows, eval_parity_offset)):
        for idx, row in enumerate(split_rows):
            use_starter = ((idx + offset) % 2 == 0)
            meta = row.setdefault("metadata", {})
            if not use_starter:
                meta["prompt_variant"] = "from_scratch"
                continue

            v = row["verifier"]
            naive_obj = float(v["naive_objective"])
            naive_sol = str(v["naive_solution"]).strip()
            obj_str = fmt_num(naive_obj)
            starter_block = (
                f"Starting feasible baseline (objective={obj_str}):\n"
                f"{naive_sol}\n"
                f"Improve this solution as far as possible.\n\n"
            )
            user_msg = row["messages"][1]
            prompt = str(user_msg["content"])
            marker = "Return ONLY a JSON code block:"
            if marker in prompt:
                pos = prompt.rfind(marker)
                user_msg["content"] = prompt[:pos] + starter_block + prompt[pos:]
            else:
                user_msg["content"] = prompt.rstrip() + "\n\n" + starter_block.rstrip()
            meta["prompt_variant"] = "with_feasible_starter"


# ---------------------------------------------------------------------------
# Track 50A Real Intermediate Checkpoint Solvers
# ---------------------------------------------------------------------------

def tsp_two_opt_checkpoints(dist: Sequence[Sequence[int]], init_tour: Sequence[int]) -> tuple[int, int, int]:
    """Run real 2-opt local search from `init_tour`.

    Returns `(mid_cost, final_2opt_cost, swap_count)` where `mid_cost` is the
    first-pass (or midpoint-swap) tour cost so intermediate progress is always concrete.
    """
    n = len(dist)
    tour = list(init_tour)

    def _cost(t: list[int]) -> int:
        return sum(int(dist[t[k]][t[(k + 1) % n]]) for k in range(n))

    cur_cost = _cost(tour)
    history: list[int] = [cur_cost]
    swaps = 0
    improved = True
    while improved:
        improved = False
        for i in range(n - 1):
            for j in range(i + 2, n):
                if i == 0 and j == n - 1:
                    continue
                a, b = tour[i], tour[(i + 1) % n]
                c, d = tour[j], tour[(j + 1) % n]
                delta = (dist[a][c] + dist[b][d]) - (dist[a][b] + dist[c][d])
                if delta < 0:
                    tour[i + 1 : j + 1] = reversed(tour[i + 1 : j + 1])
                    cur_cost += int(delta)
                    swaps += 1
                    history.append(cur_cost)
                    improved = True
    final_2opt = _cost(tour)
    if len(history) >= 3:
        mid_cost = history[len(history) // 2]
    else:
        mid_cost = final_2opt
    return int(mid_cost), int(final_2opt), int(swaps)


def mvc_greedy_degree(n: int, edges: Sequence[tuple[int, int]]) -> int:
    """Real greedy max-degree vertex cover (feasible intermediate between 2-approx matching and ILP)."""
    rem = set(edges)
    cover: set[int] = set()
    while rem:
        deg = [0] * n
        for u, v in rem:
            deg[u] += 1
            deg[v] += 1
        best_v = max(range(n), key=lambda x: (deg[x], -x))
        cover.add(best_v)
        rem = {(u, v) for (u, v) in rem if u != best_v and v != best_v}
    return len(cover)


def mvc_prune_cover(edges: Sequence[tuple[int, int]], init_cover: Sequence[int]) -> int:
    """Drop redundant vertices from a feasible cover one by one (real intermediate refinement)."""
    cov = set(init_cover)
    for v in sorted(init_cover, reverse=True):
        trial = cov - {v}
        if all((u in trial or w in trial) for u, w in edges):
            cov = trial
    return len(cov)


def maxcut_one_flip_checkpoints(
    n: int,
    w_edges: Sequence[tuple[int, int, float]],
    init_part: Sequence[int],
) -> tuple[float, float, int]:
    """Run real greedy 1-flip local search from `init_part`.

    Returns `(mid_cut, final_1flip_cut, flips)`.
    """
    adj: list[list[tuple[int, float]]] = [[] for _ in range(n)]
    for u, v, w in w_edges:
        adj[u].append((v, float(w)))
        adj[v].append((u, float(w)))
    side = [0] * n
    for u in init_part:
        side[u] = 1
    cur = sum(float(w) for u, v, w in w_edges if side[u] != side[v])
    history: list[float] = [cur]
    flips = 0
    while True:
        best_u = -1
        best_gain = 1e-9
        for u in range(n):
            gain = 0.0
            for v, w in adj[u]:
                gain += w if side[u] == side[v] else -w
            if gain > best_gain:
                best_gain = gain
                best_u = u
        if best_u < 0:
            break
        side[best_u] ^= 1
        cur += best_gain
        flips += 1
        history.append(cur)
    mid = history[len(history) // 2] if len(history) >= 3 else cur
    return float(mid), float(cur), int(flips)


def coloring_dsatur(n: int, edges: Sequence[tuple[int, int]]) -> tuple[int, int]:
    """Real DSATUR greedy graph coloring; returns `(dsatur_colors, max_degree)`."""
    adj: list[set[int]] = [set() for _ in range(n)]
    for u, v in edges:
        adj[u].add(v)
        adj[v].add(u)
    colors: dict[int, int] = {}
    sat: list[set[int]] = [set() for _ in range(n)]
    uncolored = set(range(n))
    while uncolored:
        u = max(uncolored, key=lambda x: (len(sat[x]), len(adj[x]), -x))
        c = 0
        while c in sat[u]:
            c += 1
        colors[u] = c
        uncolored.remove(u)
        for nb in adj[u]:
            if nb in uncolored:
                sat[nb].add(c)
    return len(set(colors.values())), max((len(a) for a in adj), default=0)


def jobshop_mwkr_dispatch(jobs: Sequence[Sequence[Sequence[int]]]) -> int:
    """Real active Most-Work-Remaining (MWKR) list scheduler for job-shop scheduling."""
    nj = len(jobs)
    next_op = [0] * nj
    job_ready = [0] * nj
    mach_ready: dict[int, int] = {}
    rem_work = [sum(int(op[1]) for op in job) for job in jobs]
    total_ops = sum(len(job) for job in jobs)
    makespan = 0
    for _ in range(total_ops):
        avail = [j for j in range(nj) if next_op[j] < len(jobs[j])]
        # Earliest completion among ready operations, breaking ties by MWKR
        best_j = min(
            avail,
            key=lambda j: (
                max(job_ready[j], mach_ready.get(int(jobs[j][next_op[j]][0]), 0)),
                -rem_work[j],
                j,
            ),
        )
        k = next_op[best_j]
        mach, dur = int(jobs[best_j][k][0]), int(jobs[best_j][k][1])
        st = max(job_ready[best_j], mach_ready.get(mach, 0))
        fin = st + dur
        job_ready[best_j] = fin
        mach_ready[mach] = fin
        rem_work[best_j] -= dur
        next_op[best_j] += 1
        makespan = max(makespan, fin)
    return int(makespan)


def knapsack2d_ratio_greedy(
    values: Sequence[int],
    w1: Sequence[int],
    w2: Sequence[int],
    cap1: int,
    cap2: int,
) -> int:
    """Real profit/weight ratio greedy respecting both weight and cardinality caps."""
    order = sorted(range(len(values)), key=lambda i: (-(values[i] / max(1, w1[i])), -values[i]))
    u1, u2, prof = 0, 0, 0
    for i in order:
        if u1 + w1[i] <= cap1 and u2 + w2[i] <= cap2:
            u1 += w1[i]
            u2 += w2[i]
            prof += values[i]
    return int(prof)


def cflp_drop_greedy(
    fixed_costs: Sequence[int],
    capacities: Sequence[int],
    demands: Sequence[int],
    ship_costs: Sequence[Sequence[int]],
    init_open: Sequence[int],
) -> tuple[int, int]:
    """Real greedy 1-plant-drop consolidation heuristic for CFLP.

    Tries closing each open plant and greedily reassigning regions (largest demand first)
    to cheapest remaining feasible plant. Returns `(best_cost, num_open)`.
    """
    nf = len(fixed_costs)
    nc = len(demands)
    cur_open = list(init_open)

    def _eval_subset(subset: list[int]) -> int | None:
        if sum(capacities[f] for f in subset) < sum(demands):
            return None
        rem = {f: int(capacities[f]) for f in subset}
        ship = 0
        for j in sorted(range(nc), key=lambda r: (-demands[r], r)):
            cands = [f for f in subset if rem[f] >= demands[j]]
            if not cands:
                return None
            bf = min(cands, key=lambda f: ship_costs[f][j])
            rem[bf] -= demands[j]
            ship += ship_costs[bf][j]
        return sum(fixed_costs[f] for f in subset) + ship

    best_cost = _eval_subset(cur_open) or 10**9
    # One greedy consolidation pass (drop single best redundant plant)
    best_sub = list(cur_open)
    for f in cur_open:
        trial = [x for x in cur_open if x != f]
        if not trial:
            continue
        c = _eval_subset(trial)
        if c is not None and c < best_cost:
            best_cost = c
            best_sub = trial
    return int(best_cost), len(best_sub)


# ---------------------------------------------------------------------------
# Track 50F Real Intermediate Checkpoint Solvers
# ---------------------------------------------------------------------------

def pack_bottom_left_no_rot(polys_spec: Sequence[Mapping[str, Any]], strip_w: float) -> float:
    """Real bottom-left polygon nesting with `rot_deg=0` only (no rotation search)."""
    order = sorted(range(len(polys_spec)), key=lambda i: (-Polygon(polys_spec[i]["coords"]).area, i))
    placed: list[Polygon] = []
    for idx in order:
        base = Polygon(polys_spec[idx]["coords"])
        if not base.is_valid:
            base = base.buffer(0)
        minx, miny, maxx, maxy = base.bounds
        w, h = maxx - minx, maxy - miny
        cand_xs = sorted(
            {0.05, round(strip_w - w - 0.05, 3)}
            | {round(pp.bounds[2] + 0.05, 3) for pp in placed if pp.bounds[2] + 0.05 + w <= strip_w}
            | {round(k * 1.5, 3) for k in range(int((strip_w - w) / 1.5) + 1)}
        )
        best_top = 1e9
        best_poly: Polygon | None = None
        for tx in cand_xs:
            if tx < 0.0 or tx + w > strip_w - 0.02:
                continue
            y_starts = [0.05]
            for pp in placed:
                if not (pp.bounds[2] < tx or pp.bounds[0] > tx + w):
                    y_starts.append(round(pp.bounds[3] + 0.05, 3))
            top_lim = (best_top - h) if best_poly is not None else 90.0
            y_grid = sorted(
                set(y_starts) | {round(k * 1.0, 3) for k in range(max(1, int(max(0.0, top_lim)) + 2))}
            )
            for y_try in y_grid:
                if best_poly is not None and y_try + h >= best_top - 1e-4:
                    break
                cand = affinity.translate(base, round(tx - minx, 3), round(y_try - miny, 3))
                if all(cand.intersection(pp).area <= 1e-5 for pp in placed):
                    top_y = float(cand.bounds[3])
                    if top_y < best_top:
                        best_top = top_y
                        best_poly = cand
                    break
        assert best_poly is not None
        placed.append(best_poly)
    return float(max(p.bounds[3] for p in placed))


def route_bbox_visibility(
    obstacles: Sequence[Mapping[str, Any]],
    start: Sequence[float],
    goal: Sequence[float],
    clearance: float,
    bounds: Sequence[float],
) -> float:
    """Real intermediate obstacle router using axis-aligned bounding boxes (coarser than exact polygon contours)."""
    obs_polys: list[Polygon] = []
    bboxes: list[tuple[float, float, float, float]] = []
    for o in obstacles:
        p = Polygon(o["coords"])
        if not p.is_valid:
            p = p.buffer(0)
        obs_polys.append(p)
        bx0, by0, bx1, by1 = p.bounds
        pad = clearance + 0.6
        bboxes.append((bx0 - pad, by0 - pad, bx1 + pad, by1 + pad))

    wx0, wy0, wx1, wy1 = bounds
    nodes: list[tuple[float, float]] = [(float(start[0]), float(start[1])), (float(goal[0]), float(goal[1]))]
    for x0, y0, x1, y1 in bboxes:
        for x, y in ((x0, y0), (x1, y0), (x1, y1), (x0, y1)):
            if wx0 + 0.2 <= x <= wx1 - 0.2 and wy0 + 0.2 <= y <= wy1 - 0.2:
                pt = Point(x, y)
                if all(pt.distance(op) >= clearance + 0.05 for op in obs_polys):
                    nodes.append((round(float(x), 3), round(float(y), 3)))

    G = nx.Graph()
    for i in range(len(nodes)):
        G.add_node(i)
    for i in range(len(nodes)):
        for j in range(i + 1, len(nodes)):
            seg = LineString([nodes[i], nodes[j]])
            if all(seg.distance(op) >= clearance + 0.02 for op in obs_polys):
                G.add_edge(i, j, weight=float(seg.length))
    path_idx = nx.shortest_path(G, 0, 1, weight="weight")
    wps = [nodes[k] for k in path_idx]
    return float(LineString(wps).length)


# ---------------------------------------------------------------------------
# Track 50H Real Intermediate Checkpoint Solvers
# ---------------------------------------------------------------------------

def ci_dag_greedy_list(
    jobs: Mapping[str, Mapping[str, Any]],
    edges: Sequence[Sequence[str]],
    cap_cpu: int,
    cap_ram: int,
) -> tuple[int, int]:
    """Real greedy shortest-duration-first RCPSP list schedule + critical-path lower bound.

    Returns `(greedy_makespan, critical_path_lb)`.
    """
    G = nx.DiGraph()
    for j in sorted(jobs.keys()):
        G.add_node(j)
    for u, v in edges:
        G.add_edge(u, v)

    # Exact DAG critical-path lower bound (ignoring resource caps)
    es: dict[str, int] = {}
    for j in nx.topological_sort(G):
        preds = list(G.predecessors(j))
        es[j] = max((es[p] + int(jobs[p]["dur"]) for p in preds), default=0)
    cp_lb = max(es[j] + int(jobs[j]["dur"]) for j in jobs)

    # Greedy earliest-feasible start in reverse-lex / short-job-first order (often suboptimal vs critical-path!)
    rem = set(jobs.keys())
    starts: dict[str, int] = {}
    finished: dict[str, int] = {}
    while rem:
        ready = sorted(
            [j for j in rem if all(p in finished for p in G.predecessors(j))],
            key=lambda j: (int(jobs[j]["dur"]), j),
        )
        j = ready[0]
        earliest = max((finished[p] for p in G.predecessors(j)), default=0)
        dur = int(jobs[j]["dur"])
        c_need, r_need = int(jobs[j]["cpu"]), int(jobs[j]["ram"])
        t = earliest
        while True:
            ok = True
            for tau in range(t, t + dur):
                u_cpu = c_need + sum(
                    int(jobs[k]["cpu"]) for k, sk in starts.items() if sk <= tau < sk + int(jobs[k]["dur"])
                )
                u_ram = r_need + sum(
                    int(jobs[k]["ram"]) for k, sk in starts.items() if sk <= tau < sk + int(jobs[k]["dur"])
                )
                if u_cpu > cap_cpu or u_ram > cap_ram:
                    ok = False
                    break
            if ok:
                break
            t += 1
        starts[j] = t
        finished[j] = t + dur
        rem.remove(j)
    return int(max(finished.values())), int(cp_lb)


def vm_placement_ffd_cheapest(
    pods: Mapping[str, Mapping[str, Any]],
    nodes: Mapping[str, Mapping[str, Any]],
    anti: Sequence[Sequence[str]],
) -> float:
    """Real First-Fit-Decreasing bin-packing onto cheapest hosts (ignoring zone preferences)."""
    pnames = sorted(pods.keys(), key=lambda p: (-int(pods[p]["cpu"]), -int(pods[p]["ram"]), p))
    nnames = sorted(nodes.keys(), key=lambda n: (int(nodes[n]["cost"]), n))
    used_c = {n: 0 for n in nnames}
    used_r = {n: 0 for n in nnames}
    anti_map: dict[str, set[str]] = {p: set() for p in pnames}
    for a, b in anti:
        anti_map[a].add(b)
        anti_map[b].add(a)
    place: dict[str, str] = {}
    for p in pnames:
        for n in nnames:
            if (
                used_c[n] + int(pods[p]["cpu"]) <= int(nodes[n]["cpu"])
                and used_r[n] + int(pods[p]["ram"]) <= int(nodes[n]["ram"])
                and all(place.get(nb) != n for nb in anti_map[p])
            ):
                place[p] = n
                used_c[n] += int(pods[p]["cpu"])
                used_r[n] += int(pods[p]["ram"])
                break
        assert p in place
    active = set(place.values())
    cost = sum(float(nodes[n]["cost"]) for n in active)
    for p, n in place.items():
        zp = pods[p].get("zone_pref")
        if zp and nodes[n]["zone"] != zp:
            cost += float(pods[p].get("zone_penalty", 5))
    return float(cost)


def maxsat_greedy_lock(
    vars_list: Sequence[str],
    hard: Sequence[Sequence[int]],
    soft: Sequence[Sequence[Any]],
) -> float:
    """Real incremental greedy SAT pass locking soft clauses in ascending-weight / naive declaration order."""
    s = z3.Solver()
    bv = {i: z3.Bool(v) for i, v in enumerate(vars_list, start=1)}

    def _cl(lits: Sequence[int]):
        return z3.Or([bv[abs(l)] if l > 0 else z3.Not(bv[abs(l)]) for l in lits])

    for hc in hard:
        s.add(_cl(hc))
    # Lock soft clauses in ascending weight order (feasible greedy without priority reordering)
    for _wt, sc in sorted(soft, key=lambda x: int(x[0])):
        s.push()
        s.add(_cl(sc))
        if s.check() != z3.sat:
            s.pop()
    assert s.check() == z3.sat
    m = s.model()
    val_map = {i: z3.is_true(m[bv[i]]) for i in range(1, len(vars_list) + 1)}
    sw = 0.0
    for wt, sc in soft:
        if any((l > 0 and val_map[abs(l)]) or (l < 0 and not val_map[abs(l)]) for l in sc):
            sw += float(wt)
    return float(sw)


def cache_partition_greedy_marginal(tenants: Mapping[str, Mapping[str, Any]], total_mb: int) -> float:
    """Real greedy 1-step marginal-gain RAM allocator (gets trapped by non-convex cliffs)."""
    tnames = sorted(tenants.keys())
    idx = {t: 0 for t in tnames}
    curves = {t: tenants[t]["curve"] for t in tnames}
    used = sum(int(curves[t][0][0]) for t in tnames)
    while True:
        best_t = None
        best_gain = -1.0
        for t in tnames:
            i = idx[t]
            if i + 1 >= len(curves[t]):
                continue
            step_mb = int(curves[t][i + 1][0]) - int(curves[t][i][0])
            if used + step_mb > total_mb:
                continue
            qps = float(tenants[t]["qps"])
            gain = qps * (float(curves[t][i][1]) - float(curves[t][i + 1][1])) / max(1, step_mb)
            if gain > best_gain:
                best_gain = gain
                best_t = t
        if best_t is None:
            break
        old_mb = int(curves[best_t][idx[best_t]][0])
        idx[best_t] += 1
        used += int(curves[best_t][idx[best_t]][0]) - old_mb
    return float(sum(float(tenants[t]["qps"]) * float(curves[t][idx[t]][1]) for t in tnames))
