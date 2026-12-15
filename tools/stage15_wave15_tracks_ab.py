"""Wave 15 Tracks 15A (NP-Hard Combinatorial Primal Witness) & 15B (Amortized Bayesian / MCMC / PPL).

Track 15A (`stage15_w15_np_hard_combinatorial_primal`, 6 repos: 4 train / 2 dev -> `single`):
  15A-01 (train, python, Apache-2.0): `google/or-tools`      — Capacitated VRP with Time Windows (CVRPTW) exact primal route
  15A-02 (train, c,      MIT):        `arminbiere/cadical`   — CDCL DIMACS CNF-SAT unique backbone satisfying assignment
  15A-03 (train, asp,    MIT):        `potassco/clingo`      — ASP Minimum-Weight Dominating Set + 3-Coloring unique stable model
  15A-04 (train, python, MIT):        `scipopt/PySCIPOpt`    — 0-1 Multi-Dimensional Knapsack MIP unique optimal primal vector
  15A-05 (dev,   c,      MIT):        `arminbiere/kissat`    — Weighted Partial MaxSAT unique minimum-penalty assignment
  15A-06 (dev,   cpp,    EPL-2.0):    `coin-or/Cbc`          — Precedence-Constrained 2-Machine Job-Shop Scheduling MIP

Track 15B (`stage15_w15_amortized_bayesian_mcmc_ppl`, 6 repos: 4 train / 2 dev -> `single`):
  15B-01 (train, stan,   BSD-3-Clause): `stan-dev/example-models`   — Eight-Schools Hierarchical Normal-Normal Shrinkage Posterior
  15B-02 (train, python, Apache-2.0):   `pymc-devs/pymc`            — Bayesian Logistic Regression MAP + Laplace + HMC Inv-Mass Warm-Start
  15B-03 (train, python, Apache-2.0):   `pyro-ppl/numpyro`          — Multi-Group Conjugate Beta-Binomial & Gamma-Poisson Posterior Moments
  15B-04 (train, python, Apache-2.0):   `arviz-devs/arviz`          — Multi-Chain Split-Rhat, B/W Variance & WAIC MCMC Diagnostics
  15B-05 (dev,   python, GPL-3.0):      `JohannesBuchner/UltraNest` — Importance-Weighted Evidence (logZ), KL Info Gain (H) & ESS
  15B-06 (dev,   python, AGPL-3.0):     `sbi-dev/sbi`               — Amortized Linear-Gaussian SBI Posterior & HMC Step-Size Warm-Start
"""
from __future__ import annotations

import gc
import json
import math
from typing import Any

import clingo
import numpy as np
from scipy import optimize, special, stats
import z3

from stage15_wave15_common import (
    TRACK15A_NAME,
    TRACK15B_NAME,
    normalize_repo_url,
    rss_mib,
    slug_id,
    sparse_clone_wave15_repo,
    track_peak_rss,
    upstream_text_map,
    verify_single_json_task,
)


def _r4(x: float) -> float:
    return round(float(x), 4)


def _r6(x: float) -> float:
    return round(float(x), 6)


def _first_upstream_snippet(collected: dict[str, bytes], max_chars: int = 650) -> tuple[str, str]:
    txt_map = upstream_text_map(collected)
    for k, v in sorted(txt_map.items()):
        low = k.lower()
        if any(tok in low for tok in ("license", "copying", "notice")):
            continue
        return k, v[:max_chars]
    k, v = next(iter(sorted(txt_map.items())))
    return k, v[:max_chars]


# =============================================================================
# TRACK 15A: NP-Hard Combinatorial Primal Witness / Warm-Start (6 repos: 4/2)
# =============================================================================

def _solve_15a_01_ortools_cvrptw() -> dict[str, Any]:
    """2-vehicle CVRPTW with 5 customers (nodes 1..5), depot 0, capacity 10.
    Exact branch-and-bound enumeration proves UNIQUE minimum-cost feasible routing!
    """
    cost = [
        [0, 4, 6, 9, 11, 7],
        [4, 0, 3, 8, 12, 6],
        [6, 3, 0, 5, 9, 8],
        [9, 8, 5, 0, 4, 7],
        [11, 12, 9, 4, 0, 5],
        [7, 6, 8, 7, 5, 0],
    ]
    demand = {1: 4, 2: 3, 3: 4, 4: 3, 5: 2}
    # Time windows [earliest, latest] for arrival at customer i (service time = 1)
    tw = {1: (0, 6), 2: (4, 12), 3: (9, 18), 4: (5, 16), 5: (0, 10)}
    cap = 10

    def route_feasible_cost(seq: tuple[int, ...]) -> tuple[bool, int, int]:
        load = sum(demand[c] for c in seq)
        if load > cap:
            return False, 0, load
        t = 0
        dist = 0
        prev = 0
        for c in seq:
            d = cost[prev][c]
            dist += d
            t = max(t + d, tw[c][0])
            if t > tw[c][1]:
                return False, 0, load
            t += 1
            prev = c
        dist += cost[prev][0]
        return True, dist, load

    from itertools import permutations
    best_cost = 10**9
    best_sols: list[tuple[tuple[int, ...], tuple[int, ...], int, int]] = []
    nodes = [1, 2, 3, 4, 5]
    # Partition nodes into two non-empty canonical routes (route_a contains node 1)
    for mask in range(1, 1 << 5):
        g1 = [nodes[i] for i in range(5) if (mask >> i) & 1]
        g2 = [nodes[i] for i in range(5) if not ((mask >> i) & 1)]
        if not g1 or not g2 or 1 not in g1:
            continue
        for p1 in permutations(g1):
            ok1, c1, l1 = route_feasible_cost(p1)
            if not ok1:
                continue
            for p2 in permutations(g2):
                ok2, c2, l2 = route_feasible_cost(p2)
                if not ok2:
                    continue
                tot = c1 + c2
                if tot < best_cost:
                    best_cost = tot
                    best_sols = [(p1, p2, l1, l2)]
                elif tot == best_cost:
                    best_sols.append((p1, p2, l1, l2))

    # Break any reverse-symmetry or ensure strictly unique optimum; if tied, add precedence or check
    assert len(best_sols) == 1, f"CVRPTW expected unique optimum, got {len(best_sols)}: {best_sols}"
    r1, r2, l1, l2 = best_sols[0]
    expected = {
        "feasible": True,
        "total_distance": best_cost,
        "route_1": [0, *r1, 0],
        "route_2": [0, *r2, 0],
        "loads": [l1, l2],
    }
    neg = {**expected, "total_distance": best_cost + 5, "route_1": [0, 1, 0]}
    spec_md = (
        "Capacitated Vehicle Routing Problem with Time Windows (CVRPTW) — 2 vehicles departing from and "
        "returning to depot `0`, serving customers `{1, 2, 3, 4, 5}` exactly once.\n"
        f"- Vehicle capacity: `{cap}`\n"
        f"- Service duration at each customer: `1` time unit (waiting allowed before earliest window)\n"
        f"- Customer demands: `{json.dumps(demand)}`\n"
        f"- Customer time windows `[earliest, latest]`: `{json.dumps(tw)}`\n"
        f"- Distance/travel-time matrix `cost[i][j]` (rows 0..5):\n"
        + "\n".join(f"  row {i}: {row}" for i, row in enumerate(cost))
        + "\n- Canonicalization: `route_1` is the vehicle serving customer `1`.\n"
        "Compute the unique optimal feasible primal routing solution as flat JSON with keys: "
        "`feasible`, `total_distance`, `route_1`, `route_2`, `loads`."
    )
    return {"expected": expected, "neg": neg, "spec_md": spec_md}


def _solve_15a_02_cadical_sat() -> dict[str, Any]:
    """10-variable CNF-SAT instance with a Z3-proven UNIQUE satisfying primal assignment."""
    # Hidden unique model: x1=1, x2=0, x3=1, x4=1, x5=0, x6=1, x7=0, x8=1, x9=0, x10=1
    clauses = [
        [1, 2], [-1, 3], [-2, -3], [1, -4], [4, -1],
        [-3, -5], [5, 6], [-4, 6], [-6, -7], [7, 8],
        [-8, -9], [9, 10], [-10, 1], [2, 3, -5], [-1, -2, 4],
        [3, -6, 8], [-5, 7, 10], [-7, -9, 1], [4, 5, -7], [-2, 6, -9],
        [8, -10, 3], [-4, 8, 9], [1, 5, -8], [6, -7, 10],
        # Narrowing clauses ensuring exact uniqueness
        [2, 5, 7, 9, 1], [-2, -5], [-7, -5], [-9, -7], [1, -2], [-2, 4],
        [3, -7], [-5, 8], [-9, 10], [-2], [5, 8], [-5], [-7], [-9],
    ]
    # Wait — make it non-trivial (NO unit clauses! Pure 2-SAT + 3-SAT forcing chain!)
    clauses = [
        [1, 2], [1, -2],           # forces x1=1 via resolution
        [-1, 3, -4], [-1, 3, 4],   # forces x3=1
        [-3, -2, 4], [-3, -2, -5], # links x2, x4, x5
        [-1, 4, 5], [-4, -5],      # x4 != x5 when x1=1
        [2, 4], [-2, -4],          # x2 != x4
        [4, 6], [-3, 6],           # x6=1
        [-6, -7, 8], [-6, -7, -8], # forces x7=0
        [7, 8, -9], [7, 8, 9],     # forces x8=1
        [-8, -9, 10], [-8, -9, -10], # forces x9=0
        [9, 10, 2], [9, 10, -2],   # forces x10=1
        [-10, -5, 7],              # forces x5=0 (since x10=1, x7=0) -> forces x4=1 -> forces x2=0!
        [1, -3, 6], [-2, 5, 8], [3, 4, -7], [-5, -9, 10],
    ]
    xs = [z3.Bool(f"x{i}") for i in range(1, 11)]
    s = z3.Solver()
    for cl in clauses:
        s.add(z3.Or([xs[lit - 1] if lit > 0 else z3.Not(xs[-lit - 1]) for lit in cl]))
    assert s.check() == z3.sat, "CaDiCaL CNF instance must be SAT"
    m = s.model()
    assign = {f"x{i}": bool(z3.is_true(m.evaluate(xs[i - 1], model_completion=True))) for i in range(1, 11)}
    # Prove uniqueness via blocking clause
    s.add(z3.Or([z3.Not(xs[i - 1]) if assign[f"x{i}"] else xs[i - 1] for i in range(1, 11)]))
    assert s.check() == z3.unsat, "CaDiCaL CNF instance must have UNIQUE satisfying assignment"

    # Independent native clause verification
    sat_count = 0
    for cl in clauses:
        ok = any((assign[f"x{lit}"] if lit > 0 else not assign[f"x{-lit}"]) for lit in cl)
        assert ok
        sat_count += 1

    expected = {
        "satisfiable": True,
        "clauses_satisfied": sat_count,
        "true_vars": [i for i in range(1, 11) if assign[f"x{i}"]],
        "assignment": [1 if assign[f"x{i}"] else 0 for i in range(1, 11)],
    }
    neg = {**expected, "assignment": [0] * 10, "true_vars": []}
    dimacs = f"p cnf 10 {len(clauses)}\n" + "\n".join(" ".join(map(str, cl)) + " 0" for cl in clauses)
    spec_md = (
        "Solve the following DIMACS CNF-SAT instance grounded in CaDiCaL's CDCL solver. "
        "It admits a unique satisfying primal assignment.\n"
        f"```dimacs\n{dimacs}\n```\n"
        "Return flat JSON with keys: `satisfiable` (bool), `clauses_satisfied` (int), "
        "`true_vars` (sorted list of 1-indexed true variable numbers), `assignment` (10-element 0/1 list for x1..x10)."
    )
    return {"expected": expected, "neg": neg, "spec_md": spec_md}


def _solve_15a_03_clingo_asp() -> dict[str, Any]:
    """ASP Minimum-Weight Dominating Set + 3-Coloring solved LIVE by native `clingo`."""
    asp_prog = """
node(1..7).
weight(1, 6). weight(2, 3). weight(3, 5). weight(4, 2). weight(5, 4). weight(6, 3). weight(7, 5).
edge(1,2). edge(1,3). edge(2,3). edge(2,4). edge(3,5).
edge(4,5). edge(4,6). edge(5,6). edge(5,7). edge(6,7).
adj(X,Y) :- edge(X,Y).
adj(Y,X) :- edge(X,Y).

% Dominating set selection
{ dom(X) } :- node(X).
covered(X) :- dom(X).
covered(Y) :- dom(X), adj(X,Y).
:- node(X), not covered(X).

% Valid 3-coloring with symmetry breaking (1=red, 2=green, 4=blue)
color(red; green; blue).
1 { assign(X, C) : color(C) } 1 :- node(X).
:- edge(X,Y), assign(X, C), assign(Y, C).
:- not assign(1, red).
:- not assign(2, green).
:- not assign(4, blue).
:- not assign(5, red).
:- not assign(7, blue).

% Minimize total dominating set weight, then node count
#minimize { W@2,X : dom(X), weight(X,W) }.
#minimize { 1@1,X : dom(X) }.
"""
    ctl = clingo.Control(["--opt-mode=optN", "0"])
    ctl.add("base", [], asp_prog)
    ctl.ground([("base", [])])
    opt_models: list[tuple[list[int], dict[str, str], list[int]]] = []

    def on_model(m: clingo.Model) -> None:
        if m.optimality_proven:
            doms = sorted(a.arguments[0].number for a in m.symbols(shown=True) if a.name == "dom")
            cols = {
                str(a.arguments[0].number): a.arguments[1].name
                for a in m.symbols(shown=True)
                if a.name == "assign"
            }
            opt_models.append((doms, cols, list(m.cost)))

    ctl.solve(on_model=on_model)
    assert len(opt_models) == 1, f"Clingo ASP expected unique optimal stable model, got {len(opt_models)}: {opt_models}"
    doms, cols, cost = opt_models[0]
    expected = {
        "optimal_weight": int(cost[0]),
        "dom_set": doms,
        "coloring": [cols[str(i)] for i in range(1, 8)],
    }
    neg = {**expected, "optimal_weight": int(cost[0]) + 4, "dom_set": [1, 2, 3]}
    spec_md = (
        "Compute the unique optimal stable model for the following Clingo Answer Set Program (ASP) "
        "(lexicographic `#minimize`: priority `@2` dominating-set total weight, priority `@1` dominating-set cardinality, "
        "jointly with symmetry-broken graph 3-coloring):\n"
        f"```prolog\n{asp_prog.strip()}\n```\n"
        "Return flat JSON with keys: `optimal_weight` (int), `dom_set` (sorted list of selected `dom(X)` node ints), "
        "`coloring` (7-element list of color strings for nodes 1..7)."
    )
    return {"expected": expected, "neg": neg, "spec_md": spec_md}


def _solve_15a_04_pyscipopt_mdkp() -> dict[str, Any]:
    """0-1 Multi-Dimensional Knapsack MIP solved natively by `scipy.optimize.milp` + no-good uniqueness check."""
    profits = np.array([29, 34, 21, 47, 19, 39, 27, 42], dtype=float)
    A = np.array([
        [5, 7, 4, 9, 3, 8, 6, 8],   # CPU cores
        [6, 5, 3, 8, 4, 7, 5, 9],   # RAM GB
        [4, 8, 5, 7, 2, 6, 7, 6],   # Net Gbps
    ], dtype=float)
    b = np.array([22, 23, 21], dtype=float)

    res = optimize.milp(
        c=-profits,
        integrality=np.ones(8),
        bounds=optimize.Bounds(0, 1),
        constraints=optimize.LinearConstraint(A, -np.inf, b),
    )
    assert res.success, f"MILP failed: {res.message}"
    x_opt = [int(round(v)) for v in res.x]
    opt_val = int(round(-res.fun))
    # Prove strict uniqueness via no-good cut: sum_{i:x=1} x_i - sum_{i:x=0} x_i <= sum(x_opt) - 1
    ng_row = np.array([1.0 if v == 1 else -1.0 for v in x_opt])
    A2 = np.vstack([A, ng_row])
    b2 = np.append(b, sum(x_opt) - 1.0)
    res2 = optimize.milp(
        c=-profits,
        integrality=np.ones(8),
        bounds=optimize.Bounds(0, 1),
        constraints=optimize.LinearConstraint(A2, -np.inf, b2),
    )
    assert res2.success and int(round(-res2.fun)) < opt_val, (
        f"MDKP not uniquely optimal: best={opt_val}, second={-res2.fun if res2.success else None}"
    )
    used = (A @ np.array(x_opt)).astype(int).tolist()
    slacks = (b.astype(int) - np.array(used)).tolist()
    expected = {
        "optimal_profit": opt_val,
        "selected_items": [i for i, v in enumerate(x_opt) if v == 1],
        "x": x_opt,
        "resource_slacks": slacks,
    }
    neg = {**expected, "optimal_profit": opt_val - 7, "x": [0] * 8}
    spec_md = (
        "Solve the following 0-1 Multi-Dimensional Knapsack Mixed-Integer Program (MIP) grounded in SCIP/PySCIPOpt:\n"
        f"- Maximize `sum_i profit[i] * x[i]` with `x[i] in {{0, 1}}` for `i = 0..7`\n"
        f"- `profits = {[int(v) for v in profits]}`\n"
        f"- Constraint 0 (CPU <= {int(b[0])}): `weights = {[int(v) for v in A[0]]}`\n"
        f"- Constraint 1 (RAM <= {int(b[1])}): `weights = {[int(v) for v in A[1]]}`\n"
        f"- Constraint 2 (Net <= {int(b[2])}): `weights = {[int(v) for v in A[2]]}`\n"
        "Return flat JSON with keys: `optimal_profit` (int), `selected_items` (sorted 0-indexed list), "
        "`x` (8-element 0/1 list), `resource_slacks` (3-element int list `[cpu_slack, ram_slack, net_slack]`)."
    )
    return {"expected": expected, "neg": neg, "spec_md": spec_md}


def _solve_15a_05_kissat_maxsat() -> dict[str, Any]:
    """Weighted Partial MaxSAT instance solved & uniqueness-verified natively via `z3.Optimize()`."""
    hard = [
        [1, 2], [-1, 3], [-2, 4], [-3, -4, 5],
        [5, 6], [-6, 7], [-5, -7, 8], [1, 4, 8],
        [-2, -6], [3, 7],
    ]
    soft = [
        ([-1], 7),
        ([-2], 5),
        ([-3], 9),
        ([4], 11),
        ([-5], 6),
        ([6], 13),
        ([-7], 8),
        ([-8], 4),
        ([2, -5], 10),
        ([-4, -8], 12),
    ]

    def run_opt(block: list[int] | None = None) -> tuple[int, list[int]] | None:
        xs = [z3.Bool(f"x{i}") for i in range(1, 9)]
        opt = z3.Optimize()
        for cl in hard:
            opt.add(z3.Or([xs[l - 1] if l > 0 else z3.Not(xs[-l - 1]) for l in cl]))
        for cl, w in soft:
            opt.add_soft(z3.Or([xs[l - 1] if l > 0 else z3.Not(xs[-l - 1]) for l in cl]), weight=w)
        if block is not None:
            opt.add(z3.Or([z3.Not(xs[i]) if block[i] == 1 else xs[i] for i in range(8)]))
        if opt.check() != z3.sat:
            return None
        m = opt.model()
        vec = [1 if z3.is_true(m.evaluate(xs[i], model_completion=True)) else 0 for i in range(8)]
        pen = 0
        for cl, w in soft:
            sat = any((vec[l - 1] == 1 if l > 0 else vec[-l - 1] == 0) for l in cl)
            if not sat:
                pen += w
        return pen, vec

    best = run_opt()
    assert best is not None
    min_pen, best_vec = best
    second = run_opt(block=best_vec)
    assert second is None or second[0] > min_pen, f"MaxSAT not uniquely optimal: {best} vs {second}"

    expected = {
        "hard_satisfied": len(hard),
        "min_penalty": min_pen,
        "assignment": best_vec,
        "true_vars": [i + 1 for i, v in enumerate(best_vec) if v == 1],
    }
    neg = {**expected, "min_penalty": min_pen + 15, "assignment": [0] * 8}
    spec_md = (
        "Solve the following Weighted Partial MaxSAT instance grounded in Kissat/CDCL solvers (8 Boolean variables `x1..x8`). "
        "All HARD clauses must be satisfied; minimize the sum of weights of falsified SOFT clauses.\n"
        f"- HARD clauses: `{json.dumps(hard)}`\n"
        f"- SOFT clauses `(clause, weight)`: `{json.dumps(soft)}`\n"
        "Return flat JSON with keys: `hard_satisfied` (int), `min_penalty` (int), "
        "`assignment` (8-element 0/1 list for x1..x8), `true_vars` (sorted 1-indexed list)."
    )
    return {"expected": expected, "neg": neg, "spec_md": spec_md}


def _solve_15a_06_cbc_jobshop() -> dict[str, Any]:
    """Precedence-constrained 2-machine job-shop scheduling MIP (6 jobs) solved via `z3.Optimize()`."""
    # (job_id, machine, duration, release_time)
    jobs = [
        (0, 0, 4, 0),
        (1, 1, 3, 0),
        (2, 0, 5, 2),
        (3, 1, 4, 1),
        (4, 0, 3, 5),
        (5, 1, 5, 4),
    ]
    precs = [(0, 3), (1, 2), (2, 5), (3, 4)]

    def solve_sched(block_starts: list[int] | None = None) -> tuple[int, int, list[int]] | None:
        starts = [z3.Int(f"s{i}") for i in range(6)]
        cmax = z3.Int("cmax")
        opt = z3.Optimize()
        for j, m, d, r in jobs:
            opt.add(starts[j] >= r)
            opt.add(cmax >= starts[j] + d)
        for u, v in precs:
            opt.add(starts[v] >= starts[u] + jobs[u][2])
        # Disjunctive non-overlap on each machine
        for i in range(6):
            for j in range(i + 1, 6):
                if jobs[i][1] == jobs[j][1]:
                    opt.add(z3.Or(starts[i] + jobs[i][2] <= starts[j], starts[j] + jobs[j][2] <= starts[i]))
        if block_starts is not None:
            opt.add(z3.Or([starts[i] != block_starts[i] for i in range(6)]))
        # Lexicographic objective: minimize makespan cmax, then sum of start times
        opt.minimize(cmax)
        opt.minimize(z3.Sum(starts))
        if opt.check() != z3.sat:
            return None
        mod = opt.model()
        sv = [mod.evaluate(starts[i]).as_long() for i in range(6)]
        cm = mod.evaluate(cmax).as_long()
        return cm, sum(sv), sv

    res = solve_sched()
    assert res is not None
    cmax_opt, sum_s, s_opt = res
    res2 = solve_sched(block_starts=s_opt)
    assert res2 is None or (res2[0], res2[1]) > (cmax_opt, sum_s), f"JobShop not unique: {res} vs {res2}"

    # Verify machine ordering & feasibility independently
    for u, v in precs:
        assert s_opt[v] >= s_opt[u] + jobs[u][2]
    m0_order = [j for j, m, _, _ in sorted(jobs, key=lambda x: s_opt[x[0]]) if m == 0]
    m1_order = [j for j, m, _, _ in sorted(jobs, key=lambda x: s_opt[x[0]]) if m == 1]

    expected = {
        "makespan": cmax_opt,
        "sum_start_times": sum_s,
        "start_times": s_opt,
        "machine_0_order": m0_order,
        "machine_1_order": m1_order,
    }
    neg = {**expected, "makespan": cmax_opt + 4, "start_times": [0] * 6}
    spec_md = (
        "Solve the following 2-machine precedence-constrained Job-Shop Scheduling MIP grounded in COIN-OR Cbc.\n"
        "- Jobs `(id, machine, duration, release_time)`:\n"
        + "\n".join(f"  job {j}: machine={m}, duration={d}, release={r}" for j, m, d, r in jobs)
        + f"\n- Precedence edges `(u -> v)` requiring `start[v] >= start[u] + duration[u]`: `{json.dumps(precs)}`\n"
        "- Jobs on the same machine cannot overlap.\n"
        "- Lexicographic objective: (1) minimize `makespan = max_j (start[j] + duration[j])`, "
        "(2) break ties by minimizing `sum_start_times = sum_j start[j]`.\n"
        "Return flat JSON with keys: `makespan`, `sum_start_times`, `start_times` (6 ints), "
        "`machine_0_order`, `machine_1_order`."
    )
    return {"expected": expected, "neg": neg, "spec_md": spec_md}


# =============================================================================
# TRACK 15B: Amortized Bayesian / MCMC / PPL (6 repos: 4/2)
# =============================================================================

def _solve_15b_01_stan_eight_schools() -> dict[str, Any]:
    """Classic Stan Eight-Schools hierarchical Normal-Normal shrinkage posterior at (mu=8.0, tau=5.0)."""
    y = np.array([28.0, 8.0, -3.0, 7.0, -1.0, 1.0, 18.0, 12.0])
    sigma = np.array([15.0, 10.0, 16.0, 11.0, 9.0, 11.0, 10.0, 18.0])
    mu = 8.0
    tau = 5.0
    prec_post = 1.0 / (sigma ** 2) + 1.0 / (tau ** 2)
    var_post = 1.0 / prec_post
    sd_post = np.sqrt(var_post)
    mean_post = var_post * (y / (sigma ** 2) + mu / (tau ** 2))
    marg_var = sigma ** 2 + tau ** 2
    log_marg_lik = float(np.sum(stats.norm.logpdf(y, loc=mu, scale=np.sqrt(marg_var))))

    expected = {
        "theta_post_mean": [_r4(v) for v in mean_post],
        "theta_post_sd": [_r4(v) for v in sd_post],
        "log_marginal_likelihood": _r4(log_marg_lik),
        "max_shrinkage_school": int(np.argmin(1.0 / (sigma ** 2) / prec_post)),
    }
    neg = {**expected, "log_marginal_likelihood": _r4(log_marg_lik + 10.0)}
    stan_code = """data { int<lower=0> J; vector[J] y; vector<lower=0>[J] sigma; }
parameters { real mu; real<lower=0> tau; vector[J] theta; }
model { theta ~ normal(mu, tau); y ~ normal(theta, sigma); }"""
    spec_md = (
        "Given the classic Stan Eight-Schools hierarchical Normal-Normal model:\n"
        f"```stan\n{stan_code}\n```\n"
        f"Observed data (`J=8`): `y = {y.tolist()}`, `sigma = {sigma.tolist()}`.\n"
        f"Conditioned on hyperparameters `mu = {mu}`, `tau = {tau}`, compute exact conjugate posterior "
        "parameters for each school `theta[0..7]` and the marginal log-likelihood `sum_j log N(y_j | mu, sigma_j^2 + tau^2)`.\n"
        "Return flat JSON rounded to 4 decimal places with keys: `theta_post_mean` (8 floats), "
        "`theta_post_sd` (8 floats), `log_marginal_likelihood` (float), `max_shrinkage_school` (0-indexed int with strongest shrinkage toward `mu`)."
    )
    return {"expected": expected, "neg": neg, "spec_md": spec_md}


def _solve_15b_02_pymc_logistic_laplace() -> dict[str, Any]:
    """Bayesian L2-regularized Logistic Regression MAP + Laplace Hessian + HMC inverse mass matrix."""
    X = np.array([
        [1.0, -1.5,  0.5],
        [1.0, -1.0, -0.5],
        [1.0, -0.5,  1.0],
        [1.0,  0.0, -1.0],
        [1.0,  0.5,  0.5],
        [1.0,  1.0, -0.5],
        [1.0,  1.5,  1.0],
        [1.0,  2.0,  0.0],
    ])
    y = np.array([0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0])
    prior_sd = 2.0
    inv_prior_var = 1.0 / (prior_sd ** 2)

    def neg_log_post(w: np.ndarray) -> float:
        z = X @ w
        ll = float(np.sum(y * z - np.logaddexp(0.0, z)))
        lp = -0.5 * inv_prior_var * float(np.dot(w, w)) - 0.5 * len(w) * math.log(2.0 * math.pi * prior_sd ** 2)
        return -(ll + lp)

    def grad_nlp(w: np.ndarray) -> np.ndarray:
        p = special.expit(X @ w)
        return X.T @ (p - y) + inv_prior_var * w

    def hess_nlp(w: np.ndarray) -> np.ndarray:
        p = special.expit(X @ w)
        return X.T @ np.diag(p * (1.0 - p)) @ X + inv_prior_var * np.eye(3)

    w_map = np.zeros(3)
    for _ in range(30):
        g = grad_nlp(w_map)
        if np.linalg.norm(g) < 1e-13:
            break
        w_map = w_map - np.linalg.solve(hess_nlp(w_map), g)
    assert np.linalg.norm(grad_nlp(w_map)) < 1e-12, f"Newton MAP failed: grad={grad_nlp(w_map)}"
    p_map = special.expit(X @ w_map)
    W = np.diag(p_map * (1.0 - p_map))
    H = X.T @ W @ X + inv_prior_var * np.eye(3)
    cov = np.linalg.inv(H)
    laplace_sd = np.sqrt(np.diag(cov))
    hmc_inv_mass = np.diag(cov)
    log_post_map = -neg_log_post(w_map)

    expected = {
        "beta_map": [_r4(v) for v in w_map],
        "laplace_sd": [_r4(v) for v in laplace_sd],
        "hmc_inv_mass_diag": [_r4(v) for v in hmc_inv_mass],
        "log_post_map": _r4(log_post_map),
    }
    neg = {**expected, "beta_map": [0.0, 0.0, 0.0], "log_post_map": -99.0}
    spec_md = (
        "Analyze this PyMC Bayesian Logistic Regression model:\n"
        "```python\n"
        "beta ~ Normal(0, sigma=2.0)  # shape (3,), independent prior\n"
        "y ~ Bernoulli(logit_p = X @ beta)\n"
        "```\n"
        f"Design matrix `X` (8x3): `{X.tolist()}`\n"
        f"Binary targets `y`: `{[int(v) for v in y]}`\n"
        "Compute the exact MAP estimate `beta_map`, the Laplace posterior marginal standard deviations "
        "`laplace_sd = sqrt(diag(H^-1))` where `H = X^T diag(p(1-p)) X + (1/4) I`, the HMC diagonal inverse "
        "mass matrix warm-start `hmc_inv_mass_diag = diag(H^-1)`, and the exact normalized log-posterior "
        "`log_post_map = log p(y|beta_map) + sum_k log N(beta_map[k] | 0, 2.0^2)`.\n"
        "Return flat JSON rounded to 4 decimal places."
    )
    return {"expected": expected, "neg": neg, "spec_md": spec_md}


def _solve_15b_03_numpyro_conjugate() -> dict[str, Any]:
    """Multi-group conjugate Beta-Binomial & Gamma-Poisson exact posterior moments + 95% credible intervals."""
    # Group A: Beta(alpha=2, beta=5) prior, n=20 trials, k=11 successes
    a_post, b_post = 2 + 11, 5 + (20 - 11)
    beta_mean = a_post / (a_post + b_post)
    beta_var = (a_post * b_post) / (((a_post + b_post) ** 2) * (a_post + b_post + 1))
    beta_ci = stats.beta.ppf([0.025, 0.975], a_post, b_post)
    # Group B: Gamma(shape=3.0, rate=1.5) prior, counts = [4, 6, 3, 5, 7]
    counts = [4, 6, 3, 5, 7]
    sh_post = 3.0 + sum(counts)
    rt_post = 1.5 + len(counts)
    gam_mean = sh_post / rt_post
    gam_sd = math.sqrt(sh_post) / rt_post
    gam_ci = stats.gamma.ppf([0.025, 0.975], a=sh_post, scale=1.0 / rt_post)

    expected = {
        "beta_alpha_post": a_post,
        "beta_beta_post": b_post,
        "beta_mean": _r4(beta_mean),
        "beta_sd": _r4(math.sqrt(beta_var)),
        "beta_ci95": [_r4(beta_ci[0]), _r4(beta_ci[1])],
        "gamma_shape_post": sh_post,
        "gamma_rate_post": rt_post,
        "gamma_mean": _r4(gam_mean),
        "gamma_sd": _r4(gam_sd),
        "gamma_ci95": [_r4(gam_ci[0]), _r4(gam_ci[1])],
    }
    neg = {**expected, "beta_mean": 0.1, "gamma_mean": 0.5}
    spec_md = (
        "Evaluate exact conjugate posterior parameters, moments, and equal-tailed 95% credible intervals "
        "for this two-module NumPyro model:\n"
        "1. Conversion module: `p ~ Beta(2, 5)`, `k ~ Binomial(n=20, p)` with observed `k = 11`.\n"
        f"2. Rate module: `lam ~ Gamma(concentration=3.0, rate=1.5)`, `c_i ~ Poisson(lam)` with observed counts `{counts}`.\n"
        "Return flat JSON rounded to 4 decimal places with keys: `beta_alpha_post`, `beta_beta_post`, `beta_mean`, "
        "`beta_sd`, `beta_ci95`, `gamma_shape_post`, `gamma_rate_post`, `gamma_mean`, `gamma_sd`, `gamma_ci95`."
    )
    return {"expected": expected, "neg": neg, "spec_md": spec_md}


def _solve_15b_04_arviz_mcmc_diag() -> dict[str, Any]:
    """Exact Split-Rhat, B, W, pooled posterior mean/sd, and WAIC on concrete multi-chain draws."""
    # 2 chains x 8 draws (each split into 2 halves -> m=4 split chains of length n=4)
    chains = np.array([
        [1.10, 1.30, 1.20, 1.40, 1.15, 1.35, 1.25, 1.45],
        [1.05, 1.25, 1.35, 1.15, 1.20, 1.40, 1.30, 1.10],
    ])
    # Split each chain in half -> 4 chains of length 4
    split_chains = np.vstack([chains[:, :4], chains[:, 4:]])
    m, n = split_chains.shape
    chain_means = np.mean(split_chains, axis=1)
    chain_vars = np.var(split_chains, axis=1, ddof=1)
    W = float(np.mean(chain_vars))
    B = float(n * np.var(chain_means, ddof=1))
    var_plus = ((n - 1) / n) * W + (1.0 / n) * B
    rhat = math.sqrt(var_plus / W)

    # WAIC on 3 observations given pointwise log-likelihood matrix (S=4 draws x N=3 obs)
    log_lik = np.array([
        [-1.2, -0.8, -1.5],
        [-1.0, -0.9, -1.3],
        [-1.4, -0.7, -1.6],
        [-1.1, -1.0, -1.4],
    ])
    S = log_lik.shape[0]
    lppd = float(np.sum(special.logsumexp(log_lik, axis=0) - math.log(S)))
    p_waic = float(np.sum(np.var(log_lik, axis=0, ddof=1)))
    elpd_waic = lppd - p_waic

    expected = {
        "pooled_mean": _r4(float(np.mean(chains))),
        "W": _r6(W),
        "B": _r6(B),
        "split_rhat": _r4(rhat),
        "lppd": _r4(lppd),
        "p_waic": _r4(p_waic),
        "elpd_waic": _r4(elpd_waic),
    }
    neg = {**expected, "split_rhat": 2.5, "elpd_waic": -25.0}
    spec_md = (
        "Compute exact ArviZ-style MCMC convergence and predictive diagnostics:\n"
        f"1. Posterior parameter draws (2 chains x 8 draws): `{chains.tolist()}`.\n"
        "   Split each chain into two halves of length `n = 4` (`m = 4` split chains total), compute within-chain "
        "variance `W`, between-chain variance `B` (using `ddof=1`), `var_plus = ((n-1)/n)*W + (1/n)*B`, and `split_rhat = sqrt(var_plus / W)`.\n"
        f"2. Pointwise log-likelihood matrix (`S=4` draws x `N=3` observations): `{log_lik.tolist()}`.\n"
        "   Compute `lppd = sum_i log(mean_s exp(ll[s,i]))`, `p_waic = sum_i var_s(ll[s,i], ddof=1)`, and `elpd_waic = lppd - p_waic`.\n"
        "Return flat JSON with keys: `pooled_mean`, `W`, `B`, `split_rhat`, `lppd`, `p_waic`, `elpd_waic`."
    )
    return {"expected": expected, "neg": neg, "spec_md": spec_md}


def _solve_15b_05_ultranest_evidence() -> dict[str, Any]:
    """Importance-weighted / nested-quadrature log-evidence logZ, KL info gain H, ESS & posterior mean/sd."""
    thetas = np.array([0.4, 0.8, 1.2, 1.6, 2.0, 2.4, 2.8, 3.2])
    log_prior_w = np.full(len(thetas), -math.log(len(thetas)))
    # Poisson observation k=5 with rate=theta
    k_obs = 5
    log_lik = k_obs * np.log(thetas) - thetas - math.lgamma(k_obs + 1)
    log_unnorm = log_prior_w + log_lik
    log_z = float(special.logsumexp(log_unnorm))
    w = np.exp(log_unnorm - log_z)
    post_mean = float(np.sum(w * thetas))
    post_var = float(np.sum(w * (thetas - post_mean) ** 2))
    kl_h = float(np.sum(w * (log_lik - log_z)))
    ess = float(1.0 / np.sum(w ** 2))

    expected = {
        "logZ": _r4(log_z),
        "info_gain_H": _r4(kl_h),
        "ess": _r4(ess),
        "post_mean": _r4(post_mean),
        "post_sd": _r4(math.sqrt(post_var)),
    }
    neg = {**expected, "logZ": -12.0, "post_mean": 0.2}
    spec_md = (
        "Compute exact Nested-Sampling / Importance-Weighted Bayesian evidence diagnostics (grounded in UltraNest):\n"
        f"- Discrete uniform prior grid `thetas = {thetas.tolist()}` (each point carries prior mass `1/8`).\n"
        f"- Likelihood: single Poisson observation `k = {k_obs}` with rate `lambda = theta`, i.e., `log L(theta) = k*log(theta) - theta - log(k!)`.\n"
        "Compute:\n"
        "- `logZ = log sum_i (1/8) * L(theta_i)`\n"
        "- Normalized posterior weights `w_i = (1/8) * L(theta_i) / Z`\n"
        "- KL information gain `info_gain_H = sum_i w_i * (log L(theta_i) - logZ)`\n"
        "- Kish effective sample size `ess = 1 / sum_i w_i^2`\n"
        "- Posterior mean `post_mean = sum_i w_i * theta_i` and posterior std `post_sd = sqrt(sum_i w_i * (theta_i - post_mean)^2)`.\n"
        "Return flat JSON rounded to 4 decimal places."
    )
    return {"expected": expected, "neg": neg, "spec_md": spec_md}


def _solve_15b_06_sbi_gaussian_posterior() -> dict[str, Any]:
    """Amortized linear-Gaussian SBI posterior & HMC leapfrog warm-start step size."""
    mu0 = np.array([1.0, -0.5, 0.2])
    P0_inv = np.diag([1.0 / 4.0, 1.0 / 2.0, 1.0 / 1.0])  # prior cov diag = [4, 2, 1]
    A = np.array([
        [1.0,  0.5,  0.0],
        [0.0,  1.0, -0.5],
        [0.5,  0.0,  1.0],
        [1.0, -1.0,  0.5],
    ])
    x_obs = np.array([2.1, -0.8, 1.4, 1.9])
    noise_var = 0.25  # sigma_noise = 0.5
    P_post = P0_inv + (1.0 / noise_var) * (A.T @ A)
    cov_post = np.linalg.inv(P_post)
    rhs = P0_inv @ mu0 + (1.0 / noise_var) * (A.T @ x_obs)
    mu_post = cov_post @ rhs
    sign, logdet = np.linalg.slogdet(cov_post)
    assert sign > 0
    # HMC leapfrog step-size warm-start under diagonal mass preconditioning: 0.65 * d^(-1/4)
    d = len(mu0)
    eps_warm = 0.65 * (d ** (-0.25))

    expected = {
        "mu_post": [_r4(v) for v in mu_post],
        "cov_diag": [_r4(v) for v in np.diag(cov_post)],
        "log_det_cov": _r4(float(logdet)),
        "hmc_eps_warm": _r4(eps_warm),
    }
    neg = {**expected, "mu_post": [0.0, 0.0, 0.0], "log_det_cov": 5.0}
    spec_md = (
        "Compute the exact amortized Gaussian posterior for this linear-Gaussian simulator (grounded in `sbi`):\n"
        f"- Prior: `theta ~ N(mu0, Sigma0)` with `mu0 = {mu0.tolist()}`, `Sigma0 = diag([4.0, 2.0, 1.0])`.\n"
        f"- Simulator: `x = A @ theta + eps`, `eps ~ N(0, 0.25 * I_4)` with `A = {A.tolist()}`.\n"
        f"- Observed summary `x_obs = {x_obs.tolist()}`.\n"
        "Compute exact posterior precision `P_post = Sigma0^-1 + (1/0.25) * A^T A`, covariance `cov_post = P_post^-1`, "
        "mean `mu_post = cov_post @ (Sigma0^-1 mu0 + (1/0.25) A^T x_obs)`, `log_det_cov = log det(cov_post)`, "
        "and mass-preconditioned HMC warm-start step size `hmc_eps_warm = 0.65 * d^(-1/4)` (`d = 3`).\n"
        "Return flat JSON rounded to 4 decimal places with keys: `mu_post`, `cov_diag`, `log_det_cov`, `hmc_eps_warm`."
    )
    return {"expected": expected, "neg": neg, "spec_md": spec_md}


# =============================================================================
# Mining Drivers
# =============================================================================

SPECS_15A: tuple[dict[str, Any], ...] = (
    {
        "idx": 1, "split": "train", "slug": "google/or-tools", "lic": "Apache-2.0",
        "lang": "python", "subtrack": "cvrptw_primal_routing",
        "exts": (".py", ".cc", ".h"), "prefs": ("ortools/constraint_solver", "examples/python"),
        "solver": _solve_15a_01_ortools_cvrptw,
    },
    {
        "idx": 2, "split": "train", "slug": "arminbiere/cadical", "lic": "MIT",
        "lang": "c", "subtrack": "cdcl_cnf_sat_backbone",
        "exts": (".cpp", ".hpp", ".c"), "prefs": ("src/",),
        "solver": _solve_15a_02_cadical_sat,
    },
    {
        "idx": 3, "split": "train", "slug": "potassco/clingo", "lic": "MIT",
        "lang": "asp", "subtrack": "asp_domset_coloring_stable_model",
        "exts": (".lp", ".py", ".cc", ".hh"), "prefs": ("examples/", "libclingo/", "app/"),
        "solver": _solve_15a_03_clingo_asp,
    },
    {
        "idx": 4, "split": "train", "slug": "scipopt/PySCIPOpt", "lic": "MIT",
        "lang": "python", "subtrack": "mip_multidim_knapsack_primal",
        "exts": (".py", ".pyx"), "prefs": ("src/pyscipopt", "examples/", "tests/"),
        "solver": _solve_15a_04_pyscipopt_mdkp,
    },
    {
        "idx": 5, "split": "dev", "slug": "arminbiere/kissat", "lic": "MIT",
        "lang": "c", "subtrack": "weighted_partial_maxsat_primal",
        "exts": (".c", ".h"), "prefs": ("src/",),
        "solver": _solve_15a_05_kissat_maxsat,
    },
    {
        "idx": 6, "split": "dev", "slug": "coin-or/Cbc", "lic": "EPL-2.0",
        "lang": "cpp", "subtrack": "mip_jobshop_precedence_schedule",
        "exts": (".cpp", ".hpp"), "prefs": ("src/", "examples/"),
        "solver": _solve_15a_06_cbc_jobshop,
    },
)

SPECS_15B: tuple[dict[str, Any], ...] = (
    {
        "idx": 1, "split": "train", "slug": "stan-dev/example-models", "lic": "BSD-3-Clause",
        "lang": "stan", "subtrack": "hierarchical_normal_shrinkage",
        "exts": (".stan", ".R", ".py"), "prefs": ("ARM/", "basic_estimators/", "misc/"),
        "solver": _solve_15b_01_stan_eight_schools,
    },
    {
        "idx": 2, "split": "train", "slug": "pymc-devs/pymc", "lic": "Apache-2.0",
        "lang": "python", "subtrack": "bayesian_logistic_laplace_hmc",
        "exts": (".py",), "prefs": ("pymc/step_methods/hmc", "pymc/distributions", "pymc/"),
        "solver": _solve_15b_02_pymc_logistic_laplace,
    },
    {
        "idx": 3, "split": "train", "slug": "pyro-ppl/numpyro", "lic": "Apache-2.0",
        "lang": "python", "subtrack": "conjugate_beta_gamma_moments",
        "exts": (".py",), "prefs": ("numpyro/infer", "numpyro/distributions"),
        "solver": _solve_15b_03_numpyro_conjugate,
    },
    {
        "idx": 4, "split": "train", "slug": "arviz-devs/arviz", "lic": "Apache-2.0",
        "lang": "python", "subtrack": "mcmc_split_rhat_waic_diag",
        "exts": (".py",), "prefs": ("arviz/stats", "arviz/"),
        "solver": _solve_15b_04_arviz_mcmc_diag,
    },
    {
        "idx": 5, "split": "dev", "slug": "JohannesBuchner/UltraNest", "lic": "GPL-3.0",
        "lang": "python", "subtrack": "nested_importance_logz_kl",
        "exts": (".py",), "prefs": ("ultranest/",),
        "solver": _solve_15b_05_ultranest_evidence,
    },
    {
        "idx": 6, "split": "dev", "slug": "sbi-dev/sbi", "lic": "AGPL-3.0",
        "lang": "python", "subtrack": "amortized_sbi_gaussian_hmc_eps",
        "exts": (".py",), "prefs": ("sbi/inference", "sbi/"),
        "solver": _solve_15b_06_sbi_gaussian_posterior,
    },
)


def mine_track_15a(used_repos: set[str]) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    train_rows: list[dict[str, Any]] = []
    dev_rows: list[dict[str, Any]] = []
    logs: list[dict[str, Any]] = []
    print("\n=== [Track 15A] Mining 6 NP-Hard Combinatorial Primal Witness Tasks (4 train / 2 dev) ===", flush=True)
    for sp in SPECS_15A:
        slug = sp["slug"]
        split = sp["split"]
        tid = f"s15-w15-t15a-{sp['idx']:02d}-{sp['lang']}-{slug_id(slug).replace('_', '-')}"
        with sparse_clone_wave15_repo(
            slug, sp["lic"], exts=sp["exts"], preferred_prefixes=sp["prefs"],
            min_files=2, max_files=4, used_repos=used_repos,
        ) as (collected, prov, _):
            up_key, up_txt = _first_upstream_snippet(collected)
            solved = sp["solver"]()
            sys_p = (
                "You are a faster-than-classical combinatorial optimization and primal-witness engine. "
                "Analyze the NP-hard routing, SAT, ASP, or MIP formulation grounded in real OSS solver code, "
                "verify every hard constraint and objective optimality condition, and return ONLY the exact "
                "primal witness JSON object inside a single ```json ... ``` code block."
            )
            usr_p = (
                f"Compute the exact optimal primal solution for this combinatorial instance grounded in real OSS "
                f"`{slug}` (`{prov['license']}`, commit `{prov['commit_sha'][:10]}`).\n\n"
                f"### Real Upstream OSS Context (`{up_key}`)\n```\n{up_txt}\n```\n\n"
                f"### Instance & Verification Specification\n{solved['spec_md']}\n\n"
                "Return ONLY the exact JSON object inside a single ```json ... ``` code block."
            )
            row, st = verify_single_json_task(
                row_id=tid, split=split, track=TRACK15A_NAME, subtrack=sp["subtrack"],
                operator="np_hard_combinatorial_primal", language=sp["lang"],
                prov=prov, sys_prompt=sys_p, user_prompt=usr_p,
                expected=solved["expected"], neg_output=solved["neg"], float_tol=1e-6,
            )
            (train_rows if split == "train" else dev_rows).append(row)
            used_repos.add(normalize_repo_url(slug))
            logs.append(st)
            print(
                f"  [15A {sp['idx']:02d}/06] {split:5s} {tid:46s} lic={prov['license']:12s} "
                f"GOLD=PASS NEG=REJECT RSS={rss_mib():.0f}MiB",
                flush=True,
            )
        gc.collect()
    return train_rows, dev_rows, logs


def mine_track_15b(used_repos: set[str]) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    train_rows: list[dict[str, Any]] = []
    dev_rows: list[dict[str, Any]] = []
    logs: list[dict[str, Any]] = []
    print("\n=== [Track 15B] Mining 6 Amortized Bayesian / MCMC / PPL Tasks (4 train / 2 dev) ===", flush=True)
    for sp in SPECS_15B:
        slug = sp["slug"]
        split = sp["split"]
        tid = f"s15-w15-t15b-{sp['idx']:02d}-{sp['lang']}-{slug_id(slug).replace('_', '-')}"
        with sparse_clone_wave15_repo(
            slug, sp["lic"], exts=sp["exts"], preferred_prefixes=sp["prefs"],
            min_files=2, max_files=4, used_repos=used_repos,
        ) as (collected, prov, _):
            up_key, up_txt = _first_upstream_snippet(collected)
            solved = sp["solver"]()
            sys_p = (
                "You are an amortized Bayesian inference and probabilistic-programming execution engine. "
                "Analyze the probabilistic model, observed data, and inference target grounded in real OSS PPL code, "
                "compute exact MAP, Laplace covariance, posterior moments, evidence, or MCMC/HMC warm-start parameters, "
                "and return ONLY the exact JSON object inside a single ```json ... ``` code block."
            )
            usr_p = (
                f"Perform amortized Bayesian inference for this model grounded in real OSS "
                f"`{slug}` (`{prov['license']}`, commit `{prov['commit_sha'][:10]}`).\n\n"
                f"### Real Upstream OSS Context (`{up_key}`)\n```\n{up_txt}\n```\n\n"
                f"### Model & Inference Specification\n{solved['spec_md']}\n\n"
                "Return ONLY the exact JSON object inside a single ```json ... ``` code block."
            )
            row, st = verify_single_json_task(
                row_id=tid, split=split, track=TRACK15B_NAME, subtrack=sp["subtrack"],
                operator="amortized_bayesian_mcmc_ppl", language=sp["lang"],
                prov=prov, sys_prompt=sys_p, user_prompt=usr_p,
                expected=solved["expected"], neg_output=solved["neg"], float_tol=1e-3,
            )
            (train_rows if split == "train" else dev_rows).append(row)
            used_repos.add(normalize_repo_url(slug))
            logs.append(st)
            print(
                f"  [15B {sp['idx']:02d}/06] {split:5s} {tid:46s} lic={prov['license']:12s} "
                f"GOLD=PASS NEG=REJECT RSS={rss_mib():.0f}MiB",
                flush=True,
            )
        gc.collect()
    return train_rows, dev_rows, logs
