#!/usr/bin/env python3
"""Track C specs for Wave 36 (`wave36-graph-flow-optimization`):
Real-OSS Graph, Flow, Scheduling, Matching & Discrete Optimization across 8 languages
(C++, Rust, Go, Python, TypeScript, OCaml, SWI-Prolog, Erlang) — 56 train / 16 eval = 72 rows
across 24 strictly disjoint permissive OSS repos (16 train + 8 eval).
"""

from __future__ import annotations

from typing import Any

from wave36_algorithms_codecs_geometry import (
    TRACK_C_NAME,
    build_bugfix_row,
    build_exec_row,
    read_repo_file,
)


def _safe_add(
    bucket: list[dict[str, Any]],
    errors: list[dict[str, str]],
    task_id: str,
    fn,
) -> None:
    try:
        bucket.append(fn())
    except Exception as exc:
        errors.append({"task_id": task_id, "error": f"{type(exc).__name__}: {exc}"})


# ===========================================================================
# C++ (7 train + 2 eval):
#   Train 1: mcximing/hungarian-algorithm-cpp (BSD-2-Clause) — Hungarian matching
#   Train 2: ekg/intervaltree (MIT) — Interval tree stabbing/overlap queries
#   Eval:    shininglion/min_cost_max_flow (BSD-2-Clause) — Min-Cost Max-Flow (Dijkstra)
# ===========================================================================

def _build_cpp_track_c(
    train: list[dict[str, Any]],
    eval_: list[dict[str, Any]],
    errors: list[dict[str, str]],
) -> None:
    # --- Train Repo 1: mcximing/hungarian-algorithm-cpp (BSD-2-Clause) ---
    repo1 = "mcximing/hungarian-algorithm-cpp"
    hung_h = read_repo_file("cpp", repo1, "Hungarian.h")
    hung_cpp = read_repo_file("cpp", repo1, "Hungarian.cpp")
    hung_oss = ["Hungarian.h", "Hungarian.cpp"]
    hung_cfg = {"cpp_sources": ["Hungarian.cpp", "main.cpp"], "entry": "main.cpp"}

    def hung_ws(main_cpp: str) -> dict[str, str]:
        return {"Hungarian.h": hung_h, "Hungarian.cpp": hung_cpp, "main.cpp": main_cpp}

    # C-cpp-01 (exec): Square 4x4 optimal linear assignment cost & permutation
    _safe_add(train, errors, "w36_c_cpp_hung_01", lambda: build_exec_row(
        task_id="w36_c_cpp_hung_01",
        split="train",
        track=TRACK_C_NAME,
        language="cpp",
        oss_repo=repo1,
        oss_files=hung_oss,
        workspace_files=hung_ws(r"""#include <iostream>
#include <vector>
#include "Hungarian.h"

int main() {
    vector<vector<double>> cost = {
        {9, 2, 7, 8},
        {6, 4, 3, 7},
        {5, 8, 1, 8},
        {7, 6, 9, 4},
    };
    HungarianAlgorithm solver;
    vector<int> assign;
    double total = solver.Solve(cost, assign);
    cout << "{\"total_cost\":" << total << ",\"assignment\":[";
    for (size_t i = 0; i < assign.size(); i++) cout << (i ? "," : "") << assign[i];
    cout << "]}\n";
    return 0;
}
"""),
        run_config=hung_cfg,
        schema_description='JSON object with `total_cost` (float/int) and `assignment` (list of 4 ints).',
        subtopic="cpp_hungarian_4x4_square",
    ))

    # C-cpp-02 (exec): Rectangular 4x5 and 5x3 assignment matrices (rows < cols and rows > cols)
    _safe_add(train, errors, "w36_c_cpp_hung_02", lambda: build_exec_row(
        task_id="w36_c_cpp_hung_02",
        split="train",
        track=TRACK_C_NAME,
        language="cpp",
        oss_repo=repo1,
        oss_files=hung_oss,
        workspace_files=hung_ws(r"""#include <iostream>
#include <vector>
#include "Hungarian.h"

int main() {
    HungarianAlgorithm solver;
    vector<vector<double>> wide = {
        {10, 19, 8, 15, 2},
        {10, 18, 7, 17, 11},
        {13, 16, 9, 14, 12},
        {12, 19, 8, 18, 9},
    };
    vector<int> a1;
    double c1 = solver.Solve(wide, a1);

    vector<vector<double>> tall = {
        {8, 4, 7},
        {5, 2, 3},
        {9, 4, 8},
        {1, 6, 5},
        {7, 3, 2},
    };
    vector<int> a2;
    double c2 = solver.Solve(tall, a2);
    int unassigned = 0;
    for (int v : a2) if (v == -1) unassigned++;
    cout << "{\"wide_cost\":" << c1 << ",\"tall_cost\":" << c2 << ",\"tall_unassigned\":" << unassigned << "}\n";
    return 0;
}
"""),
        run_config=hung_cfg,
        schema_description='JSON object with `wide_cost` (float/int), `tall_cost` (float/int), `tall_unassigned` (int).',
        subtopic="cpp_hungarian_rectangular",
    ))

    # C-cpp-03 (bugfix): Broken minimum-element comparison during column reduction in Hungarian.cpp
    _safe_add(train, errors, "w36_c_cpp_hung_bf01", lambda: build_bugfix_row(
        task_id="w36_c_cpp_hung_bf01",
        split="train",
        track=TRACK_C_NAME,
        language="cpp",
        oss_repo=repo1,
        oss_files=hung_oss,
        clean_workspace_files=hung_ws(r"""#include <cmath>
#include <iostream>
#include <vector>
#include "Hungarian.h"

int main() {
    vector<vector<double>> tall = {
        {8, 4, 7},
        {5, 2, 3},
        {9, 4, 8},
        {1, 6, 5},
        {7, 3, 2},
    };
    HungarianAlgorithm solver;
    vector<int> assign;
    double cost = solver.Solve(tall, assign);
    if (std::fabs(cost - 5.0) > 1e-6) {
        std::cerr << "FAIL tall assignment expected cost 5.0 got " << cost << "\n";
        return 1;
    }
    std::cout << "WAVE36_PASS\n";
    return 0;
}
"""),
        bug_file="Hungarian.cpp",
        bug_old="\t\t\twhile (distMatrixTemp < columnEnd)\n\t\t\t{\n\t\t\t\tvalue = *distMatrixTemp++;\n\t\t\t\tif (value < minValue)\n\t\t\t\t\tminValue = value;\n\t\t\t}",
        bug_new="\t\t\twhile (distMatrixTemp < columnEnd)\n\t\t\t{\n\t\t\t\tvalue = *distMatrixTemp++;\n\t\t\t\tif (value > minValue)\n\t\t\t\t\tminValue = value;\n\t\t\t}",
        run_config=hung_cfg,
        subtopic="cpp_hungarian_col_min_bugfix",
    ))

    # C-cpp-04 (bugfix): Broken column-uncover update in step3 in Hungarian.cpp
    _safe_add(train, errors, "w36_c_cpp_hung_bf02", lambda: build_bugfix_row(
        task_id="w36_c_cpp_hung_bf02",
        split="train",
        track=TRACK_C_NAME,
        language="cpp",
        oss_repo=repo1,
        oss_files=hung_oss,
        clean_workspace_files=hung_ws(r"""#include <cmath>
#include <iostream>
#include <vector>
#include "Hungarian.h"

int main() {
    vector<vector<double>> cost = {
        {9, 2, 7, 8},
        {6, 4, 3, 7},
        {5, 8, 1, 8},
        {7, 6, 9, 4},
    };
    HungarianAlgorithm solver;
    vector<int> assign;
    double total = solver.Solve(cost, assign);
    if (std::fabs(total - 13.0) > 1e-6) {
        std::cerr << "FAIL square assignment expected 13.0 got " << total << "\n";
        return 1;
    }
    std::cout << "WAVE36_PASS\n";
    return 0;
}
"""),
        bug_file="Hungarian.cpp",
        bug_old="\t\t\t\t\t\telse\n\t\t\t\t\t\t{\n\t\t\t\t\t\t\tcoveredRows[row] = true;\n\t\t\t\t\t\t\tcoveredColumns[starCol] = false;\n\t\t\t\t\t\t\tzerosFound = true;\n\t\t\t\t\t\t\tbreak;\n\t\t\t\t\t\t}",
        bug_new="\t\t\t\t\t\telse\n\t\t\t\t\t\t{\n\t\t\t\t\t\t\tcoveredRows[row] = true;\n\t\t\t\t\t\t\tcoveredColumns[starCol] = true;\n\t\t\t\t\t\t\tzerosFound = true;\n\t\t\t\t\t\t\tbreak;\n\t\t\t\t\t\t}",
        run_config=hung_cfg,
        subtopic="cpp_hungarian_step3_uncover_bugfix",
    ))

    # --- Train Repo 2: ekg/intervaltree (MIT) ---
    repo2 = "ekg/intervaltree"
    it_h = read_repo_file("cpp", repo2, "IntervalTree.h")
    it_cfg = {"cpp_sources": ["main.cpp"], "entry": "main.cpp"}

    def it_ws(main_cpp: str) -> dict[str, str]:
        return {"IntervalTree.h": it_h, "main.cpp": main_cpp}

    # C-cpp-05 (exec): Interval tree overlapping vs contained queries across scheduling windows
    _safe_add(train, errors, "w36_c_cpp_itree_01", lambda: build_exec_row(
        task_id="w36_c_cpp_itree_01",
        split="train",
        track=TRACK_C_NAME,
        language="cpp",
        oss_repo=repo2,
        oss_files=["IntervalTree.h"],
        workspace_files=it_ws(r"""#include <algorithm>
#include <iostream>
#include <vector>
#include "IntervalTree.h"

int main() {
    using IT = IntervalTree<int, int>;
    IT::interval_vector ivs = {
        {1, 5, 10}, {3, 8, 20}, {6, 12, 30}, {10, 15, 40},
        {2, 4, 50}, {14, 20, 60}, {7, 9, 70},
    };
    IT tree(std::move(ivs));
    auto ov = tree.findOverlapping(4, 7);
    auto ct = tree.findContained(1, 10);
    std::vector<int> ov_ids, ct_ids;
    for (const auto& x : ov) ov_ids.push_back(x.value);
    for (const auto& x : ct) ct_ids.push_back(x.value);
    std::sort(ov_ids.begin(), ov_ids.end());
    std::sort(ct_ids.begin(), ct_ids.end());
    std::cout << "{\"overlap_ids\":[";
    for (size_t i = 0; i < ov_ids.size(); i++) std::cout << (i ? "," : "") << ov_ids[i];
    std::cout << "],\"contained_ids\":[";
    for (size_t i = 0; i < ct_ids.size(); i++) std::cout << (i ? "," : "") << ct_ids[i];
    std::cout << "]}\n";
    return 0;
}
"""),
        run_config=it_cfg,
        schema_description='JSON object with sorted integer lists `overlap_ids` and `contained_ids`.',
        subtopic="cpp_interval_tree_overlap_contained",
    ))

    # C-cpp-06 (exec): Point stabbing queries & boundary endpoint touching
    _safe_add(train, errors, "w36_c_cpp_itree_02", lambda: build_exec_row(
        task_id="w36_c_cpp_itree_02",
        split="train",
        track=TRACK_C_NAME,
        language="cpp",
        oss_repo=repo2,
        oss_files=["IntervalTree.h"],
        workspace_files=it_ws(r"""#include <iostream>
#include "IntervalTree.h"

int main() {
    using IT = IntervalTree<int, int>;
    IT tree({
        {0, 10, 1}, {10, 20, 2}, {5, 15, 3}, {20, 30, 4}, {10, 10, 5}
    });
    auto at10 = tree.findOverlapping(10, 10).size();
    auto at0 = tree.findOverlapping(0, 0).size();
    auto at31 = tree.findOverlapping(31, 35).size();
    auto ext = tree.extentBruitForce();
    std::cout << "{\"at10\":" << at10 << ",\"at0\":" << at0 << ",\"at31\":" << at31
              << ",\"min_s\":" << ext.first << ",\"max_e\":" << ext.second << "}\n";
    return 0;
}
"""),
        run_config=it_cfg,
        schema_description='JSON object with integer keys `at10`, `at0`, `at31`, `min_s`, `max_e`.',
        subtopic="cpp_interval_tree_point_stabbing",
    ))

    # C-cpp-07 (bugfix): Broken findContained containment predicate in IntervalTree.h
    _safe_add(train, errors, "w36_c_cpp_itree_bf01", lambda: build_bugfix_row(
        task_id="w36_c_cpp_itree_bf01",
        split="train",
        track=TRACK_C_NAME,
        language="cpp",
        oss_repo=repo2,
        oss_files=["IntervalTree.h"],
        clean_workspace_files=it_ws(r"""#include <iostream>
#include "IntervalTree.h"

int main() {
    using IT = IntervalTree<int, int>;
    IT tree({{1, 5, 1}, {2, 4, 2}, {3, 8, 3}, {6, 9, 4}, {0, 12, 5}});
    auto got = tree.findContained(1, 6);
    if (got.size() != 2) {
        std::cerr << "FAIL findContained(1,6) expected 2 got " << got.size() << "\n";
        return 1;
    }
    std::cout << "WAVE36_PASS\n";
    return 0;
}
"""),
        bug_file="IntervalTree.h",
        bug_old="            if (start <= interval.start && interval.stop <= stop) {",
        bug_new="            if (start < interval.start && interval.stop < stop) {",
        run_config=it_cfg,
        subtopic="cpp_interval_tree_contained_bounds_bugfix",
    ))

    # --- Eval Repo: shininglion/min_cost_max_flow (BSD-2-Clause) ---
    repo_ev = "shininglion/min_cost_max_flow"
    mcmf_h = read_repo_file("cpp", repo_ev, "mcmf.h")
    mcmf_cpp = read_repo_file("cpp", repo_ev, "mcmf.cpp")
    mcmf_oss = ["mcmf.h", "mcmf.cpp"]
    mcmf_cfg = {"cpp_sources": ["main.cpp"], "entry": "main.cpp"}

    def mcmf_ws(main_cpp: str) -> dict[str, str]:
        return {"mcmf.h": mcmf_h, "mcmf.cpp": mcmf_cpp, "main.cpp": main_cpp}

    # C-cpp-eval-01 (exec): Min-Cost Max-Flow on multi-path transportation network
    _safe_add(eval_, errors, "w36_c_cpp_mcmf_ev01", lambda: build_exec_row(
        task_id="w36_c_cpp_mcmf_ev01",
        split="eval",
        track=TRACK_C_NAME,
        language="cpp",
        oss_repo=repo_ev,
        oss_files=mcmf_oss,
        workspace_files=mcmf_ws(r"""#include <iostream>
#include "mcmf.h"

int main() {
    // 6-node network: source=0, sink=5 (all paths multi-hop so path[5] > 0)
    graph::MCMF<int> net(6);
    net.addPath(0, 1, 2, 10);
    net.addPath(0, 2, 5, 8);
    net.addPath(1, 2, 1, 4);
    net.addPath(1, 3, 4, 6);
    net.addPath(1, 4, 6, 5);
    net.addPath(2, 3, 2, 7);
    net.addPath(2, 4, 3, 6);
    net.addPath(3, 5, 2, 9);
    net.addPath(4, 5, 1, 8);
    int min_cost = 0;
    int max_flow = net.findMCMF(0, 5, min_cost);
    std::cout << "{\"max_flow\":" << max_flow
              << ",\"min_cost\":" << min_cost
              << ",\"flow_0_1\":" << net.getFlow(0, 1)
              << ",\"flow_0_2\":" << net.getFlow(0, 2)
              << ",\"flow_3_5\":" << net.getFlow(3, 5)
              << ",\"flow_4_5\":" << net.getFlow(4, 5) << "}\n";
    return 0;
}
"""),
        run_config=mcmf_cfg,
        schema_description='JSON object with integer keys `max_flow`, `min_cost`, `flow_0_1`, `flow_0_2`, `flow_3_5`, `flow_4_5`.',
        subtopic="cpp_mcmf_transport_network",
    ))

    # C-cpp-eval-02 (bugfix): Broken augmenting-path cost accumulation in mcmf.cpp
    _safe_add(eval_, errors, "w36_c_cpp_mcmf_ev02", lambda: build_bugfix_row(
        task_id="w36_c_cpp_mcmf_ev02",
        split="eval",
        track=TRACK_C_NAME,
        language="cpp",
        oss_repo=repo_ev,
        oss_files=mcmf_oss,
        clean_workspace_files=mcmf_ws(r"""#include <iostream>
#include "mcmf.h"

int main() {
    graph::MCMF<int> net(4);
    // Cheap path 0->1->3 (cap 3, cost 1+2=3/unit), expensive path 0->2->3 (cap 4, cost 5+4=9/unit)
    net.addPath(0, 1, 1, 3);
    net.addPath(1, 3, 2, 3);
    net.addPath(0, 2, 5, 4);
    net.addPath(2, 3, 4, 4);
    int min_cost = 0;
    int max_flow = net.findMCMF(0, 3, min_cost);
    if (max_flow != 7 || min_cost != 45) {
        std::cerr << "FAIL expected max_flow=7 min_cost=45 got flow=" << max_flow << " cost=" << min_cost << "\n";
        return 1;
    }
    std::cout << "WAVE36_PASS\n";
    return 0;
}
"""),
        bug_file="mcmf.cpp",
        bug_old="\t\t\tfor(int j=target, i=path[j]; i!=j; i=path[j=i]){\n\t\t\t\tif(flow[j][i]) { flow[j][i] -= df; minc -= df * cost[j][i]; }\n\t\t\t\telse { flow[i][j] += df; minc += df * cost[i][j]; }\n\t\t\t}",
        bug_new="\t\t\tfor(int j=target, i=path[j]; i!=j; i=path[j=i]){\n\t\t\t\tif(flow[j][i]) { flow[j][i] -= df; minc -= cost[j][i]; }\n\t\t\t\telse { flow[i][j] += df; minc += cost[i][j]; }\n\t\t\t}",
        run_config=mcmf_cfg,
        subtopic="cpp_mcmf_cost_multiply_bugfix",
    ))


# ===========================================================================
# RUST (7 train + 2 eval):
#   Train 1: Ferdi265/toposort-scc (MIT) — Kahn's toposort & Kosaraju's SCC
#   Train 2: zaeleus/interval-tree (MIT) — Self-balancing interval tree
#   Eval:    tov/disjoint-sets-rs (MIT) — Tarjan Union-Find (Kruskal MST)
# ===========================================================================

def _build_rust_track_c(
    train: list[dict[str, Any]],
    eval_: list[dict[str, Any]],
    errors: list[dict[str, str]],
) -> None:
    # --- Train Repo 1: Ferdi265/toposort-scc (MIT) ---
    repo1 = "Ferdi265/toposort-scc"
    ts_lib = read_repo_file("rust", repo1, "src/lib.rs")
    ts_cfg = {
        "rust_lib_entry": "src/lib.rs",
        "rust_lib_name": "toposort_scc",
        "rust_lib_edition": "2018",
        "entry": "src/main.rs",
        "rust_edition": "2021",
    }

    def ts_ws(main_rs: str) -> dict[str, str]:
        return {"src/lib.rs": ts_lib, "src/main.rs": main_rs}

    # C-rs-01 (exec): Kahn's topological sort on DAG vs Kosaraju SCC on cyclic graph
    _safe_add(train, errors, "w36_c_rs_toposcc_01", lambda: build_exec_row(
        task_id="w36_c_rs_toposcc_01",
        split="train",
        track=TRACK_C_NAME,
        language="rust",
        oss_repo=repo1,
        oss_files=["src/lib.rs"],
        workspace_files=ts_ws(r"""use toposort_scc::IndexGraph;

fn main() {
    let dag = IndexGraph::from_adjacency_list(&vec![
        vec![2, 3],
        vec![3, 4],
        vec![5],
        vec![5, 6],
        vec![6],
        vec![7],
        vec![7],
        vec![],
    ]);
    let mut cyc = dag.clone();
    cyc.add_edge(5, 2); // cycle [2, 5]
    cyc.add_edge(7, 6); // cycle [6, 7]

    let topo = dag.toposort_or_scc().unwrap();
    let sccs = cyc.toposort_or_scc().unwrap_err();
    let mut scc_sizes: Vec<usize> = sccs.iter().map(|c| c.len()).collect();
    scc_sizes.sort();
    println!(
        r#"{{"topo":{:?},"num_cyclic_sccs":{},"scc_sizes":{:?}}}"#,
        topo, sccs.len(), scc_sizes
    );
}
"""),
        run_config=ts_cfg,
        schema_description='JSON object with `topo` (list of 8 ints), `num_cyclic_sccs` (int), `scc_sizes` (sorted list of ints).',
        subtopic="rust_kahn_toposort_and_kosaraju_scc",
    ))

    # C-rs-02 (exec): Graph transpose & self-loop SCC detection
    _safe_add(train, errors, "w36_c_rs_toposcc_02", lambda: build_exec_row(
        task_id="w36_c_rs_toposcc_02",
        split="train",
        track=TRACK_C_NAME,
        language="rust",
        oss_repo=repo1,
        oss_files=["src/lib.rs"],
        workspace_files=ts_ws(r"""use toposort_scc::IndexGraph;

fn main() {
    let mut g = IndexGraph::with_vertices(6);
    g.add_edge(0, 1);
    g.add_edge(1, 2);
    g.add_edge(2, 0); // 3-cycle
    g.add_edge(2, 3);
    g.add_edge(3, 4);
    g.add_edge(4, 4); // self-loop
    g.add_edge(4, 5);

    let mut gt = g.clone();
    gt.transpose();
    let mut s1: Vec<Vec<usize>> = g.scc().into_iter().map(|mut c| { c.sort(); c }).collect();
    s1.sort();
    let mut s2: Vec<Vec<usize>> = gt.scc().into_iter().map(|mut c| { c.sort(); c }).collect();
    s2.sort();
    println!(
        r#"{{"sccs":{:?},"transpose_same_sccs":{},"cyclic_count":{}}}"#,
        s1, s1 == s2, s1.len()
    );
}
"""),
        run_config=ts_cfg,
        schema_description='JSON object with `sccs` (sorted list of sorted int lists), `transpose_same_sccs` (bool), `cyclic_count` (int).',
        subtopic="rust_scc_transpose_and_selfloop",
    ))

    # C-rs-03 (bugfix): Broken in-degree zero enqueue condition in Kahn's toposort
    _safe_add(train, errors, "w36_c_rs_toposcc_bf01", lambda: build_bugfix_row(
        task_id="w36_c_rs_toposcc_bf01",
        split="train",
        track=TRACK_C_NAME,
        language="rust",
        oss_repo=repo1,
        oss_files=["src/lib.rs"],
        clean_workspace_files=ts_ws(r"""use toposort_scc::IndexGraph;

fn main() {
    let g = IndexGraph::from_adjacency_list(&vec![
        vec![1, 2],
        vec![3],
        vec![3],
        vec![4],
        vec![],
    ]);
    match g.toposort_or_scc() {
        Ok(order) if order.len() == 5 && order[0] == 0 && order[4] == 4 => println!("WAVE36_PASS"),
        other => {
            eprintln!("FAIL toposort got {:?}", other);
            std::process::exit(1);
        }
    }
}
"""),
        bug_file="src/lib.rs",
        bug_old="            if vertex.in_degree == 0 {\n                queue.push_back(idx);\n            }",
        bug_new="            if vertex.in_degree > 0 {\n                queue.push_back(idx);\n            }",
        run_config=ts_cfg,
        subtopic="rust_kahn_indegree_init_bugfix",
    ))

    # C-rs-04 (bugfix): Broken transpose edge swap in src/lib.rs
    _safe_add(train, errors, "w36_c_rs_toposcc_bf02", lambda: build_bugfix_row(
        task_id="w36_c_rs_toposcc_bf02",
        split="train",
        track=TRACK_C_NAME,
        language="rust",
        oss_repo=repo1,
        oss_files=["src/lib.rs"],
        clean_workspace_files=ts_ws(r"""use toposort_scc::IndexGraph;

fn main() {
    let mut g = IndexGraph::with_vertices(4);
    g.add_edge(0, 1);
    g.add_edge(1, 2);
    g.add_edge(2, 3);
    g.transpose();
    let order = g.toposort_or_scc().expect("transposed DAG must be acyclic");
    if order != vec![3, 2, 1, 0] {
        eprintln!("FAIL transposed toposort got {:?} expected [3,2,1,0]", order);
        std::process::exit(1);
    }
    println!("WAVE36_PASS");
}
"""),
        bug_file="src/lib.rs",
        bug_old="            mem::swap(&mut vertex.in_degree, &mut vertex.out_degree);\n            mem::swap(&mut vertex.in_edges, &mut vertex.out_edges);",
        bug_new="            mem::swap(&mut vertex.in_degree, &mut vertex.out_degree);",
        run_config=ts_cfg,
        subtopic="rust_graph_transpose_bugfix",
    ))

    # --- Train Repo 2: zaeleus/interval-tree (MIT) ---
    repo2 = "zaeleus/interval-tree"
    zit_files = {
        "src/lib.rs": read_repo_file("rust", repo2, "src/lib.rs"),
        "src/interval_tree.rs": read_repo_file("rust", repo2, "src/interval_tree.rs"),
        "src/interval_tree/node.rs": read_repo_file("rust", repo2, "src/interval_tree/node.rs"),
        "src/interval_tree/find.rs": read_repo_file("rust", repo2, "src/interval_tree/find.rs"),
        "src/interval_tree/find/entry.rs": read_repo_file("rust", repo2, "src/interval_tree/find/entry.rs"),
    }
    zit_oss = list(zit_files.keys())
    zit_cfg = {
        "rust_lib_entry": "src/lib.rs",
        "rust_lib_name": "interval_tree",
        "rust_lib_edition": "2018",
        "entry": "src/main.rs",
        "rust_edition": "2021",
    }

    def zit_ws(main_rs: str) -> dict[str, str]:
        ws = dict(zit_files)
        ws["src/main.rs"] = main_rs
        return ws

    # C-rs-05 (exec): Balanced interval tree overlapping job window queries
    _safe_add(train, errors, "w36_c_rs_itree_01", lambda: build_exec_row(
        task_id="w36_c_rs_itree_01",
        split="train",
        track=TRACK_C_NAME,
        language="rust",
        oss_repo=repo2,
        oss_files=zit_oss,
        workspace_files=zit_ws(r"""use interval_tree::IntervalTree;

fn main() {
    let mut tree = IntervalTree::new();
    tree.insert(1..=5, "jobA");
    tree.insert(4..=10, "jobB");
    tree.insert(8..=15, "jobC");
    tree.insert(12..=20, "jobD");
    tree.insert(2..=3, "jobE");
    tree.insert(6..=7, "jobF");

    let mut q1: Vec<&str> = tree.find(5..=9).map(|e| *e.get()).collect();
    q1.sort();
    let mut q2: Vec<&str> = tree.find(16..=25).map(|e| *e.get()).collect();
    q2.sort();
    let q3 = tree.find(21..=30).count();
    println!(
        r#"{{"q1":{:?},"q2":{:?},"q3_count":{}}}"#,
        q1, q2, q3
    );
}
"""),
        run_config=zit_cfg,
        schema_description='JSON object with sorted string lists `q1`, `q2` and int `q3_count`.',
        subtopic="rust_interval_tree_overlap_queries",
    ))

    # C-rs-06 (exec): Duplicate interval start collisions & inclusive endpoint stabbing
    _safe_add(train, errors, "w36_c_rs_itree_02", lambda: build_exec_row(
        task_id="w36_c_rs_itree_02",
        split="train",
        track=TRACK_C_NAME,
        language="rust",
        oss_repo=repo2,
        oss_files=zit_oss,
        workspace_files=zit_ws(r"""use interval_tree::IntervalTree;

fn main() {
    let mut tree = IntervalTree::new();
    tree.insert(10..=20, 1);
    tree.insert(10..=15, 2);
    tree.insert(10..=25, 3);
    tree.insert(20..=30, 4);
    tree.insert(1..=10, 5);

    let mut at10: Vec<i32> = tree.find(10..=10).map(|e| *e.get()).collect();
    at10.sort();
    let mut at20: Vec<i32> = tree.find(20..=20).map(|e| *e.get()).collect();
    at20.sort();
    println!(r#"{{"at10":{:?},"at20":{:?}}}"#, at10, at20);
}
"""),
        run_config=zit_cfg,
        schema_description='JSON object with sorted integer lists `at10` and `at20`.',
        subtopic="rust_interval_tree_collisions",
    ))

    # C-rs-07 (bugfix): Broken inclusive interval intersection check in find.rs
    _safe_add(train, errors, "w36_c_rs_itree_bf01", lambda: build_bugfix_row(
        task_id="w36_c_rs_itree_bf01",
        split="train",
        track=TRACK_C_NAME,
        language="rust",
        oss_repo=repo2,
        oss_files=zit_oss,
        clean_workspace_files=zit_ws(r"""use interval_tree::IntervalTree;

fn main() {
    let mut tree = IntervalTree::new();
    tree.insert(0..=5, 1);
    tree.insert(5..=10, 2);
    tree.insert(11..=15, 3);
    let mut got: Vec<i32> = tree.find(5..=5).map(|e| *e.get()).collect();
    got.sort();
    if got != vec![1, 2] {
        eprintln!("FAIL endpoint touch query got {:?} expected [1, 2]", got);
        std::process::exit(1);
    }
    println!("WAVE36_PASS");
}
"""),
        bug_file="src/interval_tree/find.rs",
        bug_old="fn intersects<K: Clone + Ord>(r: &RangeInclusive<K>, s: &RangeInclusive<K>) -> bool {\n    r.start() <= s.end() && s.start() <= r.end()\n}",
        bug_new="fn intersects<K: Clone + Ord>(r: &RangeInclusive<K>, s: &RangeInclusive<K>) -> bool {\n    r.start() < s.end() && s.start() < r.end()\n}",
        run_config=zit_cfg,
        subtopic="rust_interval_tree_intersects_bugfix",
    ))

    # --- Eval Repo: tov/disjoint-sets-rs (MIT) ---
    repo_ev = "tov/disjoint-sets-rs"
    uf_files = {
        "src/lib.rs": "mod traits;\nmod array;\npub use traits::ElementType;\npub use array::UnionFind;\n",
        "src/traits.rs": read_repo_file("rust", repo_ev, "src/traits.rs"),
        "src/array.rs": read_repo_file("rust", repo_ev, "src/array.rs"),
    }
    uf_oss = ["src/traits.rs", "src/array.rs"]
    uf_cfg = {
        "rust_lib_entry": "src/lib.rs",
        "rust_lib_name": "disjoint_sets",
        "rust_lib_edition": "2015",
        "entry": "src/main.rs",
        "rust_edition": "2021",
    }

    def uf_ws(main_rs: str) -> dict[str, str]:
        ws = dict(uf_files)
        ws["src/main.rs"] = main_rs
        return ws

    # C-rs-eval-01 (exec): Kruskal MST + connected component counting using UnionFind
    _safe_add(eval_, errors, "w36_c_rs_uf_ev01", lambda: build_exec_row(
        task_id="w36_c_rs_uf_ev01",
        split="eval",
        track=TRACK_C_NAME,
        language="rust",
        oss_repo=repo_ev,
        oss_files=uf_oss,
        workspace_files=uf_ws(r"""use disjoint_sets::UnionFind;
use std::collections::HashSet;

fn main() {
    let mut edges: Vec<(usize, usize, u32)> = vec![
        (0, 1, 4), (0, 2, 1), (1, 2, 2), (1, 3, 5),
        (2, 3, 8), (2, 4, 10), (3, 4, 2), (3, 5, 6), (4, 5, 3),
    ];
    edges.sort_by_key(|e| e.2);
    let mut uf = UnionFind::<usize>::new(7); // vertex 6 isolated
    let mut mst_weight = 0u32;
    let mut mst_edges = 0usize;
    let mut cycles_skipped = 0usize;
    for (u, v, w) in edges {
        if uf.union(u, v) {
            mst_weight += w;
            mst_edges += 1;
        } else {
            cycles_skipped += 1;
        }
    }
    let reps: HashSet<usize> = uf.to_vec().into_iter().collect();
    println!(
        r#"{{"mst_weight":{},"mst_edges":{},"cycles_skipped":{},"components":{},"equiv_0_5":{},"equiv_0_6":{}}}"#,
        mst_weight, mst_edges, cycles_skipped, reps.len(), uf.equiv(0, 5), uf.equiv(0, 6)
    );
}
"""),
        run_config=uf_cfg,
        schema_description='JSON object with ints `mst_weight`, `mst_edges`, `cycles_skipped`, `components` and bools `equiv_0_5`, `equiv_0_6`.',
        subtopic="rust_union_find_kruskal_mst",
    ))

    # C-rs-eval-02 (bugfix): Broken union-by-rank parent link in src/array.rs
    _safe_add(eval_, errors, "w36_c_rs_uf_ev02", lambda: build_bugfix_row(
        task_id="w36_c_rs_uf_ev02",
        split="eval",
        track=TRACK_C_NAME,
        language="rust",
        oss_repo=repo_ev,
        oss_files=uf_oss,
        clean_workspace_files=uf_ws(r"""use disjoint_sets::UnionFind;

fn main() {
    let mut uf = UnionFind::<usize>::new(6);
    if !uf.union(0, 1) || !uf.union(1, 2) || !uf.union(3, 4) || !uf.union(2, 3) {
        eprintln!("FAIL distinct union returned false");
        std::process::exit(1);
    }
    if uf.union(0, 4) {
        eprintln!("FAIL redundant union returned true");
        std::process::exit(1);
    }
    if !uf.equiv(0, 4) || uf.equiv(0, 5) {
        eprintln!("FAIL equiv check");
        std::process::exit(1);
    }
    println!("WAVE36_PASS");
}
"""),
        bug_file="src/array.rs",
        bug_old="        if a == b { return false; }",
        bug_new="        if a != b { return false; }",
        run_config=uf_cfg,
        subtopic="rust_union_find_guard_bugfix",
    ))


# ===========================================================================
# GO (7 train + 2 eval):
#   Train 1: looplab/tarjan (Apache-2.0) — Tarjan strongly connected components
#   Train 2: oddg/hungarian-algorithm (MIT) — Hungarian bipartite matching
#   Eval:    albertorestifo/dijkstra (MIT) — Dijkstra shortest path + queue
# ===========================================================================

def _build_go_track_c(
    train: list[dict[str, Any]],
    eval_: list[dict[str, Any]],
    errors: list[dict[str, str]],
) -> None:
    # --- Train Repo 1: looplab/tarjan (Apache-2.0) ---
    repo1 = "looplab/tarjan"
    tarj_go = read_repo_file("go", repo1, "tarjan.go")
    tarj_cfg = {"go_pkg": "./cmd", "entry": "cmd/main.go"}

    def tarj_ws(main_go: str) -> dict[str, str]:
        return {
            "go.mod": "module wave36tarjan\n\ngo 1.24\n",
            "tarjan/tarjan.go": tarj_go,
            "cmd/main.go": main_go,
        }

    # C-go-01 (exec): Tarjan SCC decomposition on multi-component directed graph
    _safe_add(train, errors, "w36_c_go_tarjan_01", lambda: build_exec_row(
        task_id="w36_c_go_tarjan_01",
        split="train",
        track=TRACK_C_NAME,
        language="go",
        oss_repo=repo1,
        oss_files=["tarjan.go"],
        workspace_files=tarj_ws(r"""package main

import (
	"encoding/json"
	"fmt"
	"sort"
	"wave36tarjan/tarjan"
)

func main() {
	g := map[interface{}][]interface{}{
		"A": {"B"},
		"B": {"C", "E"},
		"C": {"A", "D"},
		"D": {"F"},
		"E": {"F"},
		"F": {"G"},
		"G": {"E"},
		"H": {"D"},
	}
	raw := tarjan.Connections(g)
	var comps [][]string
	for _, c := range raw {
		var s []string
		for _, v := range c {
			s = append(s, v.(string))
		}
		sort.Strings(s)
		comps = append(comps, s)
	}
	sort.Slice(comps, func(i, j int) bool { return comps[i][0] < comps[j][0] })
	out := map[string]any{
		"num_sccs": len(comps),
		"sccs":     comps,
	}
	b, _ := json.Marshal(out)
	fmt.Println(string(b))
}
"""),
        run_config=tarj_cfg,
        schema_description='JSON object with `num_sccs` (int) and `sccs` (sorted list of sorted string lists).',
        subtopic="go_tarjan_scc_decomposition",
    ))

    # C-go-02 (exec): DAG (all singleton SCCs) vs single Hamiltonian cycle SCC
    _safe_add(train, errors, "w36_c_go_tarjan_02", lambda: build_exec_row(
        task_id="w36_c_go_tarjan_02",
        split="train",
        track=TRACK_C_NAME,
        language="go",
        oss_repo=repo1,
        oss_files=["tarjan.go"],
        workspace_files=tarj_ws(r"""package main

import (
	"encoding/json"
	"fmt"
	"wave36tarjan/tarjan"
)

func main() {
	dag := map[interface{}][]interface{}{
		1: {2, 3},
		2: {4},
		3: {4},
		4: {},
	}
	ring := map[interface{}][]interface{}{
		1: {2},
		2: {3},
		3: {4},
		4: {1},
	}
	cDag := tarjan.Connections(dag)
	cRing := tarjan.Connections(ring)
	out := map[string]any{
		"dag_sccs":      len(cDag),
		"ring_sccs":     len(cRing),
		"ring_scc_size": len(cRing[0]),
	}
	b, _ := json.Marshal(out)
	fmt.Println(string(b))
}
"""),
        run_config=tarj_cfg,
        schema_description='JSON object with integer keys `dag_sccs`, `ring_sccs`, `ring_scc_size`.',
        subtopic="go_tarjan_dag_vs_cycle",
    ))

    # C-go-03 (bugfix): Broken lowlink update on tree edge in tarjan/tarjan.go
    _safe_add(train, errors, "w36_c_go_tarjan_bf01", lambda: build_bugfix_row(
        task_id="w36_c_go_tarjan_bf01",
        split="train",
        track=TRACK_C_NAME,
        language="go",
        oss_repo=repo1,
        oss_files=["tarjan.go"],
        clean_workspace_files=tarj_ws(r"""package main

import (
	"fmt"
	"os"
	"wave36tarjan/tarjan"
)

func main() {
	g := map[interface{}][]interface{}{
		"a": {"b"},
		"b": {"c"},
		"c": {"d"},
		"d": {"a"},
	}
	sccs := tarjan.Connections(g)
	if len(sccs) != 1 || len(sccs[0]) != 4 {
		fmt.Fprintf(os.Stderr, "FAIL expected 1 SCC of size 4, got %v\n", sccs)
		os.Exit(1)
	}
	fmt.Println("WAVE36_PASS")
}
"""),
        bug_file="tarjan/tarjan.go",
        bug_old="\t\t\tif n.lowlink < node.lowlink {\n\t\t\t\tnode.lowlink = n.lowlink\n\t\t\t}",
        bug_new="\t\t\tif n.lowlink > node.lowlink {\n\t\t\t\tnode.lowlink = n.lowlink\n\t\t\t}",
        run_config=tarj_cfg,
        subtopic="go_tarjan_lowlink_tree_bugfix",
    ))

    # C-go-04 (bugfix): Missing stacked-flag clear when popping SCC in tarjan/tarjan.go
    _safe_add(train, errors, "w36_c_go_tarjan_bf02", lambda: build_bugfix_row(
        task_id="w36_c_go_tarjan_bf02",
        split="train",
        track=TRACK_C_NAME,
        language="go",
        oss_repo=repo1,
        oss_files=["tarjan.go"],
        clean_workspace_files=tarj_ws(r"""package main

import (
	"fmt"
	"os"
	"wave36tarjan/tarjan"
)

func main() {
	// Cross-edge from {c,d} to already-popped SCC {a,b} must NOT merge them!
	g := map[interface{}][]interface{}{
		"a": {"b"},
		"b": {"a"},
		"c": {"d", "a"},
		"d": {"c", "b"},
		"e": {"a", "c"},
	}
	for trial := 0; trial < 20; trial++ {
		sccs := tarjan.Connections(g)
		if len(sccs) != 3 {
			fmt.Fprintf(os.Stderr, "FAIL cross-edge merged SCCs: got %d (%v)\n", len(sccs), sccs)
			os.Exit(1)
		}
	}
	fmt.Println("WAVE36_PASS")
}
"""),
        bug_file="tarjan/tarjan.go",
        bug_old="\t\t\tdata.nodes[stackIndex].stacked = false",
        bug_new="\t\t\tdata.nodes[stackIndex].stacked = true",
        run_config=tarj_cfg,
        subtopic="go_tarjan_onstack_pop_bugfix",
    ))

    # --- Train Repo 2: oddg/hungarian-algorithm (MIT) ---
    repo2 = "oddg/hungarian-algorithm"
    hgo_files = {
        "hung/algo.go": read_repo_file("go", repo2, "algo.go"),
        "hung/label.go": read_repo_file("go", repo2, "label.go"),
        "hung/matching.go": read_repo_file("go", repo2, "matching.go"),
        "hung/tree.go": read_repo_file("go", repo2, "tree.go"),
        "hung/validate.go": read_repo_file("go", repo2, "validate.go"),
    }
    hgo_oss = ["algo.go", "label.go", "matching.go", "tree.go", "validate.go"]
    hgo_cfg = {"go_pkg": "./cmd", "entry": "cmd/main.go"}

    def hgo_ws(main_go: str) -> dict[str, str]:
        ws = dict(hgo_files)
        ws["go.mod"] = "module wave36hung\n\ngo 1.24\n"
        ws["cmd/main.go"] = main_go
        return ws

    # C-go-05 (exec): Integer Hungarian matching on 4x4 task-assignment cost matrix
    _safe_add(train, errors, "w36_c_go_hung_01", lambda: build_exec_row(
        task_id="w36_c_go_hung_01",
        split="train",
        track=TRACK_C_NAME,
        language="go",
        oss_repo=repo2,
        oss_files=hgo_oss,
        workspace_files=hgo_ws(r"""package main

import (
	"encoding/json"
	"fmt"
	hung "wave36hung/hung"
)

func main() {
	costs := [][]int{
		{82, 83, 69, 92},
		{77, 37, 49, 92},
		{11, 69, 5, 86},
		{8, 9, 98, 23},
	}
	sol, err := hung.Solve(costs)
	if err != nil {
		panic(err)
	}
	total := 0
	for r, c := range sol {
		total += costs[r][c]
	}
	out := map[string]any{
		"assignment": sol,
		"total_cost": total,
	}
	b, _ := json.Marshal(out)
	fmt.Println(string(b))
}
"""),
        run_config=hgo_cfg,
        schema_description='JSON object with `assignment` (list of 4 ints) and `total_cost` (int).',
        subtopic="go_hungarian_4x4_optimal",
    ))

    # C-go-06 (exec): Non-square input validation error & 5x5 tied-cost matrix
    _safe_add(train, errors, "w36_c_go_hung_02", lambda: build_exec_row(
        task_id="w36_c_go_hung_02",
        split="train",
        track=TRACK_C_NAME,
        language="go",
        oss_repo=repo2,
        oss_files=hgo_oss,
        workspace_files=hgo_ws(r"""package main

import (
	"encoding/json"
	"fmt"
	hung "wave36hung/hung"
)

func main() {
	_, badErr := hung.Solve([][]int{{1, 2, 3}, {4, 5, 6}})
	costs := [][]int{
		{7, 53, 183, 439, 863},
		{497, 383, 563, 79, 973},
		{287, 63, 343, 169, 583},
		{627, 343, 773, 959, 943},
		{767, 473, 103, 699, 303},
	}
	sol, err := hung.Solve(costs)
	if err != nil {
		panic(err)
	}
	total := 0
	for r, c := range sol {
		total += costs[r][c]
	}
	out := map[string]any{
		"nonsquare_err": badErr != nil,
		"total_cost":    total,
		"matched_count": len(sol),
	}
	b, _ := json.Marshal(out)
	fmt.Println(string(b))
}
"""),
        run_config=hgo_cfg,
        schema_description='JSON object with `nonsquare_err` (bool), `total_cost` (int), `matched_count` (int).',
        subtopic="go_hungarian_5x5_and_validation",
    ))

    # C-go-07 (bugfix): Broken dual-label update sign on column set T in hung/label.go
    _safe_add(train, errors, "w36_c_go_hung_bf01", lambda: build_bugfix_row(
        task_id="w36_c_go_hung_bf01",
        split="train",
        track=TRACK_C_NAME,
        language="go",
        oss_repo=repo2,
        oss_files=hgo_oss,
        clean_workspace_files=hgo_ws(r"""package main

import (
	"fmt"
	"os"
	hung "wave36hung/hung"
)

func main() {
	costs := [][]int{
		{82, 83, 69, 92},
		{77, 37, 49, 92},
		{11, 69, 5, 86},
		{8, 9, 98, 23},
	}
	sol, err := hung.Solve(costs)
	if err != nil {
		os.Exit(1)
	}
	total := 0
	for r, c := range sol {
		total += costs[r][c]
	}
	if total != 140 {
		fmt.Fprintf(os.Stderr, "FAIL expected optimal cost 140 got %d (sol=%v)\n", total, sol)
		os.Exit(1)
	}
	fmt.Println("WAVE36_PASS")
}
"""),
        bug_file="hung/label.go",
        bug_old="// initialize left = min_j cost[i][j] for each row i\nfunc (l *label) initialize() {\n\tfor i := 0; i < l.n; i++ {\n\t\tl.left[i] = l.costs[i][0]\n\t\tfor j := 1; j < l.n; j++ {\n\t\t\tif l.costs[i][j] < l.left[i] {\n\t\t\t\tl.left[i] = l.costs[i][j]\n\t\t\t}\n\t\t}\n\t}\n}",
        bug_new="// initialize left = min_j cost[i][j] for each row i\nfunc (l *label) initialize() {\n\tfor i := 0; i < l.n; i++ {\n\t\tl.left[i] = l.costs[i][0]\n\t\tfor j := 1; j < l.n; j++ {\n\t\t\tif l.costs[i][j] > l.left[i] {\n\t\t\t\tl.left[i] = l.costs[i][j]\n\t\t\t}\n\t\t}\n\t}\n}",
        run_config=hgo_cfg,
        subtopic="go_hungarian_init_label_bugfix",
    ))

    # --- Eval Repo: albertorestifo/dijkstra (MIT) ---
    repo_ev = "albertorestifo/dijkstra"
    dijk_go = read_repo_file("go", repo_ev, "dijkstra.go")
    q_go = read_repo_file("go", repo_ev, "queue.go")
    dijk_oss = ["dijkstra.go", "queue.go"]
    dijk_cfg = {"go_pkg": "./cmd", "entry": "cmd/main.go"}

    def dijk_ws(main_go: str) -> dict[str, str]:
        return {
            "go.mod": "module wave36dijk\n\ngo 1.24\n",
            "dijkstra/dijkstra.go": dijk_go,
            "dijkstra/queue.go": q_go,
            "cmd/main.go": main_go,
        }

    # C-go-eval-01 (exec): Weighted shortest path with multi-hop cheaper-than-direct relaxation
    _safe_add(eval_, errors, "w36_c_go_dijk_ev01", lambda: build_exec_row(
        task_id="w36_c_go_dijk_ev01",
        split="eval",
        track=TRACK_C_NAME,
        language="go",
        oss_repo=repo_ev,
        oss_files=dijk_oss,
        workspace_files=dijk_ws(r"""package main

import (
	"encoding/json"
	"fmt"
	"wave36dijk/dijkstra"
)

func main() {
	g := dijkstra.Graph{
		"S": {"A": 4, "B": 1, "T": 15},
		"A": {"C": 1, "T": 7},
		"B": {"A": 2, "C": 6},
		"C": {"D": 2, "T": 5},
		"D": {"T": 1},
		"T": {},
	}
	path, cost, err := g.Path("S", "T")
	if err != nil {
		panic(err)
	}
	out := map[string]any{
		"path": path,
		"cost": cost,
	}
	b, _ := json.Marshal(out)
	fmt.Println(string(b))
}
"""),
        run_config=dijk_cfg,
        schema_description='JSON object with `path` (list of strings) and `cost` (int).',
        subtopic="go_dijkstra_shortest_path",
    ))

    # C-go-eval-02 (bugfix): Broken frontier cost relaxation comparison in dijkstra/dijkstra.go
    _safe_add(eval_, errors, "w36_c_go_dijk_ev02", lambda: build_bugfix_row(
        task_id="w36_c_go_dijk_ev02",
        split="eval",
        track=TRACK_C_NAME,
        language="go",
        oss_repo=repo_ev,
        oss_files=dijk_oss,
        clean_workspace_files=dijk_ws(r"""package main

import (
	"fmt"
	"os"
	"wave36dijk/dijkstra"
)

func main() {
	g := dijkstra.Graph{
		"S": {"A": 10, "B": 2},
		"B": {"A": 3},
		"A": {"T": 1},
		"T": {},
	}
	path, cost, err := g.Path("S", "T")
	if err != nil || cost != 6 || len(path) != 4 {
		fmt.Fprintf(os.Stderr, "FAIL expected cost=6 path=[S B A T], got cost=%d path=%v err=%v\n", cost, path, err)
		os.Exit(1)
	}
	fmt.Println("WAVE36_PASS")
}
"""),
        bug_file="dijkstra/dijkstra.go",
        bug_old="\t\t\tif nodeCost < frontierCost {\n\t\t\t\tprevious[nKey] = n.key\n\t\t\t\tfrontier.Set(nKey, nodeCost)\n\t\t\t}",
        bug_new="\t\t\tif nodeCost > frontierCost {\n\t\t\t\tprevious[nKey] = n.key\n\t\t\t\tfrontier.Set(nKey, nodeCost)\n\t\t\t}",
        run_config=dijk_cfg,
        subtopic="go_dijkstra_relax_bugfix",
    ))


# ===========================================================================
# PYTHON (7 train + 2 eval):
#   Train 1: shah-deep/Graph-Theory-Algos (Apache-2.0) — Bellman-Ford, Floyd-Warshall, Prim, Toposort
#   Train 2: Zakaria-Fakhri/edmonds-karp-bin-packing (MIT) — Edmonds-Karp max-flow
#   Eval:    Bc-Gg/MySat (MIT) — DPLL SAT solver with unit propagation
# ===========================================================================

def _build_python_track_c(
    train: list[dict[str, Any]],
    eval_: list[dict[str, Any]],
    errors: list[dict[str, str]],
) -> None:
    # --- Train Repo 1: shah-deep/Graph-Theory-Algos (Apache-2.0) ---
    repo1 = "shah-deep/Graph-Theory-Algos"
    bf_py = read_repo_file("python", repo1, "bellmanFord.py")
    fw_py = read_repo_file("python", repo1, "floydWarshall.py")
    gta_oss = ["bellmanFord.py", "floydWarshall.py"]

    def gta_ws(driver_py: str) -> dict[str, str]:
        return {
            "bellmanFord.py": bf_py,
            "floydWarshall.py": fw_py,
            "driver.py": driver_py,
        }

    # C-py-01 (exec): Bellman-Ford shortest paths with negative edge weights (no negative cycle)
    _safe_add(train, errors, "w36_c_py_gta_01", lambda: build_exec_row(
        task_id="w36_c_py_gta_01",
        split="train",
        track=TRACK_C_NAME,
        language="python",
        oss_repo=repo1,
        oss_files=gta_oss,
        workspace_files=gta_ws(r"""import json
import bellmanFord

# 1-indexed adjacency list (vertex 0 unused)
G = [
    [],
    [(2, 6), (3, 7)],
    [(3, 8), (4, 5), (5, -4)],
    [(4, -3), (5, 9)],
    [(2, -2)],
    [(1, 2), (4, 7)],
]
dist = bellmanFord.bellman_ford(G, 1)
print(json.dumps({"distances_1_to_5": [int(x) for x in dist[1:]]}))
"""),
        run_config={"entry": "driver.py"},
        schema_description='JSON object with `distances_1_to_5` (list of 5 ints).',
        subtopic="py_bellman_ford_negative_edges",
    ))

    # C-py-02 (exec): Floyd-Warshall all-pairs shortest paths matrix
    _safe_add(train, errors, "w36_c_py_gta_02", lambda: build_exec_row(
        task_id="w36_c_py_gta_02",
        split="train",
        track=TRACK_C_NAME,
        language="python",
        oss_repo=repo1,
        oss_files=gta_oss,
        workspace_files=gta_ws(r"""import json, math
import floydWarshall

INF = math.inf
G = [
    [0, 3, INF, 7],
    [8, 0, 2, INF],
    [5, INF, 0, 1],
    [2, INF, INF, 0],
]
D = floydWarshall.FloydWarshall(G, len(G))
print(json.dumps({
    "matrix": [[int(x) for x in row] for row in D],
    "d_0_3": int(D[0][3]),
    "d_1_0": int(D[1][0]),
}))
"""),
        run_config={"entry": "driver.py"},
        schema_description='JSON object with `matrix` (4x4 int matrix), `d_0_3` (int), `d_1_0` (int).',
        subtopic="py_floyd_warshall_apsp",
    ))

    # C-py-03 (bugfix): Broken Bellman-Ford relaxation inequality in bellmanFord.py
    _safe_add(train, errors, "w36_c_py_gta_bf01", lambda: build_bugfix_row(
        task_id="w36_c_py_gta_bf01",
        split="train",
        track=TRACK_C_NAME,
        language="python",
        oss_repo=repo1,
        oss_files=gta_oss,
        clean_workspace_files=gta_ws(r"""import sys
import bellmanFord

G = [
    [],
    [(2, 6), (3, 7)],
    [(3, 8), (4, 5), (5, -4)],
    [(4, -3), (5, 9)],
    [(2, -2)],
    [(1, 2), (4, 7)],
]
dist = bellmanFord.bellman_ford(G, 1)[1:]
if dist != [0, 2, 7, 4, -2]:
    print(f"FAIL Bellman-Ford got {dist} expected [0, 2, 7, 4, -2]", file=sys.stderr)
    sys.exit(1)
print("WAVE36_PASS")
"""),
        bug_file="bellmanFord.py",
        bug_old="                if(dist[v] > (dist[u]+w)):\n                    dist[v] = dist[u] + w",
        bug_new="                if(dist[v] < (dist[u]+w)):\n                    dist[v] = dist[u] + w",
        run_config={"entry": "driver.py"},
        subtopic="py_bellman_ford_relax_bugfix",
    ))

    # C-py-04 (bugfix): Broken Floyd-Warshall triangle relaxation in floydWarshall.py
    _safe_add(train, errors, "w36_c_py_gta_bf02", lambda: build_bugfix_row(
        task_id="w36_c_py_gta_bf02",
        split="train",
        track=TRACK_C_NAME,
        language="python",
        oss_repo=repo1,
        oss_files=gta_oss,
        clean_workspace_files=gta_ws(r"""import math, sys
import floydWarshall

INF = math.inf
G = [
    [0, 3, INF, 7],
    [8, 0, 2, INF],
    [5, INF, 0, 1],
    [2, INF, INF, 0],
]
D = floydWarshall.FloydWarshall(G, len(G))
if D[0][3] != 6 or D[1][0] != 5:
    print(f"FAIL Floyd-Warshall D[0][3]={D[0][3]} D[1][0]={D[1][0]}", file=sys.stderr)
    sys.exit(1)
print("WAVE36_PASS")
"""),
        bug_file="floydWarshall.py",
        bug_old="                W[k][i][j] = min(W[k-1][i][j], (W[k-1][i][k-1]+W[k-1][k-1][j]) )",
        bug_new="                W[k][i][j] = max(W[k-1][i][j], (W[k-1][i][k-1]+W[k-1][k-1][j]) )",
        run_config={"entry": "driver.py"},
        subtopic="py_floyd_warshall_dp_bugfix",
    ))

    # --- Train Repo 2: Zakaria-Fakhri/edmonds-karp-bin-packing (MIT) ---
    repo2 = "Zakaria-Fakhri/edmonds-karp-bin-packing"
    mf_py = read_repo_file("python", repo2, "maxflow.py")
    net_py = read_repo_file("python", repo2, "network.py")
    sol_py = read_repo_file("python", repo2, "solver.py")
    ek_oss = ["maxflow.py", "network.py", "solver.py"]

    def ek_ws(driver_py: str) -> dict[str, str]:
        return {"maxflow.py": mf_py, "network.py": net_py, "solver.py": sol_py, "driver.py": driver_py}

    # C-py-05 (exec): Edmonds-Karp max-flow requiring backward residual flow cancellation
    _safe_add(train, errors, "w36_c_py_ek_01", lambda: build_exec_row(
        task_id="w36_c_py_ek_01",
        split="train",
        track=TRACK_C_NAME,
        language="python",
        oss_repo=repo2,
        oss_files=ek_oss,
        workspace_files=ek_ws(r"""import json
from maxflow import edmonds_karp

# Classic CLRS network + diamond network with backward residual edge
cap1 = {
    "s": {"a": 16, "b": 13},
    "a": {"b": 10, "c": 12},
    "b": {"a": 4, "d": 14},
    "c": {"b": 9, "t": 20},
    "d": {"c": 7, "t": 4},
    "t": {},
}
cap2 = {
    "s": {"u": 10, "v": 10},
    "u": {"v": 2, "w": 4, "t": 8},
    "v": {"w": 9},
    "w": {"t": 10},
    "t": {},
}
print(json.dumps({
    "clrs_maxflow": edmonds_karp(cap1),
    "net2_maxflow": edmonds_karp(cap2),
}))
"""),
        run_config={"entry": "driver.py"},
        schema_description='JSON object with integer keys `clrs_maxflow` and `net2_maxflow`.',
        subtopic="py_edmonds_karp_maxflow",
    ))

    # C-py-06 (exec): Flow-based bin-packing solver (`BinPackingFlowSolver`)
    _safe_add(train, errors, "w36_c_py_ek_02", lambda: build_exec_row(
        task_id="w36_c_py_ek_02",
        split="train",
        track=TRACK_C_NAME,
        language="python",
        oss_repo=repo2,
        oss_files=ek_oss,
        workspace_files=ek_ws(r"""import json
from solver import BinPackingFlowSolver

s1 = BinPackingFlowSolver([0.4, 0.8, 0.1, 0.4, 0.2, 0.1])
s2 = BinPackingFlowSolver([0.6, 0.6, 0.4, 0.4, 0.5, 0.5])
print(json.dumps({
    "bins1": s1.find_min_bins(),
    "bins2": s2.find_min_bins(),
    "s1_fits_2": s1.is_bin_packing_possible(2),
    "s2_fits_2": s2.is_bin_packing_possible(2),
}))
"""),
        run_config={"entry": "driver.py"},
        schema_description='JSON object with ints `bins1`, `bins2` and bools `s1_fits_2`, `s2_fits_2`.',
        subtopic="py_edmonds_karp_bin_packing",
    ))

    # C-py-07 (bugfix): Missing reverse residual flow cancellation in maxflow.py
    _safe_add(train, errors, "w36_c_py_ek_bf01", lambda: build_bugfix_row(
        task_id="w36_c_py_ek_bf01",
        split="train",
        track=TRACK_C_NAME,
        language="python",
        oss_repo=repo2,
        oss_files=ek_oss,
        clean_workspace_files=ek_ws(r"""import sys
from maxflow import edmonds_karp

# Shortest path is s->a->b->t (3 hops, cap 10). Reaching flow 20 requires cancelling a->b via reverse edge b->a!
cap_back = {
    "s": {"a": 10, "d": 10},
    "d": {"b": 10},
    "a": {"b": 10, "c": 10},
    "b": {"a": 0, "t": 10},
    "c": {"e": 10},
    "e": {"t": 10},
    "t": {},
}
got = edmonds_karp(cap_back)
if got != 20:
    print(f"FAIL backward residual flow got {got} expected 20", file=sys.stderr)
    sys.exit(1)
print("WAVE36_PASS")
"""),
        bug_file="maxflow.py",
        bug_old="            flow[u][v] = flow[u].get(v, 0) + path_flow\n            flow[v][u] = flow[v].get(u, 0) - path_flow",
        bug_new="            flow[u][v] = flow[u].get(v, 0) + path_flow\n            flow[v][u] = flow[v].get(u, 0) + path_flow",
        run_config={"entry": "driver.py"},
        subtopic="py_edmonds_karp_residual_bugfix",
    ))

    # --- Eval Repo: Bc-Gg/MySat (MIT) ---
    repo_ev = "Bc-Gg/MySat"
    obj_py = read_repo_file("python", repo_ev, "obj.py")
    func_py = read_repo_file("python", repo_ev, "func.py")
    main_py = read_repo_file("python", repo_ev, "main.py")
    sat_oss = ["obj.py", "func.py", "main.py"]

    def sat_ws(driver_py: str) -> dict[str, str]:
        return {"obj.py": obj_py, "func.py": func_py, "main.py": main_py, "driver.py": driver_py}

    # C-py-eval-01 (exec): DPLL SAT solver on satisfiable 3-SAT & unsatisfiable pigeonhole CNF
    _safe_add(eval_, errors, "w36_c_py_mysat_ev01", lambda: build_exec_row(
        task_id="w36_c_py_mysat_ev01",
        split="eval",
        track=TRACK_C_NAME,
        language="python",
        oss_repo=repo_ev,
        oss_files=sat_oss,
        workspace_files=sat_ws(r"""import json
import main as mysat
from obj import clause

# Satisfiable 3-SAT formula with unit propagation chain
sat_clauses = [{1, 2}, {-1, 3}, {-2, 3}, {-3, 4}, {1, -4, 5}, {-5, 2}]
mysat.solution.clear()
is_sat = mysat.process(clause([set(c) for c in sat_clauses]))
sol = {k: (v > 0) for k, v in mysat.solution.items()}
model_valid = all(
    any((lit > 0 and sol.get(abs(lit), False)) or (lit < 0 and not sol.get(abs(lit), False)) for lit in c)
    for c in sat_clauses
)

# Unsatisfiable PHP(3,2) / contradiction
unsat_clauses = [{1, 2}, {-1, 2}, {1, -2}, {-1, -2}]
mysat.solution.clear()
is_unsat = mysat.process(clause([set(c) for c in unsat_clauses]))

print(json.dumps({
    "sat_result": bool(is_sat),
    "model_valid": bool(model_valid),
    "unsat_result": bool(is_unsat),
}))
"""),
        run_config={"entry": "driver.py"},
        schema_description='JSON object with boolean keys `sat_result`, `model_valid`, `unsat_result`.',
        subtopic="py_dpll_sat_and_unsat",
    ))

    # C-py-eval-02 (bugfix): Broken negated-literal removal during unit propagation in func.py
    _safe_add(eval_, errors, "w36_c_py_mysat_ev02", lambda: build_bugfix_row(
        task_id="w36_c_py_mysat_ev02",
        split="eval",
        track=TRACK_C_NAME,
        language="python",
        oss_repo=repo_ev,
        oss_files=sat_oss,
        clean_workspace_files=sat_ws(r"""import sys
import main as mysat
from obj import clause

unsat = [{1}, {-1, 2}, {-2}]
mysat.solution.clear()
if mysat.process(clause([set(c) for c in unsat])):
    print("FAIL UNSAT unit-propagation chain returned SAT", file=sys.stderr)
    sys.exit(1)

sat = [{1}, {-1, 2}, {-2, 3}]
mysat.solution.clear()
if not mysat.process(clause([set(c) for c in sat])):
    print("FAIL SAT chain returned UNSAT", file=sys.stderr)
    sys.exit(1)
print("WAVE36_PASS")
"""),
        bug_file="func.py",
        bug_old="        for sub_cla in cla.cla:\n            if -var in sub_cla:\n                sub_cla.remove(-var)",
        bug_new="        for sub_cla in cla.cla:\n            if var in sub_cla:\n                sub_cla.remove(var)",
        run_config={"entry": "driver.py"},
        subtopic="py_dpll_unit_prop_bugfix",
    ))


# ===========================================================================
# TYPESCRIPT (7 train + 2 eval):
#   Train 1: JSuder-xx/abstract-astar (MIT) — Generic A* + MinHeap
#   Train 2: circlingthesun/rb-interval-tree (MIT) — Red-Black Interval Tree
#   Eval:    justjavac/deno_dijkstra (MIT) — Dijkstra single-source shortest paths
# ===========================================================================

def _build_ts_track_c(
    train: list[dict[str, Any]],
    eval_: list[dict[str, Any]],
    errors: list[dict[str, str]],
) -> None:
    # --- Train Repo 1: JSuder-xx/abstract-astar (MIT) ---
    repo1 = "JSuder-xx/abstract-astar"
    astar_ts = read_repo_file("typescript", repo1, "src/index.ts")

    def astar_ws(driver_ts: str) -> dict[str, str]:
        return {"src/index.ts": astar_ts, "driver.ts": driver_ts}

    # C-ts-01 (exec): A* pathfinding on grid with wall barrier & Manhattan heuristic
    _safe_add(train, errors, "w36_c_ts_astar_01", lambda: build_exec_row(
        task_id="w36_c_ts_astar_01",
        split="train",
        track=TRACK_C_NAME,
        language="typescript",
        oss_repo=repo1,
        oss_files=["src/index.ts"],
        workspace_files=astar_ws(r"""import { aStar } from "./src/index";

const walls = new Set(["2,0", "2,1", "2,2", "2,3", "4,4", "4,3", "4,2"]);
const nodes = new Map<string, { x: number; y: number }>();
const key = (x: number, y: number) => `${x},${y}`;
for (let x = 0; x < 6; x++) {
  for (let y = 0; y < 6; y++) {
    const k = key(x, y);
    if (!walls.has(k)) nodes.set(k, { x, y });
  }
}
const start = nodes.get("0,0")!;
const goal = nodes.get("5,0")!;
const path = aStar({
  start,
  goal,
  estimateFromNodeToGoal: (n) => Math.abs(n.x - goal.x) + Math.abs(n.y - goal.y),
  neighborsAdjacentToNode: (n) => {
    const out: { x: number; y: number }[] = [];
    for (const [dx, dy] of [[1,0],[-1,0],[0,1],[0,-1]]) {
      const nb = nodes.get(key(n.x + dx, n.y + dy));
      if (nb) out.push(nb);
    }
    return out;
  },
  actualCostToMove: () => 1,
});
console.log(JSON.stringify({
  found: path !== undefined,
  steps: path ? path.length - 1 : -1,
  start_end: path ? [key(path[0].x, path[0].y), key(path[path.length - 1].x, path[path.length - 1].y)] : [],
}));
"""),
        run_config={"entry": "driver.ts"},
        schema_description='JSON object with `found` (bool), `steps` (int), `start_end` (list of 2 strings).',
        subtopic="ts_astar_grid_obstacles",
    ))

    # C-ts-02 (exec): Weighted graph with turn penalty via `cameFromMap` & unreachable goal
    _safe_add(train, errors, "w36_c_ts_astar_02", lambda: build_exec_row(
        task_id="w36_c_ts_astar_02",
        split="train",
        track=TRACK_C_NAME,
        language="typescript",
        oss_repo=repo1,
        oss_files=["src/index.ts"],
        workspace_files=astar_ws(r"""import { aStar } from "./src/index";

const edges: Record<string, [string, number][]> = {
  S: [["A", 2], ["B", 5]],
  A: [["C", 4], ["D", 10]],
  B: [["C", 1], ["D", 3]],
  C: [["D", 1]],
  D: [["T", 2]],
  T: [],
  Z: [],
};
const p1 = aStar<string>({
  start: "S",
  goal: "T",
  estimateFromNodeToGoal: () => 0,
  neighborsAdjacentToNode: (n) => (edges[n] || []).map(([t]) => t),
  actualCostToMove: (_cf, u, v) => edges[u].find(([t]) => t === v)![1],
});
const p2 = aStar<string>({
  start: "S",
  goal: "Z",
  estimateFromNodeToGoal: () => 0,
  neighborsAdjacentToNode: (n) => (edges[n] || []).map(([t]) => t),
  actualCostToMove: (_cf, u, v) => edges[u].find(([t]) => t === v)![1],
});
console.log(JSON.stringify({
  path: p1,
  unreachable_is_undef: p2 === undefined,
}));
"""),
        run_config={"entry": "driver.ts"},
        schema_description='JSON object with `path` (list of strings) and `unreachable_is_undef` (bool).',
        subtopic="ts_astar_weighted_and_unreachable",
    ))

    # C-ts-03 (bugfix): Broken path reconstruction order in reconstructPath in src/index.ts
    _safe_add(train, errors, "w36_c_ts_astar_bf01", lambda: build_bugfix_row(
        task_id="w36_c_ts_astar_bf01",
        split="train",
        track=TRACK_C_NAME,
        language="typescript",
        oss_repo=repo1,
        oss_files=["src/index.ts"],
        clean_workspace_files=astar_ws(r"""import { aStar } from "./src/index";

const edges: Record<string, string[]> = { A: ["B"], B: ["C"], C: ["D"], D: [] };
const path = aStar<string>({
  start: "A",
  goal: "D",
  estimateFromNodeToGoal: () => 0,
  neighborsAdjacentToNode: (n) => edges[n] || [],
  actualCostToMove: () => 1,
});
if (JSON.stringify(path) !== JSON.stringify(["A", "B", "C", "D"])) {
  console.error("FAIL expected [A,B,C,D] got", path);
  process.exit(1);
}
console.log("WAVE36_PASS");
"""),
        bug_file="src/index.ts",
        bug_old="    if (newCurrent === undefined) return total.reverse();",
        bug_new="    if (newCurrent === undefined) return total;",
        run_config={"entry": "driver.ts"},
        subtopic="ts_astar_reconstruct_reverse_bugfix",
    ))

    # C-ts-04 (bugfix): Broken relaxation condition in aStar in src/index.ts
    _safe_add(train, errors, "w36_c_ts_astar_bf02", lambda: build_bugfix_row(
        task_id="w36_c_ts_astar_bf02",
        split="train",
        track=TRACK_C_NAME,
        language="typescript",
        oss_repo=repo1,
        oss_files=["src/index.ts"],
        clean_workspace_files=astar_ws(r"""import { aStar } from "./src/index";

const edges: Record<string, [string, number][]> = {
  S: [["A", 10], ["B", 1]],
  B: [["A", 2]],
  A: [["T", 1]],
  T: [],
};
const path = aStar<string>({
  start: "S",
  goal: "T",
  estimateFromNodeToGoal: () => 0,
  neighborsAdjacentToNode: (n) => (edges[n] || []).map(([t]) => t),
  actualCostToMove: (_cf, u, v) => edges[u].find(([t]) => t === v)![1],
});
if (JSON.stringify(path) !== JSON.stringify(["S", "B", "A", "T"])) {
  console.error("FAIL expected [S,B,A,T] got", path);
  process.exit(1);
}
console.log("WAVE36_PASS");
"""),
        bug_file="src/index.ts",
        bug_old="      if (actualCostToNeighbor < cheapestActualCostToNeighbor) {",
        bug_new="      if (actualCostToNeighbor <= cheapestActualCostToNeighbor && cheapestActualCostToNeighbor === Infinity) {",
        run_config={"entry": "driver.ts"},
        subtopic="ts_astar_relax_update_bugfix",
    ))

    # --- Train Repo 2: circlingthesun/rb-interval-tree (MIT) ---
    repo2 = "circlingthesun/rb-interval-tree"
    rbit_ts = read_repo_file("typescript", repo2, "src/rb-interval-tree.ts")

    def rbit_ws(driver_ts: str) -> dict[str, str]:
        return {"src/rb-interval-tree.ts": rbit_ts, "driver.ts": driver_ts}

    # C-ts-05 (exec): Red-Black Interval Tree insert, search, and deletion rebalancing
    _safe_add(train, errors, "w36_c_ts_rbit_01", lambda: build_exec_row(
        task_id="w36_c_ts_rbit_01",
        split="train",
        track=TRACK_C_NAME,
        language="typescript",
        oss_repo=repo2,
        oss_files=["src/rb-interval-tree.ts"],
        workspace_files=rbit_ws(r"""import IntervalTree from "./src/rb-interval-tree";

const tree = new IntervalTree<number, string>();
tree.insert(10, 20, "a");
tree.insert(5, 15, "b");
tree.insert(18, 30, "c");
tree.insert(25, 40, "d");
tree.insert(1, 4, "e");
tree.insert(12, 16, "f");

const before = tree.search(14, 19).map((x) => x[2]).sort();
tree.remove("a");
tree.remove("f");
const after = tree.search(14, 19).map((x) => x[2]).sort();
console.log(JSON.stringify({
  before,
  after,
  remaining_all: tree.search(0, 100).length,
}));
"""),
        run_config={"entry": "driver.ts"},
        schema_description='JSON object with sorted string lists `before`, `after`, and int `remaining_all`.',
        subtopic="ts_rb_interval_tree_crud",
    ))

    # C-ts-06 (exec): Stress insert/delete rebalancing across 20 scheduling slots
    _safe_add(train, errors, "w36_c_ts_rbit_02", lambda: build_exec_row(
        task_id="w36_c_ts_rbit_02",
        split="train",
        track=TRACK_C_NAME,
        language="typescript",
        oss_repo=repo2,
        oss_files=["src/rb-interval-tree.ts"],
        workspace_files=rbit_ws(r"""import IntervalTree from "./src/rb-interval-tree";

const tree = new IntervalTree<number, string>();
for (let i = 0; i < 20; i++) {
  tree.insert(i * 5, i * 5 + 8, `slot_${i}`);
}
for (let i = 0; i < 20; i += 2) {
  tree.remove(`slot_${i}`);
}
const hits = tree.search(20, 45).map((x) => x[2]).sort();
console.log(JSON.stringify({
  total_left: tree.search(0, 200).length,
  window_hits: hits,
}));
"""),
        run_config={"entry": "driver.ts"},
        schema_description='JSON object with `total_left` (int) and `window_hits` (sorted list of strings).',
        subtopic="ts_rb_interval_tree_rebalance",
    ))

    # C-ts-07 (bugfix): Broken overlap condition in search() in rb-interval-tree.ts
    _safe_add(train, errors, "w36_c_ts_rbit_bf01", lambda: build_bugfix_row(
        task_id="w36_c_ts_rbit_bf01",
        split="train",
        track=TRACK_C_NAME,
        language="typescript",
        oss_repo=repo2,
        oss_files=["src/rb-interval-tree.ts"],
        clean_workspace_files=rbit_ws(r"""import IntervalTree from "./src/rb-interval-tree";

const tree = new IntervalTree<number, string>();
tree.insert(10, 20, "a");
tree.insert(5, 12, "b");
tree.insert(25, 30, "c");
const got = tree.search(11, 15).map((x) => x[2]).sort();
if (JSON.stringify(got) !== JSON.stringify(["a", "b"])) {
  console.error("FAIL expected [a,b] got", got);
  process.exit(1);
}
console.log("WAVE36_PASS");
"""),
        bug_file="src/rb-interval-tree.ts",
        bug_old="      if (node.start < end && node.end > start) {",
        bug_new="      if (node.start < end && node.end < start) {",
        run_config={"entry": "driver.ts"},
        subtopic="ts_rb_interval_tree_search_bugfix",
    ))

    # --- Eval Repo: justjavac/deno_dijkstra (MIT) ---
    repo_ev = "justjavac/deno_dijkstra"
    dd_ts = read_repo_file("typescript", repo_ev, "mod.ts")

    def dd_ws(driver_ts: str) -> dict[str, str]:
        return {"mod.ts": dd_ts, "driver.ts": driver_ts}

    # C-ts-eval-01 (exec): Dijkstra shortest path & predecessor tree extraction
    _safe_add(eval_, errors, "w36_c_ts_dijk_ev01", lambda: build_exec_row(
        task_id="w36_c_ts_dijk_ev01",
        split="eval",
        track=TRACK_C_NAME,
        language="typescript",
        oss_repo=repo_ev,
        oss_files=["mod.ts"],
        workspace_files=dd_ws(r"""import dijkstra from "./mod";

const graph = {
  a: { b: 7, c: 9, f: 14 },
  b: { c: 10, d: 15 },
  c: { d: 11, f: 2 },
  d: { e: 6 },
  e: { f: 9 },
  f: { e: 9 },
};
const path = dijkstra.find_path(graph, "a", "e");
let cost = 0;
for (let i = 0; i + 1 < path.length; i++) {
  cost += (graph as any)[path[i]][path[i + 1]];
}
const path2 = dijkstra.find_path(graph, "a", "d");
console.log(JSON.stringify({ path_ae: path, cost_ae: cost, path_ad: path2 }));
"""),
        run_config={"entry": "driver.ts"},
        schema_description='JSON object with `path_ae` (list of strings), `cost_ae` (int), `path_ad` (list of strings).',
        subtopic="ts_dijkstra_wikipedia_graph",
    ))

    # C-ts-eval-02 (bugfix): Broken edge relaxation comparison in single_source_shortest_paths in mod.ts
    _safe_add(eval_, errors, "w36_c_ts_dijk_ev02", lambda: build_bugfix_row(
        task_id="w36_c_ts_dijk_ev02",
        split="eval",
        track=TRACK_C_NAME,
        language="typescript",
        oss_repo=repo_ev,
        oss_files=["mod.ts"],
        clean_workspace_files=dd_ws(r"""import dijkstra from "./mod";

const graph = {
  a: { b: 10, c: 2, d: 15 },
  c: { b: 3, e: 1 },
  e: { d: 2 },
  b: { d: 1 },
  d: {},
};
const path = dijkstra.find_path(graph, "a", "d");
if (JSON.stringify(path) !== JSON.stringify(["a", "c", "e", "d"])) {
  console.error("FAIL expected [a,c,e,d] got", path);
  process.exit(1);
}
console.log("WAVE36_PASS");
"""),
        bug_file="mod.ts",
        bug_old="          if (first_visit || cost_of_s_to_v > cost_of_s_to_u_plus_cost_of_e) {",
        bug_new="          if (first_visit || cost_of_s_to_v < cost_of_s_to_u_plus_cost_of_e) {",
        run_config={"entry": "driver.ts"},
        subtopic="ts_dijkstra_relax_bugfix",
    ))


# ===========================================================================
# OCAML (7 train + 2 eval):
#   Train 1: EthanBoc/pathfinding-algorithms (MIT) — Dijkstra, A*, Floyd-Warshall, BFS/DFS
#   Train 2: andrejbauer/lvr-sat (BSD-3-Clause) — DPLL & brute-force SAT solver
#   Eval:    mbarbin/union-find (MIT) — Path-compressing Union-Find
# ===========================================================================

def _build_ocaml_track_c(
    train: list[dict[str, Any]],
    eval_: list[dict[str, Any]],
    errors: list[dict[str, str]],
) -> None:
    # --- Train Repo 1: EthanBoc/pathfinding-algorithms (MIT) ---
    repo1 = "EthanBoc/pathfinding-algorithms"
    pf_graph = read_repo_file("ocaml", repo1, "lib/graph.ml")
    pf_pq = read_repo_file("ocaml", repo1, "lib/priority_queue.ml")
    pf_sp = read_repo_file("ocaml", repo1, "lib/shortest_paths.ml")
    pf_tr = read_repo_file("ocaml", repo1, "lib/traversal.ml")
    pf_oss = ["lib/graph.ml", "lib/priority_queue.ml", "lib/shortest_paths.ml", "lib/traversal.ml"]
    pf_cfg = {
        "ocaml_mode": "ocamlc",
        "compile_sources": ["graph.ml", "priority_queue.ml", "shortest_paths.ml", "traversal.ml", "driver.ml"],
        "entry": "driver.ml",
    }

    def pf_ws(driver_ml: str) -> dict[str, str]:
        return {
            "graph.ml": pf_graph,
            "priority_queue.ml": pf_pq,
            "shortest_paths.ml": pf_sp,
            "traversal.ml": pf_tr,
            "driver.ml": driver_ml,
        }

    # C-ml-01 (exec): Cross-check Dijkstra, A*, and Floyd-Warshall on cities graph
    _safe_add(train, errors, "w36_c_ml_path_01", lambda: build_exec_row(
        task_id="w36_c_ml_path_01",
        split="train",
        track=TRACK_C_NAME,
        language="ocaml",
        oss_repo=repo1,
        oss_files=pf_oss,
        workspace_files=pf_ws(r"""let () =
  let dist_d, _, vis_d = Shortest_paths.dijkstra Graph.cities 1 in
  let dist_a, _, vis_a = Shortest_paths.a_star Graph.cities 1 13 Graph.heuristic_to_strasbourg in
  let fw = Shortest_paths.floyd_warshall Graph.cities in
  Printf.printf "{\"dijk_dist\":%.1f,\"astar_dist\":%.1f,\"fw_dist\":%.1f,\"vis_d\":%d,\"vis_a\":%d,\"astar_pruned\":%b}\n"
    dist_d.(13) dist_a.(13) fw.(1).(13) vis_d vis_a (vis_a < vis_d)
"""),
        run_config=pf_cfg,
        schema_description='JSON object with floats `dijk_dist`, `astar_dist`, `fw_dist`, ints `vis_d`, `vis_a`, and bool `astar_pruned`.',
        subtopic="ocaml_dijkstra_astar_fw",
    ))

    # C-ml-02 (exec): BFS vs DFS reachability & all-pairs Floyd-Warshall diameter on small graph
    _safe_add(train, errors, "w36_c_ml_path_02", lambda: build_exec_row(
        task_id="w36_c_ml_path_02",
        split="train",
        track=TRACK_C_NAME,
        language="ocaml",
        oss_repo=repo1,
        oss_files=pf_oss,
        workspace_files=pf_ws(r"""let () =
  let bfs = Traversal.bfs Graph.small 0 in
  let dfs = Traversal.dfs Graph.small 0 in
  let same_set = (List.sort_uniq compare bfs) = (List.sort_uniq compare dfs) in
  let fw = Shortest_paths.floyd_warshall Graph.small in
  let bfs_str = String.concat "," (List.map string_of_int bfs) in
  Printf.printf "{\"bfs\":[%s],\"same_reachable\":%b,\"fw_0_6\":%.1f,\"fw_0_0\":%.1f}\n"
    bfs_str same_set fw.(0).(6) fw.(0).(0)
"""),
        run_config=pf_cfg,
        schema_description='JSON object with `bfs` (list of ints), `same_reachable` (bool), `fw_0_6` (float), `fw_0_0` (float).',
        subtopic="ocaml_bfs_dfs_floyd",
    ))

    # C-ml-03 (bugfix): Broken Dijkstra relaxation inequality in shortest_paths.ml
    _safe_add(train, errors, "w36_c_ml_path_bf01", lambda: build_bugfix_row(
        task_id="w36_c_ml_path_bf01",
        split="train",
        track=TRACK_C_NAME,
        language="ocaml",
        oss_repo=repo1,
        oss_files=pf_oss,
        clean_workspace_files=pf_ws(r"""let () =
  let dist_d, _, _ = Shortest_paths.dijkstra Graph.cities 1 in
  let fw = Shortest_paths.floyd_warshall Graph.cities in
  if abs_float (dist_d.(13) -. fw.(1).(13)) > 1e-6 then (
    Printf.eprintf "FAIL dijkstra=%.2f != fw=%.2f\n" dist_d.(13) fw.(1).(13);
    exit 1
  );
  print_endline "WAVE36_PASS"
"""),
        bug_file="shortest_paths.ml",
        bug_old="          let candidate = d +. w in\n          if candidate < dist.(i) then (\n            relax candidate i;\n            pred.(i) <- u))",
        bug_new="          let candidate = d +. w in\n          if candidate > dist.(i) then (\n            relax candidate i;\n            pred.(i) <- u))",
        run_config=pf_cfg,
        subtopic="ocaml_dijkstra_relax_bugfix",
    ))

    # C-ml-04 (bugfix): Broken A* g-score vs f-score conflation in shortest_paths.ml
    _safe_add(train, errors, "w36_c_ml_path_bf02", lambda: build_bugfix_row(
        task_id="w36_c_ml_path_bf02",
        split="train",
        track=TRACK_C_NAME,
        language="ocaml",
        oss_repo=repo1,
        oss_files=pf_oss,
        clean_workspace_files=pf_ws(r"""let () =
  let dist_d, _, _ = Shortest_paths.dijkstra Graph.cities 1 in
  let dist_a, _, _ = Shortest_paths.a_star Graph.cities 1 13 Graph.heuristic_to_strasbourg in
  if abs_float (dist_a.(13) -. dist_d.(13)) > 1e-6 then (
    Printf.eprintf "FAIL a_star=%.2f != dijkstra=%.2f\n" dist_a.(13) dist_d.(13);
    exit 1
  );
  print_endline "WAVE36_PASS"
"""),
        bug_file="shortest_paths.ml",
        bug_old="  let relax g_cost u =\n    dist.(u) <- g_cost;\n    Priority_queue.insert (g_cost +. heuristic.(u)) u q",
        bug_new="  let relax g_cost u =\n    dist.(u) <- g_cost +. heuristic.(u);\n    Priority_queue.insert (g_cost +. heuristic.(u)) u q",
        run_config=pf_cfg,
        subtopic="ocaml_astar_gscore_bugfix",
    ))

    # --- Train Repo 2: andrejbauer/lvr-sat (BSD-3-Clause) ---
    repo2 = "andrejbauer/lvr-sat"
    bool_ml = read_repo_file("ocaml", repo2, "bool.ml")
    sat_ml = read_repo_file("ocaml", repo2, "sat.ml")
    sat_oss = ["bool.ml", "sat.ml"]
    sat_cfg = {
        "ocaml_mode": "ocamlc",
        "compile_sources": ["pervasives.ml", "bool.ml", "sat.ml", "driver.ml"],
        "entry": "driver.ml",
    }

    def lvr_ws(driver_ml: str) -> dict[str, str]:
        return {
            "pervasives.ml": "include Stdlib\n",
            "bool.ml": bool_ml,
            "sat.ml": sat_ml,
            "driver.ml": driver_ml,
        }

    # C-ml-05 (exec): DPLL vs brute_force agreement on SAT and UNSAT propositional formulas
    _safe_add(train, errors, "w36_c_ml_sat_01", lambda: build_exec_row(
        task_id="w36_c_ml_sat_01",
        split="train",
        track=TRACK_C_NAME,
        language="ocaml",
        oss_repo=repo2,
        oss_files=sat_oss,
        workspace_files=lvr_ws(r"""open Bool

let () =
  let f_sat = And [
    Or [Var "a"; Var "b"];
    Or [Not (Var "a"); Var "c"];
    Or [Not (Var "b"); Var "c"];
    Or [Not (Var "c"); Var "d"];
  ] in
  let f_unsat = And [
    Or [Var "x"; Var "y"];
    Or [Not (Var "x"); Var "y"];
    Or [Var "x"; Not (Var "y")];
    Or [Not (Var "x"); Not (Var "y")];
  ] in
  let r_dpll = Sat.dpll f_sat in
  let r_bf = Sat.brute_force f_sat in
  let dpll_ok = match r_dpll with Some v -> vrednost v f_sat | None -> false in
  let bf_ok = match r_bf with Some v -> vrednost v f_sat | None -> false in
  let unsat_none = (Sat.dpll f_unsat = None) && (Sat.brute_force f_unsat = None) in
  Printf.printf "{\"dpll_sat_valid\":%b,\"bf_sat_valid\":%b,\"unsat_both_none\":%b}\n"
    dpll_ok bf_ok unsat_none
"""),
        run_config=sat_cfg,
        schema_description='JSON object with boolean keys `dpll_sat_valid`, `bf_sat_valid`, `unsat_both_none`.',
        subtopic="ocaml_dpll_vs_bruteforce",
    ))

    # C-ml-06 (exec): 3-coloring / implication chain CNF conversion and DPLL model verification
    _safe_add(train, errors, "w36_c_ml_sat_02", lambda: build_exec_row(
        task_id="w36_c_ml_sat_02",
        split="train",
        track=TRACK_C_NAME,
        language="ocaml",
        oss_repo=repo2,
        oss_files=sat_oss,
        workspace_files=lvr_ws(r"""open Bool

let () =
  (* Implication chain: p1 => p2 => p3 => p4, p1 = true *)
  let imp a b = Or [Not a; b] in
  let chain = And [
    Var 1;
    imp (Var 1) (Var 2);
    imp (Var 2) (Var 3);
    imp (Var 3) (Var 4);
    Not (Var 5);
  ] in
  let cnf_f = cnf chain in
  let CNF cs = cnf_f in
  match Sat.dpll chain with
  | None -> Printf.printf "{\"sat\":false}\n"
  | Some v ->
    let v4 = List.assoc 4 v in
    let v5 = List.assoc 5 v in
    Printf.printf "{\"sat\":true,\"clauses\":%d,\"v4\":%b,\"v5\":%b,\"eval_ok\":%b}\n"
      (List.length cs) v4 v5 (vrednost v chain)
"""),
        run_config=sat_cfg,
        schema_description='JSON object with `sat` (bool), `clauses` (int), `v4` (bool), `v5` (bool), `eval_ok` (bool).',
        subtopic="ocaml_dpll_unit_chain",
    ))

    # C-ml-07 (bugfix): Broken unit-clause literal polarity assignment in sat.ml
    _safe_add(train, errors, "w36_c_ml_sat_bf01", lambda: build_bugfix_row(
        task_id="w36_c_ml_sat_bf01",
        split="train",
        track=TRACK_C_NAME,
        language="ocaml",
        oss_repo=repo2,
        oss_files=sat_oss,
        clean_workspace_files=lvr_ws(r"""open Bool

let () =
  let f = And [
    Var "p";
    Or [Not (Var "p"); Var "q"];
    Or [Not (Var "q"); Var "r"];
    Not (Var "r");
  ] in
  if Sat.dpll f <> None then (
    Printf.eprintf "FAIL UNSAT implication chain returned Some\n";
    exit 1
  );
  let f2 = And [Var "p"; Or [Not (Var "p"); Var "q"]] in
  match Sat.dpll f2 with
  | Some v when vrednost v f2 -> print_endline "WAVE36_PASS"
  | _ -> Printf.eprintf "FAIL SAT formula failed\n"; exit 1
"""),
        bug_file="sat.ml",
        bug_old="              | Some [Lit x] -> (set x true v, del x xs, cs)\n              | Some [Til x] -> (set x false v, del x xs, cs)",
        bug_new="              | Some [Lit x] -> (set x false v, del x xs, cs)\n              | Some [Til x] -> (set x false v, del x xs, cs)",
        run_config=sat_cfg,
        subtopic="ocaml_dpll_unit_polarity_bugfix",
    ))

    # --- Eval Repo: mbarbin/union-find (MIT) ---
    repo_ev = "mbarbin/union-find"
    uf_mli = read_repo_file("ocaml", repo_ev, "src/union_find.mli")
    uf_ml = read_repo_file("ocaml", repo_ev, "src/union_find.ml")
    uf_oss = ["src/union_find.mli", "src/union_find.ml"]
    uf_cfg = {
        "ocaml_mode": "ocamlc",
        "compile_sources": ["union_find.mli", "union_find.ml", "driver.ml"],
        "entry": "driver.ml",
    }

    def uf_ws(driver_ml: str) -> dict[str, str]:
        return {"union_find.mli": uf_mli, "union_find.ml": uf_ml, "driver.ml": driver_ml}

    # C-ml-eval-01 (exec): Path-compressing Union-Find rank growth & equivalence-class merging
    _safe_add(eval_, errors, "w36_c_ml_uf_ev01", lambda: build_exec_row(
        task_id="w36_c_ml_uf_ev01",
        split="eval",
        track=TRACK_C_NAME,
        language="ocaml",
        oss_repo=repo_ev,
        oss_files=uf_oss,
        workspace_files=uf_ws(r"""let () =
  let nodes = Array.init 6 (fun i -> Union_find.create i) in
  Union_find.union nodes.(0) nodes.(1);
  Union_find.union nodes.(2) nodes.(3);
  Union_find.union nodes.(0) nodes.(2);
  Union_find.union nodes.(3) nodes.(4);
  Union_find.set nodes.(4) 99;
  let same_0_4 = Union_find.same_class nodes.(0) nodes.(4) in
  let same_0_5 = Union_find.same_class nodes.(0) nodes.(5) in
  let val_0 = Union_find.get nodes.(0) in
  let comp_3 = Union_find.Private.is_compressed nodes.(3) in
  let rk = Union_find.Private.rank nodes.(0) in
  Printf.printf "{\"same_0_4\":%b,\"same_0_5\":%b,\"val_0\":%d,\"compressed_3\":%b,\"rank\":%d}\n"
    same_0_4 same_0_5 val_0 comp_3 rk
"""),
        run_config=uf_cfg,
        schema_description='JSON object with bools `same_0_4`, `same_0_5`, `compressed_3` and ints `val_0`, `rank`.',
        subtopic="ocaml_union_find_rank_compress",
    ))

    # C-ml-eval-02 (bugfix): Broken path-compression re-pointing in union_find.ml
    _safe_add(eval_, errors, "w36_c_ml_uf_ev02", lambda: build_bugfix_row(
        task_id="w36_c_ml_uf_ev02",
        split="eval",
        track=TRACK_C_NAME,
        language="ocaml",
        oss_repo=repo_ev,
        oss_files=uf_oss,
        clean_workspace_files=uf_ws(r"""let () =
  let a = Union_find.create 1 in
  let b = Union_find.create 2 in
  let c = Union_find.create 3 in
  let d = Union_find.create 4 in
  Union_find.union a b;
  Union_find.union c d;
  Union_find.union a c;
  ignore (Union_find.get d);
  if not (Union_find.Private.is_compressed d) then (
    Printf.eprintf "FAIL node d not compressed after get\n";
    exit 1
  );
  if not (Union_find.same_class a d) then (
    Printf.eprintf "FAIL a and d not in same class\n";
    exit 1
  );
  print_endline "WAVE36_PASS"
"""),
        bug_file="union_find.ml",
        bug_old="    List.iter (fun t -> t.node <- inner_node) descendants;",
        bug_new="    ignore descendants;",
        run_config=uf_cfg,
        subtopic="ocaml_union_find_compression_bugfix",
    ))


# ===========================================================================
# SWI-PROLOG (7 train + 2 eval):
#   Train 1: diplat-dev/prolog-dpll-sat-solver (MIT) — DPLL SAT solver (unit prop + pure literals)
#   Train 2: Maher-Amara/graph-coloring-prolog (MIT) — Map/graph coloring solver
#   Eval:    JensNevens/Prolog-Scheduling-Problem (MIT) — Exam scheduling constraints
# ===========================================================================

def _build_prolog_track_c(
    train: list[dict[str, Any]],
    eval_: list[dict[str, Any]],
    errors: list[dict[str, str]],
) -> None:
    # --- Train Repo 1: diplat-dev/prolog-dpll-sat-solver (MIT) ---
    repo1 = "diplat-dev/prolog-dpll-sat-solver"
    sat_simp = read_repo_file("prolog", repo1, "src/sat_simplify.pl")
    dpll_pl = read_repo_file("prolog", repo1, "src/dpll_solver.pl")
    dpll_oss = ["src/sat_simplify.pl", "src/dpll_solver.pl"]
    dpll_cfg = {"entry": "driver.pl", "goal": "main"}

    def dpll_ws(driver_pl: str) -> dict[str, str]:
        return {
            "sat_simplify.pl": sat_simp,
            "dpll_solver.pl": dpll_pl,
            "driver.pl": driver_pl,
        }

    # C-pl-01 (exec): DPLL SAT solver on unit-propagation chain & pigeonhole UNSAT
    _safe_add(train, errors, "w36_c_pl_dpll_01", lambda: build_exec_row(
        task_id="w36_c_pl_dpll_01",
        split="train",
        track=TRACK_C_NAME,
        language="prolog",
        oss_repo=repo1,
        oss_files=dpll_oss,
        workspace_files=dpll_ws(r"""?- use_module(dpll_solver).

main :-
    SatF = [[1], [-1, 2], [-2, 3], [-3, 4], [-4, -5], [2, 5]],
    solve_cnf(5, SatF, sat(Assign)),
    member(1-V1, Assign),
    member(4-V4, Assign),
    member(5-V5, Assign),
    UnsatF = [[1, 2], [-1, 2], [1, -2], [-1, -2]],
    solve_cnf(2, UnsatF, ResU),
    (ResU == unsat -> IsUnsat = true ; IsUnsat = false),
    format('{"v1":~w,"v4":~w,"v5":~w,"unsat_ok":~w}~n', [V1, V4, V5, IsUnsat]).
"""),
        run_config=dpll_cfg,
        schema_description='JSON object with boolean keys `v1`, `v4`, `v5`, `unsat_ok`.',
        subtopic="prolog_dpll_unit_and_unsat",
    ))

    # C-pl-02 (exec): DPLL pure-literal simplification & branching on 3-SAT formula
    _safe_add(train, errors, "w36_c_pl_dpll_02", lambda: build_exec_row(
        task_id="w36_c_pl_dpll_02",
        split="train",
        track=TRACK_C_NAME,
        language="prolog",
        oss_repo=repo1,
        oss_files=dpll_oss,
        workspace_files=dpll_ws(r"""?- use_module(dpll_solver).
?- use_module(sat_simplify).

eval_clause([Lit | _], Assign) :-
    ( Lit > 0 -> member(Lit-true, Assign)
    ; Var is -Lit, member(Var-false, Assign)
    ), !.
eval_clause([_ | Rest], Assign) :-
    eval_clause(Rest, Assign).

main :-
    F = [[1, 2, 3], [-1, 2], [-2, 3], [-3, 1], [-1, -2, -3, 4]],
    simplify_formula(F, [], SimpF, SimpA, Status),
    length(SimpF, NSimp),
    length(SimpA, NPure),
    solve_cnf(4, F, sat(Assign)),
    ( forall(member(C, F), eval_clause(C, Assign)) -> Valid = true ; Valid = false ),
    member(4-V4, Assign),
    format('{"simp_status":"~w","simp_clauses":~d,"pure_assigned":~d,"v4":~w,"model_valid":~w}~n',
           [Status, NSimp, NPure, V4, Valid]).
"""),
        run_config=dpll_cfg,
        schema_description='JSON object with `simp_status` (str), `simp_clauses` (int), `pure_assigned` (int), `v4` (bool), `model_valid` (bool).',
        subtopic="prolog_dpll_pure_literals_and_3sat",
    ))

    # C-pl-03 (bugfix): Broken opposite-literal removal in reduce_formula in sat_simplify.pl
    _safe_add(train, errors, "w36_c_pl_dpll_bf01", lambda: build_bugfix_row(
        task_id="w36_c_pl_dpll_bf01",
        split="train",
        track=TRACK_C_NAME,
        language="prolog",
        oss_repo=repo1,
        oss_files=dpll_oss,
        clean_workspace_files=dpll_ws(r"""?- use_module(dpll_solver).

main :-
    Unsat = [[1], [-1, 2], [-2]],
    solve_cnf(2, Unsat, Res1),
    Sat = [[1], [-1, 2], [-2, 3]],
    solve_cnf(3, Sat, Res2),
    ( Res1 == unsat, Res2 = sat(A), member(3-true, A) ->
        writeln('WAVE36_PASS')
    ;   format(user_error, 'FAIL Res1=~w Res2=~w~n', [Res1, Res2]),
        halt(1)
    ).
"""),
        bug_file="sat_simplify.pl",
        bug_old="reduce_formula(FormulaIn, Literal, FormulaOut, Status) :-\n    OppositeLiteral is -Literal,",
        bug_new="reduce_formula(FormulaIn, Literal, FormulaOut, Status) :-\n    OppositeLiteral is Literal,",
        run_config=dpll_cfg,
        subtopic="prolog_dpll_opposite_literal_bugfix",
    ))

    # C-pl-04 (bugfix): Broken negative-branch fallback in try_branch in dpll_solver.pl
    _safe_add(train, errors, "w36_c_pl_dpll_bf02", lambda: build_bugfix_row(
        task_id="w36_c_pl_dpll_bf02",
        split="train",
        track=TRACK_C_NAME,
        language="prolog",
        oss_repo=repo1,
        oss_files=dpll_oss,
        clean_workspace_files=dpll_ws(r"""?- use_module(dpll_solver).

main :-
    % Forces branching on 1=true (contradiction) and backtracking to 1=false
    F = [[-1, 2], [-1, -2], [1, 2], [-2, 3], [-3, 2]],
    solve_cnf(3, F, Res),
    ( Res = sat(A), member(1-false, A), member(2-true, A) ->
        writeln('WAVE36_PASS')
    ;   format(user_error, 'FAIL backtracking branch got ~w~n', [Res]),
        halt(1)
    ).
"""),
        bug_file="dpll_solver.pl",
        bug_old="    ;   NegativeVariable is -Variable,\n        branch_with_literal(NegativeVariable, Formula, Assignments, Result)",
        bug_new="    ;   NegativeVariable is Variable,\n        branch_with_literal(NegativeVariable, Formula, Assignments, Result)",
        run_config=dpll_cfg,
        subtopic="prolog_dpll_backtrack_branch_bugfix",
    ))

    # --- Train Repo 2: Maher-Amara/graph-coloring-prolog (MIT) ---
    repo2 = "Maher-Amara/graph-coloring-prolog"
    gc_pl = read_repo_file("prolog", repo2, "main.pl")
    gc_cfg = {"entry": "driver.pl", "goal": "main"}

    def gc_ws(driver_pl: str) -> dict[str, str]:
        return {"main.pl": gc_pl, "driver.pl": driver_pl}

    # C-pl-05 (exec): Count all valid 4-colorings of the 5-region planar graph & check preset colorings
    _safe_add(train, errors, "w36_c_pl_gcolor_01", lambda: build_exec_row(
        task_id="w36_c_pl_gcolor_01",
        split="train",
        track=TRACK_C_NAME,
        language="prolog",
        oss_repo=repo2,
        oss_files=["main.pl"],
        workspace_files=gc_ws(r"""?- consult('main.pl').

main :-
    findall(S, trouvercolorage([1,2,3,4,5], S), Sols),
    length(Sols, Total),
    (conflictColorageGraphe(c1) -> C1 = true ; C1 = false),
    (conflictColorageGraphe(c2) -> C2 = true ; C2 = false),
    (conflictColorageGraphe(c4) -> C4 = true ; C4 = false),
    format('{"total_4colorings":~d,"c1_conflict":~w,"c2_conflict":~w,"c4_conflict":~w}~n',
           [Total, C1, C2, C4]).
"""),
        run_config=gc_cfg,
        schema_description='JSON object with `total_4colorings` (int) and bools `c1_conflict`, `c2_conflict`, `c4_conflict`.',
        subtopic="prolog_graph_4coloring_count",
    ))

    # C-pl-06 (exec): Conflict edge listing and fixed-color partial-assignment completions
    _safe_add(train, errors, "w36_c_pl_gcolor_02", lambda: build_exec_row(
        task_id="w36_c_pl_gcolor_02",
        split="train",
        track=TRACK_C_NAME,
        language="prolog",
        oss_repo=repo2,
        oss_files=["main.pl"],
        workspace_files=gc_ws(r"""?- consult('main.pl').

main :-
    findall(X-Y, (conflictColorage(X, Y, c2), X < Y), C2Pairs),
    length(C2Pairs, NC2),
    findall(S, (trouvercolorage([1,2,3,4,5], S), member(couleur(1, bleu), S), member(couleur(2, rouge), S)), Fixed),
    length(Fixed, NFixed),
    format('{"c2_conflict_edges":~d,"fixed_1blue_2red_solutions":~d}~n', [NC2, NFixed]).
"""),
        run_config=gc_cfg,
        schema_description='JSON object with integer keys `c2_conflict_edges` and `fixed_1blue_2red_solutions`.',
        subtopic="prolog_graph_coloring_constraints",
    ))

    # C-pl-07 (bugfix): Broken symmetric adjacency rule in main.pl
    _safe_add(train, errors, "w36_c_pl_gcolor_bf01", lambda: build_bugfix_row(
        task_id="w36_c_pl_gcolor_bf01",
        split="train",
        track=TRACK_C_NAME,
        language="prolog",
        oss_repo=repo2,
        oss_files=["main.pl"],
        clean_workspace_files=gc_ws(r"""?- consult('main.pl').

main :-
    findall(S, trouvercolorage([5,4,3,2,1], S), Sols),
    length(Sols, Total),
    ( Total =:= 48 ->
        writeln('WAVE36_PASS')
    ;   format(user_error, 'FAIL expected 48 valid 4-colorings on reverse vertex order got ~d~n', [Total]),
        halt(1)
    ).
"""),
        bug_file="main.pl",
        bug_old="adjacent(X,Y):-adj(X,Y);adj(Y,X).",
        bug_new="adjacent(X,Y):-adj(X,Y).",
        run_config=gc_cfg,
        subtopic="prolog_graph_coloring_symmetry_bugfix",
    ))

    # --- Eval Repo: JensNevens/Prolog-Scheduling-Problem (MIT) ---
    repo_ev = "JensNevens/Prolog-Scheduling-Problem"
    sp_small = read_repo_file("prolog", repo_ev, "small_instance.pl")
    sp_utils = read_repo_file("prolog", repo_ev, "utils.pl")
    sp_valid = read_repo_file("prolog", repo_ev, "valid.pl")
    sp_oss = ["small_instance.pl", "utils.pl", "valid.pl"]
    sp_cfg = {"entry": "driver.pl", "goal": "main"}

    def sp_ws(driver_pl: str) -> dict[str, str]:
        return {
            "small_instance.pl": sp_small,
            "utils.pl": sp_utils,
            "valid.pl": sp_valid,
            "driver.pl": driver_pl,
        }

    # C-pl-eval-01 (exec): Exam scheduling preprocessing, student/teacher overlap detection & valid schedule search
    _safe_add(eval_, errors, "w36_c_pl_sched_ev01", lambda: build_exec_row(
        task_id="w36_c_pl_sched_ev01",
        split="eval",
        track=TRACK_C_NAME,
        language="prolog",
        oss_repo=repo_ev,
        oss_files=sp_oss,
        workspace_files=sp_ws(r"""?- use_module(small_instance).
?- use_module(utils).
?- use_module(valid).

main :-
    findall(EID, exam(EID, _), EIDs),
    do_preprocess(EIDs),
    findall(C1-C2, student_overlap(C1, C2), SOver),
    length(SOver, NSOver),
    once(is_valid(schedule(Events))),
    length(Events, NScheduled),
    ( conflict(event(e1, r1, 1, 9), [event(e2, r1, 1, 10)]) -> RoomConf = true ; RoomConf = false ),
    format('{"num_exams":~d,"student_overlap_pairs":~d,"scheduled_events":~d,"room_overlap_conflict":~w}~n',
           [NScheduled, NSOver, NScheduled, RoomConf]).
"""),
        run_config=sp_cfg,
        schema_description='JSON object with ints `num_exams`, `student_overlap_pairs`, `scheduled_events`, and bool `room_overlap_conflict`.',
        subtopic="prolog_exam_scheduling_constraints",
    ))

    # C-pl-eval-02 (bugfix): Broken exam room capacity check in valid.pl
    _safe_add(eval_, errors, "w36_c_pl_sched_ev02", lambda: build_bugfix_row(
        task_id="w36_c_pl_sched_ev02",
        split="eval",
        track=TRACK_C_NAME,
        language="prolog",
        oss_repo=repo_ev,
        oss_files=sp_oss,
        clean_workspace_files=sp_ws(r"""?- use_module(small_instance).
?- use_module(utils).
?- use_module(valid).

main :-
    ( once(is_valid(schedule(Events))) ->
        forall(member(event(EID, RID, _, _), Events), (
            has_exam(CID, EID),
            follows_course(CID, Students),
            length(Students, Size),
            capacity(RID, Cap),
            Cap >= Size
        )),
        writeln('WAVE36_PASS')
    ;   writeln(user_error, 'FAIL no valid schedule found'),
        halt(1)
    ).
"""),
        bug_file="valid.pl",
        bug_old="\tcapacity(RID,Capacity),\n\tCapacity >= Size,",
        bug_new="\tcapacity(RID,Capacity),\n\tCapacity < Size,",
        run_config=sp_cfg,
        subtopic="prolog_scheduling_capacity_bugfix",
    ))


# ===========================================================================
# ERLANG (7 train + 2 eval):
#   Train 1: aggelgian/erlang-algorithms (Apache-2.0) — Kruskal MST, Edmonds-Karp max-flow, Dijkstra
#   Train 2: wkhere/erl-heaps (BSD-2-Clause) — O(log n) priority heap with delete-by-value
#   Eval:    zjislong/pathfinding (Apache-2.0) — Grid A* + Jump-Point Search
# ===========================================================================

def _build_erlang_track_c(
    train: list[dict[str, Any]],
    eval_: list[dict[str, Any]],
    errors: list[dict[str, str]],
) -> None:
    # --- Train Repo 1: aggelgian/erlang-algorithms (Apache-2.0) ---
    repo1 = "aggelgian/erlang-algorithms"
    ea_graph = read_repo_file("erlang", repo1, "src/graph.erl")
    ea_glib = read_repo_file("erlang", repo1, "src/graph_lib.erl")
    ea_uf = read_repo_file("erlang", repo1, "src/union_find.erl")
    ea_krusk = read_repo_file("erlang", repo1, "src/kruskal.erl")
    ea_ek = read_repo_file("erlang", repo1, "src/edmonds_karp.erl")
    ea_bfs = read_repo_file("erlang", repo1, "src/bfs.erl")
    ea_dfs = read_repo_file("erlang", repo1, "src/dfs.erl")
    ea_krusk_oss = ["src/graph.erl", "src/union_find.erl", "src/kruskal.erl"]
    ea_ek_oss = ["src/graph.erl", "src/graph_lib.erl", "src/bfs.erl", "src/dfs.erl", "src/edmonds_karp.erl"]
    ea_krusk_cfg = {"compile_erls": ["graph.erl", "union_find.erl", "kruskal.erl"], "entry": "driver.escript"}
    ea_ek_cfg = {
        "compile_erls": ["graph.erl", "graph_lib.erl", "bfs.erl", "dfs.erl", "edmonds_karp.erl"],
        "entry": "driver.escript",
    }

    def ea_krusk_ws(escript: str) -> dict[str, str]:
        return {
            "graph.erl": ea_graph,
            "union_find.erl": ea_uf,
            "kruskal.erl": ea_krusk,
            "driver.escript": escript,
        }

    def ea_ek_ws(escript: str) -> dict[str, str]:
        return {
            "graph.erl": ea_graph,
            "graph_lib.erl": ea_glib,
            "bfs.erl": ea_bfs,
            "dfs.erl": ea_dfs,
            "edmonds_karp.erl": ea_ek,
            "driver.escript": escript,
        }

    # C-erl-01 (exec): Kruskal Minimum Spanning Tree on weighted undirected graph
    _safe_add(train, errors, "w36_c_erl_algos_01", lambda: build_exec_row(
        task_id="w36_c_erl_algos_01",
        split="train",
        track=TRACK_C_NAME,
        language="erlang",
        oss_repo=repo1,
        oss_files=ea_krusk_oss,
        workspace_files=ea_krusk_ws(r"""#!/usr/bin/env escript
main(_) ->
    true = code:add_patha("."),
    G = graph:empty(undirected),
    lists:foreach(fun(V) -> graph:add_vertex(G, V) end, [a, b, c, d, e, f]),
    Edges = [
        {a, b, 4}, {a, c, 2}, {b, c, 1}, {b, d, 5},
        {c, d, 8}, {c, e, 10}, {d, e, 2}, {d, f, 6}, {e, f, 3}
    ],
    lists:foreach(fun({U, V, W}) -> graph:add_edge(G, U, V, W) end, Edges),
    {Cost, MST} = kruskal:run(G),
    graph:del_graph(G),
    io:format("{\"mst_cost\":~p,\"mst_edges\":~p}~n", [Cost, length(MST)]).
"""),
        run_config=ea_krusk_cfg,
        schema_description='JSON object with integer keys `mst_cost` and `mst_edges`.',
        subtopic="erlang_kruskal_mst",
    ))

    # C-erl-02 (exec): Edmonds-Karp (BFS) vs Ford-Fulkerson (DFS) max-flow agreement
    _safe_add(train, errors, "w36_c_erl_algos_02", lambda: build_exec_row(
        task_id="w36_c_erl_algos_02",
        split="train",
        track=TRACK_C_NAME,
        language="erlang",
        oss_repo=repo1,
        oss_files=ea_ek_oss,
        workspace_files=ea_ek_ws(r"""#!/usr/bin/env escript
main(_) ->
    true = code:add_patha("."),
    G = graph:empty(directed),
    lists:foreach(fun(V) -> graph:add_vertex(G, V) end, [0, 1, 2, 3, 4, 5]),
    Edges = [
        {0, 1, 16}, {0, 2, 13}, {1, 2, 10},
        {1, 3, 12}, {3, 2, 9}, {2, 4, 14}, {4, 3, 7},
        {3, 5, 20}, {4, 5, 4}
    ],
    lists:foreach(fun({U, V, W}) -> graph:add_edge(G, U, V, W) end, Edges),
    {FlowBFS, _} = edmonds_karp:run(G, 0, 5, bfs),
    {FlowDFS, _} = edmonds_karp:run(G, 0, 5, dfs),
    graph:del_graph(G),
    io:format("{\"flow_bfs\":~p,\"flow_dfs\":~p,\"agree\":~p}~n",
              [FlowBFS, FlowDFS, FlowBFS =:= FlowDFS]).
"""),
        run_config=ea_ek_cfg,
        schema_description='JSON object with `flow_bfs` (int), `flow_dfs` (int), `agree` (bool).',
        subtopic="erlang_edmonds_karp_maxflow",
    ))

    # C-erl-03 (bugfix): Broken edge-weight sort order in kruskal.erl (max spanning tree instead of min)
    _safe_add(train, errors, "w36_c_erl_algos_bf01", lambda: build_bugfix_row(
        task_id="w36_c_erl_algos_bf01",
        split="train",
        track=TRACK_C_NAME,
        language="erlang",
        oss_repo=repo1,
        oss_files=ea_krusk_oss,
        clean_workspace_files=ea_krusk_ws(r"""#!/usr/bin/env escript
main(_) ->
    true = code:add_patha("."),
    G = graph:empty(undirected),
    lists:foreach(fun(V) -> graph:add_vertex(G, V) end, [1, 2, 3, 4]),
    lists:foreach(fun({U, V, W}) -> graph:add_edge(G, U, V, W) end,
                  [{1, 2, 1}, {2, 3, 2}, {3, 4, 3}, {1, 4, 10}, {1, 3, 9}]),
    {Cost, MST} = kruskal:run(G),
    graph:del_graph(G),
    case {Cost, length(MST)} of
        {6, 3} -> io:format("WAVE36_PASS~n");
        Other ->
            io:format(standard_error, "FAIL expected {6,3} got ~p~n", [Other]),
            halt(1)
    end.
"""),
        bug_file="kruskal.erl",
        bug_old="  SEs = lists:sort(fun({_E1, W1}, {_E2, W2}) -> W1 < W2 end, WEs),",
        bug_new="  SEs = lists:sort(fun({_E1, W1}, {_E2, W2}) -> W1 > W2 end, WEs),",
        run_config=ea_krusk_cfg,
        subtopic="erlang_kruskal_sort_order_bugfix",
    ))

    # C-erl-04 (bugfix): Broken cycle-check branch in kruskal.erl
    _safe_add(train, errors, "w36_c_erl_algos_bf02", lambda: build_bugfix_row(
        task_id="w36_c_erl_algos_bf02",
        split="train",
        track=TRACK_C_NAME,
        language="erlang",
        oss_repo=repo1,
        oss_files=ea_krusk_oss,
        clean_workspace_files=ea_krusk_ws(r"""#!/usr/bin/env escript
main(_) ->
    true = code:add_patha("."),
    G = graph:empty(undirected),
    lists:foreach(fun(V) -> graph:add_vertex(G, V) end, [a, b, c, d]),
    lists:foreach(fun({U, V, W}) -> graph:add_edge(G, U, V, W) end,
                  [{a, b, 1}, {b, c, 2}, {a, c, 3}, {c, d, 4}]),
    {Cost, MST} = kruskal:run(G),
    graph:del_graph(G),
    case {Cost, length(MST)} of
        {7, 3} -> io:format("WAVE36_PASS~n");
        Other ->
            io:format(standard_error, "FAIL expected {7,3} got ~p~n", [Other]),
            halt(1)
    end.
"""),
        bug_file="kruskal.erl",
        bug_old="  case result_size(Res) < N-1 of",
        bug_new="  case result_size(Res) < N-2 of",
        run_config=ea_krusk_cfg,
        subtopic="erlang_kruskal_edge_limit_bugfix",
    ))

    # --- Train Repo 2: wkhere/erl-heaps (BSD-2-Clause) ---
    repo2 = "wkhere/erl-heaps"
    heaps_erl = read_repo_file("erlang", repo2, "src/heaps.erl")
    heaps_cfg = {"compile_erls": ["heaps.erl"], "entry": "driver.escript"}

    def heaps_ws(escript: str) -> dict[str, str]:
        return {"heaps.erl": heaps_erl, "driver.escript": escript}

    # C-erl-05 (exec): Priority heap add, O(log n) delete_by_value decrease-key, and sorted extraction
    _safe_add(train, errors, "w36_c_erl_heaps_01", lambda: build_exec_row(
        task_id="w36_c_erl_heaps_01",
        split="train",
        track=TRACK_C_NAME,
        language="erlang",
        oss_repo=repo2,
        oss_files=["src/heaps.erl"],
        workspace_files=heaps_ws(r"""#!/usr/bin/env escript
drain(H, Acc) ->
    case heaps:is_empty(H) of
        true -> lists:reverse(Acc);
        false ->
            {P, V, H1} = heaps:take_min(H),
            drain(H1, [{P, V}|Acc])
    end.

main(_) ->
    true = code:add_patha("."),
    H0 = heaps:new(),
    H1 = heaps:add(10, a, H0),
    H2 = heaps:add(5, b, H1),
    H3 = heaps:add(20, c, H2),
    H4 = heaps:add(8, d, H3),
    %% Decrease-key for c: 20 -> 3
    H5 = heaps:delete_by_value(c, H4),
    H6 = heaps:add(3, c, H5),
    Ord = drain(H6, []),
    Pris = [P || {P, _} <- Ord],
    Vals = [atom_to_list(V) || {_, V} <- Ord],
    io:format("{\"priorities\":~p,\"order\":[~s]}~n",
              [Pris, string:join(["\"" ++ V ++ "\"" || V <- Vals], ",")]).
"""),
        run_config=heaps_cfg,
        schema_description='JSON object with `priorities` (list of 4 ints) and `order` (list of 4 strings).',
        subtopic="erlang_heap_decrease_key",
    ))

    # C-erl-06 (exec): Dijkstra shortest path built atop `heaps` with decrease-key relaxation
    _safe_add(train, errors, "w36_c_erl_heaps_02", lambda: build_exec_row(
        task_id="w36_c_erl_heaps_02",
        split="train",
        track=TRACK_C_NAME,
        language="erlang",
        oss_repo=repo2,
        oss_files=["src/heaps.erl"],
        workspace_files=heaps_ws(r"""#!/usr/bin/env escript
dijk(Heap, Dist, Adj) ->
    case heaps:is_empty(Heap) of
        true -> Dist;
        false ->
            {D, U, Heap1} = heaps:take_min(Heap),
            Nbrs = maps:get(U, Adj, []),
            {Heap2, Dist2} = lists:foldl(fun({V, W}, {HAcc, DAcc}) ->
                ND = D + W,
                case maps:find(V, DAcc) of
                    {ok, Old} when ND >= Old -> {HAcc, DAcc};
                    _ ->
                        HDel = case heaps:contains_value(V, HAcc) of
                            true -> heaps:delete_by_value(V, HAcc);
                            false -> HAcc
                        end,
                        {heaps:add(ND, V, HDel), maps:put(V, ND, DAcc)}
                end
            end, {Heap1, Dist}, Nbrs),
            dijk(Heap2, Dist2, Adj)
    end.

main(_) ->
    true = code:add_patha("."),
    Adj = #{s => [{a, 7}, {b, 2}], b => [{a, 3}, {c, 8}], a => [{c, 1}, {t, 9}], c => [{t, 2}], t => []},
    D = dijk(heaps:add(0, s, heaps:new()), #{s => 0}, Adj),
    io:format("{\"dist_a\":~p,\"dist_c\":~p,\"dist_t\":~p}~n",
              [maps:get(a, D), maps:get(c, D), maps:get(t, D)]).
"""),
        run_config=heaps_cfg,
        schema_description='JSON object with integer keys `dist_a`, `dist_c`, `dist_t`.',
        subtopic="erlang_heap_dijkstra_driver",
    ))

    # C-erl-07 (bugfix): Broken reverse-dict cleanup in take_min in heaps.erl
    _safe_add(train, errors, "w36_c_erl_heaps_bf01", lambda: build_bugfix_row(
        task_id="w36_c_erl_heaps_bf01",
        split="train",
        track=TRACK_C_NAME,
        language="erlang",
        oss_repo=repo2,
        oss_files=["src/heaps.erl"],
        clean_workspace_files=heaps_ws(r"""#!/usr/bin/env escript
main(_) ->
    true = code:add_patha("."),
    H1 = heaps:add(5, x, heaps:new()),
    H2 = heaps:add(2, y, H1),
    {2, y, H3} = heaps:take_min(H2),
    case heaps:contains_value(y, H3) of
        false ->
            H4 = heaps:add(1, y, H3),
            {1, y, _} = heaps:take_min(H4),
            io:format("WAVE36_PASS~n");
        true ->
            io:format(standard_error, "FAIL popped element y still in contains_value~n", []),
            halt(1)
    end.
"""),
        bug_file="heaps.erl",
        bug_old="    {Pri, Val, {T1, r_delete(Val, R0)}}.",
        bug_new="    {Pri, Val, {T1, R0}}.",
        run_config=heaps_cfg,
        subtopic="erlang_heap_takemin_dict_bugfix",
    ))

    # --- Eval Repo: zjislong/pathfinding (Apache-2.0) ---
    repo_ev = "zjislong/pathfinding"
    pf_astar = read_repo_file("erlang", repo_ev, "src/astar.erl")
    pf_jps = read_repo_file("erlang", repo_ev, "src/jps.erl")
    epf_oss = ["src/astar.erl", "src/jps.erl"]
    epf_cfg = {"compile_erls": ["grid_map.erl", "jps.erl", "astar.erl"], "entry": "driver.escript"}

    grid_map_erl = r"""-module(grid_map).
-export([is/2]).
is(bar, {X, Y}) when X < 0; Y < 0; X >= 8; Y >= 8 -> true;
is(bar, {3, 0}) -> true;
is(bar, {3, 1}) -> true;
is(bar, {3, 2}) -> true;
is(bar, {3, 3}) -> true;
is(bar, {3, 4}) -> true;
is(bar, _) -> false.
"""

    def epf_ws(escript: str) -> dict[str, str]:
        return {
            "grid_map.erl": grid_map_erl,
            "jps.erl": pf_jps,
            "astar.erl": pf_astar,
            "driver.escript": escript,
        }

    # C-erl-eval-01 (exec): JPS jump-table generation + A* obstacle avoidance pathfinding
    _safe_add(eval_, errors, "w36_c_erl_astar_ev01", lambda: build_exec_row(
        task_id="w36_c_erl_astar_ev01",
        split="eval",
        track=TRACK_C_NAME,
        language="erlang",
        oss_repo=repo_ev,
        oss_files=epf_oss,
        workspace_files=epf_ws(r"""#!/usr/bin/env escript
main(_) ->
    true = code:add_patha("."),
    ok = filelib:ensure_dir("./data/"),
    jps:make(grid_map, 8, 8),
    {ok, grid_map_jps} = compile:file("./data/grid_map_jps.erl", [{outdir, "."}]),
    Path = astar:search({0, 0}, {6, 1}, grid_map, grid_map_jps),
    First = hd(Path),
    Last = lists:last(Path),
    ClearsWall = not lists:any(fun(P) -> grid_map:is(bar, P) end, Path),
    io:format("{\"found\":~p,\"waypoints\":~p,\"start_ok\":~p,\"goal_ok\":~p,\"clears_wall\":~p}~n",
              [is_list(Path), length(Path), First =:= {0, 0}, Last =:= {6, 1}, ClearsWall]).
"""),
        run_config=epf_cfg,
        schema_description='JSON object with `found` (bool), `waypoints` (int), `start_ok` (bool), `goal_ok` (bool), `clears_wall` (bool).',
        subtopic="erlang_astar_jps_grid",
    ))

    # C-erl-eval-02 (bugfix): Broken wall-obstacle filter in push_neighbors in astar.erl
    _safe_add(eval_, errors, "w36_c_erl_astar_ev02", lambda: build_bugfix_row(
        task_id="w36_c_erl_astar_ev02",
        split="eval",
        track=TRACK_C_NAME,
        language="erlang",
        oss_repo=repo_ev,
        oss_files=epf_oss,
        clean_workspace_files=epf_ws(r"""#!/usr/bin/env escript
main(_) ->
    true = code:add_patha("."),
    ok = filelib:ensure_dir("./data/"),
    jps:make(grid_map, 8, 8),
    {ok, grid_map_jps} = compile:file("./data/grid_map_jps.erl", [{outdir, "."}]),
    Path = astar:search({0, 0}, {6, 1}, grid_map, grid_map_jps),
    ClearsWall = is_list(Path) andalso (not lists:any(fun(P) -> grid_map:is(bar, P) end, Path)),
    case ClearsWall andalso hd(Path) =:= {0, 0} andalso lists:last(Path) =:= {6, 1} of
        true -> io:format("WAVE36_PASS~n");
        false ->
            io:format(standard_error, "FAIL invalid/wall-crossing path: ~p~n", [Path]),
            halt(1)
    end.
"""),
        bug_file="astar.erl",
        bug_old="    case not MapMod:is(bar, {X, Y}) andalso not is_closed(X, Y, ClosedDict) of",
        bug_new="    case MapMod:is(bar, {X, Y}) andalso not is_closed(X, Y, ClosedDict) of",
        run_config=epf_cfg,
        subtopic="erlang_astar_obstacle_guard_bugfix",
    ))


def build_track_c_rows() -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, str]]]:
    train: list[dict[str, Any]] = []
    eval_: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    for fn in (
        _build_cpp_track_c,
        _build_rust_track_c,
        _build_go_track_c,
        _build_python_track_c,
        _build_ts_track_c,
        _build_ocaml_track_c,
        _build_prolog_track_c,
        _build_erlang_track_c,
    ):
        fn(train, eval_, errors)
    return train, eval_, errors
