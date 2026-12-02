#!/usr/bin/env python3
"""Track C specs for Wave 37 (`wave37-crdt-consensus-merkle`):
Real-OSS Distributed Consensus (Raft), CRDTs, Vector/Hybrid Logical Clocks,
Consistent Hashing & Merkle Trees across 6 languages
(Go, Rust, Erlang, OCaml, Python, TypeScript) — 56 train / 12 eval = 68 rows
across 18 strictly disjoint permissive OSS repos (12 train + 6 eval).
"""

from __future__ import annotations

from typing import Any

from wave37_storage_databases_crdt import (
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
# Go (10 train + 2 eval):
#   Train 1: arriqaaq/merkletree (MIT) — RFC 6962 Merkle Tree, Audit Path & Consistency Proof
#   Train 2: stathat/consistent (MIT) — Consistent Hashing Ring (CRC32/FNV, GetTwo/GetN)
#   Eval:    serialx/hashring (MIT) — Weighted Consistent HashRing
# ===========================================================================

def _build_go_track_c(
    train: list[dict[str, Any]],
    eval_: list[dict[str, Any]],
    errors: list[dict[str, str]],
) -> None:
    # --- Train Repo 1: arriqaaq/merkletree (MIT) ---
    repo1 = "arriqaaq/merkletree"
    mt_go = read_repo_file("go", repo1, "tree.go")

    def mt_ws(main_go: str) -> dict[str, str]:
        return {
            "go.mod": "module wave37mt\n\ngo 1.24\n",
            "merkletree/tree.go": mt_go,
            "main.go": main_go,
        }

    mt_cfg = {"go_pkg": ".", "entry": "main.go"}

    # C-go-01 (exec): RFC 6962 Merkle Tree Hash & Audit Path verification across 7 leaves
    _safe_add(train, errors, "w37_c_go_merkle_01", lambda: build_exec_row(
        task_id="w37_c_go_merkle_01",
        split="train",
        track=TRACK_C_NAME,
        language="go",
        oss_repo=repo1,
        oss_files=["tree.go"],
        workspace_files=mt_ws(r"""package main

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"

	"wave37mt/merkletree"
)

func verifyPath(leaf []byte, idx, n uint64, path merkletree.Path, root [32]byte) bool {
	h := sha256.Sum256(append([]byte{merkletree.LeafPrefix}, leaf...))
	fn, sn := idx, n-1
	for _, sib := range path {
		var buf []byte
		buf = append(buf, merkletree.NodePrefix)
		if (fn&1) == 1 || fn == sn {
			buf = append(buf, sib[:]...)
			buf = append(buf, h[:]...)
			for fn > 0 && (fn&1) == 0 {
				fn >>= 1
				sn >>= 1
			}
		} else {
			buf = append(buf, h[:]...)
			buf = append(buf, sib[:]...)
		}
		h = sha256.Sum256(buf)
		fn >>= 1
		sn >>= 1
	}
	return h == root
}

func main() {
	entries := [][]byte{
		[]byte("tx0"), []byte("tx1"), []byte("tx2"), []byte("tx3"),
		[]byte("tx4"), []byte("tx5"), []byte("tx6"),
	}
	tr := merkletree.NewTree(entries)
	root := tr.Hash()
	allValid := true
	pathLens := make([]int, len(entries))
	for i := range entries {
		p := tr.Path(uint64(i))
		pathLens[i] = len(p)
		if !verifyPath(entries[i], uint64(i), uint64(len(entries)), p, root) {
			allValid = false
		}
	}
	tamperValid := verifyPath([]byte("tx3_tampered"), 3, uint64(len(entries)), tr.Path(3), root)
	out := map[string]any{
		"root_prefix":  hex.EncodeToString(root[:])[:16],
		"all_valid":    allValid,
		"tamper_valid": tamperValid,
		"path_lens":    pathLens,
	}
	b, _ := json.Marshal(out)
	fmt.Println(string(b))
}
"""),
        run_config=mt_cfg,
        schema_description="JSON object with `root_prefix` (string), `all_valid` (bool), `tamper_valid` (bool), `path_lens` (list of ints).",
        subtopic="go_rfc6962_merkle_audit_path",
    ))

    # C-go-02 (exec): RFC 6962 Merkle consistency proofs & empty/singleton edge cases
    _safe_add(train, errors, "w37_c_go_merkle_02", lambda: build_exec_row(
        task_id="w37_c_go_merkle_02",
        split="train",
        track=TRACK_C_NAME,
        language="go",
        oss_repo=repo1,
        oss_files=["tree.go"],
        workspace_files=mt_ws(r"""package main

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"

	"wave37mt/merkletree"
)

func main() {
	emptyRoot := merkletree.NewTree(nil).Hash()
	emptyExpected := sha256.Sum256(nil)
	single := merkletree.NewTree([][]byte{[]byte("genesis")})
	singlePathLen := len(single.Path(0))

	entries := [][]byte{
		[]byte("a"), []byte("b"), []byte("c"), []byte("d"),
		[]byte("e"), []byte("f"), []byte("g"),
	}
	t7 := merkletree.NewTree(entries)
	p3 := t7.Proof(3)
	p4 := t7.Proof(4)
	p6 := t7.Proof(6)
	p0 := t7.Proof(0)
	t4 := merkletree.NewTree(entries[:4])
	h4 := t4.Hash()
	// For m=4 (power of two), first element of Proof(4) in 7-leaf tree is MTH(D[4:7])
	tRight := merkletree.NewTree(entries[4:])
	out := map[string]any{
		"empty_matches_sha256_nil": emptyRoot == emptyExpected,
		"single_path_len":          singlePathLen,
		"proof3_len":               len(p3),
		"proof4_len":               len(p4),
		"proof6_len":               len(p6),
		"proof0_nil":               p0 == nil,
		"proof4_matches_right":     len(p4) == 1 && p4[0] == tRight.Hash(),
		"t4_prefix":                hex.EncodeToString(h4[:])[:12],
	}
	b, _ := json.Marshal(out)
	fmt.Println(string(b))
}
"""),
        run_config=mt_cfg,
        schema_description="JSON object with `empty_matches_sha256_nil` (bool), `single_path_len` (int), `proof3_len` (int), `proof4_len` (int), `proof6_len` (int), `proof0_nil` (bool), `proof4_matches_right` (bool), `t4_prefix` (string).",
        subtopic="go_rfc6962_merkle_consistency_proof",
    ))

    # C-go-03 (exec): Domain separation between leaf (0x00) and interior node (0x01)
    _safe_add(train, errors, "w37_c_go_merkle_03", lambda: build_exec_row(
        task_id="w37_c_go_merkle_03",
        split="train",
        track=TRACK_C_NAME,
        language="go",
        oss_repo=repo1,
        oss_files=["tree.go"],
        workspace_files=mt_ws(r"""package main

import (
	"encoding/hex"
	"encoding/json"
	"fmt"

	"wave37mt/merkletree"
)

func main() {
	t2 := merkletree.NewTree([][]byte{[]byte("left"), []byte("right")})
	h2 := t2.Hash()
	hL := merkletree.NewTree([][]byte{[]byte("left")}).Hash()
	hR := merkletree.NewTree([][]byte{[]byte("right")}).Hash()
	// Attempt second-preimage forgery by passing hL||hR as a single leaf
	forged := append(append([]byte{}, hL[:]...), hR[:]...)
	tForge := merkletree.NewTree([][]byte{forged})
	tSwapped := merkletree.NewTree([][]byte{[]byte("right"), []byte("left")})
	out := map[string]any{
		"t2_prefix":        hex.EncodeToString(h2[:])[:16],
		"domain_separated": h2 != tForge.Hash(),
		"order_sensitive":  h2 != tSwapped.Hash(),
		"p0_is_hR":         len(t2.Path(0)) == 1 && t2.Path(0)[0] == hR,
		"p1_is_hL":         len(t2.Path(1)) == 1 && t2.Path(1)[0] == hL,
	}
	b, _ := json.Marshal(out)
	fmt.Println(string(b))
}
"""),
        run_config=mt_cfg,
        schema_description="JSON object with `t2_prefix` (string), `domain_separated` (bool), `order_sensitive` (bool), `p0_is_hR` (bool), `p1_is_hL` (bool).",
        subtopic="go_rfc6962_domain_separation",
    ))

    # C-go-04 (bugfix): Missing domain separation prefix (NodePrefix == LeafPrefix) in tree.go
    _safe_add(train, errors, "w37_c_go_merkle_04", lambda: build_bugfix_row(
        task_id="w37_c_go_merkle_04",
        split="train",
        track=TRACK_C_NAME,
        language="go",
        oss_repo=repo1,
        oss_files=["tree.go"],
        clean_workspace_files=mt_ws(r"""package main

import (
	"fmt"
	"os"

	"wave37mt/merkletree"
)

func main() {
	hL := merkletree.NewTree([][]byte{[]byte("A")}).Hash()
	hR := merkletree.NewTree([][]byte{[]byte("B")}).Hash()
	t2 := merkletree.NewTree([][]byte{[]byte("A"), []byte("B")})
	forged := append(append([]byte{}, hL[:]...), hR[:]...)
	tForge := merkletree.NewTree([][]byte{forged})
	if t2.Hash() == tForge.Hash() {
		fmt.Fprintf(os.Stderr, "FAIL second-preimage collision: NodePrefix == LeafPrefix\n")
		os.Exit(1)
	}
	fmt.Println("WAVE37_PASS")
}
"""),
        bug_file="merkletree/tree.go",
        bug_old="LeafPrefix = byte(0)\n\tNodePrefix = byte(1)",
        bug_new="LeafPrefix = byte(0)\n\tNodePrefix = byte(0)",
        run_config=mt_cfg,
        subtopic="go_rfc6962_domain_prefix_bug",
    ))

    # C-go-05 (bugfix): Corrupted audit path sibling branch in tree.go
    _safe_add(train, errors, "w37_c_go_merkle_05", lambda: build_bugfix_row(
        task_id="w37_c_go_merkle_05",
        split="train",
        track=TRACK_C_NAME,
        language="go",
        oss_repo=repo1,
        oss_files=["tree.go"],
        clean_workspace_files=mt_ws(r"""package main

import (
	"fmt"
	"os"

	"wave37mt/merkletree"
)

func main() {
	entries := [][]byte{[]byte("d0"), []byte("d1"), []byte("d2"), []byte("d3")}
	tr := merkletree.NewTree(entries)
	hRight := merkletree.NewTree(entries[2:]).Hash()
	hLeft := merkletree.NewTree(entries[:2]).Hash()
	p0 := tr.Path(0)
	p3 := tr.Path(3)
	if len(p0) != 2 || p0[1] != hRight || len(p3) != 2 || p3[1] != hLeft {
		fmt.Fprintf(os.Stderr, "FAIL audit path sibling hashes mismatched\n")
		os.Exit(1)
	}
	fmt.Println("WAVE37_PASS")
}
"""),
        bug_file="merkletree/tree.go",
        bug_old="if m < k {\n\t\tp = append(p, t.path(m, D[0:k])...)\n\t\tp = append(p, t.hash(D[k:n]))\n\t} else {\n\t\tp = append(p, t.path(m-k, D[k:n])...)\n\t\tp = append(p, t.hash(D[0:k]))\n\t}",
        bug_new="if m < k {\n\t\tp = append(p, t.path(m, D[0:k])...)\n\t\tp = append(p, t.hash(D[0:k]))\n\t} else {\n\t\tp = append(p, t.path(m-k, D[k:n])...)\n\t\tp = append(p, t.hash(D[k:n]))\n\t}",
        run_config=mt_cfg,
        subtopic="go_rfc6962_audit_sibling_bug",
    ))

    # --- Train Repo 2: stathat/consistent (MIT) ---
    repo2 = "stathat/consistent"
    cons_go = read_repo_file("go", repo2, "consistent.go")

    def cons_ws(main_go: str) -> dict[str, str]:
        return {
            "go.mod": "module wave37cons\n\ngo 1.24\n",
            "consistent/consistent.go": cons_go,
            "main.go": main_go,
        }

    cons_cfg = {"go_pkg": ".", "entry": "main.go"}

    # C-go-06 (exec): Consistent ring Add/Remove/Get + minimal key disruption on node addition
    _safe_add(train, errors, "w37_c_go_cons_01", lambda: build_exec_row(
        task_id="w37_c_go_cons_01",
        split="train",
        track=TRACK_C_NAME,
        language="go",
        oss_repo=repo2,
        oss_files=["consistent.go"],
        workspace_files=cons_ws(r"""package main

import (
	"encoding/json"
	"fmt"

	"wave37cons/consistent"
)

func main() {
	c := consistent.New()
	c.NumberOfReplicas = 32
	for _, n := range []string{"node-a", "node-b", "node-c"} {
		c.Add(n)
	}
	before := make([]string, 200)
	for i := 0; i < 200; i++ {
		before[i], _ = c.Get(fmt.Sprintf("key-%03d", i))
	}
	c.Add("node-d")
	moved := 0
	movedToNew := 0
	for i := 0; i < 200; i++ {
		after, _ := c.Get(fmt.Sprintf("key-%03d", i))
		if after != before[i] {
			moved++
			if after == "node-d" {
				movedToNew++
			}
		}
	}
	out := map[string]any{
		"members":          len(c.Members()),
		"moved":            moved,
		"all_moved_to_new": moved == movedToNew && moved > 0,
		"k0_after":         func() string { v, _ := c.Get("key-000"); return v }(),
		"k50_after":        func() string { v, _ := c.Get("key-050"); return v }(),
	}
	b, _ := json.Marshal(out)
	fmt.Println(string(b))
}
"""),
        run_config=cons_cfg,
        schema_description="JSON object with `members` (int), `moved` (int), `all_moved_to_new` (bool), `k0_after` (string), `k50_after` (string).",
        subtopic="go_consistent_minimal_rebalance",
    ))

    # C-go-07 (exec): GetTwo / GetN distinct replica selection & Set membership replacement
    _safe_add(train, errors, "w37_c_go_cons_02", lambda: build_exec_row(
        task_id="w37_c_go_cons_02",
        split="train",
        track=TRACK_C_NAME,
        language="go",
        oss_repo=repo2,
        oss_files=["consistent.go"],
        workspace_files=cons_ws(r"""package main

import (
	"encoding/json"
	"fmt"
	"sort"

	"wave37cons/consistent"
)

func main() {
	c := consistent.New()
	c.UseFnv = true
	c.NumberOfReplicas = 20
	c.Set([]string{"s1", "s2", "s3", "s4"})
	a, b, _ := c.GetTwo("user:42")
	top3, _ := c.GetN("user:42", 3)
	c.Set([]string{"s2", "s4", "s5"})
	m := c.Members()
	sort.Strings(m)
	after, _ := c.Get("user:42")
	out := map[string]any{
		"two_distinct": a != b,
		"a":            a,
		"b":            b,
		"top3":         top3,
		"members":      m,
		"after_set":    after,
	}
	raw, _ := json.Marshal(out)
	fmt.Println(string(raw))
}
"""),
        run_config=cons_cfg,
        schema_description="JSON object with `two_distinct` (bool), `a` (string), `b` (string), `top3` (list of strings), `members` (list of strings), `after_set` (string).",
        subtopic="go_consistent_getn_and_set",
    ))

    # C-go-08 (exec): Empty circle error, Remove all, re-Add determinism
    _safe_add(train, errors, "w37_c_go_cons_03", lambda: build_exec_row(
        task_id="w37_c_go_cons_03",
        split="train",
        track=TRACK_C_NAME,
        language="go",
        oss_repo=repo2,
        oss_files=["consistent.go"],
        workspace_files=cons_ws(r"""package main

import (
	"encoding/json"
	"fmt"

	"wave37cons/consistent"
)

func main() {
	c := consistent.New()
	_, errEmpty := c.Get("alpha")
	c.Add("r1")
	c.Add("r2")
	v1, _ := c.Get("alpha")
	c.Remove("r1")
	v2, _ := c.Get("alpha")
	c.Remove("r2")
	_, errAfterRemove := c.Get("alpha")
	c.Add("r2")
	c.Add("r1")
	v3, _ := c.Get("alpha")
	out := map[string]any{
		"empty_err":       errEmpty == consistent.ErrEmptyCircle,
		"after_rm_err":    errAfterRemove == consistent.ErrEmptyCircle,
		"only_r2_val":     v2,
		"readd_identical": v1 == v3,
	}
	raw, _ := json.Marshal(out)
	fmt.Println(string(raw))
}
"""),
        run_config=cons_cfg,
        schema_description="JSON object with `empty_err` (bool), `after_rm_err` (bool), `only_r2_val` (string), `readd_identical` (bool).",
        subtopic="go_consistent_remove_and_determinism",
    ))

    # C-go-09 (bugfix): Corrupted ring wrap-around in search() in consistent.go
    _safe_add(train, errors, "w37_c_go_cons_04", lambda: build_bugfix_row(
        task_id="w37_c_go_cons_04",
        split="train",
        track=TRACK_C_NAME,
        language="go",
        oss_repo=repo2,
        oss_files=["consistent.go"],
        clean_workspace_files=cons_ws(r"""package main

import (
	"fmt"
	"os"

	"wave37cons/consistent"
)

func main() {
	c := consistent.New()
	c.NumberOfReplicas = 1
	c.Add("n1")
	c.Add("n2")
	// Test many keys so at least some hash past the largest ring point and must wrap around to index 0
	for i := 0; i < 100; i++ {
		n, err := c.Get(fmt.Sprintf("wrap-key-%d", i))
		if err != nil || (n != "n1" && n != "n2") {
			fmt.Fprintf(os.Stderr, "FAIL key %d -> %q err=%v\n", i, n, err)
			os.Exit(1)
		}
	}
	fmt.Println("WAVE37_PASS")
}
"""),
        bug_file="consistent/consistent.go",
        bug_old="if i >= len(c.sortedHashes) {\n\t\ti = 0\n\t}",
        bug_new="if i >= len(c.sortedHashes) {\n\t\ti = len(c.sortedHashes)\n\t}",
        run_config=cons_cfg,
        subtopic="go_consistent_wraparound_oob_bug",
    ))

    # C-go-10 (bugfix): Corrupted Remove leaving stale virtual nodes in circle in consistent.go
    _safe_add(train, errors, "w37_c_go_cons_05", lambda: build_bugfix_row(
        task_id="w37_c_go_cons_05",
        split="train",
        track=TRACK_C_NAME,
        language="go",
        oss_repo=repo2,
        oss_files=["consistent.go"],
        clean_workspace_files=cons_ws(r"""package main

import (
	"fmt"
	"os"

	"wave37cons/consistent"
)

func main() {
	c := consistent.New()
	c.Add("keep-a")
	c.Add("drop-b")
	c.Remove("drop-b")
	for i := 0; i < 100; i++ {
		n, err := c.Get(fmt.Sprintf("k-%d", i))
		if err != nil || n != "keep-a" {
			fmt.Fprintf(os.Stderr, "FAIL key %d routed to removed node %q\n", i, n)
			os.Exit(1)
		}
	}
	fmt.Println("WAVE37_PASS")
}
"""),
        bug_file="consistent/consistent.go",
        bug_old="for i := 0; i < c.NumberOfReplicas; i++ {\n\t\tdelete(c.circle, c.hashKey(c.eltKey(elt, i)))\n\t}",
        bug_new="for i := 0; i < c.NumberOfReplicas; i++ {\n\t\t_ = c.hashKey(c.eltKey(elt, i))\n\t}",
        run_config=cons_cfg,
        subtopic="go_consistent_remove_stale_vnodes_bug",
    ))

    # --- Eval Repo: serialx/hashring (MIT) ---
    repo_ev = "serialx/hashring"
    hr_files = ["hash.go", "hashring.go", "key.go"]
    hr_srcs = {f"hashring/{f}": read_repo_file("go", repo_ev, f) for f in hr_files}

    def hr_ws(main_go: str) -> dict[str, str]:
        return {
            "go.mod": "module wave37hr\n\ngo 1.24\n",
            **hr_srcs,
            "main.go": main_go,
        }

    hr_cfg = {"go_pkg": ".", "entry": "main.go"}

    # C-go-ev-01 (exec): Weighted HashRing GetNode, GetNodes distinct replicas, AddWeightedNode & RemoveNode
    _safe_add(eval_, errors, "w37_c_go_hashring_ev01", lambda: build_exec_row(
        task_id="w37_c_go_hashring_ev01",
        split="eval",
        track=TRACK_C_NAME,
        language="go",
        oss_repo=repo_ev,
        oss_files=hr_files,
        workspace_files=hr_ws(r"""package main

import (
	"encoding/json"
	"fmt"

	"wave37hr/hashring"
)

func main() {
	ring := hashring.NewWithWeights(map[string]int{
		"cache-1": 10,
		"cache-2": 30,
		"cache-3": 10,
	})
	counts := map[string]int{}
	for i := 0; i < 500; i++ {
		n, _ := ring.GetNode(fmt.Sprintf("obj:%d", i))
		counts[n]++
	}
	replicas, ok := ring.GetNodes("session:99", 2)
	ring2 := ring.RemoveNode("cache-2")
	afterRm, _ := ring2.GetNode("session:99")
	out := map[string]any{
		"size_before":     ring.Size(),
		"size_after":      ring2.Size(),
		"heavy_gets_most": counts["cache-2"] > counts["cache-1"] && counts["cache-2"] > counts["cache-3"],
		"replicas_ok":     ok && len(replicas) == 2 && replicas[0] != replicas[1],
		"replicas":        replicas,
		"after_rm":        afterRm,
	}
	b, _ := json.Marshal(out)
	fmt.Println(string(b))
}
"""),
        run_config=hr_cfg,
        schema_description="JSON object with `size_before` (int), `size_after` (int), `heavy_gets_most` (bool), `replicas_ok` (bool), `replicas` (list of strings), `after_rm` (string).",
        subtopic="go_weighted_hashring_replicas",
    ))

    # C-go-ev-02 (bugfix): Corrupted GetNodes deduplication allowing duplicate replicas in hashring.go
    _safe_add(eval_, errors, "w37_c_go_hashring_ev02", lambda: build_bugfix_row(
        task_id="w37_c_go_hashring_ev02",
        split="eval",
        track=TRACK_C_NAME,
        language="go",
        oss_repo=repo_ev,
        oss_files=hr_files,
        clean_workspace_files=hr_ws(r"""package main

import (
	"fmt"
	"os"

	"wave37hr/hashring"
)

func main() {
	ring := hashring.NewWithWeights(map[string]int{
		"n1": 25,
		"n2": 25,
		"n3": 25,
	})
	for i := 0; i < 40; i++ {
		nodes, ok := ring.GetNodes(fmt.Sprintf("k-%d", i), 3)
		if !ok || len(nodes) != 3 {
			fmt.Fprintf(os.Stderr, "FAIL GetNodes k-%d len=%d ok=%v\n", i, len(nodes), ok)
			os.Exit(1)
		}
		seen := map[string]bool{}
		for _, n := range nodes {
			if seen[n] {
				fmt.Fprintf(os.Stderr, "FAIL duplicate replica %q in %v\n", n, nodes)
				os.Exit(1)
			}
			seen[n] = true
		}
	}
	fmt.Println("WAVE37_PASS")
}
"""),
        bug_file="hashring/hashring.go",
        bug_old="if !returnedValues[val] {\n\t\t\treturnedValues[val] = true\n\t\t\tresultSlice = append(resultSlice, val)\n\t\t}",
        bug_new="if !returnedValues[val] {\n\t\t\tresultSlice = append(resultSlice, val)\n\t\t}",
        run_config=hr_cfg,
        subtopic="go_hashring_getnodes_dedup_bug",
    ))


# ===========================================================================
# Rust (10 train + 2 eval):
#   Train 1: kavirajk/clock (MIT) — Vector Clock & Dotted Version Vector
#   Train 2: compiledbyutkarsh/quorum (MIT) — Deterministic Raft Consensus Simulator
#   Eval:    kasapdev/rs-raftlite (MIT) — Deterministic Raft Cluster & Log Matching
# ===========================================================================

def _build_rust_track_c(
    train: list[dict[str, Any]],
    eval_: list[dict[str, Any]],
    errors: list[dict[str, str]],
) -> None:
    # --- Train Repo 1: kavirajk/clock (MIT) ---
    repo1 = "kavirajk/clock"
    clk_files = ["src/lib.rs", "src/vclock.rs", "src/dvv.rs"]
    clk_srcs = {f: read_repo_file("rust", repo1, f) for f in clk_files}

    def clk_ws(main_rs: str) -> dict[str, str]:
        return {**clk_srcs, "src/main.rs": main_rs}

    clk_cfg = {
        "entry": "src/main.rs",
        "rust_lib_entry": "src/lib.rs",
        "rust_lib_name": "clock",
        "rust_edition": "2021",
        "rust_lib_edition": "2018",
    }

    # C-rs-01 (exec): VectorClock causal happens-before vs concurrency detection
    _safe_add(train, errors, "w37_c_rs_clock_01", lambda: build_exec_row(
        task_id="w37_c_rs_clock_01",
        split="train",
        track=TRACK_C_NAME,
        language="rust",
        oss_repo=repo1,
        oss_files=clk_files,
        workspace_files=clk_ws(r"""use clock::VectorClock;

fn main() {
    let a = VectorClock::new().inc("n1").inc("n1").inc("n2");
    let b = VectorClock::new().inc("n1").inc("n1").inc("n2").inc("n3");
    let c = VectorClock::new().inc("n1").inc("n2").inc("n2");
    let eq = VectorClock::new().inc("n1").inc("n1").inc("n2");
    println!(
        "{{\"a_before_b\":{},\"b_before_a\":{},\"a_conc_b\":{},\"a_conc_c\":{},\"a_before_eq\":{},\"a_conc_eq\":{}}}",
        a.happened_before(&b), b.happened_before(&a), a.concurrent(&b),
        a.concurrent(&c), a.happened_before(&eq), a.concurrent(&eq)
    );
}
"""),
        run_config=clk_cfg,
        schema_description="JSON object with `a_before_b` (bool), `b_before_a` (bool), `a_conc_b` (bool), `a_conc_c` (bool), `a_before_eq` (bool), `a_conc_eq` (bool).",
        subtopic="rust_vclock_causal_order",
    ))

    # C-rs-02 (exec): VersionVector merge commutativity, associativity, idempotence & Dot descent
    _safe_add(train, errors, "w37_c_rs_clock_02", lambda: build_exec_row(
        task_id="w37_c_rs_clock_02",
        split="train",
        track=TRACK_C_NAME,
        language="rust",
        oss_repo=repo1,
        oss_files=clk_files,
        workspace_files=clk_ws(r"""use clock::{Dot, VersionVector};

fn main() {
    let v1 = VersionVector::new().inc("A").inc("A").inc("B");
    let v2 = VersionVector::new().inc("B").inc("B").inc("C");
    let m12 = v1.merge(&v2);
    let m21 = v2.merge(&v1);
    let idem = m12.merge(&m12);
    let d_a2 = m12.get_dot("A");
    let d_c1 = m12.get_dot("C");
    let d_c2 = VersionVector::new().inc("C").inc("C").get_dot("C");
    println!(
        "{{\"v1_conc_v2\":{},\"m12_desc_v1\":{},\"m12_desc_v2\":{},\"commute_eq\":{},\"idem_eq\":{},\"desc_a2\":{},\"desc_c1\":{},\"desc_c2\":{}}}",
        v1.concurrent(&v2), m12.descends(&v1), m12.descends(&v2),
        m12.descends(&m21) && m21.descends(&m12),
        m12.descends(&idem) && idem.descends(&m12),
        m12.descends_dot(&d_a2), m12.descends_dot(&d_c1), m12.descends_dot(&d_c2)
    );
}
"""),
        run_config=clk_cfg,
        schema_description="JSON object with `v1_conc_v2` (bool), `m12_desc_v1` (bool), `m12_desc_v2` (bool), `commute_eq` (bool), `idem_eq` (bool), `desc_a2` (bool), `desc_c1` (bool), `desc_c2` (bool).",
        subtopic="rust_dvv_semilattice_laws",
    ))

    # C-rs-03 (exec): Multi-replica 3-way VersionVector conflict resolution & Dot comparisons
    _safe_add(train, errors, "w37_c_rs_clock_03", lambda: build_exec_row(
        task_id="w37_c_rs_clock_03",
        split="train",
        track=TRACK_C_NAME,
        language="rust",
        oss_repo=repo1,
        oss_files=clk_files,
        workspace_files=clk_ws(r"""use clock::VersionVector;

fn main() {
    let base = VersionVector::new().inc("r1");
    let r2 = base.clone().inc("r2").inc("r2");
    let r3 = base.clone().inc("r3");
    let merged = r2.merge(&r3).inc("r1");
    let d1 = merged.get_dot("r1");
    let d2 = r2.get_dot("r2");
    let d3_base = base.get_dot("r1");
    println!(
        "{{\"r2_desc_base\":{},\"r3_desc_base\":{},\"r2_conc_r3\":{},\"merged_desc_both\":{},\"d1_desc_d3base\":{},\"d2_desc_merged\":{}}}",
        r2.descends(&base), r3.descends(&base), r2.concurrent(&r3),
        merged.descends(&r2) && merged.descends(&r3),
        d1.descends(&d3_base), d2.descends_vv(&merged)
    );
}
"""),
        run_config=clk_cfg,
        schema_description="JSON object with `r2_desc_base` (bool), `r3_desc_base` (bool), `r2_conc_r3` (bool), `merged_desc_both` (bool), `d1_desc_d3base` (bool), `d2_desc_merged` (bool).",
        subtopic="rust_dvv_dot_descent",
    ))

    # C-rs-04 (bugfix): Corrupted VersionVector::merge using min instead of max in src/dvv.rs
    _safe_add(train, errors, "w37_c_rs_clock_04", lambda: build_bugfix_row(
        task_id="w37_c_rs_clock_04",
        split="train",
        track=TRACK_C_NAME,
        language="rust",
        oss_repo=repo1,
        oss_files=clk_files,
        clean_workspace_files=clk_ws(r"""use clock::VersionVector;

fn main() {
    let v1 = VersionVector::new().inc("A").inc("A").inc("B");
    let v2 = VersionVector::new().inc("B").inc("B").inc("C");
    let m = v1.merge(&v2);
    if !m.descends(&v1) || !m.descends(&v2) {
        eprintln!("FAIL merge does not dominate inputs: {:?}", m);
        std::process::exit(1);
    }
    println!("WAVE37_PASS");
}
"""),
        bug_file="src/dvv.rs",
        bug_old="res.insert(k.to_string(), std::cmp::max(e1, e2));",
        bug_new="res.insert(k.to_string(), std::cmp::min(e1, e2));",
        run_config=clk_cfg,
        subtopic="rust_dvv_merge_min_bug",
    ))

    # C-rs-05 (bugfix): Corrupted VectorClock::happened_before strict-inequality check in src/vclock.rs
    _safe_add(train, errors, "w37_c_rs_clock_05", lambda: build_bugfix_row(
        task_id="w37_c_rs_clock_05",
        split="train",
        track=TRACK_C_NAME,
        language="rust",
        oss_repo=repo1,
        oss_files=clk_files,
        clean_workspace_files=clk_ws(r"""use clock::VectorClock;

fn main() {
    let v1 = VectorClock::new().inc("A").inc("B");
    let v2 = VectorClock::new().inc("A").inc("B");
    let v3 = VectorClock::new().inc("A").inc("B").inc("B");
    if v1.happened_before(&v2) || !v1.happened_before(&v3) || v3.happened_before(&v1) {
        eprintln!("FAIL happened_before broken on equal/strict pairs");
        std::process::exit(1);
    }
    println!("WAVE37_PASS");
}
"""),
        bug_file="src/vclock.rs",
        bug_old="        sc > 0\n    }",
        bug_new="        sc >= 0\n    }",
        run_config=clk_cfg,
        subtopic="rust_vclock_strict_before_bug",
    ))

    # --- Train Repo 2: compiledbyutkarsh/quorum (MIT) ---
    repo2 = "compiledbyutkarsh/quorum"
    qm_files = [
        "src/lib.rs",
        "src/log.rs",
        "src/message.rs",
        "src/node.rs",
        "src/sim.rs",
        "src/state.rs",
        "src/types.rs",
    ]
    qm_srcs = {f: read_repo_file("rust", repo2, f) for f in qm_files}

    def qm_ws(main_rs: str) -> dict[str, str]:
        return {**qm_srcs, "src/main.rs": main_rs}

    qm_cfg = {
        "entry": "src/main.rs",
        "rust_lib_entry": "src/lib.rs",
        "rust_lib_name": "quorum",
        "rust_edition": "2021",
        "rust_lib_edition": "2021",
    }

    # C-rs-06 (exec): 5-node Raft deterministic election & log replication to majority
    _safe_add(train, errors, "w37_c_rs_quorum_01", lambda: build_exec_row(
        task_id="w37_c_rs_quorum_01",
        split="train",
        track=TRACK_C_NAME,
        language="rust",
        oss_repo=repo2,
        oss_files=qm_files,
        workspace_files=qm_ws(r"""use quorum::node::Node;
use quorum::sim::Simulator;

fn main() {
    let mut sim = Simulator::new(42);
    let ids = [1u64, 2, 3, 4, 5];
    for &id in &ids {
        let peers: Vec<u64> = ids.iter().copied().filter(|&p| p != id).collect();
        sim.add_node(Node::new(id, peers, 10 + (id as u32)));
    }
    sim.run_ticks(50);
    let leader = sim.current_leader().unwrap();
    let idx1 = sim.nodes.get_mut(&leader).unwrap().propose(b"set a=1".to_vec()).unwrap();
    let idx2 = sim.nodes.get_mut(&leader).unwrap().propose(b"set b=2".to_vec()).unwrap();
    sim.run_ticks(30);
    let leaders = sim.nodes.values().filter(|n| n.state.role.is_leader()).count();
    let committed_all = sim.nodes.values().filter(|n| n.committed.len() == 2).count();
    let term = sim.nodes[&leader].state.current_term;
    println!(
        "{{\"leader\":{},\"leaders\":{},\"term\":{},\"idx1\":{},\"idx2\":{},\"committed_all\":{}}}",
        leader, leaders, term, idx1, idx2, committed_all
    );
}
"""),
        run_config=qm_cfg,
        schema_description="JSON object with `leader` (int), `leaders` (int), `term` (int), `idx1` (int), `idx2` (int), `committed_all` (int).",
        subtopic="rust_raft_election_and_replication",
    ))

    # C-rs-07 (exec): Raft minority partition resilience & healing catch-up
    _safe_add(train, errors, "w37_c_rs_quorum_02", lambda: build_exec_row(
        task_id="w37_c_rs_quorum_02",
        split="train",
        track=TRACK_C_NAME,
        language="rust",
        oss_repo=repo2,
        oss_files=qm_files,
        workspace_files=qm_ws(r"""use quorum::node::Node;
use quorum::sim::Simulator;

fn main() {
    let mut sim = Simulator::new(123);
    let ids = [1u64, 2, 3, 4, 5];
    for &id in &ids {
        let peers: Vec<u64> = ids.iter().copied().filter(|&p| p != id).collect();
        sim.add_node(Node::new(id, peers, 10 + (id as u32)));
    }
    sim.run_ticks(50);
    let l1 = sim.current_leader().unwrap();
    // Isolate node 4 and 5 (minority)
    for &a in &[4u64, 5u64] {
        for b in [1u64, 2, 3] {
            sim.conditions.partition(a, b);
        }
    }
    sim.run_ticks(40);
    let l2 = sim.current_leader().unwrap();
    let idx = sim.nodes.get_mut(&l2).unwrap().propose(b"during_partition".to_vec()).unwrap();
    sim.run_ticks(30);
    let maj_comm = [1u64, 2, 3].iter().filter(|id| sim.nodes[id].committed.iter().any(|(i, _)| *i == idx)).count();
    let min_comm_before = [4u64, 5].iter().filter(|id| sim.nodes[id].committed.iter().any(|(i, _)| *i == idx)).count();
    sim.conditions.heal_all();
    sim.run_ticks(40);
    let all_comm_after = ids.iter().filter(|id| sim.nodes[id].committed.iter().any(|(i, _)| *i == idx)).count();
    println!(
        "{{\"l1\":{},\"l2\":{},\"maj_comm\":{},\"min_comm_before\":{},\"all_comm_after\":{}}}",
        l1, l2, maj_comm, min_comm_before, all_comm_after
    );
}
"""),
        run_config=qm_cfg,
        schema_description="JSON object with `l1` (int), `l2` (int), `maj_comm` (int), `min_comm_before` (int), `all_comm_after` (int).",
        subtopic="rust_raft_partition_and_heal",
    ))

    # C-rs-08 (exec): RaftLog append, truncate_from, entries_from & follower proposal rejection
    _safe_add(train, errors, "w37_c_rs_quorum_03", lambda: build_exec_row(
        task_id="w37_c_rs_quorum_03",
        split="train",
        track=TRACK_C_NAME,
        language="rust",
        oss_repo=repo2,
        oss_files=qm_files,
        workspace_files=qm_ws(r"""use quorum::log::Log;
use quorum::node::Node;
use quorum::sim::Simulator;

fn main() {
    let mut log = Log::new();
    let i1 = log.append(1, b"k1".to_vec());
    let i2 = log.append(1, b"k2".to_vec());
    let i3 = log.append(2, b"k3".to_vec());
    let last_before = log.last_index();
    let term_before = log.last_term();
    log.truncate_from(2);
    let after_trunc = log.last_index();
    let i2b = log.append(3, b"k2_new".to_vec());

    let mut sim = Simulator::new(7);
    for &id in &[1u64, 2, 3] {
        let peers: Vec<u64> = [1u64, 2, 3].into_iter().filter(|&p| p != id).collect();
        sim.add_node(Node::new(id, peers, 10 + (id as u32)));
    }
    sim.run_ticks(40);
    let leader = sim.current_leader().unwrap();
    let follower = [1u64, 2, 3].into_iter().find(|&id| id != leader).unwrap();
    let follower_err = sim.nodes.get_mut(&follower).unwrap().propose(b"nope".to_vec()).is_none();
    println!(
        "{{\"indices\":[{},{},{}],\"last_before\":{},\"term_before\":{},\"after_trunc\":{},\"i2b\":{},\"new_term\":{},\"follower_rejected\":{}}}",
        i1, i2, i3, last_before, term_before, after_trunc, i2b, log.last_term(), follower_err
    );
}
"""),
        run_config=qm_cfg,
        schema_description="JSON object with `indices` (list of ints), `last_before` (int), `term_before` (int), `after_trunc` (int), `i2b` (int), `new_term` (int), `follower_rejected` (bool).",
        subtopic="rust_raft_log_truncation_and_follower_reject",
    ))

    # C-rs-09 (bugfix): Corrupted Log::truncate_from off-by-one in src/log.rs
    _safe_add(train, errors, "w37_c_rs_quorum_04", lambda: build_bugfix_row(
        task_id="w37_c_rs_quorum_04",
        split="train",
        track=TRACK_C_NAME,
        language="rust",
        oss_repo=repo2,
        oss_files=qm_files,
        clean_workspace_files=qm_ws(r"""use quorum::log::Log;

fn main() {
    let mut log = Log::new();
    log.append(1, b"e1".to_vec());
    log.append(1, b"e2".to_vec());
    log.append(2, b"e3".to_vec());
    log.truncate_from(2);
    if log.last_index() != 1 || log.last_term() != 1 {
        eprintln!("FAIL after truncate_from(2): last_index={} last_term={}", log.last_index(), log.last_term());
        std::process::exit(1);
    }
    println!("WAVE37_PASS");
}
"""),
        bug_file="src/log.rs",
        bug_old="        self.entries.truncate((from_index - 1) as usize);",
        bug_new="        self.entries.truncate(from_index as usize);",
        run_config=qm_cfg,
        subtopic="rust_raft_log_truncate_off_by_one",
    ))

    # C-rs-10 (bugfix): Corrupted match_index monotonicity check in src/node.rs
    _safe_add(train, errors, "w37_c_rs_quorum_05", lambda: build_bugfix_row(
        task_id="w37_c_rs_quorum_05",
        split="train",
        track=TRACK_C_NAME,
        language="rust",
        oss_repo=repo2,
        oss_files=qm_files,
        clean_workspace_files=qm_ws(r"""use quorum::node::Node;
use quorum::sim::Simulator;

fn main() {
    let mut sim = Simulator::new(99);
    let ids = [1u64, 2, 3, 4, 5];
    for &id in &ids {
        let peers: Vec<u64> = ids.iter().copied().filter(|&p| p != id).collect();
        sim.add_node(Node::new(id, peers, 10 + (id as u32)));
    }
    sim.run_ticks(50);
    let leader = sim.current_leader().unwrap();
    let idx = sim.nodes.get_mut(&leader).unwrap().propose(b"cmd1".to_vec()).unwrap();
    sim.run_ticks(25);
    let committed = sim.nodes.values().filter(|n| n.committed.iter().any(|(i, _)| *i == idx)).count();
    if committed < 3 {
        eprintln!("FAIL committed={} want >= 3", committed);
        std::process::exit(1);
    }
    println!("WAVE37_PASS");
}
"""),
        bug_file="src/node.rs",
        bug_old="                if reply.match_index > current {\n                    match_index.insert(from, reply.match_index);\n                }",
        bug_new="                if reply.match_index < current {\n                    match_index.insert(from, reply.match_index);\n                }",
        run_config=qm_cfg,
        subtopic="rust_raft_match_index_regression_bug",
    ))

    # --- Eval Repo: sile/rendezvous_hash (MIT) — Rendezvous (HRW) & Weighted Consistent Hashing ---
    repo_ev = "sile/rendezvous_hash"
    rv_files = ["src/lib.rs", "src/node.rs"]
    rv_srcs = {f: read_repo_file("rust", repo_ev, f) for f in rv_files}

    def rv_ws(main_rs: str) -> dict[str, str]:
        return {**rv_srcs, "src/main.rs": main_rs}

    rv_cfg = {
        "entry": "src/main.rs",
        "rust_lib_entry": "src/lib.rs",
        "rust_lib_name": "rendezvous_hash",
        "rust_edition": "2021",
        "rust_lib_edition": "2018",
    }

    # C-rs-ev-01 (exec): Rendezvous (HRW) relative-order preservation on removal & WeightedNode distribution
    _safe_add(eval_, errors, "w37_c_rs_rendezvous_ev01", lambda: build_exec_row(
        task_id="w37_c_rs_rendezvous_ev01",
        split="eval",
        track=TRACK_C_NAME,
        language="rust",
        oss_repo=repo_ev,
        oss_files=rv_files,
        workspace_files=rv_ws(r"""use std::collections::HashMap;
use rendezvous_hash::{Capacity, RendezvousNodes, WeightedNode};

fn main() {
    let mut nodes = RendezvousNodes::default();
    for n in ["n1", "n2", "n3", "n4"] {
        nodes.insert(n);
    }
    let before: Vec<&str> = nodes.calc_candidates(&"shard:42").copied().collect();
    nodes.remove(&"n3");
    let after: Vec<&str> = nodes.calc_candidates(&"shard:42").copied().collect();
    let expected_after: Vec<&str> = before.iter().copied().filter(|&x| x != "n3").collect();

    let mut wnodes = RendezvousNodes::default();
    wnodes.insert(WeightedNode::new("heavy", Capacity::new(80.0).unwrap()));
    wnodes.insert(WeightedNode::new("light", Capacity::new(20.0).unwrap()));
    let mut counts: HashMap<&str, usize> = HashMap::new();
    for i in 0u64..1000 {
        let top = wnodes.calc_candidates(&i).next().unwrap().node;
        *counts.entry(top).or_insert(0) += 1;
    }
    let heavy_n = *counts.get("heavy").unwrap_or(&0);
    let light_n = *counts.get("light").unwrap_or(&0);
    println!(
        "{{\"before\":{:?},\"order_preserved\":{},\"len_after\":{},\"heavy_gt_3x_light\":{}}}",
        before, after == expected_after, nodes.len(), heavy_n > light_n * 3
    );
}
"""),
        run_config=rv_cfg,
        schema_description="JSON object with `before` (list of strings), `order_preserved` (bool), `len_after` (int), `heavy_gt_3x_light` (bool).",
        subtopic="rust_rendezvous_hrw_and_weighted",
    ))

    # C-rs-ev-02 (bugfix): Corrupted descending candidate sort direction in RendezvousNodes::calc_candidates in src/lib.rs
    _safe_add(eval_, errors, "w37_c_rs_rendezvous_ev02", lambda: build_bugfix_row(
        task_id="w37_c_rs_rendezvous_ev02",
        split="eval",
        track=TRACK_C_NAME,
        language="rust",
        oss_repo=repo_ev,
        oss_files=rv_files,
        clean_workspace_files=rv_ws(r"""use std::collections::HashMap;
use rendezvous_hash::{Capacity, RendezvousNodes, WeightedNode};

fn main() {
    let mut wnodes = RendezvousNodes::default();
    wnodes.insert(WeightedNode::new("big", Capacity::new(90.0).unwrap()));
    wnodes.insert(WeightedNode::new("tiny", Capacity::new(10.0).unwrap()));
    let mut counts: HashMap<&str, usize> = HashMap::new();
    for i in 0u64..1000 {
        let top = wnodes.calc_candidates(&i).next().unwrap().node;
        *counts.entry(top).or_insert(0) += 1;
    }
    let big = *counts.get("big").unwrap_or(&0);
    if big < 800 {
        eprintln!("FAIL weighted HRW big={} want >= 800 (sort order inverted!)", big);
        std::process::exit(1);
    }
    println!("WAVE37_PASS");
}
"""),
        bug_file="src/lib.rs",
        bug_old="        nodes.sort_unstable_by(|a, b| (&b.1, b.0.node_id()).cmp(&(&a.1, a.0.node_id())));",
        bug_new="        nodes.sort_unstable_by(|a, b| (&a.1, a.0.node_id()).cmp(&(&b.1, b.0.node_id())));",
        run_config=rv_cfg,
        subtopic="rust_rendezvous_sort_direction_bug",
    ))


# ===========================================================================
# Erlang (8 train + 2 eval):
#   Train 1: carlosgaldino/merkletree (MIT) — Anti-entropy Binary Merkle Tree
#   Train 2: processone/ecrdt (Apache-2.0) — PN-Counter & LWW-Set CRDTs
#   Eval:    carlosgaldino/concha (MIT) — SHA-256 Virtual-Node Consistent Hashing Ring
# ===========================================================================

def _build_erlang_track_c(
    train: list[dict[str, Any]],
    eval_: list[dict[str, Any]],
    errors: list[dict[str, str]],
) -> None:
    # --- Train Repo 1: carlosgaldino/merkletree (MIT) ---
    repo1 = "carlosgaldino/merkletree"
    mt_erl = read_repo_file("erlang", repo1, "src/merkletree.erl")

    def emt_ws(driver_erl: str) -> dict[str, str]:
        return {"merkletree.erl": mt_erl, "driver.erl": driver_erl}

    emt_cfg = {
        "compile_erls": ["merkletree.erl"],
        "entry": "driver.erl",
    }

    # C-erl-01 (exec): Merkle tree anti-entropy diff detecting modified, inserted & deleted keys
    _safe_add(train, errors, "w37_c_erl_merkle_01", lambda: build_exec_row(
        task_id="w37_c_erl_merkle_01",
        split="train",
        track=TRACK_C_NAME,
        language="erlang",
        oss_repo=repo1,
        oss_files=["src/merkletree.erl"],
        workspace_files=emt_ws(r"""-module(driver).
-export([main/1]).

fmt_list(L) ->
    "[" ++ string:join(["\"" ++ binary_to_list(B) ++ "\"" || B <- L], ",") ++ "]".

main(_) ->
    Base = [{<<"k1">>, <<"v1">>}, {<<"k2">>, <<"v2">>}, {<<"k3">>, <<"v3">>}, {<<"k4">>, <<"v4">>}],
    Mod  = [{<<"k1">>, <<"v1">>}, {<<"k2">>, <<"v2_new">>}, {<<"k4">>, <<"v4">>}, {<<"k5">>, <<"v5">>}],
    T1 = merkletree:build(Base),
    T2 = merkletree:build(Mod),
    DiffSame = merkletree:diff(T1, T1),
    Diff12 = merkletree:diff(T1, T2),
    Diff21 = merkletree:diff(T2, T1),
    Keys1 = merkletree:keys(T1),
    io:format("{\"same_empty\":~p,\"symmetric\":~p,\"diff\":~s,\"keys1\":~s}~n",
              [DiffSame =:= [], Diff12 =:= Diff21, fmt_list(Diff12), fmt_list(Keys1)]).
"""),
        run_config=emt_cfg,
        schema_description="JSON object with `same_empty` (bool), `symmetric` (bool), `diff` (list of strings), `keys1` (list of strings).",
        subtopic="erlang_merkle_antientropy_diff",
    ))

    # C-erl-02 (exec): Merkle tree build ordering invariance & empty-tree diff
    _safe_add(train, errors, "w37_c_erl_merkle_02", lambda: build_exec_row(
        task_id="w37_c_erl_merkle_02",
        split="train",
        track=TRACK_C_NAME,
        language="erlang",
        oss_repo=repo1,
        oss_files=["src/merkletree.erl"],
        workspace_files=emt_ws(r"""-module(driver).
-export([main/1]).

fmt_list(L) ->
    "[" ++ string:join(["\"" ++ binary_to_list(B) ++ "\"" || B <- L], ",") ++ "]".

main(_) ->
    A = merkletree:build([{<<"c">>, <<"3">>}, {<<"a">>, <<"1">>}, {<<"b">>, <<"2">>}]),
    B = merkletree:build([{<<"a">>, <<"1">>}, {<<"b">>, <<"2">>}, {<<"c">>, <<"3">>}]),
    Empty = merkletree:build([]),
    DiffEmpty = merkletree:diff(Empty, A),
    io:format("{\"order_invariant\":~p,\"empty_is_nil\":~p,\"diff_from_empty\":~s,\"key_count\":~p}~n",
              [A =:= B, Empty =:= nil, fmt_list(DiffEmpty), length(merkletree:keys(A))]).
"""),
        run_config=emt_cfg,
        schema_description="JSON object with `order_invariant` (bool), `empty_is_nil` (bool), `diff_from_empty` (list of strings), `key_count` (int).",
        subtopic="erlang_merkle_order_invariance",
    ))

    # C-erl-03 (bugfix): Corrupted remove_equal_elements keeping matching keys in diff in merkletree.erl
    _safe_add(train, errors, "w37_c_erl_merkle_03", lambda: build_bugfix_row(
        task_id="w37_c_erl_merkle_03",
        split="train",
        track=TRACK_C_NAME,
        language="erlang",
        oss_repo=repo1,
        oss_files=["src/merkletree.erl"],
        clean_workspace_files=emt_ws(r"""-module(driver).
-export([main/1]).

main(_) ->
    T1 = merkletree:build([{<<"b">>, <<"2">>}, {<<"c">>, <<"3">>}, {<<"d">>, <<"4">>}]),
    T2 = merkletree:build([{<<"a">>, <<"1">>}, {<<"b">>, <<"2">>}, {<<"c">>, <<"3">>}, {<<"d">>, <<"4">>}]),
    case merkletree:diff(T1, T2) of
        [<<"a">>] -> io:format("WAVE37_PASS~n");
        Other ->
            io:format(standard_error, "FAIL diff=~p want=[<<\"a\">>]~n", [Other]),
            halt(1)
    end.
"""),
        bug_file="merkletree.erl",
        bug_old="    case sets:is_element(H, Set) of\n        true -> remove_equal_elements(T, sets:del_element(H, Set));\n        false -> remove_equal_elements(T, sets:add_element(H, Set))\n    end.",
        bug_new="    case sets:is_element(H, Set) of\n        true -> remove_equal_elements(T, Set);\n        false -> remove_equal_elements(T, sets:add_element(H, Set))\n    end.",
        run_config=emt_cfg,
        subtopic="erlang_merkle_diff_cancel_bug",
    ))

    # C-erl-04 (bugfix): Corrupted build keysort omitted so differently-ordered builds disagree
    _safe_add(train, errors, "w37_c_erl_merkle_04", lambda: build_bugfix_row(
        task_id="w37_c_erl_merkle_04",
        split="train",
        track=TRACK_C_NAME,
        language="erlang",
        oss_repo=repo1,
        oss_files=["src/merkletree.erl"],
        clean_workspace_files=emt_ws(r"""-module(driver).
-export([main/1]).

main(_) ->
    T1 = merkletree:build([{<<"z">>, <<"1">>}, {<<"a">>, <<"2">>}, {<<"m">>, <<"3">>}]),
    T2 = merkletree:build([{<<"a">>, <<"2">>}, {<<"m">>, <<"3">>}, {<<"z">>, <<"1">>}]),
    case {T1 =:= T2, merkletree:diff(T1, T2)} of
        {true, []} -> io:format("WAVE37_PASS~n");
        Other ->
            io:format(standard_error, "FAIL order invariance broken: ~p~n", [Other]),
            halt(1)
    end.
"""),
        bug_file="merkletree.erl",
        bug_old="build(L) ->\n    List = [to_inner(X) || X <- lists:keysort(1, L)],\n    build_tree(List).",
        bug_new="build(L) ->\n    List = [to_inner(X) || X <- L],\n    build_tree(List).",
        run_config=emt_cfg,
        subtopic="erlang_merkle_build_sort_bug",
    ))

    # --- Train Repo 2: processone/ecrdt (Apache-2.0) ---
    repo2 = "processone/ecrdt"
    ec_files = [
        "include/ecrdt.hrl",
        "src/ecrdt.erl",
        "src/ecrdt_counter.erl",
        "src/ecrdt_sets.erl",
    ]
    ec_srcs = {
        "ecrdt.hrl": read_repo_file("erlang", repo2, "include/ecrdt.hrl"),
        "ecrdt.erl": read_repo_file("erlang", repo2, "src/ecrdt.erl"),
        "ecrdt_counter.erl": read_repo_file("erlang", repo2, "src/ecrdt_counter.erl"),
        "ecrdt_sets.erl": read_repo_file("erlang", repo2, "src/ecrdt_sets.erl"),
    }

    def ec_ws(driver_erl: str) -> dict[str, str]:
        return {**ec_srcs, "driver.erl": driver_erl}

    ec_cfg = {
        "compile_erls": ["ecrdt.erl", "ecrdt_counter.erl", "ecrdt_sets.erl"],
        "entry": "driver.erl",
    }

    # C-erl-05 (exec): PN-Counter multi-node concurrent increments/decrements & semilattice merge laws
    _safe_add(train, errors, "w37_c_erl_ecrdt_01", lambda: build_exec_row(
        task_id="w37_c_erl_ecrdt_01",
        split="train",
        track=TRACK_C_NAME,
        language="erlang",
        oss_repo=repo2,
        oss_files=ec_files,
        workspace_files=ec_ws(r"""-module(driver).
-export([main/1]).

main(_) ->
    C0 = ecrdt_counter:new(),
    C1 = ecrdt_counter:update(n1, ecrdt_counter:update(n1, C0, 10), -3),
    C2 = ecrdt_counter:update(n2, ecrdt_counter:update(n1, C0, 4), 7),
    C3 = ecrdt_counter:update(n3, C0, -5),
    M12 = ecrdt_counter:merge(C1, C2),
    M21 = ecrdt_counter:merge(C2, C1),
    MAll = ecrdt_counter:merge([C1, C2, C3]),
    MIdem = ecrdt_counter:merge(MAll, MAll),
    io:format("{\"v1\":~p,\"v2\":~p,\"m12\":~p,\"commute\":~p,\"m_all\":~p,\"idem\":~p}~n",
              [ecrdt_counter:value(C1), ecrdt_counter:value(C2),
               ecrdt_counter:value(M12),
               ecrdt_counter:value(M12) =:= ecrdt_counter:value(M21),
               ecrdt_counter:value(MAll),
               ecrdt_counter:value(MIdem) =:= ecrdt_counter:value(MAll)]).
"""),
        run_config=ec_cfg,
        schema_description="JSON object with `v1` (int), `v2` (int), `m12` (int), `commute` (bool), `m_all` (int), `idem` (bool).",
        subtopic="erlang_ecrdt_pncounter_merge",
    ))

    # C-erl-06 (exec): LWW-Element-Set add/remove/re-add/merge/subtract semantics
    _safe_add(train, errors, "w37_c_erl_ecrdt_02", lambda: build_exec_row(
        task_id="w37_c_erl_ecrdt_02",
        split="train",
        track=TRACK_C_NAME,
        language="erlang",
        oss_repo=repo2,
        oss_files=ec_files,
        workspace_files=ec_ws(r"""-module(driver).
-export([main/1]).

fmt_list(L) ->
    "[" ++ string:join(["\"" ++ atom_to_list(A) ++ "\"" || A <- lists:sort(L)], ",") ++ "]".

main(_) ->
    S1 = ecrdt_sets:from_list([alpha, beta, gamma]),
    S2 = ecrdt_sets:from_list([gamma, delta]),
    U = ecrdt_sets:merge(S1, S2),
    S3 = ecrdt_sets:del_element(beta, U),
    Sub = ecrdt_sets:subtract(S3, ecrdt_sets:from_list([alpha])),
    io:format("{\"u_size\":~p,\"has_beta_after_del\":~p,\"sub_size\":~p,\"sub_elems\":~s}~n",
              [ecrdt_sets:size(U), ecrdt_sets:is_element(beta, S3),
               ecrdt_sets:size(Sub), fmt_list(ecrdt_sets:to_list(Sub))]).
"""),
        run_config=ec_cfg,
        schema_description="JSON object with `u_size` (int), `has_beta_after_del` (bool), `sub_size` (int), `sub_elems` (list of strings).",
        subtopic="erlang_ecrdt_sets_merge_subtract",
    ))

    # C-erl-07 (bugfix): Corrupted PN-Counter merge taking min instead of max in ecrdt_counter.erl
    _safe_add(train, errors, "w37_c_erl_ecrdt_03", lambda: build_bugfix_row(
        task_id="w37_c_erl_ecrdt_03",
        split="train",
        track=TRACK_C_NAME,
        language="erlang",
        oss_repo=repo2,
        oss_files=ec_files,
        clean_workspace_files=ec_ws(r"""-module(driver).
-export([main/1]).

main(_) ->
    C1 = ecrdt_counter:update(n1, ecrdt_counter:new(), 10),
    C2 = ecrdt_counter:update(n1, ecrdt_counter:new(), 3),
    M = ecrdt_counter:merge(C1, C2),
    case ecrdt_counter:value(M) of
        10 -> io:format("WAVE37_PASS~n");
        Other ->
            io:format(standard_error, "FAIL merged=~p want=10~n", [Other]),
            halt(1)
    end.
"""),
        bug_file="ecrdt_counter.erl",
        bug_old="            [{Node, lists:max([V1, V2])}|merge2(C1, C2)];",
        bug_new="            [{Node, lists:min([V1, V2])}|merge2(C1, C2)];",
        run_config=ec_cfg,
        subtopic="erlang_ecrdt_counter_merge_min_bug",
    ))

    # C-erl-08 (bugfix): Corrupted PN-Counter value summing pos + neg instead of pos - neg in ecrdt_counter.erl
    _safe_add(train, errors, "w37_c_erl_ecrdt_04", lambda: build_bugfix_row(
        task_id="w37_c_erl_ecrdt_04",
        split="train",
        track=TRACK_C_NAME,
        language="erlang",
        oss_repo=repo2,
        oss_files=ec_files,
        clean_workspace_files=ec_ws(r"""-module(driver).
-export([main/1]).

main(_) ->
    C0 = ecrdt_counter:new(),
    C1 = ecrdt_counter:update(n1, C0, 12),
    C2 = ecrdt_counter:update(n2, C1, -5),
    case ecrdt_counter:value(C2) of
        7 -> io:format("WAVE37_PASS~n");
        Other ->
            io:format(standard_error, "FAIL value=~p want=7~n", [Other]),
            halt(1)
    end.
"""),
        bug_file="ecrdt_counter.erl",
        bug_old="    lists:sum([N || {_, N} <- Pos]) - lists:sum([N || {_, N} <- Neg]).",
        bug_new="    lists:sum([N || {_, N} <- Pos]) + lists:sum([N || {_, N} <- Neg]).",
        run_config=ec_cfg,
        subtopic="erlang_ecrdt_counter_sign_bug",
    ))

    # --- Eval Repo: carlosgaldino/concha (MIT) ---
    repo_ev = "carlosgaldino/concha"
    concha_erl = read_repo_file("erlang", repo_ev, "src/concha.erl")

    def con_ws(driver_erl: str) -> dict[str, str]:
        return {"concha.erl": concha_erl, "driver.erl": driver_erl}

    con_cfg = {
        "compile_erls": ["concha.erl"],
        "entry": "driver.erl",
    }

    # C-erl-ev-01 (exec): Concha SHA-256 vnode ring add/remove/contains/lookup/minimal remapping
    _safe_add(eval_, errors, "w37_c_erl_concha_ev01", lambda: build_exec_row(
        task_id="w37_c_erl_concha_ev01",
        split="eval",
        track=TRACK_C_NAME,
        language="erlang",
        oss_repo=repo_ev,
        oss_files=["src/concha.erl"],
        workspace_files=con_ws(r"""-module(driver).
-export([main/1]).

main(_) ->
    Empty = concha:new([]),
    R1 = concha:new(16, [n1, n2, n3]),
    Keys = [list_to_binary("key_" ++ integer_to_list(I)) || I <- lists:seq(1, 120)],
    Before = [concha:lookup(K, R1) || K <- Keys],
    R2 = concha:add(n4, R1),
    After = [concha:lookup(K, R2) || K <- Keys],
    Moved = length([1 || {A, B} <- lists:zip(Before, After), A =/= B]),
    MovedToN4 = length([1 || {A, B} <- lists:zip(Before, After), A =/= B, B =:= n4]),
    R3 = concha:remove(n2, R2),
    io:format("{\"empty_err\":~p,\"size_r1\":~p,\"size_r2\":~p,\"size_r3\":~p,\"moved\":~p,\"all_to_n4\":~p,\"has_n2_after\":~p,\"members_r3\":~p}~n",
              [concha:lookup(<<"x">>, Empty) =:= {error, empty_ring},
               concha:size(R1), concha:size(R2), concha:size(R3),
               Moved, Moved =:= MovedToN4 andalso Moved > 0,
               concha:contains(n2, R3), length(concha:members(R3))]).
"""),
        run_config=con_cfg,
        schema_description="JSON object with `empty_err` (bool), `size_r1` (int), `size_r2` (int), `size_r3` (int), `moved` (int), `all_to_n4` (bool), `has_n2_after` (bool), `members_r3` (int).",
        subtopic="erlang_concha_vnode_ring_rebalance",
    ))

    # C-erl-ev-02 (bugfix): Corrupted lookup wrap-around returning largest instead of smallest in concha.erl
    _safe_add(eval_, errors, "w37_c_erl_concha_ev02", lambda: build_bugfix_row(
        task_id="w37_c_erl_concha_ev02",
        split="eval",
        track=TRACK_C_NAME,
        language="erlang",
        oss_repo=repo_ev,
        oss_files=["src/concha.erl"],
        clean_workspace_files=con_ws(r"""-module(driver).
-export([main/1]).

main(_) ->
    R = concha:new(1, [n1, n2, n3]),
    % Verify clockwise wrap-around matches expected smallest ring entry for keys past max ring position
    {_V, Inner} = R,
    {SmallestPos, SmallestNode} = gb_trees:smallest(Inner),
    {LargestPos, _LargestNode} = gb_trees:largest(Inner),
    % Find a key whose sha256 > LargestPos
    WrapKey = hd([K || I <- lists:seq(1, 500),
                       K <- [<<"wrap_", (integer_to_binary(I))/binary>>],
                       crypto:hash(sha256, term_to_binary(K)) > LargestPos]),
    _ = SmallestPos,
    Got = concha:lookup(WrapKey, R),
    case Got =:= SmallestNode of
        true -> io:format("WAVE37_PASS~n");
        false ->
            io:format(standard_error, "FAIL wrap lookup got=~p want=~p~n", [Got, SmallestNode]),
            halt(1)
    end.
"""),
        bug_file="concha.erl",
        bug_old="                none -> element(2, gb_trees:smallest(InnerRing))",
        bug_new="                none -> element(2, gb_trees:largest(InnerRing))",
        run_config=con_cfg,
        subtopic="erlang_concha_wraparound_largest_bug",
    ))


# ===========================================================================
# OCaml (8 train + 2 eval):
#   Train 1: kayceesrk/mergeable-vector (ISC) — Operational-Transformation 3-Way Mergeable CRDT Vector
#   Train 2: renatoalencar/angela (MIT) — Merkle Tree Proof & Incremental Append
#   Eval:    let-def/grenier (ISC) — Jump Consistent Hash + Balanced Tree
# ===========================================================================

_OCAML_STDLIB_CSTRUCT_ML = r"""(* Minimal pure-stdlib Cstruct shim for renatoalencar/angela *)
type t = string

let of_string s = s
let to_string s = s
let length s = String.length s

let of_hex hex =
  let n = String.length hex / 2 in
  let b = Bytes.create n in
  for i = 0 to n - 1 do
    let hi = int_of_string ("0x" ^ String.sub hex (2 * i) 2) in
    Bytes.set b i (Char.chr hi)
  done;
  Bytes.to_string b

let to_hex s =
  let buf = Buffer.create (String.length s * 2) in
  String.iter (fun c -> Buffer.add_string buf (Printf.sprintf "%02x" (Char.code c))) s;
  Buffer.contents buf

let hexdump_pp fmt s = Format.pp_print_string fmt (to_hex s)
"""

_OCAML_STDLIB_MIRAGE_CRYPTO_ML = r"""(* Minimal pure-stdlib Mirage_crypto.Hash shim over OCaml Digest *)
module Hash = struct
  module type S = sig
    type t
    val empty : t
    val feed : t -> Cstruct.t -> t
    val get : t -> Cstruct.t
  end

  module MD5 : S = struct
    type t = string
    let empty = ""
    let feed acc chunk = acc ^ Cstruct.to_string chunk
    let get acc = Cstruct.of_string (Digest.string acc)
  end
end
"""


def _build_ocaml_track_c(
    train: list[dict[str, Any]],
    eval_: list[dict[str, Any]],
    errors: list[dict[str, str]],
) -> None:
    # --- Train Repo 1: kayceesrk/mergeable-vector (ISC) ---
    repo1 = "kayceesrk/mergeable-vector"
    mv_mli = read_repo_file("ocaml", repo1, "src/mergeable_vector.mli")
    mv_ml = read_repo_file("ocaml", repo1, "src/mergeable_vector.ml")

    def mv_ws(driver_ml: str) -> dict[str, str]:
        return {"mergeable_vector.mli": mv_mli, "mergeable_vector.ml": mv_ml, "driver.ml": driver_ml}

    mv_cfg = {
        "ocaml_mode": "ocamlc",
        "compile_sources": ["mergeable_vector.mli", "mergeable_vector.ml", "driver.ml"],
        "entry": "driver.ml",
    }

    # C-ml-01 (exec): 3-way OT merge on concurrent non-overlapping & conflicting string edits
    _safe_add(train, errors, "w37_c_ml_mvec_01", lambda: build_exec_row(
        task_id="w37_c_ml_mvec_01",
        split="train",
        track=TRACK_C_NAME,
        language="ocaml",
        oss_repo=repo1,
        oss_files=["src/mergeable_vector.mli", "src/mergeable_vector.ml"],
        workspace_files=mv_ws(r"""module MS = Mergeable_vector.String

let () =
  let resolve a b = if Char.compare a b <= 0 then a else b in
  let anc = "hello world" in
  let l1 = "hello! world" in
  let r1 = "hello world?" in
  let m1 = MS.merge ~resolve ~ancestor:anc l1 r1 in
  let m1_rev = MS.merge ~resolve ~ancestor:anc r1 l1 in
  let anc2 = "abc" in
  let l2 = "aXc" in
  let r2 = "aYc" in
  let m2 = MS.merge ~resolve ~ancestor:anc2 l2 r2 in
  let m2_rev = MS.merge ~resolve ~ancestor:anc2 r2 l2 in
  Printf.printf "{\"m1\":\"%s\",\"m1_commutes\":%b,\"m2\":\"%s\",\"m2_commutes\":%b}\n"
    m1 (m1 = m1_rev) m2 (m2 = m2_rev)
"""),
        run_config=mv_cfg,
        schema_description="JSON object with `m1` (string), `m1_commutes` (bool), `m2` (string), `m2_commutes` (bool).",
        subtopic="ocaml_ot_three_way_merge",
    ))

    # C-ml-02 (exec): Wagner-Fischer diff/apply roundtrip + custom int-list Vector functor
    _safe_add(train, errors, "w37_c_ml_mvec_02", lambda: build_exec_row(
        task_id="w37_c_ml_mvec_02",
        split="train",
        track=TRACK_C_NAME,
        language="ocaml",
        oss_repo=repo1,
        oss_files=["src/mergeable_vector.mli", "src/mergeable_vector.ml"],
        workspace_files=mv_ws(r"""module MS = Mergeable_vector.String

let () =
  let a = "kitten" in
  let b = "sitting" in
  let p = MS.diff a b in
  let applied = MS.apply a p in
  let anc = "abcdef" in
  let del_left = "abef" in
  let ins_right = "abcXYdef" in
  let resolve a b = min a b in
  let m_lr = MS.merge ~resolve ~ancestor:anc del_left ins_right in
  let m_rl = MS.merge ~resolve ~ancestor:anc ins_right del_left in
  Printf.printf "{\"applied\":\"%s\",\"diff_exact\":%b,\"m_lr\":\"%s\",\"del_ins_commutes\":%b}\n"
    applied (applied = b) m_lr (m_lr = m_rl)
"""),
        run_config=mv_cfg,
        schema_description="JSON object with `applied` (string), `diff_exact` (bool), `m_lr` (string), `del_ins_commutes` (bool).",
        subtopic="ocaml_ot_diff_apply_delete_insert",
    ))

    # C-ml-03 (bugfix): Corrupted apply offset increment on Ins in mergeable_vector.ml
    _safe_add(train, errors, "w37_c_ml_mvec_03", lambda: build_bugfix_row(
        task_id="w37_c_ml_mvec_03",
        split="train",
        track=TRACK_C_NAME,
        language="ocaml",
        oss_repo=repo1,
        oss_files=["src/mergeable_vector.mli", "src/mergeable_vector.ml"],
        clean_workspace_files=mv_ws(r"""module MS = Mergeable_vector.String

let () =
  let a = "ac" in
  let b = "aXXbYYc" in
  let got = MS.apply a (MS.diff a b) in
  if got <> b then (
    Printf.eprintf "FAIL apply got=%S want=%S\n" got b;
    exit 1
  );
  print_endline "WAVE37_PASS"
"""),
        bug_file="mergeable_vector.ml",
        bug_old="    | Ins(pos,c)::tl ->\n        let s' = V.insert s (pos+off) c in\n        apply (off + 1) s' tl",
        bug_new="    | Ins(pos,c)::tl ->\n        let s' = V.insert s (pos+off) c in\n        apply off s' tl",
        run_config=mv_cfg,
        subtopic="ocaml_ot_apply_ins_offset_bug",
    ))

    # C-ml-04 (bugfix): Corrupted merge using un-transformed patch q instead of q' in mergeable_vector.ml
    _safe_add(train, errors, "w37_c_ml_mvec_04", lambda: build_bugfix_row(
        task_id="w37_c_ml_mvec_04",
        split="train",
        track=TRACK_C_NAME,
        language="ocaml",
        oss_repo=repo1,
        oss_files=["src/mergeable_vector.mli", "src/mergeable_vector.ml"],
        clean_workspace_files=mv_ws(r"""module MS = Mergeable_vector.String

let () =
  let resolve a b = min a b in
  let anc = "hello" in
  let l = "XXhello" in
  let r = "helloYY" in
  let got = MS.merge ~resolve ~ancestor:anc l r in
  if got <> "XXhelloYY" then (
    Printf.eprintf "FAIL merge got=%S want=\"XXhelloYY\"\n" got;
    exit 1
  );
  print_endline "WAVE37_PASS"
"""),
        bug_file="mergeable_vector.ml",
        bug_old="    let _,q' = transform ~resolve p q in\n    apply l q'",
        bug_new="    let _,_q' = transform ~resolve p q in\n    apply l q",
        run_config=mv_cfg,
        subtopic="ocaml_ot_merge_untransformed_patch_bug",
    ))

    # --- Train Repo 2: renatoalencar/angela (MIT) ---
    repo2 = "renatoalencar/angela"
    ang_files = ["src/tree.ml", "src/print.ml", "src/merkle.ml"]
    ang_srcs = {
        "cstruct.ml": _OCAML_STDLIB_CSTRUCT_ML,
        "mirage_crypto.ml": _OCAML_STDLIB_MIRAGE_CRYPTO_ML,
        "tree.ml": read_repo_file("ocaml", repo2, "src/tree.ml"),
        "print.ml": read_repo_file("ocaml", repo2, "src/print.ml"),
        "merkle.ml": read_repo_file("ocaml", repo2, "src/merkle.ml"),
    }

    def ang_ws(driver_ml: str) -> dict[str, str]:
        return {**ang_srcs, "driver.ml": driver_ml}

    ang_cfg = {
        "ocaml_mode": "ocamlc",
        "compile_sources": ["cstruct.ml", "mirage_crypto.ml", "tree.ml", "print.ml", "merkle.ml", "driver.ml"],
        "entry": "driver.ml",
    }

    # C-ml-05 (exec): Merkle.compute, find_proof, verify_path on odd (5) and power-of-2 (4) leaf sets
    _safe_add(train, errors, "w37_c_ml_angela_01", lambda: build_exec_row(
        task_id="w37_c_ml_angela_01",
        split="train",
        track=TRACK_C_NAME,
        language="ocaml",
        oss_repo=repo2,
        oss_files=ang_files,
        workspace_files=ang_ws(r"""module M = Merkle.Make (Mirage_crypto.Hash.MD5)

let leaf s = Cstruct.of_string (Digest.string s)

let () =
  let xs = List.map leaf ["tx0"; "tx1"; "tx2"; "tx3"; "tx4"] in
  let tr = M.compute xs in
  let root = Option.get (M.root tr) in
  let proofs = List.filter_map (M.find_proof tr) xs in
  let all_ok = List.for_all (M.verify_path root) proofs in
  let absent = M.find_proof tr (leaf "not_in_tree") = None in
  let fake_root = leaf "fake_root" in
  let tamper_reject = not (M.verify_path fake_root (List.hd proofs)) in
  Printf.printf "{\"len\":%d,\"height\":%d,\"proofs\":%d,\"all_ok\":%b,\"absent\":%b,\"tamper_reject\":%b,\"root_prefix\":\"%s\"}\n"
    (M.length tr) (M.height tr) (List.length proofs) all_ok absent tamper_reject
    (String.sub (Cstruct.to_hex root) 0 12)
"""),
        run_config=ang_cfg,
        schema_description="JSON object with `len` (int), `height` (int), `proofs` (int), `all_ok` (bool), `absent` (bool), `tamper_reject` (bool), `root_prefix` (string).",
        subtopic="ocaml_angela_merkle_proof_verify",
    ))

    # C-ml-06 (exec): Incremental Merkle.add equivalence with batch Merkle.compute across sizes 1..7
    _safe_add(train, errors, "w37_c_ml_angela_02", lambda: build_exec_row(
        task_id="w37_c_ml_angela_02",
        split="train",
        track=TRACK_C_NAME,
        language="ocaml",
        oss_repo=repo2,
        oss_files=ang_files,
        workspace_files=ang_ws(r"""module M = Merkle.Make (Mirage_crypto.Hash.MD5)

let leaf s = Cstruct.of_string (Digest.string s)

let () =
  let items = List.map leaf ["a"; "b"; "c"; "d"; "e"; "f"; "g"] in
  let inc_tr = ref M.empty in
  let acc = ref [] in
  let matches = ref 0 in
  List.iter (fun x ->
    inc_tr := M.add !inc_tr x;
    acc := !acc @ [x];
    let batch = M.compute !acc in
    if M.root !inc_tr = M.root batch then incr matches
  ) items;
  Printf.printf "{\"steps\":%d,\"root_matches\":%d,\"final_len\":%d,\"final_height\":%d}\n"
    (List.length items) !matches (M.length !inc_tr) (M.height !inc_tr)
"""),
        run_config=ang_cfg,
        schema_description="JSON object with `steps` (int), `root_matches` (int), `final_len` (int), `final_height` (int).",
        subtopic="ocaml_angela_incremental_add_equiv",
    ))

    # C-ml-07 (bugfix): Corrupted verify_path swapping Left sibling hash order in merkle.ml
    _safe_add(train, errors, "w37_c_ml_angela_03", lambda: build_bugfix_row(
        task_id="w37_c_ml_angela_03",
        split="train",
        track=TRACK_C_NAME,
        language="ocaml",
        oss_repo=repo2,
        oss_files=ang_files,
        clean_workspace_files=ang_ws(r"""module M = Merkle.Make (Mirage_crypto.Hash.MD5)

let leaf s = Cstruct.of_string (Digest.string s)

let () =
  let xs = List.map leaf ["alpha"; "beta"; "gamma"; "delta"] in
  let tr = M.compute xs in
  let root = Option.get (M.root tr) in
  List.iter (fun x ->
    match M.find_proof tr x with
    | Some p when M.verify_path root p -> ()
    | _ -> prerr_endline "FAIL proof verification failed"; exit 1
  ) xs;
  print_endline "WAVE37_PASS"
"""),
        bug_file="merkle.ml",
        bug_old="      | Left  (left, path)  -> hash_pair left (hash_path path)",
        bug_new="      | Left  (left, path)  -> hash_pair (hash_path path) left",
        run_config=ang_cfg,
        subtopic="ocaml_angela_verify_left_order_bug",
    ))

    # C-ml-08 (bugfix): Corrupted is_full_node check breaking incremental add in merkle.ml
    _safe_add(train, errors, "w37_c_ml_angela_04", lambda: build_bugfix_row(
        task_id="w37_c_ml_angela_04",
        split="train",
        track=TRACK_C_NAME,
        language="ocaml",
        oss_repo=repo2,
        oss_files=ang_files,
        clean_workspace_files=ang_ws(r"""module M = Merkle.Make (Mirage_crypto.Hash.MD5)

let leaf s = Cstruct.of_string (Digest.string s)

let () =
  let xs = List.map leaf ["k1"; "k2"; "k3"; "k4"; "k5"] in
  let inc = List.fold_left M.add M.empty xs in
  let batch = M.compute xs in
  if M.root inc <> M.root batch then (
    prerr_endline "FAIL incremental add root disagrees with batch compute";
    exit 1
  );
  print_endline "WAVE37_PASS"
"""),
        bug_file="merkle.ml",
        bug_old="    | Node { left; right; _ } -> length left = length right",
        bug_new="    | Node { left; right; _ } -> length left <> length right",
        run_config=ang_cfg,
        subtopic="ocaml_angela_is_full_node_bug",
    ))

    # --- Eval Repo: let-def/grenier (ISC) ---
    repo_ev = "let-def/grenier"
    jmp_mli = read_repo_file("ocaml", repo_ev, "jmphash/jmphash.mli")
    jmp_ml = read_repo_file("ocaml", repo_ev, "jmphash/jmphash.ml")

    def jmp_ws(driver_ml: str) -> dict[str, str]:
        return {"jmphash.mli": jmp_mli, "jmphash.ml": jmp_ml, "driver.ml": driver_ml}

    jmp_cfg = {
        "ocaml_mode": "ocamlc",
        "compile_sources": ["jmphash.mli", "jmphash.ml", "driver.ml"],
        "entry": "driver.ml",
    }

    # C-ml-ev-01 (exec): Jump Consistent Hash monotonicity & minimal disruption on scaling N->N+1
    _safe_add(eval_, errors, "w37_c_ml_jmphash_ev01", lambda: build_exec_row(
        task_id="w37_c_ml_jmphash_ev01",
        split="eval",
        track=TRACK_C_NAME,
        language="ocaml",
        oss_repo=repo_ev,
        oss_files=["jmphash/jmphash.mli", "jmphash/jmphash.ml"],
        workspace_files=jmp_ws(r"""let () =
  let n_keys = 1000 in
  let moved = ref 0 in
  let moved_to_new = ref 0 in
  let in_bounds = ref true in
  for i = 0 to n_keys - 1 do
    let k = Int64.of_int (i * 1337 + 17) in
    let b8 = Jmphash.host ~hosts:8 k in
    let b9 = Jmphash.host ~hosts:9 k in
    if b8 < 0 || b8 >= 8 || b9 < 0 || b9 >= 9 then in_bounds := false;
    if b8 <> b9 then (
      incr moved;
      if b9 = 8 then incr moved_to_new
    )
  done;
  let sample = List.map (fun k -> Jmphash.host ~hosts:16 (Int64.of_int k)) [0; 1; 42; 999; 123456] in
  let s_str = String.concat "," (List.map string_of_int sample) in
  Printf.printf "{\"in_bounds\":%b,\"moved\":%d,\"monotone\":%b,\"sample_16\":[%s]}\n"
    !in_bounds !moved (!moved = !moved_to_new && !moved > 0) s_str
"""),
        run_config=jmp_cfg,
        schema_description="JSON object with `in_bounds` (bool), `moved` (int), `monotone` (bool), `sample_16` (list of ints).",
        subtopic="ocaml_jump_consistent_hash_monotonicity",
    ))

    # C-ml-ev-02 (bugfix): Corrupted loop termination condition in jmphash.ml
    _safe_add(eval_, errors, "w37_c_ml_jmphash_ev02", lambda: build_bugfix_row(
        task_id="w37_c_ml_jmphash_ev02",
        split="eval",
        track=TRACK_C_NAME,
        language="ocaml",
        oss_repo=repo_ev,
        oss_files=["jmphash/jmphash.mli", "jmphash/jmphash.ml"],
        clean_workspace_files=jmp_ws(r"""let () =
  for i = 0 to 500 do
    let k = Int64.of_int i in
    let b = Jmphash.host ~hosts:10 k in
    if b < 0 || b >= 10 then (
      Printf.eprintf "FAIL key=%d bucket=%d out of range [0,10)\n" i b;
      exit 1
    )
  done;
  print_endline "WAVE37_PASS"
"""),
        bug_file="jmphash.ml",
        bug_old="  if j' >= Int64.of_int n then\n    j",
        bug_new="  if j' > Int64.of_int n then\n    j",
        run_config=jmp_cfg,
        subtopic="ocaml_jmphash_oob_boundary_bug",
    ))


# ===========================================================================
# Python (10 train + 2 eval):
#   Train 1: anshulahuja98/python3-crdt (MIT) — GCounter, PNCounter, GSet, TwoPSet CRDTs
#   Train 2: DavidBuchanan314/merkle-search-tree (MIT) — Immutable Merkle Search Tree
#   Eval:    Tierion/pymerkletools (MIT) — SHA-256 Merkle Tree & Proof Verification
# ===========================================================================

def _build_python_track_c(
    train: list[dict[str, Any]],
    eval_: list[dict[str, Any]],
    errors: list[dict[str, str]],
) -> None:
    # --- Train Repo 1: anshulahuja98/python3-crdt (MIT) ---
    repo1 = "anshulahuja98/python3-crdt"
    crdt_files = [
        "py3crdt/__init__.py",
        "py3crdt/gcounter.py",
        "py3crdt/pncounter.py",
        "py3crdt/gset.py",
        "py3crdt/twopset.py",
    ]
    crdt_srcs = {f: read_repo_file("python", repo1, f) for f in crdt_files}

    def crdt_ws(driver_py: str) -> dict[str, str]:
        return {**crdt_srcs, "driver.py": driver_py}

    crdt_cfg = {"entry": "driver.py"}

    # C-py-01 (exec): GCounter & PNCounter replica divergence and semilattice merge
    _safe_add(train, errors, "w37_c_py_crdt_01", lambda: build_exec_row(
        task_id="w37_c_py_crdt_01",
        split="train",
        track=TRACK_C_NAME,
        language="python",
        oss_repo=repo1,
        oss_files=crdt_files,
        workspace_files=crdt_ws(r"""import json
from py3crdt.gcounter import GCounter
from py3crdt.pncounter import PNCounter

g1 = GCounter("r1")
g2 = GCounter("r2")
for k in ("r1", "r2", "r3"):
    g1.add_new_node(k)
    g2.add_new_node(k)
for _ in range(4): g1.inc("r1")
g1.inc("r2")
for _ in range(3): g2.inc("r2")
for _ in range(2): g2.inc("r3")
g1.merge(g2)
g2.merge(g1)

p1 = PNCounter("r1")
p2 = PNCounter("r2")
for k in ("r1", "r2"):
    p1.add_new_node(k)
    p2.add_new_node(k)
for _ in range(5): p1.inc("r1")
p1.dec("r1")
for _ in range(2): p2.inc("r2")
for _ in range(4): p2.dec("r2")
p1.merge(p2)
p2.merge(p1)

out = {
    "g1_val": g1.query(),
    "g_converged": g1.query() == g2.query() and g1.payload == g2.payload,
    "p1_val": p1.query(),
    "p_converged": p1.query() == p2.query(),
}
print(json.dumps(out))
"""),
        run_config=crdt_cfg,
        schema_description="JSON object with `g1_val` (int), `g_converged` (bool), `p1_val` (int), `p_converged` (bool).",
        subtopic="py_crdt_gcounter_pncounter_merge",
    ))

    # C-py-02 (exec): TwoPSet tombstone permanence & GSet union convergence
    _safe_add(train, errors, "w37_c_py_crdt_02", lambda: build_exec_row(
        task_id="w37_c_py_crdt_02",
        split="train",
        track=TRACK_C_NAME,
        language="python",
        oss_repo=repo1,
        oss_files=crdt_files,
        workspace_files=crdt_ws(r"""import json
from py3crdt.gset import GSet
from py3crdt.twopset import TwoPSet

s1 = GSet("a")
s2 = GSet("b")
for x in ("wal", "lsm"): s1.add(x)
for x in ("lsm", "btree"): s2.add(x)
s1.merge(s2)

tp1 = TwoPSet("a")
tp2 = TwoPSet("b")
for x in ("k1", "k2", "k3"):
    tp1.add(x)
    tp2.add(x)
tp1.remove("k2")
tp2.add("k4")
tp2.merge(tp1)
# Re-adding tombstoned element k2 cannot resurrect it in a 2P-Set
tp2.add("k2")
out = {
    "gset_sorted": sorted(s1.payload),
    "tp2_has_k1": tp2.query("k1"),
    "tp2_has_k2": tp2.query("k2"),
    "tp2_has_k4": tp2.query("k4"),
    "tp2_active": sorted(set(tp2.A.payload) - set(tp2.R.payload)),
}
print(json.dumps(out))
"""),
        run_config=crdt_cfg,
        schema_description="JSON object with `gset_sorted` (list of strings), `tp2_has_k1` (bool), `tp2_has_k2` (bool), `tp2_has_k4` (bool), `tp2_active` (list of strings).",
        subtopic="py_crdt_twopset_tombstone",
    ))

    # C-py-03 (exec): PNCounter associativity & idempotence across 3 replicas
    _safe_add(train, errors, "w37_c_py_crdt_03", lambda: build_exec_row(
        task_id="w37_c_py_crdt_03",
        split="train",
        track=TRACK_C_NAME,
        language="python",
        oss_repo=repo1,
        oss_files=crdt_files,
        workspace_files=crdt_ws(r"""import copy, json
from py3crdt.pncounter import PNCounter

def make_pn(rid, incs, decs):
    c = PNCounter(rid)
    for k in ("a", "b", "c"):
        c.add_new_node(k)
    for _ in range(incs): c.inc(rid)
    for _ in range(decs): c.dec(rid)
    return c

a = make_pn("a", 10, 2)
b = make_pn("b", 3, 7)
c = make_pn("c", 4, 1)

# (a merge b) merge c
lhs = copy.deepcopy(a)
lhs.merge(b)
lhs.merge(c)

# a merge (b merge c)
bc = copy.deepcopy(b)
bc.merge(c)
rhs = copy.deepcopy(a)
rhs.merge(bc)

before_idem = lhs.query()
lhs.merge(copy.deepcopy(lhs))

out = {
    "lhs_val": before_idem,
    "rhs_val": rhs.query(),
    "assoc_equal": before_idem == rhs.query() and lhs.P.payload == rhs.P.payload and lhs.N.payload == rhs.N.payload,
    "idem_equal": lhs.query() == before_idem,
}
print(json.dumps(out))
"""),
        run_config=crdt_cfg,
        schema_description="JSON object with `lhs_val` (int), `rhs_val` (int), `assoc_equal` (bool), `idem_equal` (bool).",
        subtopic="py_crdt_pncounter_associativity",
    ))

    # C-py-04 (bugfix): Corrupted GCounter.merge using min instead of max in py3crdt/gcounter.py
    _safe_add(train, errors, "w37_c_py_crdt_04", lambda: build_bugfix_row(
        task_id="w37_c_py_crdt_04",
        split="train",
        track=TRACK_C_NAME,
        language="python",
        oss_repo=repo1,
        oss_files=crdt_files,
        clean_workspace_files=crdt_ws(r"""import sys
from py3crdt.gcounter import GCounter

g1 = GCounter("n1")
g2 = GCounter("n2")
for k in ("n1", "n2"):
    g1.add_new_node(k)
    g2.add_new_node(k)
for _ in range(5): g1.inc("n1")
for _ in range(3): g2.inc("n2")
g1.merge(g2)
if g1.query() != 8:
    print(f"FAIL g1.query()={g1.query()} want=8", file=sys.stderr)
    sys.exit(1)
print("WAVE37_PASS")
"""),
        bug_file="py3crdt/gcounter.py",
        bug_old="            new_payload[key] = max(self.payload[key], gc2.payload[key])",
        bug_new="            new_payload[key] = min(self.payload[key], gc2.payload[key])",
        run_config=crdt_cfg,
        subtopic="py_crdt_gcounter_merge_min_bug",
    ))

    # C-py-05 (bugfix): Corrupted TwoPSet.query ignoring tombstone remove set R in py3crdt/twopset.py
    _safe_add(train, errors, "w37_c_py_crdt_05", lambda: build_bugfix_row(
        task_id="w37_c_py_crdt_05",
        split="train",
        track=TRACK_C_NAME,
        language="python",
        oss_repo=repo1,
        oss_files=crdt_files,
        clean_workspace_files=crdt_ws(r"""import sys
from py3crdt.twopset import TwoPSet

s = TwoPSet("n1")
s.add("alpha")
s.add("beta")
s.remove("alpha")
if s.query("alpha") or not s.query("beta"):
    print(f"FAIL query(alpha)={s.query('alpha')} query(beta)={s.query('beta')}", file=sys.stderr)
    sys.exit(1)
print("WAVE37_PASS")
"""),
        bug_file="py3crdt/twopset.py",
        bug_old="return self.A.query(elem) and not self.R.query(elem)",
        bug_new="return self.A.query(elem) or not self.R.query(elem)",
        run_config=crdt_cfg,
        subtopic="py_crdt_twopset_query_or_bug",
    ))

    # --- Train Repo 2: DavidBuchanan314/merkle-search-tree (MIT) ---
    repo2 = "DavidBuchanan314/merkle-search-tree"
    mst_py = read_repo_file("python", repo2, "mst.py")

    def mst_ws(driver_py: str) -> dict[str, str]:
        return {"mst.py": mst_py, "driver.py": driver_py}

    mst_cfg = {"entry": "driver.py"}

    # C-py-06 (exec): MST insertion-order-independent canonical tree equality (SHA-256 leading-zero height)
    _safe_add(train, errors, "w37_c_py_mst_01", lambda: build_exec_row(
        task_id="w37_c_py_mst_01",
        split="train",
        track=TRACK_C_NAME,
        language="python",
        oss_repo=repo2,
        oss_files=["mst.py"],
        workspace_files=mst_ws(r"""import hashlib, json
from mst import MST, MSTNode

class ShaNode(MSTNode):
    @staticmethod
    def key_height(key: str) -> int:
        h = hashlib.sha256(key.encode()).digest()
        lz = 0
        for b in h:
            if b == 0:
                lz += 4
            else:
                for shift in (6, 4, 2, 0):
                    if ((b >> shift) & 3) == 0:
                        lz += 1
                    else:
                        return lz
        return lz

pairs = [(f"doc/{i:02d}", f"val_{i}") for i in range(20)]
t1 = MST.new_with(ShaNode)
for k, v in pairs:
    t1[k] = v
t2 = MST.new_with(ShaNode)
for k, v in reversed(pairs):
    t2[k] = v
t3 = MST.new_with(ShaNode)
for k, v in pairs[::2] + pairs[1::2]:
    t3[k] = v

out = {
    "canonical_rev": t1.root == t2.root,
    "canonical_interleaved": t1.root == t3.root,
    "height": t1.height(),
    "get_doc05": t1["doc/05"],
    "get_missing": t1.get("doc/99", "NONE"),
}
print(json.dumps(out))
"""),
        run_config=mst_cfg,
        schema_description="JSON object with `canonical_rev` (bool), `canonical_interleaved` (bool), `height` (int), `get_doc05` (string), `get_missing` (string).",
        subtopic="py_mst_canonical_order_invariance",
    ))

    # C-py-07 (exec): MST delete + re-insert + immutability snapshot isolation
    _safe_add(train, errors, "w37_c_py_mst_02", lambda: build_exec_row(
        task_id="w37_c_py_mst_02",
        split="train",
        track=TRACK_C_NAME,
        language="python",
        oss_repo=repo2,
        oss_files=["mst.py"],
        workspace_files=mst_ws(r"""import json
from mst import MST, MSTNode

class LenNode(MSTNode):
    @staticmethod
    def key_height(key: str) -> int:
        return len(key)

t = MST.new_with(LenNode)
for k in ("a", "bb", "ccc", "dddd", "ee", "fff"):
    t[k] = k.upper()
snap = MST(t.root)
h_before = t.height()
del t["dddd"]
del t["bb"]
h_after = t.height()
# Rebuild fresh tree with only surviving keys and compare canonical root
t_fresh = MST.new_with(LenNode)
for k in ("fff", "a", "ccc", "ee"):
    t_fresh[k] = k.upper()
out = {
    "h_before": h_before,
    "h_after": h_after,
    "snap_still_has_dddd": snap.get("dddd") == "DDDD",
    "t_missing_dddd": t.get("dddd") is None,
    "delete_canonical": t.root == t_fresh.root,
}
print(json.dumps(out))
"""),
        run_config=mst_cfg,
        schema_description="JSON object with `h_before` (int), `h_after` (int), `snap_still_has_dddd` (bool), `t_missing_dddd` (bool), `delete_canonical` (bool).",
        subtopic="py_mst_delete_and_snapshot_isolation",
    ))

    # C-py-08 (exec): MST overwrite existing key & squash-top shrink on deleting tallest key
    _safe_add(train, errors, "w37_c_py_mst_03", lambda: build_exec_row(
        task_id="w37_c_py_mst_03",
        split="train",
        track=TRACK_C_NAME,
        language="python",
        oss_repo=repo2,
        oss_files=["mst.py"],
        workspace_files=mst_ws(r"""import json
from mst import MST, MSTNode

class LenNode(MSTNode):
    @staticmethod
    def key_height(key: str) -> int:
        return len(key)

t = MST.new_with(LenNode)
t["x"] = "v1"
t["very_tall_key"] = "top"
h_tall = t.height()
t["x"] = "v2"
del t["very_tall_key"]
h_squashed = t.height()
del t["x"]
h_empty = t.height()
missing_del_raised = False
try:
    del t["x"]
except KeyError:
    missing_del_raised = True
out = {
    "h_tall": h_tall,
    "h_squashed": h_squashed,
    "h_empty": h_empty,
    "missing_del_raised": missing_del_raised,
    "empty_eq": t.root == LenNode.empty_root(),
}
print(json.dumps(out))
"""),
        run_config=mst_cfg,
        schema_description="JSON object with `h_tall` (int), `h_squashed` (int), `h_empty` (int), `missing_del_raised` (bool), `empty_eq` (bool).",
        subtopic="py_mst_overwrite_and_squash",
    ))

    # C-py-09 (bugfix): Corrupted _gte_index comparison breaking sorted lookup in mst.py
    _safe_add(train, errors, "w37_c_py_mst_04", lambda: build_bugfix_row(
        task_id="w37_c_py_mst_04",
        split="train",
        track=TRACK_C_NAME,
        language="python",
        oss_repo=repo2,
        oss_files=["mst.py"],
        clean_workspace_files=mst_ws(r"""import sys
from mst import MST, MSTNode

class LenNode(MSTNode):
    @staticmethod
    def key_height(key: str) -> int:
        return len(key)

t = MST.new_with(LenNode)
for k in ("cat", "ant", "dog", "bat"):
    t[k] = k + "_v"
for k in ("ant", "bat", "cat", "dog"):
    if t.get(k) != k + "_v":
        print(f"FAIL get({k})={t.get(k)}", file=sys.stderr)
        sys.exit(1)
print("WAVE37_PASS")
"""),
        bug_file="mst.py",
        bug_old="		while i < len(self.keys) and key > self.keys[i]:",
        bug_new="		while i < len(self.keys) and key >= self.keys[i]:",
        run_config=mst_cfg,
        subtopic="py_mst_gte_index_bug",
    ))

    # C-py-10 (bugfix): Corrupted _merge concatenating right before left in mst.py
    _safe_add(train, errors, "w37_c_py_mst_05", lambda: build_bugfix_row(
        task_id="w37_c_py_mst_05",
        split="train",
        track=TRACK_C_NAME,
        language="python",
        oss_repo=repo2,
        oss_files=["mst.py"],
        clean_workspace_files=mst_ws(r"""import sys
from mst import MST, MSTNode

class LenNode(MSTNode):
    @staticmethod
    def key_height(key: str) -> int:
        return len(key)

t = MST.new_with(LenNode)
for k in ("a", "c", "bb", "d"):
    t[k] = k.upper()
# Deleting height-2 separator "bb" merges height-1 left ("a") and right ("c", "d")
del t["bb"]
for k in ("a", "c", "d"):
    if t.get(k) != k.upper():
        print(f"FAIL after merge get({k})={t.get(k)}", file=sys.stderr)
        sys.exit(1)
print("WAVE37_PASS")
"""),
        bug_file="mst.py",
        bug_old="			keys=left.keys + right.keys,\n			vals=left.vals + right.vals",
        bug_new="			keys=right.keys + left.keys,\n			vals=right.vals + left.vals",
        run_config=mst_cfg,
        subtopic="py_mst_merge_order_bug",
    ))

    # --- Eval Repo: Tierion/pymerkletools (MIT) ---
    repo_ev = "Tierion/pymerkletools"
    pmt_py = read_repo_file("python", repo_ev, "merkletools/__init__.py")

    def pmt_ws(driver_py: str) -> dict[str, str]:
        return {"merkletools/__init__.py": pmt_py, "driver.py": driver_py}

    pmt_cfg = {"entry": "driver.py"}

    # C-py-ev-01 (exec): MerkleTools build, odd-leaf promotion, proof generation & tamper rejection
    _safe_add(eval_, errors, "w37_c_py_merkletools_ev01", lambda: build_exec_row(
        task_id="w37_c_py_merkletools_ev01",
        split="eval",
        track=TRACK_C_NAME,
        language="python",
        oss_repo=repo_ev,
        oss_files=["merkletools/__init__.py"],
        workspace_files=pmt_ws(r"""import hashlib, json
from merkletools import MerkleTools

mt = MerkleTools(hash_type="sha256")
mt.add_leaf(["tx_0", "tx_1", "tx_2", "tx_3", "tx_4"], do_hash=True)
ready_before = mt.get_tree_ready_state()
mt.make_tree()
root = mt.get_merkle_root()
all_valid = all(
    mt.validate_proof(mt.get_proof(i), mt.get_leaf(i), root)
    for i in range(mt.get_leaf_count())
)
tampered_leaf = hashlib.sha256(b"tx_forged").hexdigest()
tamper_ok = not mt.validate_proof(mt.get_proof(2), tampered_leaf, root)
proof_lens = [len(mt.get_proof(i)) for i in range(mt.get_leaf_count())]
out = {
    "ready_before": ready_before,
    "ready_after": mt.get_tree_ready_state(),
    "leaf_count": mt.get_leaf_count(),
    "root_prefix": root[:16],
    "all_valid": all_valid,
    "tamper_rejected": tamper_ok,
    "proof_lens": proof_lens,
}
print(json.dumps(out))
"""),
        run_config=pmt_cfg,
        schema_description="JSON object with `ready_before` (bool), `ready_after` (bool), `leaf_count` (int), `root_prefix` (string), `all_valid` (bool), `tamper_rejected` (bool), `proof_lens` (list of ints).",
        subtopic="py_merkletools_proof_and_tamper",
    ))

    # C-py-ev-02 (bugfix): Corrupted validate_proof left-sibling concatenation order in merkletools/__init__.py
    _safe_add(eval_, errors, "w37_c_py_merkletools_ev02", lambda: build_bugfix_row(
        task_id="w37_c_py_merkletools_ev02",
        split="eval",
        track=TRACK_C_NAME,
        language="python",
        oss_repo=repo_ev,
        oss_files=["merkletools/__init__.py"],
        clean_workspace_files=pmt_ws(r"""import sys
from merkletools import MerkleTools

mt = MerkleTools(hash_type="sha256")
mt.add_leaf(["a", "b", "c", "d"], do_hash=True)
mt.make_tree()
root = mt.get_merkle_root()
for i in range(4):
    if not mt.validate_proof(mt.get_proof(i), mt.get_leaf(i), root):
        print(f"FAIL proof {i} failed validation", file=sys.stderr)
        sys.exit(1)
print("WAVE37_PASS")
"""),
        bug_file="merkletools/__init__.py",
        bug_old="                    # the sibling is a left node\n                    sibling = bytearray.fromhex(p['left'])\n                    proof_hash = self.hash_function(sibling + proof_hash).digest()",
        bug_new="                    # the sibling is a left node\n                    sibling = bytearray.fromhex(p['left'])\n                    proof_hash = self.hash_function(proof_hash + sibling).digest()",
        run_config=pmt_cfg,
        subtopic="py_merkletools_left_concat_order_bug",
    ))


# ===========================================================================
# TypeScript (10 train + 2 eval):
#   Train 1: nkohari/kseq (Apache-2.0) — LSEQ/KSeq Sequence CmRDT
#   Train 2: dldc-packages/hybrid-logical-clock (MIT) — Hybrid Logical Clock (HLC)
#   Eval:    su9er/vnode-hashring (MIT) — Virtual-Node Consistent Hash Ring
# ===========================================================================

def _build_ts_track_c(
    train: list[dict[str, Any]],
    eval_: list[dict[str, Any]],
    errors: list[dict[str, str]],
) -> None:
    # --- Train Repo 1: nkohari/kseq (Apache-2.0) ---
    repo1 = "nkohari/kseq"
    kseq_files = [
        "src/KSeq.ts",
        "src/Op.ts",
        "src/idents/Ident.ts",
        "src/idents/IdentGenerator.ts",
        "src/idents/IdentSet.ts",
        "src/idents/LSEQIdentGenerator.ts",
        "src/idents/Segment.ts",
        "src/idents/index.ts",
        "src/storage/ArrayAtomList.ts",
        "src/storage/Atom.ts",
        "src/storage/AtomList.ts",
        "src/storage/index.ts",
    ]
    kseq_srcs = {f: read_repo_file("typescript", repo1, f) for f in kseq_files}

    def kseq_ws(driver_ts: str) -> dict[str, str]:
        return {**kseq_srcs, "driver.ts": driver_ts}

    kseq_cfg = {"entry": "driver.ts", "ts_no_check": True}

    # C-ts-01 (exec): Two-replica concurrent inserts/removes with deterministic seeded LSEQ convergence
    _safe_add(train, errors, "w37_c_ts_kseq_01", lambda: build_exec_row(
        task_id="w37_c_ts_kseq_01",
        split="train",
        track=TRACK_C_NAME,
        language="typescript",
        oss_repo=repo1,
        oss_files=kseq_files,
        workspace_files=kseq_ws(r"""import { KSeq } from "./src/KSeq";
import { ArrayAtomList } from "./src/storage";
import { LSEQIdentGenerator } from "./src/idents";

function makeRng(seed: number) {
    let s = seed >>> 0;
    return () => { s = (Math.imul(1664525, s) + 1013904223) >>> 0; return s / 4294967296; };
}

const rA = new KSeq<string>("A", new ArrayAtomList<string>(), new LSEQIdentGenerator(makeRng(1)));
const rB = new KSeq<string>("B", new ArrayAtomList<string>(), new LSEQIdentGenerator(makeRng(2)));

const initOps = [rA.append("h"), rA.append("e"), rA.append("o")];
for (const op of initOps) rB.apply(op);

// Concurrent edits at position 2 on both replicas
const opA1 = rA.insert("l", 2);
const opA2 = rA.insert("l", 3);
const opB1 = rB.insert("X", 2);
const opB2 = rB.remove(0);

// Apply in opposite orders on rA and rB
rA.apply(opB1); rA.apply(opB2);
rB.apply(opA2); rB.apply(opA1);

console.log(JSON.stringify({
    a_text: rA.toArray().join(""),
    b_text: rB.toArray().join(""),
    converged: rA.toArray().join("") === rB.toArray().join(""),
    size: rA.size(),
}));
"""),
        run_config=kseq_cfg,
        schema_description="JSON object with `a_text` (string), `b_text` (string), `converged` (bool), `size` (int).",
        subtopic="ts_kseq_concurrent_edit_convergence",
    ))

    # C-ts-02 (exec): Out-of-order Remove-before-Insert tombstone immunity & idempotent replay
    _safe_add(train, errors, "w37_c_ts_kseq_02", lambda: build_exec_row(
        task_id="w37_c_ts_kseq_02",
        split="train",
        track=TRACK_C_NAME,
        language="typescript",
        oss_repo=repo1,
        oss_files=kseq_files,
        workspace_files=kseq_ws(r"""import { KSeq } from "./src/KSeq";
import { ArrayAtomList } from "./src/storage";
import { LSEQIdentGenerator } from "./src/idents";

const gen = () => new LSEQIdentGenerator(() => 0.5);
const src = new KSeq<string>("src", new ArrayAtomList<string>(), gen());
const dst = new KSeq<string>("dst", new ArrayAtomList<string>(), gen());

const ins1 = src.append("alpha");
const ins2 = src.append("beta");
const rm2 = src.remove(1);
const ins3 = src.append("gamma");

// Deliver rm2 BEFORE ins2, plus duplicate ins1
dst.apply(ins1);
dst.apply(rm2);
dst.apply(ins2);
dst.apply(ins3);
dst.apply(ins1);

console.log(JSON.stringify({
    src: src.toArray(),
    dst: dst.toArray(),
    converged: JSON.stringify(src.toArray()) === JSON.stringify(dst.toArray()),
    dst_size: dst.size(),
    first_val: dst.get(0),
}));
"""),
        run_config=kseq_cfg,
        schema_description="JSON object with `src` (list of strings), `dst` (list of strings), `converged` (bool), `dst_size` (int), `first_val` (string).",
        subtopic="ts_kseq_out_of_order_tombstone",
    ))

    # C-ts-03 (exec): Ident total-order comparison & serialization via toJSON/fromJSON
    _safe_add(train, errors, "w37_c_ts_kseq_03", lambda: build_exec_row(
        task_id="w37_c_ts_kseq_03",
        split="train",
        track=TRACK_C_NAME,
        language="typescript",
        oss_repo=repo1,
        oss_files=kseq_files,
        workspace_files=kseq_ws(r"""import { KSeq } from "./src/KSeq";
import { ArrayAtomList } from "./src/storage";
import { Ident, LSEQIdentGenerator } from "./src/idents";

const seq = new KSeq<number>("node1", new ArrayAtomList<number>(), new LSEQIdentGenerator(() => 0.25));
seq.append(10);
seq.append(30);
seq.insert(20, 1);
seq.remove(0);
const snap = seq.toJSON() as any;
const idA = Ident.parse("1#1:A");
const idB = Ident.parse("1#1:B");
const idC = Ident.parse("1#2:A");
console.log(JSON.stringify({
    values: seq.toArray(),
    json_name: snap.n,
    json_time: snap.t,
    removed_count: snap.r.length,
    idA_lt_idB: idA.compare(idB) < 0,
    idB_lt_idC: idB.compare(idC) < 0,
    roundtrip_id: idA.toString(),
}));
"""),
        run_config=kseq_cfg,
        schema_description="JSON object with `values` (list of ints), `json_name` (string), `json_time` (int), `removed_count` (int), `idA_lt_idB` (bool), `idB_lt_idC` (bool), `roundtrip_id` (string).",
        subtopic="ts_kseq_ident_order_and_json",
    ))

    # C-ts-04 (bugfix): Corrupted out-of-order tombstone guard in KSeq.apply in src/KSeq.ts
    _safe_add(train, errors, "w37_c_ts_kseq_04", lambda: build_bugfix_row(
        task_id="w37_c_ts_kseq_04",
        split="train",
        track=TRACK_C_NAME,
        language="typescript",
        oss_repo=repo1,
        oss_files=kseq_files,
        clean_workspace_files=kseq_ws(r"""import { KSeq } from "./src/KSeq";
import { ArrayAtomList } from "./src/storage";
import { LSEQIdentGenerator } from "./src/idents";

const gen = () => new LSEQIdentGenerator(() => 0.5);
const a = new KSeq<string>("a", new ArrayAtomList<string>(), gen());
const b = new KSeq<string>("b", new ArrayAtomList<string>(), gen());
const ins = a.append("ghost");
const rm = a.remove(0);
// Deliver Remove before Insert on replica b
b.apply(rm);
b.apply(ins);
if (b.size() !== 0) {
    console.error("FAIL tombstoned atom resurrected:", b.toArray());
    process.exit(1);
}
console.log("WAVE37_PASS");
"""),
        bug_file="src/KSeq.ts",
        bug_old="        if (!this.removed.has(insertOp.id)) {\n          this.atoms.add(insertOp.id, insertOp.value);\n        }",
        bug_new="        if (this.removed.has(insertOp.id)) {\n          this.atoms.add(insertOp.id, insertOp.value);\n        }",
        run_config=kseq_cfg,
        subtopic="ts_kseq_tombstone_guard_bug",
    ))

    # C-ts-05 (bugfix): Corrupted KSeq.remove failing to remove atom from storage in src/KSeq.ts
    _safe_add(train, errors, "w37_c_ts_kseq_05", lambda: build_bugfix_row(
        task_id="w37_c_ts_kseq_05",
        split="train",
        track=TRACK_C_NAME,
        language="typescript",
        oss_repo=repo1,
        oss_files=kseq_files,
        clean_workspace_files=kseq_ws(r"""import { KSeq } from "./src/KSeq";
import { ArrayAtomList } from "./src/storage";
import { LSEQIdentGenerator } from "./src/idents";

const seq = new KSeq<string>("n1", new ArrayAtomList<string>(), new LSEQIdentGenerator(() => 0.5));
seq.append("first");
seq.append("second");
seq.append("third");
seq.remove(1);
const arr = seq.toArray();
if (arr.join(",") !== "first,third") {
    console.error("FAIL remove did not delete middle element:", arr);
    process.exit(1);
}
console.log("WAVE37_PASS");
"""),
        bug_file="src/KSeq.ts",
        bug_old="        if (!this.removed.has(removeOp.id)) {\n          this.atoms.remove(removeOp.id);\n          this.removed.add(removeOp.id);\n        }",
        bug_new="        if (this.removed.has(removeOp.id)) {\n          this.atoms.remove(removeOp.id);\n          this.removed.add(removeOp.id);\n        }",
        run_config=kseq_cfg,
        subtopic="ts_kseq_remove_tombstone_cond_bug",
    ))

    # --- Train Repo 2: MattLloyd101/ts-vector-clock (Apache-2.0) ---
    repo2 = "MattLloyd101/ts-vector-clock"
    vc_ts = read_repo_file("typescript", repo2, "src/VectorClock.ts")

    def vc_ws(driver_ts: str) -> dict[str, str]:
        return {"src/VectorClock.ts": vc_ts, "driver.ts": driver_ts}

    vc_cfg = {"entry": "driver.ts", "ts_no_check": True}

    # C-ts-06 (exec): VectorClock causal ordering, concurrency & message-receive merge
    _safe_add(train, errors, "w37_c_ts_vclock_01", lambda: build_exec_row(
        task_id="w37_c_ts_vclock_01",
        split="train",
        track=TRACK_C_NAME,
        language="typescript",
        oss_repo=repo2,
        oss_files=["src/VectorClock.ts"],
        workspace_files=vc_ws(r"""import VectorClock from "./src/VectorClock";

let c0 = new VectorClock(0, [0, 0, 0]).increment(); // [1,0,0]
let c1 = new VectorClock(1, [0, 0, 0]).increment().increment(); // [0,2,0]
const conc01 = c0.concurrentWith(c1);
const c0Recv = c0.update(c1); // [2,2,0]
const c2 = new VectorClock(2, [0, 0, 0]).update(c0Recv); // [2,2,1]

console.log(JSON.stringify({
    conc01,
    c0_recv_vec: c0Recv.vector,
    c2_vec: c2.vector,
    c1_before_c0recv: c1.lessThan(c0Recv),
    c0recv_before_c2: c0Recv.lessThan(c2),
    c2_before_c1: c2.lessThan(c1),
}));
"""),
        run_config=vc_cfg,
        schema_description="JSON object with `conc01` (bool), `c0_recv_vec` (list of ints), `c2_vec` (list of ints), `c1_before_c0recv` (bool), `c0recv_before_c2` (bool), `c2_before_c1` (bool).",
        subtopic="ts_vclock_causal_merge",
    ))

    # C-ts-07 (exec): VectorClock compare deterministic tie-breaking on concurrent events & immutability
    _safe_add(train, errors, "w37_c_ts_vclock_02", lambda: build_exec_row(
        task_id="w37_c_ts_vclock_02",
        split="train",
        track=TRACK_C_NAME,
        language="typescript",
        oss_repo=repo2,
        oss_files=["src/VectorClock.ts"],
        workspace_files=vc_ws(r"""import VectorClock from "./src/VectorClock";

const base = new VectorClock(0, [1, 1, 1]);
const next = base.increment();
const a = new VectorClock(0, [2, 1, 0]);
const b = new VectorClock(1, [1, 2, 0]);
const c = new VectorClock(2, [2, 2, 1]);
const sorted = [c, b, a].sort(VectorClock.compare);

console.log(JSON.stringify({
    base_immutable: base.equalTo(new VectorClock(0, [1, 1, 1])),
    next_vec: next.vector,
    a_conc_b: a.concurrentWith(b),
    sorted_members: sorted.map((x) => x.memberIndex),
    equal_reflexive: a.equalTo(new VectorClock(99, [2, 1, 0])),
}));
"""),
        run_config=vc_cfg,
        schema_description="JSON object with `base_immutable` (bool), `next_vec` (list of ints), `a_conc_b` (bool), `sorted_members` (list of ints), `equal_reflexive` (bool).",
        subtopic="ts_vclock_compare_and_immutability",
    ))

    # C-ts-08 (exec): VectorClock partial order laws (reflexive <=, irreflexive <, transitive <)
    _safe_add(train, errors, "w37_c_ts_vclock_03", lambda: build_exec_row(
        task_id="w37_c_ts_vclock_03",
        split="train",
        track=TRACK_C_NAME,
        language="typescript",
        oss_repo=repo2,
        oss_files=["src/VectorClock.ts"],
        workspace_files=vc_ws(r"""import VectorClock from "./src/VectorClock";

const v0 = new VectorClock(0, [1, 2, 0]);
const v1 = new VectorClock(1, [1, 3, 0]);
const v2 = new VectorClock(2, [2, 3, 1]);
const diffLen = new VectorClock(0, [1, 2]);

console.log(JSON.stringify({
    refl_le: v0.lessThanOrEqualTo(v0),
    irrefl_lt: !v0.lessThan(v0),
    not_conc_self: !v0.concurrentWith(v0),
    chain_lt: v0.lessThan(v1) && v1.lessThan(v2) && v0.lessThan(v2),
    diff_len_eq: v0.equalTo(diffLen),
    diff_len_le: v0.lessThanOrEqualTo(diffLen),
}));
"""),
        run_config=vc_cfg,
        schema_description="JSON object with `refl_le` (bool), `irrefl_lt` (bool), `not_conc_self` (bool), `chain_lt` (bool), `diff_len_eq` (bool), `diff_len_le` (bool).",
        subtopic="ts_vclock_partial_order_laws",
    ))

    # C-ts-09 (bugfix): Corrupted VectorClock.update taking Math.min instead of Math.max in src/VectorClock.ts
    _safe_add(train, errors, "w37_c_ts_vclock_04", lambda: build_bugfix_row(
        task_id="w37_c_ts_vclock_04",
        split="train",
        track=TRACK_C_NAME,
        language="typescript",
        oss_repo=repo2,
        oss_files=["src/VectorClock.ts"],
        clean_workspace_files=vc_ws(r"""import VectorClock from "./src/VectorClock";

const a = new VectorClock(0, [2, 0, 1]);
const b = new VectorClock(1, [0, 4, 3]);
const merged = a.update(b);
if (JSON.stringify(merged.vector) !== JSON.stringify([3, 4, 3])) {
    console.error("FAIL merged vector:", merged.vector, "want [3,4,3]");
    process.exit(1);
}
console.log("WAVE37_PASS");
"""),
        bug_file="src/VectorClock.ts",
        bug_old="            return Math.max(v1, v2);",
        bug_new="            return Math.min(v1, v2);",
        run_config=vc_cfg,
        subtopic="ts_vclock_update_min_bug",
    ))

    # C-ts-10 (bugfix): Corrupted causallyRelatedTo returning true on equal clocks in src/VectorClock.ts
    _safe_add(train, errors, "w37_c_ts_vclock_05", lambda: build_bugfix_row(
        task_id="w37_c_ts_vclock_05",
        split="train",
        track=TRACK_C_NAME,
        language="typescript",
        oss_repo=repo2,
        oss_files=["src/VectorClock.ts"],
        clean_workspace_files=vc_ws(r"""import VectorClock from "./src/VectorClock";

const a = new VectorClock(0, [2, 3]);
const eq = new VectorClock(1, [2, 3]);
const gt = new VectorClock(1, [2, 4]);
if (a.lessThan(eq) || !a.lessThan(gt) || gt.lessThan(a)) {
    console.error("FAIL strict causal order broken");
    process.exit(1);
}
console.log("WAVE37_PASS");
"""),
        bug_file="src/VectorClock.ts",
        bug_old="    static causallyRelatedTo(clock1: VectorClock, clock2: VectorClock): boolean {\n        return VectorClock.lessThanOrEqualTo(clock1, clock2) && clock1.vector.reduce((out, v1, i) => {\n            const v2 = clock2.get(i);\n            return out || v1 < v2;\n        }, false);\n    }",
        bug_new="    static causallyRelatedTo(clock1: VectorClock, clock2: VectorClock): boolean {\n        return VectorClock.lessThanOrEqualTo(clock1, clock2) && clock1.vector.reduce((out, v1, i) => {\n            const v2 = clock2.get(i);\n            return out || v1 <= v2;\n        }, false);\n    }",
        run_config=vc_cfg,
        subtopic="ts_vclock_strict_causal_bug",
    ))

    # --- Eval Repo: su9er/vnode-hashring (MIT) ---
    repo_ev = "su9er/vnode-hashring"
    vn_hr = read_repo_file("typescript", repo_ev, "src/hash_ring.ts")
    vn_ty = read_repo_file("typescript", repo_ev, "src/type.ts")

    def vn_ws(driver_ts: str) -> dict[str, str]:
        return {"src/hash_ring.ts": vn_hr, "src/type.ts": vn_ty, "driver.ts": driver_ts}

    vn_cfg = {"entry": "driver.ts", "ts_no_check": True}

    # C-ts-ev-01 (exec): VNode Hashring weighted node assignment, minimal disruption on addNode & removeNode
    _safe_add(eval_, errors, "w37_c_ts_vnode_ev01", lambda: build_exec_row(
        task_id="w37_c_ts_vnode_ev01",
        split="eval",
        track=TRACK_C_NAME,
        language="typescript",
        oss_repo=repo_ev,
        oss_files=["src/hash_ring.ts", "src/type.ts"],
        workspace_files=vn_ws(r"""import Hashring from "./src/hash_ring";

const ring = new Hashring(
    [
        { address: "10.0.0.1:6379", vnodes: 20 },
        { address: "10.0.0.2:6379", vnodes: 20 },
        { address: "10.0.0.3:6379", vnodes: 60 },
    ],
    { algorithm: "sha256" }
);
const vnodesBefore = ring.getRingVNodeCount();
const before: string[] = [];
for (let i = 0; i < 150; i++) before.push(String(ring.getNode(`shard:${i}`)));

ring.addNode({ address: "10.0.0.4:6379", vnodes: 25 });
let moved = 0;
let movedTo4 = 0;
for (let i = 0; i < 150; i++) {
    const after = String(ring.getNode(`shard:${i}`));
    if (after !== before[i]) {
        moved++;
        if (after === "10.0.0.4:6379") movedTo4++;
    }
}
ring.removeNode("10.0.0.2:6379");
console.log(JSON.stringify({
    vnodes_before: vnodesBefore,
    vnodes_after_rm: ring.getRingVNodeCount(),
    moved,
    all_to_new: moved === movedTo4 && moved > 0,
    nodes_after: ring.getNodes(),
}));
"""),
        run_config=vn_cfg,
        schema_description="JSON object with `vnodes_before` (int), `vnodes_after_rm` (int), `moved` (int), `all_to_new` (bool), `nodes_after` (list of strings).",
        subtopic="ts_vnode_hashring_rebalance",
    ))

    # C-ts-ev-02 (bugfix): Corrupted binary search direction in getNodePosition in src/hash_ring.ts
    _safe_add(eval_, errors, "w37_c_ts_vnode_ev02", lambda: build_bugfix_row(
        task_id="w37_c_ts_vnode_ev02",
        split="eval",
        track=TRACK_C_NAME,
        language="typescript",
        oss_repo=repo_ev,
        oss_files=["src/hash_ring.ts", "src/type.ts"],
        clean_workspace_files=vn_ws(r"""import Hashring from "./src/hash_ring";

const ring = new Hashring(["n1", "n2", "n3"], { vnodes: 30, algorithm: "sha256" });
const hits: Record<string, number> = { n1: 0, n2: 0, n3: 0 };
for (let i = 0; i < 300; i++) {
    const node = String(ring.getNode(`item_${i}`));
    if (!(node in hits)) {
        console.error("FAIL unexpected node:", node);
        process.exit(1);
    }
    hits[node]++;
}
// Every node should receive a healthy share of the 300 keys (not collapsed onto 1 node)
if (hits.n1 < 40 || hits.n2 < 40 || hits.n3 < 40) {
    console.error("FAIL skewed distribution from broken binary search:", hits);
    process.exit(1);
}
console.log("WAVE37_PASS");
"""),
        bug_file="src/hash_ring.ts",
        bug_old="      if (this.keys[middleIndex] < hash) {\n      // Go to the right half of the array.\n        startIndex = middleIndex + 1",
        bug_new="      if (this.keys[middleIndex] > hash) {\n      // Go to the right half of the array.\n        startIndex = middleIndex + 1",
        run_config=vn_cfg,
        subtopic="ts_vnode_hashring_bsearch_bug",
    ))


def build_track_c_rows() -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, str]]]:
    train: list[dict[str, Any]] = []
    eval_: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    for fn in (
        _build_go_track_c,
        _build_rust_track_c,
        _build_erlang_track_c,
        _build_ocaml_track_c,
        _build_python_track_c,
        _build_ts_track_c,
    ):
        fn(train, eval_, errors)
    return train, eval_, errors
