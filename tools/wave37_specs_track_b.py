#!/usr/bin/env python3
"""Track B specs for Wave 37 (`wave37-indexes-probabilistic-query`):
Real-OSS Probabilistic Sketches, Bitsets, Skip-Lists & Full-Text/Search Indexes across 7 languages
(Go, Rust, C, C++, Python, TypeScript, OCaml) — 56 train / 14 eval = 70 rows
across 21 strictly disjoint permissive OSS repos (14 train + 7 eval).
"""

from __future__ import annotations

from typing import Any

from wave37_storage_databases_crdt import (
    TRACK_B_NAME,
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
# Go (8 train + 2 eval):
#   Train 1: irfansharif/cfilter (MIT) — Cuckoo Filter with insert/lookup/delete
#   Train 2: huandu/skiplist (MIT) — Ordered Skip-List index
#   Eval:    clarkduvall/hyperloglog (MIT) — HyperLogLog cardinality estimator
# ===========================================================================

def _build_go_track_b(
    train: list[dict[str, Any]],
    eval_: list[dict[str, Any]],
    errors: list[dict[str, str]],
) -> None:
    # --- Train Repo 1: irfansharif/cfilter (MIT) ---
    repo1 = "irfansharif/cfilter"
    cf_files = ["bucket.go", "cfilter.go", "fingerprint.go", "options.go"]
    cf_srcs = {f"cfilter/{f}": read_repo_file("go", repo1, f) for f in cf_files}

    def cf_ws(main_go: str) -> dict[str, str]:
        return {
            "go.mod": "module wave37cfilter\n\ngo 1.24\n",
            **cf_srcs,
            "main.go": main_go,
        }

    cf_cfg = {"go_pkg": ".", "entry": "main.go"}

    # B-go-01 (exec): Cuckoo filter insert/lookup/delete/count invariants
    _safe_add(train, errors, "w37_b_go_cfilter_01", lambda: build_exec_row(
        task_id="w37_b_go_cfilter_01",
        split="train",
        track=TRACK_B_NAME,
        language="go",
        oss_repo=repo1,
        oss_files=cf_files,
        workspace_files=cf_ws(r"""package main

import (
	"encoding/json"
	"fmt"

	"wave37cfilter/cfilter"
)

func main() {
	cf := cfilter.New(cfilter.Size(128), cfilter.BucketSize(4), cfilter.FingerprintSize(3))
	keys := []string{"alpha", "beta", "gamma", "delta", "epsilon", "zeta"}
	for _, k := range keys {
		cf.Insert([]byte(k))
	}
	countBefore := cf.Count()
	allHit := true
	for _, k := range keys {
		if !cf.Lookup([]byte(k)) {
			allHit = false
		}
	}
	delGamma := cf.Delete([]byte("gamma"))
	delMiss := cf.Delete([]byte("nonexistent_key_999"))
	out := map[string]any{
		"count_before":  countBefore,
		"all_hit":       allHit,
		"del_gamma":     delGamma,
		"del_miss":      delMiss,
		"gamma_present": cf.Lookup([]byte("gamma")),
		"delta_present": cf.Lookup([]byte("delta")),
		"count_after":   cf.Count(),
	}
	b, _ := json.Marshal(out)
	fmt.Println(string(b))
}
"""),
        run_config=cf_cfg,
        schema_description="JSON object with `count_before` (int), `all_hit` (bool), `del_gamma` (bool), `del_miss` (bool), `gamma_present` (bool), `delta_present` (bool), `count_after` (int).",
        subtopic="cuckoo_filter_insert_delete",
    ))

    # B-go-02 (exec): Cuckoo filter duplicate insertion & selective deletion
    _safe_add(train, errors, "w37_b_go_cfilter_02", lambda: build_exec_row(
        task_id="w37_b_go_cfilter_02",
        split="train",
        track=TRACK_B_NAME,
        language="go",
        oss_repo=repo1,
        oss_files=cf_files,
        workspace_files=cf_ws(r"""package main

import (
	"encoding/json"
	"fmt"

	"wave37cfilter/cfilter"
)

func main() {
	cf := cfilter.New(cfilter.Size(64), cfilter.BucketSize(4), cfilter.FingerprintSize(4))
	cf.Insert([]byte("dup"))
	cf.Insert([]byte("dup"))
	cf.Insert([]byte("unique"))
	c2 := cf.Count()
	cf.Delete([]byte("dup"))
	stillHasDup := cf.Lookup([]byte("dup"))
	cf.Delete([]byte("dup"))
	goneDup := !cf.Lookup([]byte("dup"))
	out := map[string]any{
		"count_after_inserts": c2,
		"still_has_dup":       stillHasDup,
		"gone_after_second":   goneDup,
		"unique_ok":           cf.Lookup([]byte("unique")),
		"final_count":         cf.Count(),
	}
	b, _ := json.Marshal(out)
	fmt.Println(string(b))
}
"""),
        run_config=cf_cfg,
        schema_description="JSON object with `count_after_inserts` (int), `still_has_dup` (bool), `gone_after_second` (bool), `unique_ok` (bool), `final_count` (int).",
        subtopic="cuckoo_filter_multiset_semantics",
    ))

    # B-go-03 (bugfix): Corrupted Delete count decrement in cfilter.go
    _safe_add(train, errors, "w37_b_go_cfilter_03", lambda: build_bugfix_row(
        task_id="w37_b_go_cfilter_03",
        split="train",
        track=TRACK_B_NAME,
        language="go",
        oss_repo=repo1,
        oss_files=cf_files,
        clean_workspace_files=cf_ws(r"""package main

import (
	"fmt"
	"os"

	"wave37cfilter/cfilter"
)

func main() {
	cf := cfilter.New(cfilter.Size(64), cfilter.BucketSize(4), cfilter.FingerprintSize(3))
	cf.Insert([]byte("k1"))
	cf.Insert([]byte("k2"))
	cf.Insert([]byte("k3"))
	if !cf.Delete([]byte("k2")) || cf.Count() != 2 || cf.Lookup([]byte("k2")) {
		fmt.Fprintf(os.Stderr, "FAIL count=%d has_k2=%v\n", cf.Count(), cf.Lookup([]byte("k2")))
		os.Exit(1)
	}
	fmt.Println("WAVE37_PASS")
}
"""),
        bug_file="cfilter/cfilter.go",
        bug_old="if cf.buckets[j].remove(f) || cf.buckets[k].remove(f) {\n\t\tcf.count--\n\t\treturn true\n\t}",
        bug_new="if cf.buckets[j].remove(f) || cf.buckets[k].remove(f) {\n\t\tcf.count++\n\t\treturn true\n\t}",
        run_config=cf_cfg,
        subtopic="cuckoo_filter_delete_count_bug",
    ))

    # B-go-04 (bugfix): Lookup uses AND instead of OR across candidate buckets in cfilter.go
    _safe_add(train, errors, "w37_b_go_cfilter_04", lambda: build_bugfix_row(
        task_id="w37_b_go_cfilter_04",
        split="train",
        track=TRACK_B_NAME,
        language="go",
        oss_repo=repo1,
        oss_files=cf_files,
        clean_workspace_files=cf_ws(r"""package main

import (
	"fmt"
	"os"

	"wave37cfilter/cfilter"
)

func main() {
	cf := cfilter.New(cfilter.Size(128), cfilter.BucketSize(4), cfilter.FingerprintSize(3))
	for i := 0; i < 12; i++ {
		k := fmt.Sprintf("item-%02d", i)
		if !cf.Insert([]byte(k)) {
			fmt.Fprintf(os.Stderr, "FAIL insert %s\n", k)
			os.Exit(1)
		}
	}
	for i := 0; i < 12; i++ {
		k := fmt.Sprintf("item-%02d", i)
		if !cf.Lookup([]byte(k)) {
			fmt.Fprintf(os.Stderr, "FAIL lookup %s returned false\n", k)
			os.Exit(1)
		}
	}
	fmt.Println("WAVE37_PASS")
}
"""),
        bug_file="cfilter/cfilter.go",
        bug_old="return cf.buckets[j].lookup(f) || cf.buckets[k].lookup(f)",
        bug_new="return cf.buckets[j].lookup(f) && cf.buckets[k].lookup(f)",
        run_config=cf_cfg,
        subtopic="cuckoo_filter_lookup_and_bug",
    ))

    # --- Train Repo 2: huandu/skiplist (MIT) ---
    repo2 = "huandu/skiplist"
    sl_files = ["comparable.go", "element.go", "scorable.go", "skiplist.go", "types.go"]
    sl_srcs = {f"skiplist/{f}": read_repo_file("go", repo2, f) for f in sl_files}

    def sl_ws(main_go: str) -> dict[str, str]:
        return {
            "go.mod": "module wave37sl\n\ngo 1.24\n",
            **sl_srcs,
            "main.go": main_go,
        }

    sl_cfg = {"go_pkg": ".", "entry": "main.go"}

    # B-go-05 (exec): Ordered SkipList insert, range Find, overwrite, Remove & Front/Back
    _safe_add(train, errors, "w37_b_go_skiplist_01", lambda: build_exec_row(
        task_id="w37_b_go_skiplist_01",
        split="train",
        track=TRACK_B_NAME,
        language="go",
        oss_repo=repo2,
        oss_files=sl_files,
        workspace_files=sl_ws(r"""package main

import (
	"encoding/json"
	"fmt"
	"math/rand"

	"wave37sl/skiplist"
)

func main() {
	sl := skiplist.New(skiplist.Int)
	sl.SetRandSource(rand.NewSource(42))
	for _, k := range []int{30, 10, 50, 20, 40, 25, 35} {
		sl.Set(k, k*10)
	}
	sl.Set(25, 999)
	sl.Remove(40)

	var keys []int
	for e := sl.Front(); e != nil; e = e.Next() {
		keys = append(keys, e.Key().(int))
	}
	ge22 := sl.Find(22)
	v25, ok25 := sl.GetValue(25)
	_, ok40 := sl.GetValue(40)
	out := map[string]any{
		"len":      sl.Len(),
		"keys":     keys,
		"front":    sl.Front().Key().(int),
		"back":     sl.Back().Key().(int),
		"ge_22":    ge22.Key().(int),
		"v25":      v25,
		"ok25":     ok25,
		"ok40":     ok40,
	}
	b, _ := json.Marshal(out)
	fmt.Println(string(b))
}
"""),
        run_config=sl_cfg,
        schema_description="JSON object with `len` (int), `keys` (list of ints), `front` (int), `back` (int), `ge_22` (int), `v25` (int), `ok25` (bool), `ok40` (bool).",
        subtopic="go_skiplist_ordered_range",
    ))

    # B-go-06 (exec): Reverse-ordered StringDesc SkipList + RemoveFront/RemoveBack
    _safe_add(train, errors, "w37_b_go_skiplist_02", lambda: build_exec_row(
        task_id="w37_b_go_skiplist_02",
        split="train",
        track=TRACK_B_NAME,
        language="go",
        oss_repo=repo2,
        oss_files=sl_files,
        workspace_files=sl_ws(r"""package main

import (
	"encoding/json"
	"fmt"
	"math/rand"

	"wave37sl/skiplist"
)

func main() {
	sl := skiplist.New(skiplist.StringDesc)
	sl.SetRandSource(rand.NewSource(7))
	for idx, w := range []string{"alpha", "charlie", "bravo", "echo", "delta"} {
		sl.Set(w, idx+1)
	}
	rf := sl.RemoveFront().Key().(string)
	rb := sl.RemoveBack().Key().(string)
	var rem []string
	for e := sl.Front(); e != nil; e = e.Next() {
		rem = append(rem, e.Key().(string))
	}
	out := map[string]any{
		"removed_front": rf,
		"removed_back":  rb,
		"remaining":     rem,
		"len":           sl.Len(),
	}
	b, _ := json.Marshal(out)
	fmt.Println(string(b))
}
"""),
        run_config=sl_cfg,
        schema_description="JSON object with `removed_front` (string), `removed_back` (string), `remaining` (list of strings), `len` (int).",
        subtopic="go_skiplist_desc_remove_ends",
    ))

    # B-go-07 (bugfix): Corrupted exact equality check in SkipList.Get in skiplist.go
    _safe_add(train, errors, "w37_b_go_skiplist_03", lambda: build_bugfix_row(
        task_id="w37_b_go_skiplist_03",
        split="train",
        track=TRACK_B_NAME,
        language="go",
        oss_repo=repo2,
        oss_files=sl_files,
        clean_workspace_files=sl_ws(r"""package main

import (
	"fmt"
	"math/rand"
	"os"

	"wave37sl/skiplist"
)

func main() {
	sl := skiplist.New(skiplist.Int)
	sl.SetRandSource(rand.NewSource(9))
	for _, k := range []int{10, 20, 30, 40} {
		sl.Set(k, k*2)
	}
	if v, ok := sl.GetValue(20); !ok || v.(int) != 40 {
		fmt.Fprintf(os.Stderr, "FAIL get 20 got=%v ok=%v\n", v, ok)
		os.Exit(1)
	}
	if _, ok := sl.GetValue(25); ok {
		fmt.Fprintf(os.Stderr, "FAIL missing key 25 returned ok=true\n")
		os.Exit(1)
	}
	fmt.Println("WAVE37_PASS")
}
"""),
        bug_file="skiplist/skiplist.go",
        bug_old="if list.compare(score, key, firstElem) != 0 {\n\t\treturn\n\t}",
        bug_new="if list.compare(score, key, firstElem) == 0 {\n\t\treturn\n\t}",
        run_config=sl_cfg,
        subtopic="go_skiplist_get_compare_bug",
    ))

    # B-go-08 (bugfix): Corrupted GetValue ok flag in skiplist.go
    _safe_add(train, errors, "w37_b_go_skiplist_04", lambda: build_bugfix_row(
        task_id="w37_b_go_skiplist_04",
        split="train",
        track=TRACK_B_NAME,
        language="go",
        oss_repo=repo2,
        oss_files=sl_files,
        clean_workspace_files=sl_ws(r"""package main

import (
	"fmt"
	"math/rand"
	"os"

	"wave37sl/skiplist"
)

func main() {
	sl := skiplist.New(skiplist.String)
	sl.SetRandSource(rand.NewSource(11))
	sl.Set("btree", 1)
	sl.Set("lsm", 2)
	sl.Set("wal", 3)
	v, ok := sl.GetValue("lsm")
	if !ok || v.(int) != 2 {
		fmt.Fprintf(os.Stderr, "FAIL lsm got=%v ok=%v\n", v, ok)
		os.Exit(1)
	}
	fmt.Println("WAVE37_PASS")
}
"""),
        bug_file="skiplist/skiplist.go",
        bug_old="val = element.Value\n\tok = true",
        bug_new="val = element.Value\n\tok = false",
        run_config=sl_cfg,
        subtopic="go_skiplist_getvalue_ok_bug",
    ))

    # --- Eval Repo: clarkduvall/hyperloglog (MIT) ---
    repo_ev = "clarkduvall/hyperloglog"
    hll_go = read_repo_file("go", repo_ev, "hyperloglog.go")
    common_go = read_repo_file("go", repo_ev, "common.go")

    def hll_ws(main_go: str) -> dict[str, str]:
        return {
            "go.mod": "module wave37hll\n\ngo 1.24\n",
            "hll/hyperloglog.go": hll_go,
            "hll/common.go": common_go,
            "main.go": main_go,
        }

    hll_cfg = {"go_pkg": ".", "entry": "main.go"}

    # B-go-ev-01 (exec): HyperLogLog add, idempotence, Merge commutativity & GobEncode/Decode
    _safe_add(eval_, errors, "w37_b_go_hll_ev01", lambda: build_exec_row(
        task_id="w37_b_go_hll_ev01",
        split="eval",
        track=TRACK_B_NAME,
        language="go",
        oss_repo=repo_ev,
        oss_files=["hyperloglog.go", "common.go"],
        workspace_files=hll_ws(r"""package main

import (
	"encoding/json"
	"fmt"
	"hash/fnv"

	hll "wave37hll/hll"
)

func hashItem(s string) hll.Hash32 {
	h := fnv.New32a()
	_, _ = h.Write([]byte(s))
	return h
}

func main() {
	h1, _ := hll.New(10)
	h2, _ := hll.New(10)
	for i := 0; i < 400; i++ {
		h1.Add(hashItem(fmt.Sprintf("user_%d", i)))
	}
	c1 := h1.Count()
	// Re-adding duplicates must keep count identical
	for i := 0; i < 400; i++ {
		h1.Add(hashItem(fmt.Sprintf("user_%d", i)))
	}
	c1Dup := h1.Count()
	for i := 200; i < 600; i++ {
		h2.Add(hashItem(fmt.Sprintf("user_%d", i)))
	}
	c2 := h2.Count()
	_ = h1.Merge(h2)
	cMerged := h1.Count()
	raw, _ := h1.GobEncode()
	h3, _ := hll.New(10)
	_ = h3.GobDecode(raw)
	out := map[string]any{
		"c1":           c1,
		"idempotent":   c1 == c1Dup,
		"c2":           c2,
		"c_merged":     cMerged,
		"gob_roundtrip": h3.Count() == cMerged,
	}
	b, _ := json.Marshal(out)
	fmt.Println(string(b))
}
"""),
        run_config=hll_cfg,
        schema_description="JSON object with `c1` (int), `idempotent` (bool), `c2` (int), `c_merged` (int), `gob_roundtrip` (bool).",
        subtopic="go_hll_merge_and_gob",
    ))

    # B-go-ev-02 (bugfix): Corrupted register max update in HyperLogLog.Merge in hyperloglog.go
    _safe_add(eval_, errors, "w37_b_go_hll_ev02", lambda: build_bugfix_row(
        task_id="w37_b_go_hll_ev02",
        split="eval",
        track=TRACK_B_NAME,
        language="go",
        oss_repo=repo_ev,
        oss_files=["hyperloglog.go", "common.go"],
        clean_workspace_files=hll_ws(r"""package main

import (
	"fmt"
	"hash/fnv"
	"os"

	hll "wave37hll/hll"
)

func hashItem(s string) hll.Hash32 {
	h := fnv.New32a()
	_, _ = h.Write([]byte(s))
	return h
}

func main() {
	h1, _ := hll.New(10)
	h2, _ := hll.New(10)
	for i := 0; i < 500; i++ {
		h1.Add(hashItem(fmt.Sprintf("a_%d", i)))
	}
	for i := 500; i < 1000; i++ {
		h2.Add(hashItem(fmt.Sprintf("a_%d", i)))
	}
	c1 := h1.Count()
	if err := h1.Merge(h2); err != nil {
		panic(err)
	}
	cm := h1.Count()
	if cm <= c1+150 {
		fmt.Fprintf(os.Stderr, "FAIL merged count=%d (c1=%d)\n", cm, c1)
		os.Exit(1)
	}
	fmt.Println("WAVE37_PASS")
}
"""),
        bug_file="hll/hyperloglog.go",
        bug_old="for i, v := range other.reg {\n\t\tif v > h.reg[i] {\n\t\t\th.reg[i] = v\n\t\t}\n\t}",
        bug_new="for i, v := range other.reg {\n\t\tif v < h.reg[i] {\n\t\t\th.reg[i] = v\n\t\t}\n\t}",
        run_config=hll_cfg,
        subtopic="go_hll_merge_min_instead_of_max",
    ))


# ===========================================================================
# Rust (8 train + 2 eval):
#   Train 1: CasualX/bitset-core (MIT) — No-std BitSet algebra & popcount
#   Train 2: benaubin/hyperloglog (MIT) — Atomic HyperLogLog cardinality sketch
#   Eval:    pwbh/inverted-index (Apache-2.0) — File-corpus Inverted Index
# ===========================================================================

def _build_rust_track_b(
    train: list[dict[str, Any]],
    eval_: list[dict[str, Any]],
    errors: list[dict[str, str]],
) -> None:
    # --- Train Repo 1: nurmohammed840/index-set (MIT) — Atomic & Slice BitSet Index ---
    repo1 = "nurmohammed840/index-set"
    bs_files = [
        "README.md",
        "src/lib.rs",
        "src/atomic_bitset.rs",
        "src/bitset.rs",
        "src/bitset_mut.rs",
        "src/shared_bitset.rs",
        "src/slot_count.rs",
        "src/utils.rs",
    ]
    bs_srcs = {f: read_repo_file("rust", repo1, f) for f in bs_files}

    def bs_ws(main_rs: str) -> dict[str, str]:
        return {**bs_srcs, "src/main.rs": main_rs}

    bs_cfg = {
        "entry": "src/main.rs",
        "rust_lib_entry": "src/lib.rs",
        "rust_lib_name": "index_set",
        "rust_edition": "2021",
        "rust_lib_edition": "2021",
    }

    # B-rs-01 (exec): Growable Vec<u64> BitSet insert, duplicate detection, remove, clear & capacity
    _safe_add(train, errors, "w37_b_rs_indexset_01", lambda: build_exec_row(
        task_id="w37_b_rs_indexset_01",
        split="train",
        track=TRACK_B_NAME,
        language="rust",
        oss_repo=repo1,
        oss_files=bs_files,
        workspace_files=bs_ws(r"""use index_set::{BitSet, BitSetMut};

fn main() {
    let mut bits: Vec<u64> = Vec::new();
    let r1 = BitSetMut::insert(&mut bits, 5).unwrap();
    let r2 = BitSetMut::insert(&mut bits, 5).unwrap();
    let r3 = BitSetMut::insert(&mut bits, 130).unwrap();
    let r4 = BitSetMut::insert(&mut bits, 64).unwrap();
    let sz_before = BitSet::size(&bits[..]);
    let cap = BitSet::capacity(&bits[..]);
    let rm64 = BitSetMut::remove(&mut bits, 64);
    let rm999 = BitSetMut::remove(&mut bits, 999);
    println!(
        "{{\"r1\":{},\"r2\":{},\"r3\":{},\"r4\":{},\"sz_before\":{},\"cap\":{},\"rm64\":{},\"rm999_none\":{},\"has130\":{},\"sz_after\":{}}}",
        r1, r2, r3, r4, sz_before, cap, rm64 == Some(true), rm999.is_none(), BitSet::has(&bits[..], 130), BitSet::size(&bits[..])
    );
}
"""),
        run_config=bs_cfg,
        schema_description="JSON object with `r1` (bool), `r2` (bool), `r3` (bool), `r4` (bool), `sz_before` (int), `cap` (int), `rm64` (bool), `rm999_none` (bool), `has130` (bool), `sz_after` (int).",
        subtopic="rust_indexset_growable_bitset",
    ))

    # B-rs-02 (exec): AtomicBitSet free-slot allocator (set_next_free_bit) & recycling
    _safe_add(train, errors, "w37_b_rs_indexset_02", lambda: build_exec_row(
        task_id="w37_b_rs_indexset_02",
        split="train",
        track=TRACK_B_NAME,
        language="rust",
        oss_repo=repo1,
        oss_files=bs_files,
        workspace_files=bs_ws(r"""use index_set::{slot_count, AtomicBitSet, BitSet, SharedBitSet};

fn main() {
    let bs: AtomicBitSet<{ slot_count::from_bits(128) }> = AtomicBitSet::new();
    let a = bs.set_next_free_bit().unwrap();
    bs.insert(2).unwrap();
    let b = bs.set_next_free_bit().unwrap();
    let c = bs.set_next_free_bit().unwrap();
    bs.remove(1);
    let d = bs.set_next_free_bit().unwrap();
    println!(
        "{{\"allocs\":[{},{},{},{}],\"size\":{},\"has2\":{},\"has1\":{},\"is_empty\":{}}}",
        a, b, c, d, bs.size(), bs.has(2), bs.has(1), bs.is_empty()
    );
}
"""),
        run_config=bs_cfg,
        schema_description="JSON object with `allocs` (list of ints), `size` (int), `has2` (bool), `has1` (bool), `is_empty` (bool).",
        subtopic="rust_indexset_atomic_slot_allocator",
    ))

    # B-rs-03 (bugfix): Corrupted remove bit-clear mask in src/bitset_mut.rs
    _safe_add(train, errors, "w37_b_rs_indexset_03", lambda: build_bugfix_row(
        task_id="w37_b_rs_indexset_03",
        split="train",
        track=TRACK_B_NAME,
        language="rust",
        oss_repo=repo1,
        oss_files=bs_files,
        clean_workspace_files=bs_ws(r"""use index_set::{BitSet, BitSetMut};

fn main() {
    let mut bits: [u32; 2] = [0; 2];
    bits.insert(5).unwrap();
    bits.insert(37).unwrap();
    bits.remove(5);
    if bits.has(5) || !bits.has(37) || bits.size() != 1 {
        eprintln!("FAIL h5={} h37={} sz={}", bits.has(5), bits.has(37), bits.size());
        std::process::exit(1);
    }
    println!("WAVE37_PASS");
}
"""),
        bug_file="src/bitset_mut.rs",
        bug_old="                let old_value = *slot & mask != 0;\n                *slot &= !mask;\n                Some(old_value)",
        bug_new="                let old_value = *slot & mask != 0;\n                *slot |= mask;\n                Some(old_value)",
        run_config=bs_cfg,
        subtopic="rust_indexset_remove_mask_bug",
    ))

    # B-rs-04 (bugfix): Corrupted BitSet::size counting zeros instead of ones in src/bitset.rs
    _safe_add(train, errors, "w37_b_rs_indexset_04", lambda: build_bugfix_row(
        task_id="w37_b_rs_indexset_04",
        split="train",
        track=TRACK_B_NAME,
        language="rust",
        oss_repo=repo1,
        oss_files=bs_files,
        clean_workspace_files=bs_ws(r"""use index_set::{BitSet, BitSetMut};

fn main() {
    let mut bits: [u64; 2] = [0; 2];
    bits.insert(0).unwrap();
    bits.insert(63).unwrap();
    bits.insert(100).unwrap();
    if bits.size() != 3 {
        eprintln!("FAIL size={} want=3", bits.size());
        std::process::exit(1);
    }
    println!("WAVE37_PASS");
}
"""),
        bug_file="src/bitset.rs",
        bug_old="            fn size(&self) -> $ty {\n                self.iter().map(|slot| slot.count_ones() as $ty).sum()\n            }",
        bug_new="            fn size(&self) -> $ty {\n                self.iter().map(|slot| slot.count_zeros() as $ty).sum()\n            }",
        run_config=bs_cfg,
        subtopic="rust_indexset_popcount_bug",
    ))

    # --- Train Repo 2: benaubin/hyperloglog (MIT) ---
    repo2 = "benaubin/hyperloglog"
    rhll_rs = read_repo_file("rust", repo2, "src/lib.rs")

    def rhll_ws(main_rs: str) -> dict[str, str]:
        return {"src/lib.rs": rhll_rs, "src/main.rs": main_rs}

    rhll_cfg = {
        "entry": "src/main.rs",
        "rust_lib_entry": "src/lib.rs",
        "rust_lib_name": "atomic_hyperloglog",
        "rust_edition": "2021",
        "rust_lib_edition": "2021",
    }

    # B-rs-05 (exec): Atomic HyperLogLog deterministic FNV64 hasher cardinality & idempotence
    _safe_add(train, errors, "w37_b_rs_hll_01", lambda: build_exec_row(
        task_id="w37_b_rs_hll_01",
        split="train",
        track=TRACK_B_NAME,
        language="rust",
        oss_repo=repo2,
        oss_files=["src/lib.rs"],
        workspace_files=rhll_ws(r"""use std::hash::{BuildHasher, Hasher};
use atomic_hyperloglog::HyperLogLog;

#[derive(Clone, Default)]
struct Fnv64(u64);
impl Hasher for Fnv64 {
    fn write(&mut self, bytes: &[u8]) {
        let mut h = if self.0 == 0 { 0xcbf29ce484222325 } else { self.0 };
        for &b in bytes {
            h ^= b as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
        self.0 = h;
    }
    fn finish(&self) -> u64 { self.0 }
}
struct FnvBuild;
impl BuildHasher for FnvBuild {
    type Hasher = Fnv64;
    fn build_hasher(&self) -> Fnv64 { Fnv64(0xcbf29ce484222325) }
}

fn main() {
    let hll = HyperLogLog::new(FnvBuild, 10);
    let c0 = hll.cardinality().round() as i64;
    for i in 0u64..1000 {
        hll.add(format!("key_{}", i));
    }
    let c1 = hll.cardinality().round() as i64;
    for i in 0u64..1000 {
        hll.add(format!("key_{}", i));
    }
    let c2 = hll.cardinality().round() as i64;
    println!(
        "{{\"c0\":{},\"c1\":{},\"idempotent\":{},\"within_10pct\":{}}}",
        c0, c1, c1 == c2, (c1 >= 900 && c1 <= 1100)
    );
}
"""),
        run_config=rhll_cfg,
        schema_description="JSON object with `c0` (int), `c1` (int), `idempotent` (bool), `within_10pct` (bool).",
        subtopic="rust_atomic_hll_cardinality",
    ))

    # B-rs-06 (exec): Atomic HyperLogLog merge of overlapping streams
    _safe_add(train, errors, "w37_b_rs_hll_02", lambda: build_exec_row(
        task_id="w37_b_rs_hll_02",
        split="train",
        track=TRACK_B_NAME,
        language="rust",
        oss_repo=repo2,
        oss_files=["src/lib.rs"],
        workspace_files=rhll_ws(r"""use std::hash::{BuildHasher, Hasher};
use atomic_hyperloglog::HyperLogLog;

struct SplitMix64(u64);
impl Hasher for SplitMix64 {
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15 ^ (b as u64));
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
            self.0 = z ^ (z >> 31);
        }
    }
    fn finish(&self) -> u64 { self.0 }
}
struct SmBuild;
impl BuildHasher for SmBuild {
    type Hasher = SplitMix64;
    fn build_hasher(&self) -> SplitMix64 { SplitMix64(0x12345678) }
}

fn main() {
    let a = HyperLogLog::new(SmBuild, 8);
    let b = HyperLogLog::new(SmBuild, 8);
    for i in 0u64..300 { a.add(i); }
    for i in 150u64..450 { b.add(i); }
    let ca = a.cardinality().round() as i64;
    let cb = b.cardinality().round() as i64;
    a.merge(&b);
    let cm = a.cardinality().round() as i64;
    println!(
        "{{\"ca\":{},\"cb\":{},\"cm\":{},\"merged_grew\":{}}}",
        ca, cb, cm, cm > ca && cm > cb
    );
}
"""),
        run_config=rhll_cfg,
        schema_description="JSON object with `ca` (int), `cb` (int), `cm` (int), `merged_grew` (bool).",
        subtopic="rust_atomic_hll_merge",
    ))

    # B-rs-07 (bugfix): Corrupted leading-zeros rank offset in benaubin/hyperloglog
    _safe_add(train, errors, "w37_b_rs_hll_03", lambda: build_bugfix_row(
        task_id="w37_b_rs_hll_03",
        split="train",
        track=TRACK_B_NAME,
        language="rust",
        oss_repo=repo2,
        oss_files=["src/lib.rs"],
        clean_workspace_files=rhll_ws(r"""use std::hash::{BuildHasher, Hasher};
use atomic_hyperloglog::HyperLogLog;

struct SplitMix64(u64);
impl Hasher for SplitMix64 {
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15 ^ (b as u64));
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
            self.0 = z ^ (z >> 31);
        }
    }
    fn finish(&self) -> u64 { self.0 }
}
struct SmBuild;
impl BuildHasher for SmBuild {
    type Hasher = SplitMix64;
    fn build_hasher(&self) -> SplitMix64 { SplitMix64(0xdeadbeef) }
}

fn main() {
    let h = HyperLogLog::new(SmBuild, 10);
    for i in 0u64..4000 {
        h.add(i);
    }
    let est = h.cardinality();
    if !(3400.0..=4600.0).contains(&est) {
        eprintln!("FAIL est={}", est);
        std::process::exit(1);
    }
    println!("WAVE37_PASS");
}
"""),
        bug_file="src/lib.rs",
        bug_old="let p = 1 + x.leading_zeros();",
        bug_new="let p = x.leading_zeros();",
        run_config=rhll_cfg,
        subtopic="rust_hll_leading_zeros_rank_bug",
    ))

    # B-rs-08 (bugfix): Corrupted merge register comparison in benaubin/hyperloglog
    _safe_add(train, errors, "w37_b_rs_hll_04", lambda: build_bugfix_row(
        task_id="w37_b_rs_hll_04",
        split="train",
        track=TRACK_B_NAME,
        language="rust",
        oss_repo=repo2,
        oss_files=["src/lib.rs"],
        clean_workspace_files=rhll_ws(r"""use std::hash::{BuildHasher, Hasher};
use atomic_hyperloglog::HyperLogLog;

struct SplitMix64(u64);
impl Hasher for SplitMix64 {
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15 ^ (b as u64));
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
            self.0 = z ^ (z >> 31);
        }
    }
    fn finish(&self) -> u64 { self.0 }
}
struct SmBuild;
impl BuildHasher for SmBuild {
    type Hasher = SplitMix64;
    fn build_hasher(&self) -> SplitMix64 { SplitMix64(0x13579bdf) }
}

fn main() {
    let a = HyperLogLog::new(SmBuild, 8);
    let b = HyperLogLog::new(SmBuild, 8);
    for i in 0u64..1500 { a.add(i); }
    for i in 1500u64..3000 { b.add(i); }
    let before = a.cardinality();
    a.merge(&b);
    let after = a.cardinality();
    if after <= before + 800.0 {
        eprintln!("FAIL merge before={} after={}", before, after);
        std::process::exit(1);
    }
    println!("WAVE37_PASS");
}
"""),
        bug_file="src/lib.rs",
        bug_old="counters.reciprical_sum.fetch_sub(reciprocal_adj, Ordering::Relaxed);\n            counters.zero_count.fetch_sub(zero_count_adj, Ordering::Relaxed);",
        bug_new="counters.reciprical_sum.fetch_add(reciprocal_adj, Ordering::Relaxed);\n            counters.zero_count.fetch_sub(zero_count_adj, Ordering::Relaxed);",
        run_config=rhll_cfg,
        subtopic="rust_hll_merge_recip_sum_sign_bug",
    ))

    # --- Eval Repo: pwbh/inverted-index (Apache-2.0) ---
    repo_ev = "pwbh/inverted-index"
    inv_rs = read_repo_file("rust", repo_ev, "src/lib.rs")

    def inv_ws(main_rs: str) -> dict[str, str]:
        return {"src/lib.rs": inv_rs, "src/main.rs": main_rs}

    inv_cfg = {
        "entry": "src/main.rs",
        "rust_lib_entry": "src/lib.rs",
        "rust_lib_name": "inverted_index",
        "rust_edition": "2021",
        "rust_lib_edition": "2021",
    }

    # B-rs-ev-01 (exec): Multi-document disk inverted index build & cardinality/Display
    _safe_add(eval_, errors, "w37_b_rs_invidx_ev01", lambda: build_exec_row(
        task_id="w37_b_rs_invidx_ev01",
        split="eval",
        track=TRACK_B_NAME,
        language="rust",
        oss_repo=repo_ev,
        oss_files=["src/lib.rs"],
        workspace_files=inv_ws(r"""use std::fs;
use inverted_index::InvertedIndex;

fn main() {
    fs::write("doc1.txt", "Rust BTree storage engine\nwith WAL replay\n").unwrap();
    fs::write("doc2.txt", "LSM storage engine uses\nBloom filters and WAL\n").unwrap();
    fs::write("doc3.txt", "CRDT merge a Merkle tree\n").unwrap();

    let idx = InvertedIndex::new();
    let len0 = idx.len();
    idx.index("doc1.txt", 2).unwrap();
    let len1 = idx.len();
    idx.index("doc2.txt", 2).unwrap();
    let len2 = idx.len();
    idx.index("doc3.txt", 1).unwrap();
    let len3 = idx.len();
    let missing_err = idx.index("does_not_exist.txt", 1).is_err();
    let summary = format!("{}", idx);
    println!(
        "{{\"len0\":{},\"len1\":{},\"len2\":{},\"len3\":{},\"missing_err\":{},\"display\":\"{}\"}}",
        len0, len1, len2, len3, missing_err, summary
    );
}
"""),
        run_config=inv_cfg,
        schema_description="JSON object with `len0` (int), `len1` (int), `len2` (int), `len3` (int), `missing_err` (bool), `display` (string).",
        subtopic="rust_inverted_index_multithread",
    ))

    # B-rs-ev-02 (bugfix): Corrupted case normalization in inverted-index causes duplicate vocabulary keys
    _safe_add(eval_, errors, "w37_b_rs_invidx_ev02", lambda: build_bugfix_row(
        task_id="w37_b_rs_invidx_ev02",
        split="eval",
        track=TRACK_B_NAME,
        language="rust",
        oss_repo=repo_ev,
        oss_files=["src/lib.rs"],
        clean_workspace_files=inv_ws(r"""use std::fs;
use inverted_index::InvertedIndex;

fn main() {
    fs::write("a.txt", "Bloom Filter\n").unwrap();
    fs::write("b.txt", "bloom filter\n").unwrap();
    let idx = InvertedIndex::new();
    idx.index("a.txt", 1).unwrap();
    idx.index("b.txt", 1).unwrap();
    if idx.len() != 2 {
        eprintln!("FAIL len={} want=2 (case normalization broken)", idx.len());
        std::process::exit(1);
    }
    println!("WAVE37_PASS");
}
"""),
        bug_file="src/lib.rs",
        bug_old="            } else {\n                word.to_lowercase()\n            };",
        bug_new="            } else {\n                word.to_string()\n            };",
        run_config=inv_cfg,
        subtopic="rust_inverted_index_case_fold_bug",
    ))


# ===========================================================================
# C (8 train + 2 eval):
#   Train 1: skeeto/xf8 (Unlicense) — 8-bit XOR filter
#   Train 2: lemire/cbitset (Apache-2.0) — Dynamic bitset with set algebra & shifts
#   Eval:    begeekmyfriend/skiplist (MIT) — Ranked Skip-List (like Redis zset)
# ===========================================================================

def _build_c_track_b(
    train: list[dict[str, Any]],
    eval_: list[dict[str, Any]],
    errors: list[dict[str, str]],
) -> None:
    # --- Train Repo 1: skeeto/xf8 (Unlicense) ---
    repo1 = "skeeto/xf8"
    xf8_h = read_repo_file("c", repo1, "xf8.h")
    xf8_c = read_repo_file("c", repo1, "xf8.c")

    def xf8_ws(main_c: str) -> dict[str, str]:
        return {"xf8.h": xf8_h, "xf8.c": xf8_c, "main.c": main_c}

    xf8_cfg = {"c_sources": ["xf8.c", "main.c"], "c_include_dirs": ["."], "entry": "main.c"}

    # B-c-01 (exec): 8-bit XOR filter construction, 0% false negatives, low FP rate
    _safe_add(train, errors, "w37_b_c_xf8_01", lambda: build_exec_row(
        task_id="w37_b_c_xf8_01",
        split="train",
        track=TRACK_B_NAME,
        language="c",
        oss_repo=repo1,
        oss_files=["xf8.h", "xf8.c"],
        workspace_files=xf8_ws(r"""#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include "xf8.h"

int main(void) {
    uint64_t keys[64];
    for (int i = 0; i < 64; i++) keys[i] = (uint64_t)(i + 1) * 0x9e3779b97f4a7c15ULL;
    struct xf8 *xf = xf8_create(64);
    int ok = xf && xf8_populate(xf, keys, 64);
    int hits = 0;
    for (int i = 0; i < 64; i++) {
        if (xf8_member(xf, keys[i])) hits++;
    }
    int fps = 0;
    for (int i = 1000; i < 2000; i++) {
        if (xf8_member(xf, (uint64_t)i * 0x517cc1b727220a95ULL)) fps++;
    }
    printf("{\"init_ok\":%s,\"hits\":%d,\"fps_under_20\":%s,\"seed\":%d,\"block_len\":%zu}\n",
           ok ? "true" : "false", hits, fps < 20 ? "true" : "false",
           xf->seed, (size_t)xf->len);
    free(xf);
    return 0;
}
"""),
        run_config=xf8_cfg,
        schema_description="JSON object with `init_ok` (bool), `hits` (int), `fps_under_20` (bool), `seed` (int), `block_len` (int).",
        subtopic="c_xor8_filter_construction",
    ))

    # B-c-02 (exec): 8-bit XOR filter small & singleton sets
    _safe_add(train, errors, "w37_b_c_xf8_02", lambda: build_exec_row(
        task_id="w37_b_c_xf8_02",
        split="train",
        track=TRACK_B_NAME,
        language="c",
        oss_repo=repo1,
        oss_files=["xf8.h", "xf8.c"],
        workspace_files=xf8_ws(r"""#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include "xf8.h"

int main(void) {
    uint64_t k1[1] = {0xdeadbeefcafebabeULL};
    struct xf8 *xf1 = xf8_create(1);
    int ok1 = xf1 && xf8_populate(xf1, k1, 1);
    int m1 = xf8_member(xf1, k1[0]);
    int miss1 = xf8_member(xf1, 0x1111111111111111ULL);
    free(xf1);

    uint64_t k10[10];
    for (int i = 0; i < 10; i++) k10[i] = 1000ULL + (uint64_t)i * 17ULL;
    struct xf8 *xf10 = xf8_create(10);
    int ok10 = xf10 && xf8_populate(xf10, k10, 10);
    int all10 = 1;
    for (int i = 0; i < 10; i++) if (!xf8_member(xf10, k10[i])) all10 = 0;
    free(xf10);

    printf("{\"ok1\":%s,\"m1\":%s,\"miss1\":%s,\"ok10\":%s,\"all10\":%s}\n",
           ok1 ? "true" : "false", m1 ? "true" : "false",
           miss1 ? "true" : "false", ok10 ? "true" : "false",
           all10 ? "true" : "false");
    return 0;
}
"""),
        run_config=xf8_cfg,
        schema_description="JSON object with `ok1` (bool), `m1` (bool), `miss1` (bool), `ok10` (bool), `all10` (bool).",
        subtopic="c_xor8_singleton_and_small",
    ))

    # B-c-03 (bugfix): Corrupted XOR probe comparison in xf8_member in xf8.c
    _safe_add(train, errors, "w37_b_c_xf8_03", lambda: build_bugfix_row(
        task_id="w37_b_c_xf8_03",
        split="train",
        track=TRACK_B_NAME,
        language="c",
        oss_repo=repo1,
        oss_files=["xf8.h", "xf8.c"],
        clean_workspace_files=xf8_ws(r"""#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include "xf8.h"

int main(void) {
    uint64_t keys[32];
    for (int i = 0; i < 32; i++) keys[i] = (uint64_t)(i + 7) * 0x100000001b3ULL;
    struct xf8 *xf = xf8_create(32);
    if (!xf || !xf8_populate(xf, keys, 32)) exit(1);
    for (int i = 0; i < 32; i++) {
        if (!xf8_member(xf, keys[i])) {
            fprintf(stderr, "FAIL false negative on idx %d\n", i);
            exit(1);
        }
    }
    free(xf);
    printf("WAVE37_PASS\n");
    return 0;
}
"""),
        bug_file="xf8.c",
        bug_old="return (xf8slot)key == (b[c[0]] ^ b[c[1]] ^ b[c[2]]);",
        bug_new="return (xf8slot)key == (b[c[0]] ^ b[c[1]]);",
        run_config=xf8_cfg,
        subtopic="c_xor8_missing_third_slot_bug",
    ))

    # B-c-04 (bugfix): Corrupted slot assignment XOR in xf8_populate in xf8.c
    _safe_add(train, errors, "w37_b_c_xf8_04", lambda: build_bugfix_row(
        task_id="w37_b_c_xf8_04",
        split="train",
        track=TRACK_B_NAME,
        language="c",
        oss_repo=repo1,
        oss_files=["xf8.h", "xf8.c"],
        clean_workspace_files=xf8_ws(r"""#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include "xf8.h"

int main(void) {
    uint64_t keys[24];
    for (int i = 0; i < 24; i++) keys[i] = (uint64_t)(i + 1) * 0x9e3779b97f4a7c15ULL;
    struct xf8 *xf = xf8_create(24);
    if (!xf || !xf8_populate(xf, keys, 24)) exit(1);
    for (int i = 0; i < 24; i++) {
        if (!xf8_member(xf, keys[i])) {
            fprintf(stderr, "FAIL missing key %d\n", i);
            exit(1);
        }
    }
    free(xf);
    printf("WAVE37_PASS\n");
    return 0;
}
"""),
        bug_file="xf8.c",
        bug_old="xf->slots[i] = b[c[0]] ^ b[c[1]] ^ b[c[2]] ^ keys[k];",
        bug_new="xf->slots[i] = b[c[0]] ^ b[c[1]] ^ b[c[2]];",
        run_config=xf8_cfg,
        subtopic="c_xor8_missing_key_xor_bug",
    ))

    # --- Train Repo 2: lemire/cbitset (Apache-2.0) ---
    repo2 = "lemire/cbitset"
    cb_h = read_repo_file("c", repo2, "include/bitset.h")
    cb_port = read_repo_file("c", repo2, "include/portability.h")
    cb_c = read_repo_file("c", repo2, "src/bitset.c")

    def cb_ws(main_c: str) -> dict[str, str]:
        return {
            "include/bitset.h": cb_h,
            "include/portability.h": cb_port,
            "src/bitset.c": cb_c,
            "main.c": main_c,
        }

    cb_cfg = {
        "c_sources": ["src/bitset.c", "main.c"],
        "c_include_dirs": [".", "include"],
        "entry": "main.c",
    }

    # B-c-05 (exec): cbitset set/get/count/min/max & union/intersection/difference
    _safe_add(train, errors, "w37_b_c_cbitset_01", lambda: build_exec_row(
        task_id="w37_b_c_cbitset_01",
        split="train",
        track=TRACK_B_NAME,
        language="c",
        oss_repo=repo2,
        oss_files=["include/bitset.h", "include/portability.h", "src/bitset.c"],
        workspace_files=cb_ws(r"""#include <stdio.h>
#include "bitset.h"

int main(void) {
    bitset_t *a = bitset_create();
    bitset_t *b = bitset_create();
    size_t sa[] = {3, 17, 64, 128, 200};
    size_t sb[] = {17, 64, 99, 255};
    for (int i = 0; i < 5; i++) bitset_set(a, sa[i]);
    for (int i = 0; i < 4; i++) bitset_set(b, sb[i]);

    size_t inter_cnt = bitset_intersection_count(a, b);
    size_t union_cnt = bitset_union_count(a, b);
    size_t diff_cnt = bitset_difference_count(a, b);
    bitset_inplace_union(a, b);
    printf("{\"inter\":%zu,\"union\":%zu,\"diff\":%zu,\"after_union_cnt\":%zu,\"min\":%zu,\"max\":%zu}\n",
           inter_cnt, union_cnt, diff_cnt, bitset_count(a), bitset_minimum(a), bitset_maximum(a));
    bitset_free(a);
    bitset_free(b);
    return 0;
}
"""),
        run_config=cb_cfg,
        schema_description="JSON object with `inter` (int), `union` (int), `diff` (int), `after_union_cnt` (int), `min` (int), `max` (int).",
        subtopic="c_bitset_set_algebra",
    ))

    # B-c-06 (exec): cbitset right-shift across word boundary & iteration
    _safe_add(train, errors, "w37_b_c_cbitset_02", lambda: build_exec_row(
        task_id="w37_b_c_cbitset_02",
        split="train",
        track=TRACK_B_NAME,
        language="c",
        oss_repo=repo2,
        oss_files=["include/bitset.h", "include/portability.h", "src/bitset.c"],
        workspace_files=cb_ws(r"""#include <stdio.h>
#include "bitset.h"

int main(void) {
    bitset_t *bs = bitset_create();
    bitset_set(bs, 5);
    bitset_set(bs, 64);
    bitset_set(bs, 70);
    bitset_set(bs, 130);
    bitset_shift_right(bs, 10);
    size_t vals[16];
    int n = 0;
    for (size_t i = 0; bitset_next_set_bit(bs, &i); i++) {
        vals[n++] = i;
    }
    printf("{\"count\":%d,\"bits\":[", n);
    for (int i = 0; i < n; i++) printf("%s%zu", i ? "," : "", vals[i]);
    printf("]}\n");
    bitset_free(bs);
    return 0;
}
"""),
        run_config=cb_cfg,
        schema_description="JSON object with `count` (int), `bits` (list of ints).",
        subtopic="c_bitset_word_boundary_shift",
    ))

    # B-c-07 (bugfix): Corrupted cross-word carry in bitset_shift_right in src/bitset.c
    _safe_add(train, errors, "w37_b_c_cbitset_03", lambda: build_bugfix_row(
        task_id="w37_b_c_cbitset_03",
        split="train",
        track=TRACK_B_NAME,
        language="c",
        oss_repo=repo2,
        oss_files=["include/bitset.h", "include/portability.h", "src/bitset.c"],
        clean_workspace_files=cb_ws(r"""#include <stdio.h>
#include <stdlib.h>
#include "bitset.h"

int main(void) {
    bitset_t *bs = bitset_create();
    bitset_set(bs, 66);
    bitset_set(bs, 130);
    bitset_shift_right(bs, 5);
    if (!bitset_get(bs, 61) || !bitset_get(bs, 125) || bitset_count(bs) != 2) {
        fprintf(stderr, "FAIL cnt=%zu g61=%d g125=%d\n", bitset_count(bs), bitset_get(bs, 61), bitset_get(bs, 125));
        exit(1);
    }
    bitset_free(bs);
    printf("WAVE37_PASS\n");
    return 0;
}
"""),
        bug_file="src/bitset.c",
        bug_old="bitset->array[i] = (bitset->array[i + extra_words] >> inword_shift)\n      | (bitset->array[i + extra_words + 1] << (64 - inword_shift));",
        bug_new="bitset->array[i] = (bitset->array[i + extra_words] >> inword_shift);",
        run_config=cb_cfg,
        subtopic="c_bitset_shift_carry_bug",
    ))

    # B-c-08 (bugfix): Corrupted bitset_get bit check in include/bitset.h
    _safe_add(train, errors, "w37_b_c_cbitset_04", lambda: build_bugfix_row(
        task_id="w37_b_c_cbitset_04",
        split="train",
        track=TRACK_B_NAME,
        language="c",
        oss_repo=repo2,
        oss_files=["include/bitset.h", "include/portability.h", "src/bitset.c"],
        clean_workspace_files=cb_ws(r"""#include <stdio.h>
#include <stdlib.h>
#include "bitset.h"

int main(void) {
    bitset_t *bs = bitset_create();
    bitset_set(bs, 7);
    bitset_set(bs, 71);
    if (!bitset_get(bs, 7) || !bitset_get(bs, 71) || bitset_get(bs, 8)) {
        fprintf(stderr, "FAIL g7=%d g71=%d g8=%d\n", bitset_get(bs, 7), bitset_get(bs, 71), bitset_get(bs, 8));
        exit(1);
    }
    bitset_free(bs);
    printf("WAVE37_PASS\n");
    return 0;
}
"""),
        bug_file="include/bitset.h",
        bug_old="return ( bitset->array[shiftedi] & ( ((uint64_t)1) << (i % 64))) != 0 ;",
        bug_new="return ( bitset->array[shiftedi] & ( ((uint64_t)1) << (i % 64))) == 0 ;",
        run_config=cb_cfg,
        subtopic="c_bitset_get_invert_bug",
    ))

    # --- Eval Repo: begeekmyfriend/skiplist (MIT) ---
    repo_ev = "begeekmyfriend/skiplist"
    slr_h = read_repo_file("c", repo_ev, "skiplist_with_rank.h")

    def slr_ws(main_c: str) -> dict[str, str]:
        return {"skiplist_with_rank.h": slr_h, "main.c": main_c}

    slr_cfg = {"c_sources": ["main.c"], "c_include_dirs": ["."], "c_std": "gnu11", "entry": "main.c"}

    # B-c-ev-01 (exec): Ranked SkipList insert, rank lookup, range-by-rank & delete
    _safe_add(eval_, errors, "w37_b_c_skiplist_ev01", lambda: build_exec_row(
        task_id="w37_b_c_skiplist_ev01",
        split="eval",
        track=TRACK_B_NAME,
        language="c",
        oss_repo=repo_ev,
        oss_files=["skiplist_with_rank.h"],
        workspace_files=slr_ws(r"""#define _DEFAULT_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include "skiplist_with_rank.h"

int main(void) {
    srandom(123);
    struct skiplist *sl = skiplist_new();
    int keys[] = {50, 10, 40, 20, 30, 60};
    for (int i = 0; i < 6; i++) {
        skiplist_insert(sl, keys[i], keys[i] * 10);
    }
    int r30 = skiplist_key_rank(sl, 30);
    int r50 = skiplist_key_rank(sl, 50);
    skiplist_remove(sl, 20);
    int r30_after = skiplist_key_rank(sl, 30);
    struct skipnode *n3 = skiplist_search_by_rank(sl, 3);
    struct skipnode *found40 = skiplist_search_by_key(sl, 40);
    int removed_rng = remove_in_rank(sl, 4, 5);
    printf("{\"count_after\":%d,\"r30\":%d,\"r50\":%d,\"r30_after\":%d,\"rank3_key\":%d,\"found40_val\":%d,\"removed_rng\":%d}\n",
           sl->count, r30, r50, r30_after, n3 ? n3->key : -1, found40 ? found40->value : -1, removed_rng);
    skiplist_delete(sl);
    return 0;
}
"""),
        run_config=slr_cfg,
        schema_description="JSON object with `count_after` (int), `r30` (int), `r50` (int), `r30_after` (int), `rank3_key` (int), `found40_val` (int), `removed_rng` (int).",
        subtopic="c_ranked_skiplist_rank_and_range",
    ))

    # B-c-ev-02 (bugfix): Corrupted span update on skiplist_insert in skiplist_with_rank.h
    _safe_add(eval_, errors, "w37_b_c_skiplist_ev02", lambda: build_bugfix_row(
        task_id="w37_b_c_skiplist_ev02",
        split="eval",
        track=TRACK_B_NAME,
        language="c",
        oss_repo=repo_ev,
        oss_files=["skiplist_with_rank.h"],
        clean_workspace_files=slr_ws(r"""#define _DEFAULT_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include "skiplist_with_rank.h"

int main(void) {
    srandom(99);
    struct skiplist *sl = skiplist_new();
    for (int k = 10; k <= 80; k += 10) {
        skiplist_insert(sl, k, k);
    }
    for (int i = 1; i <= 8; i++) {
        int k = i * 10;
        int r = skiplist_key_rank(sl, k);
        struct skipnode *nd = skiplist_search_by_rank(sl, i);
        if (r != i || !nd || nd->key != k) {
            fprintf(stderr, "FAIL k=%d rank=%d want=%d nd_key=%d\n", k, r, i, nd ? nd->key : -1);
            exit(1);
        }
    }
    skiplist_delete(sl);
    printf("WAVE37_PASS\n");
    return 0;
}
"""),
        bug_file="skiplist_with_rank.h",
        bug_old="node->link[i].span = rank[0] - rank[i] + 1;\n                                update[i]->span -= node->link[i].span - 1;",
        bug_new="node->link[i].span = rank[0] - rank[i];\n                                update[i]->span -= node->link[i].span;",
        run_config=slr_cfg,
        subtopic="c_ranked_skiplist_span_off_by_one",
    ))


# ===========================================================================
# C++ (8 train + 2 eval):
#   Train 1: goldsborough/bloom-cpp (MIT) — Header-only C++14 Bloom Filter
#   Train 2: greensky00/skiplist (MIT) — Lock-free Skip-List Map/Set
#   Eval:    s-yata/madoka (BSD-2-Clause) — Count-Min Sketch (`madoka::Croquis`)
# ===========================================================================

def _build_cpp_track_b(
    train: list[dict[str, Any]],
    eval_: list[dict[str, Any]],
    errors: list[dict[str, str]],
) -> None:
    # --- Train Repo 1: goldsborough/bloom-cpp (MIT) ---
    repo1 = "goldsborough/bloom-cpp"
    bl_files = [
        "include/bloom/filter.hpp",
        "include/bloom/hash.hpp",
        "include/bloom/options.hpp",
        "include/bloom/slice.hpp",
        "include/bloom/static-filter.hpp",
    ]
    bl_srcs = {f: read_repo_file("cpp", repo1, f) for f in bl_files}

    def bl_ws(main_cpp: str) -> dict[str, str]:
        return {**bl_srcs, "main.cpp": main_cpp}

    bl_cfg = {"cpp_sources": ["main.cpp"], "cpp_include_dirs": [".", "include"], "entry": "main.cpp"}

    # B-cpp-01 (exec): Bloom::Filter with Options::ForFalsePositiveRate + put/query/clear
    _safe_add(train, errors, "w37_b_cpp_bloom_01", lambda: build_exec_row(
        task_id="w37_b_cpp_bloom_01",
        split="train",
        track=TRACK_B_NAME,
        language="cpp",
        oss_repo=repo1,
        oss_files=bl_files,
        workspace_files=bl_ws(r"""#include <iostream>
#include <cstdint>
#include <bloom/filter.hpp>

int main() {
    auto opts = Bloom::Options::ForFalsePositiveRate(512, 0.01);
    Bloom::Filter f(opts);
    for (int i = 0; i < 25; ++i) f.put(i * 100 + 7);
    int hits = 0;
    for (int i = 0; i < 25; ++i) if (f.query(i * 100 + 7)) hits++;
    bool miss = !f.query(999999);
    size_t sz = f.size();
    size_t hc = f.hash_count();
    f.clear();
    bool after_clear = f.query(7);
    std::cout << "{\"size\":" << sz << ",\"hash_count\":" << hc
              << ",\"hits\":" << hits << ",\"miss_ok\":" << (miss ? "true" : "false")
              << ",\"after_clear\":" << (after_clear ? "true" : "false") << "}\n";
    return 0;
}
"""),
        run_config=bl_cfg,
        schema_description="JSON object with `size` (int), `hash_count` (int), `hits` (int), `miss_ok` (bool), `after_clear` (bool).",
        subtopic="cpp_bloom_filter_options_and_clear",
    ))

    # B-cpp-02 (exec): Bloom::StaticFilter with custom deterministic hashers & exact collision test
    _safe_add(train, errors, "w37_b_cpp_bloom_02", lambda: build_exec_row(
        task_id="w37_b_cpp_bloom_02",
        split="train",
        track=TRACK_B_NAME,
        language="cpp",
        oss_repo=repo1,
        oss_files=bl_files,
        workspace_files=bl_ws(r"""#include <iostream>
#include <bloom/static-filter.hpp>

struct ModHash {
    uint32_t mult;
    explicit ModHash(uint32_t m) : mult(m) {}
    uint32_t operator()(Bloom::Slice s) const noexcept {
        uint32_t h = 0;
        for (size_t i = 0; i < s.size(); ++i) h = h * mult + static_cast<uint8_t>(s.data()[i]);
        return h;
    }
};

int main() {
    Bloom::StaticFilter<64, 2, ModHash> sf(ModHash(31), ModHash(131));
    sf.put("alpha");
    sf.put("beta");
    sf.put("gamma");
    std::cout << "{\"size\":" << sf.size() << ",\"hashes\":" << sf.hash_count()
              << ",\"alpha\":" << (sf.query("alpha") ? "true" : "false")
              << ",\"beta\":" << (sf.query("beta") ? "true" : "false")
              << ",\"omega\":" << (sf.query("omega") ? "true" : "false") << "}\n";
    return 0;
}
"""),
        run_config=bl_cfg,
        schema_description="JSON object with `size` (int), `hashes` (int), `alpha` (bool), `beta` (bool), `omega` (bool).",
        subtopic="cpp_static_bloom_custom_hasher",
    ))

    # B-cpp-03 (bugfix): Filter::query uses any_of instead of all_of in include/bloom/filter.hpp
    _safe_add(train, errors, "w37_b_cpp_bloom_03", lambda: build_bugfix_row(
        task_id="w37_b_cpp_bloom_03",
        split="train",
        track=TRACK_B_NAME,
        language="cpp",
        oss_repo=repo1,
        oss_files=bl_files,
        clean_workspace_files=bl_ws(r"""#include <iostream>
#include <bloom/filter.hpp>

int main() {
    struct H {
        uint32_t off;
        uint32_t operator()(Bloom::Slice s) const { return static_cast<uint8_t>(s.data()[0]) + off; }
    };
    Bloom::Filter f(64, {H{0}, H{10}, H{20}});
    f.put("A");
    // "K" shares one bit (65+10 == 75+0) with "A" so any_of gives a false positive while all_of returns false!
    if (!f.query("A") || f.query("K")) {
        std::cerr << "FAIL qA=" << f.query("A") << " qK=" << f.query("K") << "\n";
        return 1;
    }
    std::cout << "WAVE37_PASS\n";
    return 0;
}
"""),
        bug_file="include/bloom/filter.hpp",
        bug_old="return std::all_of(hashers_.begin(),",
        bug_new="return std::any_of(hashers_.begin(),",
        run_config=bl_cfg,
        subtopic="cpp_bloom_query_any_of_bug",
    ))

    # B-cpp-04 (bugfix): Filter::clear sets all bits to 1 instead of 0 in include/bloom/filter.hpp
    _safe_add(train, errors, "w37_b_cpp_bloom_04", lambda: build_bugfix_row(
        task_id="w37_b_cpp_bloom_04",
        split="train",
        track=TRACK_B_NAME,
        language="cpp",
        oss_repo=repo1,
        oss_files=bl_files,
        clean_workspace_files=bl_ws(r"""#include <iostream>
#include <bloom/filter.hpp>

int main() {
    Bloom::Filter f(Bloom::Options(128, 3));
    f.put("hello");
    if (!f.query("hello")) return 1;
    f.clear();
    if (f.query("hello") || f.query("world")) {
        std::cerr << "FAIL query returned true after clear\n";
        return 1;
    }
    std::cout << "WAVE37_PASS\n";
    return 0;
}
"""),
        bug_file="include/bloom/filter.hpp",
        bug_old="void clear() { std::fill(bits_.begin(), bits_.end(), 0); }",
        bug_new="void clear() { std::fill(bits_.begin(), bits_.end(), 1); }",
        run_config=bl_cfg,
        subtopic="cpp_bloom_clear_fill_ones_bug",
    ))

    # --- Train Repo 2: Garfield1002/jhr_skip_list (Unlicense) — Indexed Skip List ---
    repo2 = "Garfield1002/jhr_skip_list"
    jhr_hpp = read_repo_file("cpp", repo2, "jhr_skip_list.hpp")

    def jhr_ws(main_cpp: str) -> dict[str, str]:
        return {"jhr_skip_list.hpp": jhr_hpp, "main.cpp": main_cpp}

    jhr_cfg = {
        "cpp_sources": ["main.cpp"],
        "cpp_include_dirs": ["."],
        "entry": "main.cpp",
    }

    # B-cpp-05 (exec): Indexed Skip_List<int> insert, sorted random access at(i), find & remove
    _safe_add(train, errors, "w37_b_cpp_jhrsl_01", lambda: build_exec_row(
        task_id="w37_b_cpp_jhrsl_01",
        split="train",
        track=TRACK_B_NAME,
        language="cpp",
        oss_repo=repo2,
        oss_files=["jhr_skip_list.hpp"],
        workspace_files=jhr_ws(r"""#include <cstdlib>
#include <iostream>
#include <memory>
#include <vector>
#define JHR_SKIP_LIST_IMPLEMENTATION
#include "jhr_skip_list.hpp"

int main() {
    std::srand(42);
    jhr::Skip_List<int> sl;
    std::vector<int> vals = {40, 10, 50, 20, 30, 25, 60};
    for (int &v : vals) sl.insert(v);
    int len_before = static_cast<int>(sl.length());
    std::vector<int> ordered;
    for (size_t i = 0; i < sl.length(); ++i) ordered.push_back(sl.at(i));
    const int* f30 = sl.find(30);
    const int* f35 = sl.find(35);
    const int* removed = sl.remove(20);
    const int* f20_after = sl.find(20);
    std::cout << "{\"len_before\":" << len_before
              << ",\"f30\":" << (f30 ? *f30 : -1)
              << ",\"f35_null\":" << (f35 == nullptr ? "true" : "false")
              << ",\"removed\":" << (removed ? *removed : -1)
              << ",\"f20_after_null\":" << (f20_after == nullptr ? "true" : "false")
              << ",\"ordered\":[";
    for (size_t i = 0; i < ordered.size(); ++i) std::cout << (i ? "," : "") << ordered[i];
    std::cout << "]}\n";
    return 0;
}
"""),
        run_config=jhr_cfg,
        schema_description="JSON object with `len_before` (int), `f30` (int), `f35_null` (bool), `removed` (int), `f20_after_null` (bool), `ordered` (list of ints).",
        subtopic="cpp_indexed_skiplist_at_and_remove",
    ))

    # B-cpp-06 (exec): Indexed Skip_List<int> duplicate handling, empty checks & overflow exception
    _safe_add(train, errors, "w37_b_cpp_jhrsl_02", lambda: build_exec_row(
        task_id="w37_b_cpp_jhrsl_02",
        split="train",
        track=TRACK_B_NAME,
        language="cpp",
        oss_repo=repo2,
        oss_files=["jhr_skip_list.hpp"],
        workspace_files=jhr_ws(r"""#include <iostream>
#include <memory>
#include <stdexcept>
#define JHR_SKIP_LIST_IMPLEMENTATION
#include "jhr_skip_list.hpp"

int main() {
    jhr::Skip_List<int> sl;
    bool empty0 = sl.empty();
    int a = 15, b = 5, c = 25, d = 15;
    sl.insert(a);
    sl.insert(b);
    sl.insert(c);
    sl.insert(d); // duplicate update
    bool oob_threw = false;
    try {
        (void)sl.at(99);
    } catch (const std::overflow_error&) {
        oob_threw = true;
    }
    int at0 = sl.at(0), at1 = sl.at(1), at2 = sl.at(2);
    sl.remove(b);
    sl.remove(a);
    sl.remove(c);
    std::cout << "{\"empty0\":" << (empty0 ? "true" : "false")
              << ",\"at_vals\":[" << at0 << "," << at1 << "," << at2 << "]"
              << ",\"oob_threw\":" << (oob_threw ? "true" : "false")
              << ",\"empty_after\":" << (sl.empty() ? "true" : "false")
              << ",\"len_after\":" << sl.length() << "}\n";
    return 0;
}
"""),
        run_config=jhr_cfg,
        schema_description="JSON object with `empty0` (bool), `at_vals` (list of ints), `oob_threw` (bool), `empty_after` (bool), `len_after` (int).",
        subtopic="cpp_indexed_skiplist_bounds_and_empty",
    ))

    # B-cpp-07 (bugfix): Corrupted indexed at() width traversal condition in jhr_skip_list.hpp
    _safe_add(train, errors, "w37_b_cpp_jhrsl_03", lambda: build_bugfix_row(
        task_id="w37_b_cpp_jhrsl_03",
        split="train",
        track=TRACK_B_NAME,
        language="cpp",
        oss_repo=repo2,
        oss_files=["jhr_skip_list.hpp"],
        clean_workspace_files=jhr_ws(r"""#include <cstdlib>
#include <iostream>
#include <memory>
#include <vector>
#define JHR_SKIP_LIST_IMPLEMENTATION
#include "jhr_skip_list.hpp"

int main() {
    std::srand(42);
    jhr::Skip_List<int> sl;
    std::vector<int> vals = {90, 10, 70, 30, 50, 20, 80, 40, 60};
    for (int &v : vals) sl.insert(v);
    for (size_t i = 0; i < 9; ++i) {
        int want = static_cast<int>((i + 1) * 10);
        int got = sl.at(i);
        if (got != want) {
            std::cerr << "FAIL at(" << i << ")=" << got << " want=" << want << "\n";
            return 1;
        }
    }
    std::cout << "WAVE37_PASS\n";
    return 0;
}
"""),
        bug_file="jhr_skip_list.hpp",
        bug_old="    while (x->forward_[i - 1].node != nullptr &&\n           x->forward_[i - 1].width <= w) {",
        bug_new="    while (x->forward_[i - 1].node != nullptr &&\n           x->forward_[i - 1].width < w) {",
        run_config=jhr_cfg,
        subtopic="cpp_indexed_skiplist_at_width_bug",
    ))

    # B-cpp-08 (bugfix): Corrupted find() equality check in jhr_skip_list.hpp
    _safe_add(train, errors, "w37_b_cpp_jhrsl_04", lambda: build_bugfix_row(
        task_id="w37_b_cpp_jhrsl_04",
        split="train",
        track=TRACK_B_NAME,
        language="cpp",
        oss_repo=repo2,
        oss_files=["jhr_skip_list.hpp"],
        clean_workspace_files=jhr_ws(r"""#include <iostream>
#include <memory>
#include <vector>
#define JHR_SKIP_LIST_IMPLEMENTATION
#include "jhr_skip_list.hpp"

int main() {
    jhr::Skip_List<int> sl;
    std::vector<int> vals = {10, 20, 30, 40, 50};
    for (int &v : vals) sl.insert(v);
    const int* f30 = sl.find(30);
    const int* f25 = sl.find(25);
    if (!f30 || *f30 != 30 || f25 != nullptr) {
        std::cerr << "FAIL find broken\n";
        return 1;
    }
    std::cout << "WAVE37_PASS\n";
    return 0;
}
"""),
        bug_file="jhr_skip_list.hpp",
        bug_old="  if (*(x->ptr_) == ptr) return x->ptr_;",
        bug_new="  if (*(x->ptr_) != ptr) return x->ptr_;",
        run_config=jhr_cfg,
        subtopic="cpp_indexed_skiplist_find_cmp_bug",
    ))

    # --- Eval Repo: RobBa/count-min-sketch (MIT) — Templated Count-Min Sketch ---
    repo_ev = "RobBa/count-min-sketch"
    cms_hh = read_repo_file("cpp", repo_ev, "hashfunction.h")
    cms_ch = read_repo_file("cpp", repo_ev, "countminsketch.h")

    def rcms_ws(main_cpp: str) -> dict[str, str]:
        return {"hashfunction.h": cms_hh, "countminsketch.h": cms_ch, "main.cpp": main_cpp}

    rcms_cfg = {
        "cpp_sources": ["main.cpp"],
        "cpp_include_dirs": ["."],
        "entry": "main.cpp",
    }

    # B-cpp-ev-01 (exec): CountMinSketch<int> store, getCount, sketch addition/subtraction & reset
    _safe_add(eval_, errors, "w37_b_cpp_cms_ev01", lambda: build_exec_row(
        task_id="w37_b_cpp_cms_ev01",
        split="eval",
        track=TRACK_B_NAME,
        language="cpp",
        oss_repo=repo_ev,
        oss_files=["hashfunction.h", "countminsketch.h"],
        workspace_files=rcms_ws(r"""#include <cmath>
#include <cstdlib>
#include <iostream>
#include "countminsketch.h"

template<> const std::hash<int> HashFunction<int>::objHash{};
template<> const std::hash<int> HashFunction<int>::intHash{};

int main() {
    srand(42);
    CountMinSketch<int> s1(512, 4);
    CountMinSketch<int> s2(512, 4);
    for (int i = 0; i < 7; ++i) s1.store(101);
    for (int i = 0; i < 3; ++i) s1.store(202);
    for (int i = 0; i < 5; ++i) s2.store(101);
    for (int i = 0; i < 4; ++i) s2.store(303);

    unsigned int c101_before = s1.getCount(101);
    s1 + s2;
    unsigned int c101_sum = s1.getCount(101);
    unsigned int c303_sum = s1.getCount(303);
    unsigned int c_miss = s1.getCount(999999);
    s1 - s2;
    unsigned int c101_after_sub = s1.getCount(101);
    s1.reset();
    unsigned int c101_after_reset = s1.getCount(101);

    std::cout << "{\"c101_before\":" << c101_before
              << ",\"c101_sum\":" << c101_sum
              << ",\"c303_sum\":" << c303_sum
              << ",\"c_miss\":" << c_miss
              << ",\"c101_after_sub\":" << c101_after_sub
              << ",\"c101_after_reset\":" << c101_after_reset << "}\n";
    return 0;
}
"""),
        run_config=rcms_cfg,
        schema_description="JSON object with `c101_before` (int), `c101_sum` (int), `c303_sum` (int), `c_miss` (int), `c101_after_sub` (int), `c101_after_reset` (int).",
        subtopic="cpp_cms_merge_sub_reset",
    ))

    # B-cpp-ev-02 (bugfix): Corrupted getCount taking max instead of min in countminsketch.h
    _safe_add(eval_, errors, "w37_b_cpp_cms_ev02", lambda: build_bugfix_row(
        task_id="w37_b_cpp_cms_ev02",
        split="eval",
        track=TRACK_B_NAME,
        language="cpp",
        oss_repo=repo_ev,
        oss_files=["hashfunction.h", "countminsketch.h"],
        clean_workspace_files=rcms_ws(r"""#include <cmath>
#include <cstdlib>
#include <iostream>
#include "countminsketch.h"

template<> const std::hash<int> HashFunction<int>::objHash{};
template<> const std::hash<int> HashFunction<int>::intHash{};

int main() {
    srand(42);
    CountMinSketch<int> sk(37, 6);
    for (int k = 1; k <= 30; ++k) {
        for (int c = 0; c < 10; ++c) sk.store(k * 97);
    }
    unsigned int total = 0;
    for (int j = 0; j < 10; ++j) {
        int probe = 77770 + j;
        sk.store(probe);
        sk.store(probe);
        total += sk.getCount(probe);
    }
    if (total > 40) {
        std::cerr << "FAIL total=" << total << " (expected <= 40, min-sketch estimate)\n";
        return 1;
    }
    std::cout << "WAVE37_PASS\n";
    return 0;
}
"""),
        bug_file="countminsketch.h",
        bug_old="    minVal = std::min(minVal, counts[i][hashedIndex]);",
        bug_new="    minVal = (i == 0) ? counts[i][hashedIndex] : std::max(minVal, counts[i][hashedIndex]);",
        run_config=rcms_cfg,
        subtopic="cpp_cms_getcount_max_bug",
    ))


# ===========================================================================
# Python (8 train + 2 eval):
#   Train 1: GiacomoSaccaggi/CardinalityKit (MIT) — HyperLogLog & Flajolet-Martin Sketches
#   Train 2: nhirakawa/BM25 (MIT) — Inverted Index + BM25 Ranking Query Engine
#   Eval:    rajathagasthya/cuckoopy (MIT) — Pure-Python FNV64 Cuckoo Filter
# ===========================================================================

def _build_python_track_b(
    train: list[dict[str, Any]],
    eval_: list[dict[str, Any]],
    errors: list[dict[str, str]],
) -> None:
    # --- Train Repo 1: GiacomoSaccaggi/CardinalityKit (MIT) ---
    repo1 = "GiacomoSaccaggi/CardinalityKit"
    hll_py = read_repo_file("python", repo1, "cardinalitykit/algorithms/hyperloglog.py")
    fm_py = read_repo_file("python", repo1, "cardinalitykit/algorithms/flajolet_martin.py")

    def ck_ws(driver_py: str) -> dict[str, str]:
        return {"hyperloglog.py": hll_py, "flajolet_martin.py": fm_py, "driver.py": driver_py}

    ck_cfg = {"entry": "driver.py"}

    # B-py-01 (exec): HyperLogLogEstimator small-range linear counting & duplicate idempotence
    _safe_add(train, errors, "w37_b_py_ck_01", lambda: build_exec_row(
        task_id="w37_b_py_ck_01",
        split="train",
        track=TRACK_B_NAME,
        language="python",
        oss_repo=repo1,
        oss_files=["cardinalitykit/algorithms/hyperloglog.py", "cardinalitykit/algorithms/flajolet_martin.py"],
        workspace_files=ck_ws(r"""import hashlib, json
from hyperloglog import HyperLogLogEstimator

def h32(s: str) -> str:
    return format(int(hashlib.sha256(s.encode()).hexdigest()[:8], 16), "032b")

est = HyperLogLogEstimator(k=6)
for i in range(40):
    est.update(h32(f"item_{i}"))
c1 = round(est.estimate(), 4)
for i in range(40):
    est.update(h32(f"item_{i}"))
c2 = round(est.estimate(), 4)
nonzero = sum(1 for b in est.buckets if b > 0)
out = {
    "m": est.m,
    "nonzero_buckets": nonzero,
    "est1": c1,
    "idempotent": c1 == c2,
    "within_range": 25.0 <= c1 <= 55.0,
}
print(json.dumps(out))
"""),
        run_config=ck_cfg,
        schema_description="JSON object with `m` (int), `nonzero_buckets` (int), `est1` (float), `idempotent` (bool), `within_range` (bool).",
        subtopic="py_hll_small_range_idempotence",
    ))

    # B-py-02 (exec): FlajoletMartinEstimator & HyperLogLog large-stream harmonic mean comparison
    _safe_add(train, errors, "w37_b_py_ck_02", lambda: build_exec_row(
        task_id="w37_b_py_ck_02",
        split="train",
        track=TRACK_B_NAME,
        language="python",
        oss_repo=repo1,
        oss_files=["cardinalitykit/algorithms/hyperloglog.py", "cardinalitykit/algorithms/flajolet_martin.py"],
        workspace_files=ck_ws(r"""import hashlib, json
from hyperloglog import HyperLogLogEstimator
from flajolet_martin import FlajoletMartinEstimator

def h32(s: str) -> str:
    return format(int(hashlib.md5(s.encode()).hexdigest()[:8], 16), "032b")

hll = HyperLogLogEstimator(k=8)
fm = FlajoletMartinEstimator()
for i in range(800):
    hv = h32(f"row_{i}")
    hll.update(hv)
    fm.update(hv)
hll_est = round(hll.estimate(), 4)
fm_est = round(fm.estimate(), 4)
out = {
    "hll_est": hll_est,
    "fm_est": fm_est,
    "hll_zeros": sum(1 for b in hll.buckets if b == 0),
    "fm_ones": sum(1 for c in fm.bitmap if c == "1"),
}
print(json.dumps(out))
"""),
        run_config=ck_cfg,
        schema_description="JSON object with `hll_est` (float), `fm_est` (float), `hll_zeros` (int), `fm_ones` (int).",
        subtopic="py_hll_and_flajolet_martin",
    ))

    # B-py-03 (bugfix): Corrupted bucket register update (min instead of max) in hyperloglog.py
    _safe_add(train, errors, "w37_b_py_ck_03", lambda: build_bugfix_row(
        task_id="w37_b_py_ck_03",
        split="train",
        track=TRACK_B_NAME,
        language="python",
        oss_repo=repo1,
        oss_files=["cardinalitykit/algorithms/hyperloglog.py", "cardinalitykit/algorithms/flajolet_martin.py"],
        clean_workspace_files=ck_ws(r"""import hashlib, sys
from hyperloglog import HyperLogLogEstimator

def h32(s: str) -> str:
    return format(int(hashlib.sha256(s.encode()).hexdigest()[:8], 16), "032b")

est = HyperLogLogEstimator(k=6)
for i in range(500):
    est.update(h32(f"k_{i}"))
val = est.estimate()
if not (350.0 <= val <= 650.0):
    print(f"FAIL est={val} out of expected range", file=sys.stderr)
    sys.exit(1)
print("WAVE37_PASS")
"""),
        bug_file="hyperloglog.py",
        bug_old="self.buckets[j] = max(self.buckets[j], rank)",
        bug_new="self.buckets[j] = min(self.buckets[j], rank)",
        run_config=ck_cfg,
        subtopic="py_hll_bucket_min_bug",
    ))

    # B-py-04 (bugfix): Corrupted Flajolet-Martin trailing-zero rank loop in flajolet_martin.py
    _safe_add(train, errors, "w37_b_py_ck_04", lambda: build_bugfix_row(
        task_id="w37_b_py_ck_04",
        split="train",
        track=TRACK_B_NAME,
        language="python",
        oss_repo=repo1,
        oss_files=["cardinalitykit/algorithms/hyperloglog.py", "cardinalitykit/algorithms/flajolet_martin.py"],
        clean_workspace_files=ck_ws(r"""import sys
from flajolet_martin import FlajoletMartinEstimator

fm = FlajoletMartinEstimator()
# Trailing zero counts: 0, 1, 2, 3 -> bitmap[0..3] = '1', r = 4, est = 16 / 0.77351
for h in ["0001", "0010", "0100", "1000"]:
    fm.update(h)
est = fm.estimate()
want = 16 / 0.77351
if abs(est - want) > 1e-4:
    print(f"FAIL est={est} want={want}", file=sys.stderr)
    sys.exit(1)
print("WAVE37_PASS")
"""),
        bug_file="flajolet_martin.py",
        bug_old='            if c == "0":\n                rank += 1',
        bug_new='            if c == "1":\n                rank += 1',
        run_config=ck_cfg,
        subtopic="py_fm_trailing_zero_bug",
    ))

    # --- Train Repo 2: nhirakawa/BM25 (MIT) ---
    repo2 = "nhirakawa/BM25"
    bm_files = ["src/invdx.py", "src/rank.py", "src/query.py"]
    invdx_py = read_repo_file("python", repo2, "src/invdx.py")
    rank_py = read_repo_file("python", repo2, "src/rank.py")
    query_py = read_repo_file("python", repo2, "src/query.py")

    def bm_ws(driver_py: str) -> dict[str, str]:
        return {
            "invdx.py": invdx_py,
            "rank.py": rank_py,
            "query.py": query_py,
            "driver.py": driver_py,
        }

    bm_cfg = {"entry": "driver.py"}

    # B-py-05 (exec): InvertedIndex + DocumentLengthTable + BM25 QueryProcessor ranking
    _safe_add(train, errors, "w37_b_py_bm25_01", lambda: build_exec_row(
        task_id="w37_b_py_bm25_01",
        split="train",
        track=TRACK_B_NAME,
        language="python",
        oss_repo=repo2,
        oss_files=bm_files,
        workspace_files=bm_ws(r"""import json
from invdx import build_data_structures
from query import QueryProcessor

corpus = {
    "d1": ["btree", "storage", "engine", "wal", "btree"],
    "d2": ["lsm", "memtable", "sstable", "wal", "compaction"],
    "d3": ["bloom", "cuckoo", "filter", "sketch", "index"],
    "d4": ["btree", "index", "query", "btree", "btree"],
}
idx, dlt = build_data_structures(corpus)
qp = QueryProcessor([["btree", "wal"]], corpus)
res = qp.run()[0]
ranked = sorted(res.items(), key=lambda kv: (-kv[1], kv[0]))
out = {
    "avdl": round(dlt.get_average_length(), 4),
    "btree_df": idx.get_document_frequency("btree", "d4"),
    "top_doc": ranked[0][0],
    "ranking": [k for k, _ in ranked],
    "scores": {k: round(v, 4) for k, v in ranked},
}
print(json.dumps(out))
"""),
        run_config=bm_cfg,
        schema_description="JSON object with `avdl` (float), `btree_df` (int), `top_doc` (string), `ranking` (list of strings), `scores` (dict of string->float).",
        subtopic="py_bm25_inverted_index_ranking",
    ))

    # B-py-06 (exec): BM25 document length normalization across short vs long matching docs
    _safe_add(train, errors, "w37_b_py_bm25_02", lambda: build_exec_row(
        task_id="w37_b_py_bm25_02",
        split="train",
        track=TRACK_B_NAME,
        language="python",
        oss_repo=repo2,
        oss_files=bm_files,
        workspace_files=bm_ws(r"""import json
from invdx import build_data_structures
from query import QueryProcessor

corpus = {
    "short": ["raft", "log"],
    "long": ["raft", "log", "pad1", "pad2", "pad3", "pad4", "pad5", "pad6", "pad7", "pad8"],
    "other1": ["merkle", "tree", "hash"],
    "other2": ["crdt", "clock", "merge"],
    "other3": ["bloom", "sketch", "count"],
}
qp = QueryProcessor([["raft"]], corpus)
res = qp.run()[0]
out = {
    "short_score": round(res["short"], 4),
    "long_score": round(res["long"], 4),
    "short_beats_long": res["short"] > res["long"],
    "matched_count": len(res),
}
print(json.dumps(out))
"""),
        run_config=bm_cfg,
        schema_description="JSON object with `short_score` (float), `long_score` (float), `short_beats_long` (bool), `matched_count` (int).",
        subtopic="py_bm25_length_normalization",
    ))

    # B-py-07 (bugfix): Corrupted BM25 K length normalization formula in rank.py
    _safe_add(train, errors, "w37_b_py_bm25_03", lambda: build_bugfix_row(
        task_id="w37_b_py_bm25_03",
        split="train",
        track=TRACK_B_NAME,
        language="python",
        oss_repo=repo2,
        oss_files=bm_files,
        clean_workspace_files=bm_ws(r"""import sys
from rank import compute_K, score_BM25

k_short = compute_K(2, 10)
k_long = compute_K(20, 10)
if not (k_short < k_long and abs(k_short - 0.48) < 1e-6 and abs(k_long - 2.1) < 1e-6):
    print(f"FAIL k_short={k_short} k_long={k_long}", file=sys.stderr)
    sys.exit(1)
s_short = score_BM25(n=1, f=1, qf=1, r=0, N=10, dl=2, avdl=10)
s_long = score_BM25(n=1, f=1, qf=1, r=0, N=10, dl=20, avdl=10)
if not (s_short > s_long):
    print(f"FAIL s_short={s_short} <= s_long={s_long}", file=sys.stderr)
    sys.exit(1)
print("WAVE37_PASS")
"""),
        bug_file="rank.py",
        bug_old="return k1 * ((1-b) + b * (float(dl)/float(avdl)) )",
        bug_new="return k1 * ((1-b) + b * (float(avdl)/float(dl)) )",
        run_config=bm_cfg,
        subtopic="py_bm25_compute_k_inversion",
    ))

    # B-py-08 (bugfix): QueryProcessor overwrites instead of summing multi-term scores in query.py
    _safe_add(train, errors, "w37_b_py_bm25_04", lambda: build_bugfix_row(
        task_id="w37_b_py_bm25_04",
        split="train",
        track=TRACK_B_NAME,
        language="python",
        oss_repo=repo2,
        oss_files=bm_files,
        clean_workspace_files=bm_ws(r"""import sys
from invdx import build_data_structures
from query import QueryProcessor

corpus = {
    "both": ["wal", "btree", "disk"],
    "only1": ["wal", "other", "misc"],
    "only2": ["btree", "other", "misc"],
    "none1": ["x", "y", "z"],
    "none2": ["p", "q", "r"],
    "none3": ["m", "n", "o"],
}
qp = QueryProcessor([["wal", "btree"]], corpus)
res = qp.run()[0]
if not (res["both"] > res["only1"] * 1.5 and res["both"] > res["only2"] * 1.5):
    print(f"FAIL multi-term sum broken: {res}", file=sys.stderr)
    sys.exit(1)
print("WAVE37_PASS")
"""),
        bug_file="query.py",
        bug_old="query_result[docid] += score",
        bug_new="query_result[docid] = score",
        run_config=bm_cfg,
        subtopic="py_bm25_multi_term_overwrite_bug",
    ))

    # --- Eval Repo: rajathagasthya/cuckoopy (MIT) ---
    repo_ev = "rajathagasthya/cuckoopy"
    cp_files = [
        "cuckoopy/__init__.py",
        "cuckoopy/bucket.py",
        "cuckoopy/cuckoofilter.py",
        "cuckoopy/exceptions.py",
        "cuckoopy/hashutils.py",
    ]
    cp_srcs = {f: read_repo_file("python", repo_ev, f) for f in cp_files}

    def cp_ws(driver_py: str) -> dict[str, str]:
        return {**cp_srcs, "driver.py": driver_py}

    cp_cfg = {"entry": "driver.py"}

    # B-py-ev-01 (exec): CuckooFilter insert/contains/delete/load_factor with FNV64 fingerprints
    _safe_add(eval_, errors, "w37_b_py_cuckoopy_ev01", lambda: build_exec_row(
        task_id="w37_b_py_cuckoopy_ev01",
        split="eval",
        track=TRACK_B_NAME,
        language="python",
        oss_repo=repo_ev,
        oss_files=cp_files,
        workspace_files=cp_ws(r"""import json, random
from cuckoopy import CuckooFilter

random.seed(42)
cf = CuckooFilter(capacity=64, bucket_size=4, fingerprint_size=2)
items = [f"key_{i}" for i in range(16)]
for it in items:
    cf.insert(it)
all_present = all(it in cf for it in items)
sz_before = len(cf)
del_ok = cf.delete("key_5")
del_miss = cf.delete("absent_key_xyz")
out = {
    "all_present": all_present,
    "sz_before": sz_before,
    "del_ok": del_ok,
    "del_miss": del_miss,
    "key5_after": "key_5" in cf,
    "key6_after": "key_6" in cf,
    "sz_after": len(cf),
}
print(json.dumps(out))
"""),
        run_config=cp_cfg,
        schema_description="JSON object with `all_present` (bool), `sz_before` (int), `del_ok` (bool), `del_miss` (bool), `key5_after` (bool), `key6_after` (bool), `sz_after` (int).",
        subtopic="py_cuckoo_filter_crud",
    ))

    # B-py-ev-02 (bugfix): Corrupted alternate bucket XOR calculation in cuckoofilter.py
    _safe_add(eval_, errors, "w37_b_py_cuckoopy_ev02", lambda: build_bugfix_row(
        task_id="w37_b_py_cuckoopy_ev02",
        split="eval",
        track=TRACK_B_NAME,
        language="python",
        oss_repo=repo_ev,
        oss_files=cp_files,
        clean_workspace_files=cp_ws(r"""import random, sys
from cuckoopy import CuckooFilter

random.seed(7)
# Small capacity=16 (power of 2) with 40 items forces cuckoo kick displacements!
cf = CuckooFilter(capacity=16, bucket_size=4, fingerprint_size=2)
items = [f"rec_{i}" for i in range(40)]
for it in items:
    cf.insert(it)
for it in items:
    if it not in cf:
        print(f"FAIL displaced item {it} lost after kicks!", file=sys.stderr)
        sys.exit(1)
print("WAVE37_PASS")
"""),
        bug_file="cuckoopy/cuckoofilter.py",
        bug_old="return fingerprint in self.buckets[i] or fingerprint in self.buckets[j]",
        bug_new="return fingerprint in self.buckets[i] and fingerprint in self.buckets[j]",
        run_config=cp_cfg,
        subtopic="py_cuckoo_contains_and_bug",
    ))


# ===========================================================================
# TypeScript (8 train + 2 eval):
#   Train 1: localvoid/ndx (MIT) — Trie-based BM25 Full-Text Inverted Index
#   Train 2: rawify/BloomFilter.js (MIT) — Enhanced Double-Hashing Bloom Filter
#   Eval:    lemire/TypedFastBitSet.js (Apache-2.0) — TypedArray Fast BitSet
# ===========================================================================

def _build_ts_track_b(
    train: list[dict[str, Any]],
    eval_: list[dict[str, Any]],
    errors: list[dict[str, str]],
) -> None:
    # --- Train Repo 1: localvoid/ndx (MIT) ---
    repo1 = "localvoid/ndx"
    ndx_idx = read_repo_file("typescript", repo1, "src/index.ts")
    ndx_qry = read_repo_file("typescript", repo1, "src/query.ts")

    def ndx_ws(driver_ts: str) -> dict[str, str]:
        return {"src/index.ts": ndx_idx, "src/query.ts": ndx_qry, "driver.ts": driver_ts}

    ndx_cfg = {"entry": "driver.ts", "ts_no_check": True}

    # B-ts-01 (exec): Multi-field BM25 indexing, field-boost query ranking & prefix expansion
    _safe_add(train, errors, "w37_b_ts_ndx_01", lambda: build_exec_row(
        task_id="w37_b_ts_ndx_01",
        split="train",
        track=TRACK_B_NAME,
        language="typescript",
        oss_repo=repo1,
        oss_files=["src/index.ts", "src/query.ts"],
        workspace_files=ndx_ws(r"""import { createIndex, indexAdd } from "./src/index";
import { indexQuery } from "./src/query";

type Doc = { id: string; title: string; body: string };
const tok = (s: string) => s.split(/\s+/);
const flt = (s: string) => s.toLowerCase();
const idx = createIndex<string>(2, tok, flt);
const getters = [(d: Doc) => d.title, (d: Doc) => d.body];
const docs: Doc[] = [
    { id: "d1", title: "WAL Recovery", body: "write ahead log crash recovery" },
    { id: "d2", title: "LSM Compaction", body: "sstable merge and wal flush" },
    { id: "d3", title: "Bloom Filter", body: "probabilistic membership test" },
];
for (const d of docs) indexAdd(idx, getters, d.id, d);

const rWal = indexQuery(idx, [2, 1], 1.2, 0.75, "wal");
const rBloom = indexQuery(idx, [2, 1], 1.2, 0.75, "bloom");
console.log(JSON.stringify({
    wal_keys: rWal.map((r) => r.key),
    wal_top_gt_second: rWal.length === 2 && rWal[0].score > rWal[1].score,
    bloom_keys: rBloom.map((r) => r.key),
    doc_count: idx.docs.size,
}));
"""),
        run_config=ndx_cfg,
        schema_description="JSON object with `wal_keys` (list of strings), `wal_top_gt_second` (bool), `bloom_keys` (list of strings), `doc_count` (int).",
        subtopic="ts_ndx_bm25_multifield",
    ))

    # B-ts-02 (exec): Document removal & indexVacuum garbage collection
    _safe_add(train, errors, "w37_b_ts_ndx_02", lambda: build_exec_row(
        task_id="w37_b_ts_ndx_02",
        split="train",
        track=TRACK_B_NAME,
        language="typescript",
        oss_repo=repo1,
        oss_files=["src/index.ts", "src/query.ts"],
        workspace_files=ndx_ws(r"""import { createIndex, indexAdd, indexRemove, indexVacuum } from "./src/index";
import { indexQuery } from "./src/query";

const tok = (s: string) => s.split(/\s+/);
const flt = (s: string) => s.toLowerCase();
const idx = createIndex<number>(1, tok, flt);
const getters = [(s: string) => s];
indexAdd(idx, getters, 1, "merkle tree proof");
indexAdd(idx, getters, 2, "merkle search tree");
indexAdd(idx, getters, 3, "vector clock crdt");

const before = indexQuery(idx, [1], 1.2, 0.75, "merkle").map((r) => r.key);
indexRemove(idx, 1);
const afterDel = indexQuery(idx, [1], 1.2, 0.75, "merkle").map((r) => r.key);
const removedBeforeVac = idx.removed;
indexVacuum(idx);
const afterVac = indexQuery(idx, [1], 1.2, 0.75, "merkle").map((r) => r.key);
console.log(JSON.stringify({
    before_len: before.length,
    after_del: afterDel,
    removed_before_vac: removedBeforeVac,
    removed_after_vac: idx.removed,
    after_vac: afterVac,
}));
"""),
        run_config=ndx_cfg,
        schema_description="JSON object with `before_len` (int), `after_del` (list of ints), `removed_before_vac` (int), `removed_after_vac` (int), `after_vac` (list of ints).",
        subtopic="ts_ndx_remove_and_vacuum",
    ))

    # B-ts-03 (bugfix): Corrupted descending sort order in src/query.ts
    _safe_add(train, errors, "w37_b_ts_ndx_03", lambda: build_bugfix_row(
        task_id="w37_b_ts_ndx_03",
        split="train",
        track=TRACK_B_NAME,
        language="typescript",
        oss_repo=repo1,
        oss_files=["src/index.ts", "src/query.ts"],
        clean_workspace_files=ndx_ws(r"""import { createIndex, indexAdd } from "./src/index";
import { indexQuery } from "./src/query";

type D = { id: string; title: string; body: string };
const tok = (s: string) => s.split(/\s+/);
const flt = (s: string) => s.toLowerCase();
const idx = createIndex<string>(2, tok, flt);
const g = [(d: D) => d.title, (d: D) => d.body];
indexAdd(idx, g, "low", { id: "low", title: "other", body: "raft" });
indexAdd(idx, g, "high", { id: "high", title: "raft raft", body: "raft consensus" });
const res = indexQuery(idx, [3, 1], 1.2, 0.75, "raft");
if (res.length !== 2 || res[0].key !== "high" || !(res[0].score > res[1].score)) {
    console.error("FAIL ranking:", res);
    process.exit(1);
}
console.log("WAVE37_PASS");
"""),
        bug_file="src/query.ts",
        bug_old="const sortByScore = (\n  a: QueryResult<any>,\n  b: QueryResult<any>,\n) => b.score - a.score;",
        bug_new="const sortByScore = (\n  a: QueryResult<any>,\n  b: QueryResult<any>,\n) => a.score - b.score;",
        run_config=ndx_cfg,
        subtopic="ts_ndx_sort_direction_bug",
    ))

    # B-ts-04 (bugfix): Removed documents not excluded in query scoring in src/query.ts
    _safe_add(train, errors, "w37_b_ts_ndx_04", lambda: build_bugfix_row(
        task_id="w37_b_ts_ndx_04",
        split="train",
        track=TRACK_B_NAME,
        language="typescript",
        oss_repo=repo1,
        oss_files=["src/index.ts", "src/query.ts"],
        clean_workspace_files=ndx_ws(r"""import { createIndex, indexAdd, indexRemove } from "./src/index";
import { indexQuery } from "./src/query";

const tok = (s: string) => s.split(/\s+/);
const flt = (s: string) => s.toLowerCase();
const idx = createIndex<string>(1, tok, flt);
const g = [(s: string) => s];
indexAdd(idx, g, "keep", "bitcask storage");
indexAdd(idx, g, "gone", "bitcask storage");
indexRemove(idx, "gone");
const res = indexQuery(idx, [1], 1.2, 0.75, "bitcask");
if (res.length !== 1 || res[0].key !== "keep") {
    console.error("FAIL removed doc appeared:", res);
    process.exit(1);
}
console.log("WAVE37_PASS");
"""),
        bug_file="src/query.ts",
        bug_old="              if (pointer.details.removed === false) {\n                let score = 0;",
        bug_new="              if (pointer.details.removed === true) {\n                let score = 0;",
        run_config=ndx_cfg,
        subtopic="ts_ndx_removed_filter_bug",
    ))

    # --- Train Repo 2: rawify/BloomFilter.js (MIT) ---
    repo2 = "rawify/BloomFilter.js"
    rbf_ts = read_repo_file("typescript", repo2, "src/bloomfilter.ts")

    def rbf_ws(driver_ts: str) -> dict[str, str]:
        return {"src/bloomfilter.ts": rbf_ts, "driver.ts": driver_ts}

    rbf_cfg = {"entry": "driver.ts", "ts_no_check": True}

    # B-ts-05 (exec): BloomFilter add, mightContain, popcount, estimatedCardinality & JSON roundtrip
    _safe_add(train, errors, "w37_b_ts_bloom_01", lambda: build_exec_row(
        task_id="w37_b_ts_bloom_01",
        split="train",
        track=TRACK_B_NAME,
        language="typescript",
        oss_repo=repo2,
        oss_files=["src/bloomfilter.ts"],
        workspace_files=rbf_ws(r"""import { BloomFilter } from "./src/bloomfilter";

const bf = new BloomFilter({ bitCount: 512, hashCount: 4 });
const keys = ["wal", "lsm", "btree", "sstable", "memtable", "cuckoo", "bloom", "hll"];
for (const k of keys) bf.add(k);
const allHit = keys.every((k) => bf.mightContain(k));
const missAbsent = !bf.mightContain("definitely_not_inserted_98765");
const rt = BloomFilter.fromJSON(bf.toJSON());
console.log(JSON.stringify({
    bit_count: bf.bitCount,
    hash_count: bf.hashCount,
    set_bits: bf.countSetBits(),
    all_hit: allHit,
    miss_absent: missAbsent,
    rt_set_bits: rt.countSetBits(),
    rt_has_lsm: rt.mightContain("lsm"),
}));
"""),
        run_config=rbf_cfg,
        schema_description="JSON object with `bit_count` (int), `hash_count` (int), `set_bits` (int), `all_hit` (bool), `miss_absent` (bool), `rt_set_bits` (int), `rt_has_lsm` (bool).",
        subtopic="ts_bloom_popcount_and_json",
    ))

    # B-ts-06 (exec): BloomFilter capacity/errorRate sizing + power-of-two bitmask + clear
    _safe_add(train, errors, "w37_b_ts_bloom_02", lambda: build_exec_row(
        task_id="w37_b_ts_bloom_02",
        split="train",
        track=TRACK_B_NAME,
        language="typescript",
        oss_repo=repo2,
        oss_files=["src/bloomfilter.ts"],
        workspace_files=rbf_ws(r"""import { BloomFilter } from "./src/bloomfilter";

const bf = new BloomFilter({ capacity: 100, errorRate: 0.01, usePowerOfTwoBits: true });
for (let i = 0; i < 30; i++) bf.add(`doc_${i}`);
const est = Math.round(bf.estimatedCardinality());
const beforeClear = bf.countSetBits();
bf.clear();
console.log(JSON.stringify({
    bit_count: bf.bitCount,
    hash_count: bf.hashCount,
    before_clear: beforeClear,
    est_in_range: est >= 20 && est <= 40,
    after_clear: bf.countSetBits(),
    has_doc0_after: bf.mightContain("doc_0"),
}));
"""),
        run_config=rbf_cfg,
        schema_description="JSON object with `bit_count` (int), `hash_count` (int), `before_clear` (int), `est_in_range` (bool), `after_clear` (int), `has_doc0_after` (bool).",
        subtopic="ts_bloom_pow2_cardinality",
    ))

    # B-ts-07 (bugfix): Corrupted mightContain early return in src/bloomfilter.ts
    _safe_add(train, errors, "w37_b_ts_bloom_03", lambda: build_bugfix_row(
        task_id="w37_b_ts_bloom_03",
        split="train",
        track=TRACK_B_NAME,
        language="typescript",
        oss_repo=repo2,
        oss_files=["src/bloomfilter.ts"],
        clean_workspace_files=rbf_ws(r"""import { BloomFilter } from "./src/bloomfilter";

const bf = new BloomFilter({ bitCount: 256, hashCount: 4 });
bf.add("alpha");
bf.add("beta");
if (!bf.mightContain("alpha") || !bf.mightContain("beta") || bf.mightContain("omega_absent_99")) {
    console.error("FAIL membership check broken");
    process.exit(1);
}
console.log("WAVE37_PASS");
"""),
        bug_file="src/bloomfilter.ts",
        bug_old="if (!getBit(this._bitset, bitIndex)) return false; // definitely not present",
        bug_new="if (getBit(this._bitset, bitIndex)) return true; // definitely not present",
        run_config=rbf_cfg,
        subtopic="ts_bloom_mightcontain_early_true_bug",
    ))

    # B-ts-08 (bugfix): Corrupted clear() failing to reset bitset in src/bloomfilter.ts
    _safe_add(train, errors, "w37_b_ts_bloom_04", lambda: build_bugfix_row(
        task_id="w37_b_ts_bloom_04",
        split="train",
        track=TRACK_B_NAME,
        language="typescript",
        oss_repo=repo2,
        oss_files=["src/bloomfilter.ts"],
        clean_workspace_files=rbf_ws(r"""import { BloomFilter } from "./src/bloomfilter";

const bf = new BloomFilter({ bitCount: 256, hashCount: 3 });
bf.add("item1");
bf.add("item2");
bf.clear();
if (bf.countSetBits() !== 0 || bf.mightContain("item1")) {
    console.error("FAIL clear did not zero bitset:", bf.countSetBits());
    process.exit(1);
}
console.log("WAVE37_PASS");
"""),
        bug_file="src/bloomfilter.ts",
        bug_old="this._bitset.fill(0);",
        bug_new="this._bitset.fill(1);",
        run_config=rbf_cfg,
        subtopic="ts_bloom_clear_bug",
    ))

    # --- Eval Repo: lemire/TypedFastBitSet.js (Apache-2.0) ---
    repo_ev = "lemire/TypedFastBitSet.js"
    tfb_ts = read_repo_file("typescript", repo_ev, "src/TypedFastBitSet.ts")
    tfb_utils = read_repo_file("typescript", repo_ev, "src/utils.ts")

    def tfb_ws(driver_ts: str) -> dict[str, str]:
        return {"src/TypedFastBitSet.ts": tfb_ts, "src/utils.ts": tfb_utils, "driver.ts": driver_ts}

    tfb_cfg = {"entry": "driver.ts", "ts_no_check": True}

    # B-ts-ev-01 (exec): TypedFastBitSet union/intersection/difference/change & array/range ops
    _safe_add(eval_, errors, "w37_b_ts_fastbitset_ev01", lambda: build_exec_row(
        task_id="w37_b_ts_fastbitset_ev01",
        split="eval",
        track=TRACK_B_NAME,
        language="typescript",
        oss_repo=repo_ev,
        oss_files=["src/TypedFastBitSet.ts", "src/utils.ts"],
        workspace_files=tfb_ws(r"""import { TypedFastBitSet } from "./src/TypedFastBitSet";

const a = new TypedFastBitSet([1, 5, 32, 65, 100]);
const b = new TypedFastBitSet([5, 32, 70, 100, 128]);
const inter = a.new_intersection(b);
const diff = a.new_difference(b);
const sym = a.new_change(b);
a.union(b);
console.log(JSON.stringify({
    inter: inter.array(),
    diff: diff.array(),
    sym: sym.array(),
    union_size: a.size(),
    has_128: a.has(128),
    has_64: a.has(64),
}));
"""),
        run_config=tfb_cfg,
        schema_description="JSON object with `inter` (list of ints), `diff` (list of ints), `sym` (list of ints), `union_size` (int), `has_128` (bool), `has_64` (bool).",
        subtopic="ts_fastbitset_set_algebra",
    ))

    # B-ts-ev-02 (bugfix): Corrupted has() bit test in src/TypedFastBitSet.ts
    _safe_add(eval_, errors, "w37_b_ts_fastbitset_ev02", lambda: build_bugfix_row(
        task_id="w37_b_ts_fastbitset_ev02",
        split="eval",
        track=TRACK_B_NAME,
        language="typescript",
        oss_repo=repo_ev,
        oss_files=["src/TypedFastBitSet.ts", "src/utils.ts"],
        clean_workspace_files=tfb_ws(r"""import { TypedFastBitSet } from "./src/TypedFastBitSet";

const bs = new TypedFastBitSet([0, 7, 31, 32, 95]);
if (!bs.has(0) || !bs.has(32) || !bs.has(95) || bs.has(1) || bs.has(33)) {
    console.error("FAIL has() broken");
    process.exit(1);
}
bs.remove(32);
if (bs.has(32) || bs.size() !== 4) {
    console.error("FAIL remove(32) broken");
    process.exit(1);
}
console.log("WAVE37_PASS");
"""),
        bug_file="src/TypedFastBitSet.ts",
        bug_old="return (this.words[index >>> 5] & (1 << index)) !== 0;",
        bug_new="return (this.words[index >>> 5] & (1 << index)) === 0;",
        run_config=tfb_cfg,
        subtopic="ts_fastbitset_has_invert_bug",
    ))


# ===========================================================================
# OCaml (8 train + 2 eval):
#   Train 1: pqwy/psq (ISC) — Functional Priority Search Queue
#   Train 2: mirage/bloomf (MIT) — Partitioned Coprime Bloom Filter
#   Eval:    patricoferris/ocaml-search (MIT) — TF-IDF Full-Text Search Index
# ===========================================================================

_OCAML_STDLIB_BITV_ML = r"""(* Minimal pure-stdlib Bitv module backing mirage/bloomf *)
type t = { len : int; buf : bytes }

let create len v =
  if len < 0 then invalid_arg "Bitv.create";
  let nbytes = (len + 7) / 8 in
  let buf = Bytes.make nbytes (if v then '\255' else '\000') in
  { len; buf }

let copy t = { len = t.len; buf = Bytes.copy t.buf }

let unsafe_get t i =
  let b = Char.code (Bytes.get t.buf (i lsr 3)) in
  (b lsr (i land 7)) land 1 <> 0

let unsafe_set t i v =
  let idx = i lsr 3 in
  let mask = 1 lsl (i land 7) in
  let b = Char.code (Bytes.get t.buf idx) in
  let b' = if v then b lor mask else b land (lnot mask) in
  Bytes.set t.buf idx (Char.chr b')

let fill t ofs len v =
  for i = ofs to ofs + len - 1 do
    unsafe_set t i v
  done

let bw_or a b =
  let n = Bytes.length a.buf in
  let buf = Bytes.create n in
  for i = 0 to n - 1 do
    Bytes.set buf i (Char.chr ((Char.code (Bytes.get a.buf i)) lor (Char.code (Bytes.get b.buf i))))
  done;
  { len = a.len; buf }

let bw_and a b =
  let n = Bytes.length a.buf in
  let buf = Bytes.create n in
  for i = 0 to n - 1 do
    Bytes.set buf i (Char.chr ((Char.code (Bytes.get a.buf i)) land (Char.code (Bytes.get b.buf i))))
  done;
  { len = a.len; buf }

let pop t =
  let c = ref 0 in
  for i = 0 to t.len - 1 do
    if unsafe_get t i then incr c
  done;
  !c

let to_bytes t =
  let n = Bytes.length t.buf in
  let out = Bytes.create (8 + n) in
  Bytes.set_int64_be out 0 (Int64.of_int t.len);
  Bytes.blit t.buf 0 out 8 n;
  out

let of_bytes b =
  let len = Int64.to_int (Bytes.get_int64_be b 0) in
  let buf = Bytes.sub b 8 (Bytes.length b - 8) in
  { len; buf }
"""


def _build_ocaml_track_b(
    train: list[dict[str, Any]],
    eval_: list[dict[str, Any]],
    errors: list[dict[str, str]],
) -> None:
    # --- Train Repo 1: pqwy/psq (ISC) ---
    repo1 = "pqwy/psq"
    psq_ml = read_repo_file("ocaml", repo1, "src/psq.ml")
    psq_mli = read_repo_file("ocaml", repo1, "src/psq.mli")

    def psq_ws(driver_ml: str) -> dict[str, str]:
        return {"psq.mli": psq_mli, "psq.ml": psq_ml, "driver.ml": driver_ml}

    psq_cfg = {"ocaml_mode": "ocamlc", "compile_sources": ["psq.mli", "psq.ml", "driver.ml"], "entry": "driver.ml"}

    # B-ml-01 (exec): Priority Search Queue add/push/min/pop/at_most range query
    _safe_add(train, errors, "w37_b_ml_psq_01", lambda: build_exec_row(
        task_id="w37_b_ml_psq_01",
        split="train",
        track=TRACK_B_NAME,
        language="ocaml",
        oss_repo=repo1,
        oss_files=["src/psq.mli", "src/psq.ml"],
        workspace_files=psq_ws(r"""module K = struct type t = string let compare = String.compare end
module P = struct type t = int let compare = Int.compare end
module Q = Psq.Make (K) (P)

let () =
  let q =
    Q.empty
    |> Q.add "k3" 30
    |> Q.add "k1" 10
    |> Q.add "k4" 40
    |> Q.add "k2" 20
    |> Q.push "k3" 5
    |> Q.push "k2" 99
  in
  let min_k, min_p = match Q.min q with Some x -> x | None -> ("", -1) in
  let low = List.of_seq (Q.to_seq_at_most 25 q) in
  let q2 = match Q.pop q with Some (_, rest) -> rest | None -> Q.empty in
  let next_k, next_p = match Q.min q2 with Some x -> x | None -> ("", -1) in
  let low_s = String.concat "," (List.map (fun (k, p) -> Printf.sprintf "\"%s:%d\"" k p) low) in
  Printf.printf "{\"size\":%d,\"min_k\":\"%s\",\"min_p\":%d,\"at_most_25\":[%s],\"next_k\":\"%s\",\"next_p\":%d}\n"
    (Q.size q) min_k min_p low_s next_k next_p
"""),
        run_config=psq_cfg,
        schema_description="JSON object with `size` (int), `min_k` (string), `min_p` (int), `at_most_25` (list of strings), `next_k` (string), `next_p` (int).",
        subtopic="ocaml_psq_priority_range",
    ))

    # B-ml-02 (exec): Priority Search Queue union (++), remove, find & mem
    _safe_add(train, errors, "w37_b_ml_psq_02", lambda: build_exec_row(
        task_id="w37_b_ml_psq_02",
        split="train",
        track=TRACK_B_NAME,
        language="ocaml",
        oss_repo=repo1,
        oss_files=["src/psq.mli", "src/psq.ml"],
        workspace_files=psq_ws(r"""module K = struct type t = int let compare = Int.compare end
module P = struct type t = int let compare = Int.compare end
module Q = Psq.Make (K) (P)

let () =
  let q1 = Q.of_list [(1, 50); (2, 20); (3, 40)] in
  let q2 = Q.of_list [(2, 10); (4, 15); (5, 30)] in
  let u = Q.(q1 ++ q2) in
  let u' = Q.remove 4 u in
  let f2 = match Q.find 2 u' with Some p -> p | None -> -1 in
  let ordered = Q.to_priority_list u' in
  let ks = String.concat "," (List.map (fun (k, _) -> string_of_int k) ordered) in
  Printf.printf "{\"size\":%d,\"f2\":%d,\"mem4\":%b,\"priority_keys\":[%s]}\n"
    (Q.size u') f2 (Q.mem 4 u') ks
"""),
        run_config=psq_cfg,
        schema_description="JSON object with `size` (int), `f2` (int), `mem4` (bool), `priority_keys` (list of ints).",
        subtopic="ocaml_psq_union_and_remove",
    ))

    # B-ml-03 (bugfix): Corrupted push priority comparison (keeps higher instead of lower) in psq.ml
    _safe_add(train, errors, "w37_b_ml_psq_03", lambda: build_bugfix_row(
        task_id="w37_b_ml_psq_03",
        split="train",
        track=TRACK_B_NAME,
        language="ocaml",
        oss_repo=repo1,
        oss_files=["src/psq.mli", "src/psq.ml"],
        clean_workspace_files=psq_ws(r"""module K = struct type t = string let compare = String.compare end
module P = struct type t = int let compare = Int.compare end
module Q = Psq.Make (K) (P)

let () =
  let q = Q.empty |> Q.push "a" 20 |> Q.push "a" 5 |> Q.push "a" 50 in
  match Q.find "a" q with
  | Some 5 -> print_endline "WAVE37_PASS"
  | other ->
      Printf.eprintf "FAIL got %s want Some 5\n" (match other with Some x -> string_of_int x | None -> "None");
      exit 1
"""),
        bug_file="psq.ml",
        bug_old="  let push k p t = update k (function\n    | Some p0 -> Some (if P.compare p p0 < 0 then p else p0)\n    | None -> Some p) t",
        bug_new="  let push k p t = update k (function\n    | Some p0 -> Some (if P.compare p p0 > 0 then p else p0)\n    | None -> Some p) t",
        run_config=psq_cfg,
        subtopic="ocaml_psq_push_max_bug",
    ))

    # B-ml-04 (bugfix): Corrupted split_at key comparison in psq.ml
    _safe_add(train, errors, "w37_b_ml_psq_04", lambda: build_bugfix_row(
        task_id="w37_b_ml_psq_04",
        split="train",
        track=TRACK_B_NAME,
        language="ocaml",
        oss_repo=repo1,
        oss_files=["src/psq.mli", "src/psq.ml"],
        clean_workspace_files=psq_ws(r"""module K = struct type t = int let compare = Int.compare end
module P = struct type t = int let compare = Int.compare end
module Q = Psq.Make (K) (P)

let () =
  let q = Q.of_list [(1, 10); (2, 20); (3, 30); (4, 40); (5, 50)] in
  let lo, hi = Q.split_at 3 q in
  if Q.size lo <> 3 || Q.size hi <> 2 || not (Q.mem 3 lo) || Q.mem 3 hi then (
    Printf.eprintf "FAIL split_at lo=%d hi=%d\n" (Q.size lo) (Q.size hi);
    exit 1
  );
  print_endline "WAVE37_PASS"
"""),
        bug_file="psq.ml",
        bug_old="| Lf -> if K.compare (fst pk) k0 <= 0 then sg pk, empty else empty, sg pk",
        bug_new="| Lf -> if K.compare (fst pk) k0 < 0 then sg pk, empty else empty, sg pk",
        run_config=psq_cfg,
        subtopic="ocaml_psq_split_at_boundary_bug",
    ))

    # --- Train Repo 2: mirage/bloomf (MIT) ---
    repo2 = "mirage/bloomf"
    bloomf_ml = read_repo_file("ocaml", repo2, "src/bloomf.ml")

    def bf_ml_ws(driver_ml: str) -> dict[str, str]:
        return {"bitv.ml": _OCAML_STDLIB_BITV_ML, "bloomf.ml": bloomf_ml, "driver.ml": driver_ml}

    bf_ml_cfg = {"ocaml_mode": "ocamlc", "compile_sources": ["bitv.ml", "bloomf.ml", "driver.ml"], "entry": "driver.ml"}

    # B-ml-05 (exec): Partitioned coprime Bloomf create/add/mem/size_estimate & binary serialization
    _safe_add(train, errors, "w37_b_ml_bloomf_01", lambda: build_exec_row(
        task_id="w37_b_ml_bloomf_01",
        split="train",
        track=TRACK_B_NAME,
        language="ocaml",
        oss_repo=repo2,
        oss_files=["src/bloomf.ml"],
        workspace_files=bf_ml_ws(r"""let () =
  let bf = Bloomf.create ~error_rate:0.01 50 in
  let items = ["wal"; "btree"; "lsm"; "sstable"; "memtable"; "cuckoo"; "bloom"; "hll"] in
  List.iter (Bloomf.add bf) items;
  let all_hit = List.for_all (Bloomf.mem bf) items in
  let miss_ok = not (Bloomf.mem bf "definitely_absent_key_9999") in
  let raw = Bloomf.to_bytes bf in
  let rt_ok = match Bloomf.of_bytes raw with
    | Ok bf2 -> List.for_all (Bloomf.mem bf2) items && not (Bloomf.mem bf2 "definitely_absent_key_9999")
    | Error _ -> false
  in
  let est = Bloomf.size_estimate bf in
  Printf.printf "{\"all_hit\":%b,\"miss_ok\":%b,\"rt_ok\":%b,\"est_ok\":%b,\"bytes_len\":%d}\n"
    all_hit miss_ok rt_ok (est >= 5 && est <= 12) (Bytes.length raw)
"""),
        run_config=bf_ml_cfg,
        schema_description="JSON object with `all_hit` (bool), `miss_ok` (bool), `rt_ok` (bool), `est_ok` (bool), `bytes_len` (int).",
        subtopic="ocaml_bloomf_add_mem_serialize",
    ))

    # B-ml-06 (exec): Bloomf union, intersection, copy & clear invariants
    _safe_add(train, errors, "w37_b_ml_bloomf_02", lambda: build_exec_row(
        task_id="w37_b_ml_bloomf_02",
        split="train",
        track=TRACK_B_NAME,
        language="ocaml",
        oss_repo=repo2,
        oss_files=["src/bloomf.ml"],
        workspace_files=bf_ml_ws(r"""let () =
  let a = Bloomf.create ~error_rate:0.01 40 in
  let b = Bloomf.create ~error_rate:0.01 40 in
  List.iter (Bloomf.add a) ["k1"; "k2"; "shared"];
  List.iter (Bloomf.add b) ["k3"; "k4"; "shared"];
  let u = Bloomf.union a b in
  let i = Bloomf.inter a b in
  let c = Bloomf.copy a in
  Bloomf.clear a;
  Printf.printf "{\"u_has_all\":%b,\"i_has_shared\":%b,\"i_no_k1\":%b,\"copy_has_k1\":%b,\"cleared_no_k1\":%b}\n"
    (List.for_all (Bloomf.mem u) ["k1"; "k2"; "k3"; "k4"; "shared"])
    (Bloomf.mem i "shared")
    (not (Bloomf.mem i "k1"))
    (Bloomf.mem c "k1")
    (not (Bloomf.mem a "k1"))
"""),
        run_config=bf_ml_cfg,
        schema_description="JSON object with `u_has_all` (bool), `i_has_shared` (bool), `i_no_k1` (bool), `copy_has_k1` (bool), `cleared_no_k1` (bool).",
        subtopic="ocaml_bloomf_union_inter_clear",
    ))

    # B-ml-07 (bugfix): Corrupted union using bw_and instead of bw_or in bloomf.ml
    _safe_add(train, errors, "w37_b_ml_bloomf_03", lambda: build_bugfix_row(
        task_id="w37_b_ml_bloomf_03",
        split="train",
        track=TRACK_B_NAME,
        language="ocaml",
        oss_repo=repo2,
        oss_files=["src/bloomf.ml"],
        clean_workspace_files=bf_ml_ws(r"""let () =
  let a = Bloomf.create ~error_rate:0.01 30 in
  let b = Bloomf.create ~error_rate:0.01 30 in
  Bloomf.add a "left_only";
  Bloomf.add b "right_only";
  let u = Bloomf.union a b in
  if not (Bloomf.mem u "left_only" && Bloomf.mem u "right_only") then (
    prerr_endline "FAIL union missing element";
    exit 1
  );
  print_endline "WAVE37_PASS"
"""),
        bug_file="bloomf.ml",
        bug_old="let union bf1 bf2 = op Bitv.bw_or bf1 bf2",
        bug_new="let union bf1 bf2 = op Bitv.bw_and bf1 bf2",
        run_config=bf_ml_cfg,
        subtopic="ocaml_bloomf_union_bw_and_bug",
    ))

    # B-ml-08 (bugfix): Corrupted mem_priv returning true on unset bit in bloomf.ml
    _safe_add(train, errors, "w37_b_ml_bloomf_04", lambda: build_bugfix_row(
        task_id="w37_b_ml_bloomf_04",
        split="train",
        track=TRACK_B_NAME,
        language="ocaml",
        oss_repo=repo2,
        oss_files=["src/bloomf.ml"],
        clean_workspace_files=bf_ml_ws(r"""let () =
  let bf = Bloomf.create ~error_rate:0.01 40 in
  Bloomf.add bf "present_key";
  if not (Bloomf.mem bf "present_key") || Bloomf.mem bf "absent_key_xyz" then (
    prerr_endline "FAIL bloomf membership broken";
    exit 1
  );
  print_endline "WAVE37_PASS"
"""),
        bug_file="bloomf.ml",
        bug_old="if res then loop tl else false",
        bug_new="if res then true else loop tl",
        run_config=bf_ml_cfg,
        subtopic="ocaml_bloomf_mem_shortcircuit_bug",
    ))

    # --- Eval Repo: patricoferris/ocaml-search (MIT) ---
    repo_ev = "patricoferris/ocaml-search"
    os_files = ["src/import.ml", "src/witness.ml", "src/search_intf.ml", "src/tfidf.ml", "src/search.ml"]
    os_srcs = {
        "import.ml": read_repo_file("ocaml", repo_ev, "src/import.ml"),
        "witness.ml": read_repo_file("ocaml", repo_ev, "src/witness.ml"),
        "search_intf.ml": read_repo_file("ocaml", repo_ev, "src/search_intf.ml"),
        "tfidf.ml": read_repo_file("ocaml", repo_ev, "src/tfidf.ml"),
        "search.ml": read_repo_file("ocaml", repo_ev, "src/search.ml"),
    }

    def os_ws(driver_ml: str) -> dict[str, str]:
        return {**os_srcs, "driver.ml": driver_ml}

    os_cfg = {
        "ocaml_mode": "ocamlc",
        "compile_sources": ["import.ml", "witness.ml", "search_intf.ml", "tfidf.ml", "search.ml", "driver.ml"],
        "entry": "driver.ml",
    }

    # B-ml-ev-01 (exec): Multi-field TF-IDF Mono search index with prefix matching
    _safe_add(eval_, errors, "w37_b_ml_search_ev01", lambda: build_exec_row(
        task_id="w37_b_ml_search_ev01",
        split="eval",
        track=TRACK_B_NAME,
        language="ocaml",
        oss_repo=repo_ev,
        oss_files=os_files,
        workspace_files=os_ws(r"""module Doc = struct
  type t = { uid : string; title : string; tag : string }
  let pp ppf d = Format.fprintf ppf "%s" d.uid
end
module Mono = Search.Tfidf.Mono (Search.Uids.String) (Doc)

let () =
  let s = Mono.empty () in
  Mono.add_indexes s [(fun d -> d.Doc.title); (fun d -> d.Doc.tag)];
  let docs = [
    { Doc.uid = "d1"; title = "BTree Storage"; tag = "tree" };
    { Doc.uid = "d2"; title = "Bloom Filter"; tag = "probabilistic" };
    { Doc.uid = "d3"; title = "Bitcask Log"; tag = "storage" };
  ] in
  List.iter (fun d -> Mono.add_document s d.Doc.uid d) docs;
  let r_stor = List.map (fun d -> d.Doc.uid) (Mono.search s "stor") in
  let r_bl = List.map (fun d -> d.Doc.uid) (Mono.search s "bloo") in
  let r_none = List.map (fun d -> d.Doc.uid) (Mono.search s "paxos") in
  let fmt_l xs = "[" ^ String.concat "," (List.map (fun x -> "\"" ^ x ^ "\"") xs) ^ "]" in
  Printf.printf "{\"stor_count\":%d,\"stor_has_d1\":%b,\"stor_has_d3\":%b,\"bloo\":%s,\"none\":%s}\n"
    (List.length r_stor) (List.mem "d1" r_stor) (List.mem "d3" r_stor) (fmt_l r_bl) (fmt_l r_none)
"""),
        run_config=os_cfg,
        schema_description="JSON object with `stor_count` (int), `stor_has_d1` (bool), `stor_has_d3` (bool), `bloo` (list of strings), `none` (list of strings).",
        subtopic="ocaml_tfidf_prefix_search",
    ))

    # B-ml-ev-02 (bugfix): Corrupted TF-IDF document ranking sort order in tfidf.ml
    _safe_add(eval_, errors, "w37_b_ml_search_ev02", lambda: build_bugfix_row(
        task_id="w37_b_ml_search_ev02",
        split="eval",
        track=TRACK_B_NAME,
        language="ocaml",
        oss_repo=repo_ev,
        oss_files=os_files,
        clean_workspace_files=os_ws(r"""module Doc = struct
  type t = { uid : string; body : string }
  let pp ppf d = Format.fprintf ppf "%s" d.uid
end
module Mono = Search.Tfidf.Mono (Search.Uids.String) (Doc)

let () =
  let s = Mono.empty () in
  Mono.add_index s (fun d -> d.Doc.body);
  Mono.add_document s "low" { Doc.uid = "low"; body = "wal" };
  Mono.add_document s "high" { Doc.uid = "high"; body = "wal wal wal wal wal" };
  Mono.add_document s "other1" { Doc.uid = "other1"; body = "bloom" };
  Mono.add_document s "other2" { Doc.uid = "other2"; body = "cuckoo" };
  match Mono.search s "wal" with
  | d :: _ when d.Doc.uid = "high" -> print_endline "WAVE37_PASS"
  | res ->
      Printf.eprintf "FAIL top=%s\n" (match res with d :: _ -> d.Doc.uid | [] -> "empty");
      exit 1
"""),
        bug_file="tfidf.ml",
        bug_old="    let tf = tfidf t tokens t.documents in\n    List.sort (fun d1 d2 -> score_cmp @@ (tf d2 -. tf d1)) documents\n    |> List.map snd",
        bug_new="    let tf = tfidf t tokens t.documents in\n    List.sort (fun d1 d2 -> score_cmp @@ (tf d1 -. tf d2)) documents\n    |> List.map snd",
        run_config=os_cfg,
        subtopic="ocaml_tfidf_sort_direction_bug",
    ))


def build_track_b_rows() -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, str]]]:
    train: list[dict[str, Any]] = []
    eval_: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    for fn in (
        _build_go_track_b,
        _build_rust_track_b,
        _build_c_track_b,
        _build_cpp_track_b,
        _build_python_track_b,
        _build_ts_track_b,
        _build_ocaml_track_b,
    ):
        fn(train, eval_, errors)
    return train, eval_, errors
