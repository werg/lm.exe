#!/usr/bin/env python3
"""Track A specs for Wave 37 (`wave37-btrees-lsm-wal`):
Real-OSS B-Trees, LSM-Trees, Bitcask/Flash-KV, WAL & Buffer-Pool Storage Engines across 6 languages
(Go, Rust, C, C++, Python, TypeScript) — 60 train / 12 eval = 72 rows
across 18 strictly disjoint permissive OSS repos (12 train + 6 eval).
"""

from __future__ import annotations

from typing import Any

from wave37_storage_databases_crdt import (
    TRACK_A_NAME,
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
#   Train 1: amit-davidson/btree (MIT) — B-Tree with splits, rotations & merges
#   Train 2: alialaee/logfile (MIT) — Sector-aligned CRC32 Write-Ahead Log
#   Eval:    tidwall/bfile (MIT) — Sharded LRU buffer-pool file pager
# ===========================================================================

def _build_go_track_a(
    train: list[dict[str, Any]],
    eval_: list[dict[str, Any]],
    errors: list[dict[str, str]],
) -> None:
    # --- Train Repo 1: amit-davidson/btree (MIT) ---
    repo1 = "amit-davidson/btree"
    btree_go = read_repo_file("go", repo1, "btree.go")

    def bt_ws(main_go: str) -> dict[str, str]:
        return {
            "go.mod": "module wave37btree\n\ngo 1.24\n",
            "btree.go": btree_go,
            "main.go": main_go,
        }

    bt_cfg = {"go_pkg": ".", "entry": "main.go"}

    # A-go-01 (exec): Multi-level B-Tree insertions, splits, overwrites & lookups
    _safe_add(train, errors, "w37_a_go_btree_01", lambda: build_exec_row(
        task_id="w37_a_go_btree_01",
        split="train",
        track=TRACK_A_NAME,
        language="go",
        oss_repo=repo1,
        oss_files=["btree.go"],
        workspace_files=bt_ws(r"""package main

import (
	"encoding/json"
	"fmt"
)

func treeHeight(n *Node) int {
	if n == nil {
		return 0
	}
	if n.isLeaf() {
		return 1
	}
	return 1 + treeHeight(n.childNodes[0])
}

func collectKeys(n *Node, out *[]string) {
	if n == nil {
		return
	}
	for i := 0; i < len(n.items); i++ {
		if !n.isLeaf() {
			collectKeys(n.childNodes[i], out)
		}
		*out = append(*out, n.items[i].key)
	}
	if !n.isLeaf() && len(n.childNodes) > len(n.items) {
		collectKeys(n.childNodes[len(n.items)], out)
	}
}

func main() {
	t := NewTree(2)
	keys := []string{"k10", "k03", "k22", "k07", "k15", "k01", "k19", "k05", "k12", "k25", "k09", "k17"}
	for idx, k := range keys {
		t.Put(k, idx*10)
	}
	t.Put("k15", 999)
	var ordered []string
	collectKeys(t.root, &ordered)
	f15 := t.Find("k15")
	fMissing := t.Find("k99")
	out := map[string]any{
		"height":      treeHeight(t.root),
		"root_keys":   len(t.root.items),
		"total_keys":  len(ordered),
		"first_key":   ordered[0],
		"last_key":    ordered[len(ordered)-1],
		"k15_val":     f15.value,
		"missing_nil": fMissing == nil,
	}
	b, _ := json.Marshal(out)
	fmt.Println(string(b))
}
"""),
        run_config=bt_cfg,
        schema_description="JSON object with `height` (int), `root_keys` (int), `total_keys` (int), `first_key` (string), `last_key` (string), `k15_val` (int), `missing_nil` (bool).",
        subtopic="btree_insert_split_lookup",
    ))

    # A-go-02 (exec): B-Tree deletions triggering leaf removals, sibling rotations & merges
    _safe_add(train, errors, "w37_a_go_btree_02", lambda: build_exec_row(
        task_id="w37_a_go_btree_02",
        split="train",
        track=TRACK_A_NAME,
        language="go",
        oss_repo=repo1,
        oss_files=["btree.go"],
        workspace_files=bt_ws(r"""package main

import (
	"encoding/json"
	"fmt"
)

func collect(n *Node, out *[]string) {
	if n == nil {
		return
	}
	for i := 0; i < len(n.items); i++ {
		if !n.isLeaf() {
			collect(n.childNodes[i], out)
		}
		*out = append(*out, n.items[i].key)
	}
	if !n.isLeaf() && len(n.childNodes) > len(n.items) {
		collect(n.childNodes[len(n.items)], out)
	}
}

func main() {
	t := NewTree(2)
	for i := 1; i <= 15; i++ {
		t.Put(fmt.Sprintf("n%02d", i), i*i)
	}
	for _, k := range []string{"n03", "n06", "n09", "n12", "n01", "n15", "n07"} {
		t.Remove(k)
	}
	var rem []string
	collect(t.root, &rem)
	sorted := true
	for i := 1; i < len(rem); i++ {
		if rem[i-1] >= rem[i] {
			sorted = false
		}
	}
	out := map[string]any{
		"remaining_count": len(rem),
		"remaining":       rem,
		"strictly_sorted": sorted,
		"n08_val":         t.Find("n08").value,
		"n06_gone":        t.Find("n06") == nil,
	}
	b, _ := json.Marshal(out)
	fmt.Println(string(b))
}
"""),
        run_config=bt_cfg,
        schema_description="JSON object with `remaining_count` (int), `remaining` (list of strings), `strictly_sorted` (bool), `n08_val` (int), `n06_gone` (bool).",
        subtopic="btree_delete_rebalance_merge",
    ))

    # A-go-03 (exec): High-order B-Tree (minItems=3) reverse insertion & internal node removal
    _safe_add(train, errors, "w37_a_go_btree_03", lambda: build_exec_row(
        task_id="w37_a_go_btree_03",
        split="train",
        track=TRACK_A_NAME,
        language="go",
        oss_repo=repo1,
        oss_files=["btree.go"],
        workspace_files=bt_ws(r"""package main

import (
	"encoding/json"
	"fmt"
)

func main() {
	t := NewTree(3)
	for i := 20; i >= 1; i-- {
		t.Put(fmt.Sprintf("p%02d", i), i)
	}
	beforeRoot := make([]string, len(t.root.items))
	for i, it := range t.root.items {
		beforeRoot[i] = it.key
	}
	t.Remove(beforeRoot[0])
	afterRoot := make([]string, len(t.root.items))
	for i, it := range t.root.items {
		afterRoot[i] = it.key
	}
	found := 0
	for i := 1; i <= 20; i++ {
		if t.Find(fmt.Sprintf("p%02d", i)) != nil {
			found++
		}
	}
	out := map[string]any{
		"before_root":   beforeRoot,
		"after_root":    afterRoot,
		"found_count":   found,
		"deleted_gone":  t.Find(beforeRoot[0]) == nil,
		"root_children": len(t.root.childNodes),
	}
	b, _ := json.Marshal(out)
	fmt.Println(string(b))
}
"""),
        run_config=bt_cfg,
        schema_description="JSON object with `before_root` (list of strings), `after_root` (list of strings), `found_count` (int), `deleted_gone` (bool), `root_children` (int).",
        subtopic="btree_internal_node_delete",
    ))

    # A-go-04 (bugfix): Corrupted node split boundary in btree.go
    _safe_add(train, errors, "w37_a_go_btree_04", lambda: build_bugfix_row(
        task_id="w37_a_go_btree_04",
        split="train",
        track=TRACK_A_NAME,
        language="go",
        oss_repo=repo1,
        oss_files=["btree.go"],
        clean_workspace_files=bt_ws(r"""package main

import (
	"fmt"
	"os"
)

func main() {
	t := NewTree(2)
	for i := 1; i <= 14; i++ {
		t.Put(fmt.Sprintf("k%02d", i), i*3)
	}
	for i := 1; i <= 14; i++ {
		k := fmt.Sprintf("k%02d", i)
		it := t.Find(k)
		if it == nil || it.value != i*3 {
			fmt.Fprintf(os.Stderr, "FAIL key=%s got=%v want=%d\n", k, it, i*3)
			os.Exit(1)
		}
	}
	fmt.Println("WAVE37_PASS")
}
"""),
        bug_file="btree.go",
        bug_old="newNode = NewNode(n.bucket, modifiedNode.items[nodeSize+1:], []*Node{})",
        bug_new="newNode = NewNode(n.bucket, modifiedNode.items[nodeSize:], []*Node{})",
        run_config=bt_cfg,
        subtopic="btree_leaf_split_off_by_one",
    ))

    # A-go-05 (bugfix): Rebalance sibling eligibility bug in btree.go
    _safe_add(train, errors, "w37_a_go_btree_05", lambda: build_bugfix_row(
        task_id="w37_a_go_btree_05",
        split="train",
        track=TRACK_A_NAME,
        language="go",
        oss_repo=repo1,
        oss_files=["btree.go"],
        clean_workspace_files=bt_ws(r"""package main

import (
	"fmt"
	"os"
)

func checkMinItems(n *Node, isRoot bool, minItems int) error {
	if !isRoot && len(n.items) < minItems {
		return fmt.Errorf("underpopulated node with %d items < %d", len(n.items), minItems)
	}
	for _, ch := range n.childNodes {
		if err := checkMinItems(ch, false, minItems); err != nil {
			return err
		}
	}
	return nil
}

func main() {
	t := NewTree(2)
	for i := 1; i <= 10; i++ {
		t.Put(fmt.Sprintf("k%02d", i), i)
	}
	for _, k := range []string{"k05", "k04", "k06"} {
		t.Remove(k)
		if err := checkMinItems(t.root, true, 2); err != nil {
			fmt.Fprintf(os.Stderr, "FAIL after removing %s: %v\n", k, err)
			os.Exit(1)
		}
	}
	for i := 1; i <= 10; i++ {
		k := fmt.Sprintf("k%02d", i)
		removed := (k == "k04" || k == "k05" || k == "k06")
		it := t.Find(k)
		if removed && it != nil {
			fmt.Fprintf(os.Stderr, "FAIL key %s should be removed\n", k)
			os.Exit(1)
		}
		if !removed && (it == nil || it.value != i) {
			fmt.Fprintf(os.Stderr, "FAIL key %s missing or wrong val\n", k)
			os.Exit(1)
		}
	}
	fmt.Println("WAVE37_PASS")
}
"""),
        bug_file="btree.go",
        bug_old="if len(leftNode.items) > n.bucket.minItems {",
        bug_new="if len(leftNode.items) >= n.bucket.minItems {",
        run_config=bt_cfg,
        subtopic="btree_rebalance_borrow_threshold",
    ))

    # --- Train Repo 2: alialaee/logfile (MIT) ---
    repo2 = "alialaee/logfile"
    logfile_go = read_repo_file("go", repo2, "logfile.go")

    def lf_ws(main_go: str) -> dict[str, str]:
        return {
            "go.mod": "module wave37wal\n\ngo 1.24\n",
            "logfile/logfile.go": logfile_go,
            "main.go": main_go,
        }

    lf_cfg = {"go_pkg": ".", "entry": "main.go"}

    # A-go-06 (exec): WAL synchronous framed writes & sequential Reader replay
    _safe_add(train, errors, "w37_a_go_logfile_01", lambda: build_exec_row(
        task_id="w37_a_go_logfile_01",
        split="train",
        track=TRACK_A_NAME,
        language="go",
        oss_repo=repo2,
        oss_files=["logfile.go"],
        workspace_files=lf_ws(r"""package main

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"os"

	"wave37wal/logfile"
)

func main() {
	f, err := os.Create("wal.dat")
	if err != nil {
		panic(err)
	}
	lf, err := logfile.New(f, 0, 64*1024, true)
	if err != nil {
		panic(err)
	}
	ctx := context.Background()
	recs := []string{"PUT:alpha=1", "PUT:beta=22", "DEL:alpha", "PUT:gamma=333"}
	offsets := make([]int64, 0, len(recs))
	for _, rec := range recs {
		off, err := lf.Write(ctx, []byte(rec))
		if err != nil {
			panic(err)
		}
		offsets = append(offsets, off)
	}
	if err := lf.Close(); err != nil {
		panic(err)
	}
	_ = f.Close()

	rf, err := os.Open("wal.dat")
	if err != nil {
		panic(err)
	}
	defer rf.Close()
	rd := logfile.NewReader(rf, 0)
	var replayed []string
	buf := make([]byte, 64)
	for {
		rec, err := rd.ReadNext(buf)
		if err == io.EOF {
			break
		}
		if err != nil {
			panic(err)
		}
		replayed = append(replayed, string(rec))
	}
	st, _ := rf.Stat()
	out := map[string]any{
		"write_offsets": offsets,
		"replayed":      replayed,
		"reader_offset": rd.Offset(),
		"file_size":     st.Size(),
	}
	b, _ := json.Marshal(out)
	fmt.Println(string(b))
}
"""),
        run_config=lf_cfg,
        schema_description="JSON object with `write_offsets` (list of ints), `replayed` (list of strings), `reader_offset` (int), `file_size` (int).",
        subtopic="wal_sync_write_and_replay",
    ))

    # A-go-07 (exec): WAL async pipelined batching + Flush + crash-recovery reopen from offset
    _safe_add(train, errors, "w37_a_go_logfile_02", lambda: build_exec_row(
        task_id="w37_a_go_logfile_02",
        split="train",
        track=TRACK_A_NAME,
        language="go",
        oss_repo=repo2,
        oss_files=["logfile.go"],
        workspace_files=lf_ws(r"""package main

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"os"

	"wave37wal/logfile"
)

func main() {
	f, err := os.OpenFile("async.wal", os.O_CREATE|os.O_RDWR|os.O_TRUNC, 0644)
	if err != nil {
		panic(err)
	}
	lf, err := logfile.New(f, 0, 64*1024, true)
	if err != nil {
		panic(err)
	}
	ctx := context.Background()
	var off1 []int64
	for _, msg := range []string{"tx1:begin", "tx1:set:a=10", "tx1:commit"} {
		off, err := lf.WriteAsync(ctx, []byte(msg))
		if err != nil {
			panic(err)
		}
		off1 = append(off1, off)
	}
	if err := lf.Flush(ctx); err != nil {
		panic(err)
	}
	_ = lf.Close()

	rd1 := logfile.NewReader(f, 0)
	n1 := 0
	for {
		_, err := rd1.ReadNext(nil)
		if err == io.EOF {
			break
		}
		if err != nil {
			panic(err)
		}
		n1++
	}
	tail := rd1.Offset()
	lf2, err := logfile.New(f, tail, 64*1024, true)
	if err != nil {
		panic(err)
	}
	off2, err := lf2.Write(ctx, []byte("tx2:set:b=20"))
	if err != nil {
		panic(err)
	}
	_ = lf2.Close()

	rd2 := logfile.NewReader(f, 0)
	var all []string
	for {
		rec, err := rd2.ReadNext(nil)
		if err == io.EOF {
			break
		}
		if err != nil {
			panic(err)
		}
		all = append(all, string(rec))
	}
	_ = f.Close()
	out := map[string]any{
		"phase1_offsets": off1,
		"phase1_count":   n1,
		"reopen_tail":    tail,
		"phase2_offset":  off2,
		"all_records":    all,
		"final_offset":   rd2.Offset(),
	}
	b, _ := json.Marshal(out)
	fmt.Println(string(b))
}
"""),
        run_config=lf_cfg,
        schema_description="JSON object with `phase1_offsets` (list of ints), `phase1_count` (int), `reopen_tail` (int), `phase2_offset` (int), `all_records` (list of strings), `final_offset` (int).",
        subtopic="wal_async_flush_reopen",
    ))

    # A-go-08 (exec): WAL CRC32 corruption detection
    _safe_add(train, errors, "w37_a_go_logfile_03", lambda: build_exec_row(
        task_id="w37_a_go_logfile_03",
        split="train",
        track=TRACK_A_NAME,
        language="go",
        oss_repo=repo2,
        oss_files=["logfile.go"],
        workspace_files=lf_ws(r"""package main

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"

	"wave37wal/logfile"
)

func main() {
	f, err := os.OpenFile("corrupt.wal", os.O_CREATE|os.O_RDWR|os.O_TRUNC, 0644)
	if err != nil {
		panic(err)
	}
	lf, err := logfile.New(f, 0, 64*1024, true)
	if err != nil {
		panic(err)
	}
	ctx := context.Background()
	o1, _ := lf.Write(ctx, []byte("good-one"))
	o2, _ := lf.Write(ctx, []byte("tampered"))
	_ = lf.Close()

	var b1 [1]byte
	_, _ = f.ReadAt(b1[:], o2+9)
	b1[0] ^= 0x01
	_, _ = f.WriteAt(b1[:], o2+9)

	rd := logfile.NewReader(f, 0)
	r1, e1 := rd.ReadNext(nil)
	_, e2 := rd.ReadNext(nil)
	_ = f.Close()

	out := map[string]any{
		"o1":           o1,
		"o2":           o2,
		"first_rec":    string(r1),
		"first_ok":     e1 == nil,
		"crc_mismatch": errors.Is(e2, logfile.ErrCRCMismatch),
		"stopped_at":   rd.Offset(),
	}
	b, _ := json.Marshal(out)
	fmt.Println(string(b))
}
"""),
        run_config=lf_cfg,
        schema_description="JSON object with `o1` (int), `o2` (int), `first_rec` (string), `first_ok` (bool), `crc_mismatch` (bool), `stopped_at` (int).",
        subtopic="wal_crc32_corruption_detection",
    ))

    # A-go-09 (bugfix): CRC verification skipped due to inverted comparison in logfile.go
    _safe_add(train, errors, "w37_a_go_logfile_04", lambda: build_bugfix_row(
        task_id="w37_a_go_logfile_04",
        split="train",
        track=TRACK_A_NAME,
        language="go",
        oss_repo=repo2,
        oss_files=["logfile.go"],
        clean_workspace_files=lf_ws(r"""package main

import (
	"context"
	"errors"
	"fmt"
	"os"

	"wave37wal/logfile"
)

func main() {
	f, err := os.OpenFile("t.wal", os.O_CREATE|os.O_RDWR|os.O_TRUNC, 0644)
	if err != nil {
		panic(err)
	}
	defer f.Close()
	lf, err := logfile.New(f, 0, 64*1024, true)
	if err != nil {
		panic(err)
	}
	ctx := context.Background()
	_, _ = lf.Write(ctx, []byte("rec-1"))
	off2, _ := lf.Write(ctx, []byte("rec-2-payload"))
	_ = lf.Close()

	rd := logfile.NewReader(f, 0)
	r1, err := rd.ReadNext(nil)
	if err != nil || string(r1) != "rec-1" {
		fmt.Fprintf(os.Stderr, "FAIL r1: %q err=%v\n", string(r1), err)
		os.Exit(1)
	}
	var one [1]byte
	_, _ = f.ReadAt(one[:], off2+10)
	one[0] ^= 0xff
	_, _ = f.WriteAt(one[:], off2+10)
	_, err = rd.ReadNext(nil)
	if !errors.Is(err, logfile.ErrCRCMismatch) {
		fmt.Fprintf(os.Stderr, "FAIL expected ErrCRCMismatch, got %v\n", err)
		os.Exit(1)
	}
	fmt.Println("WAVE37_PASS")
}
"""),
        bug_file="logfile/logfile.go",
        bug_old="if actual := crc32.ChecksumIEEE(buf); actual != expectedCRC {",
        bug_new="if actual := crc32.ChecksumIEEE(buf); actual == expectedCRC {",
        run_config=lf_cfg,
        subtopic="wal_crc_check_inversion",
    ))

    # A-go-10 (bugfix): Reader offset miscalculation missing 9-byte header in logfile.go
    _safe_add(train, errors, "w37_a_go_logfile_05", lambda: build_bugfix_row(
        task_id="w37_a_go_logfile_05",
        split="train",
        track=TRACK_A_NAME,
        language="go",
        oss_repo=repo2,
        oss_files=["logfile.go"],
        clean_workspace_files=lf_ws(r"""package main

import (
	"context"
	"fmt"
	"io"
	"os"

	"wave37wal/logfile"
)

func main() {
	f, err := os.OpenFile("t2.wal", os.O_CREATE|os.O_RDWR|os.O_TRUNC, 0644)
	if err != nil {
		panic(err)
	}
	defer f.Close()
	lf, _ := logfile.New(f, 0, 64*1024, true)
	ctx := context.Background()
	want := []string{"alpha", "beta-2", "gamma-33"}
	for _, s := range want {
		if _, err := lf.Write(ctx, []byte(s)); err != nil {
			panic(err)
		}
	}
	_ = lf.Close()

	rd := logfile.NewReader(f, 0)
	var got []string
	for {
		rec, err := rd.ReadNext(nil)
		if err == io.EOF {
			break
		}
		if err != nil {
			fmt.Fprintf(os.Stderr, "FAIL read err: %v\n", err)
			os.Exit(1)
		}
		got = append(got, string(rec))
	}
	if len(got) != len(want) {
		fmt.Fprintf(os.Stderr, "FAIL count got=%d want=%d\n", len(got), len(want))
		os.Exit(1)
	}
	for i := range want {
		if got[i] != want[i] {
			fmt.Fprintf(os.Stderr, "FAIL idx=%d got=%q want=%q\n", i, got[i], want[i])
			os.Exit(1)
		}
	}
	fmt.Println("WAVE37_PASS")
}
"""),
        bug_file="logfile/logfile.go",
        bug_old="r.offset += 9 + int64(length)",
        bug_new="r.offset += int64(length)",
        run_config=lf_cfg,
        subtopic="wal_reader_offset_header_skip",
    ))

    # --- Eval Repo: tidwall/bfile (MIT) ---
    repo_ev = "tidwall/bfile"
    bfile_go = read_repo_file("go", repo_ev, "bfile.go")

    def bf_ws(main_go: str) -> dict[str, str]:
        return {
            "go.mod": "module wave37bfile\n\ngo 1.24\n",
            "bfile/bfile.go": bfile_go,
            "main.go": main_go,
        }

    bf_cfg = {"go_pkg": ".", "entry": "main.go"}

    # A-go-ev-01 (exec): Multi-page buffer-pool writes, LRU eviction, Flush & disk reopen verification
    _safe_add(eval_, errors, "w37_a_go_bfile_ev01", lambda: build_exec_row(
        task_id="w37_a_go_bfile_ev01",
        split="eval",
        track=TRACK_A_NAME,
        language="go",
        oss_repo=repo_ev,
        oss_files=["bfile.go"],
        workspace_files=bf_ws(r"""package main

import (
	"encoding/json"
	"fmt"
	"os"

	"wave37bfile/bfile"
)

func main() {
	f, err := os.OpenFile("pages.bin", os.O_CREATE|os.O_RDWR|os.O_TRUNC, 0644)
	if err != nil {
		panic(err)
	}
	p := bfile.NewPagerSize(f, 64, 256)
	for i := 0; i < 8; i++ {
		msg := fmt.Sprintf("PAGE_%02d_DATA_OK!", i)
		if _, err := p.WriteAt([]byte(msg), int64(i*64+4)); err != nil {
			panic(err)
		}
	}
	if _, err := p.WriteAt([]byte("CROSS_BOUNDARY_WRITE"), 56); err != nil {
		panic(err)
	}
	if err := p.Flush(); err != nil {
		panic(err)
	}
	_ = f.Close()

	rf, err := os.OpenFile("pages.bin", os.O_RDWR, 0644)
	if err != nil {
		panic(err)
	}
	defer rf.Close()
	p2 := bfile.NewPagerSize(rf, 64, 256)
	b0 := make([]byte, 16)
	_, _ = p2.ReadAt(b0, 4)
	bc := make([]byte, 20)
	_, _ = p2.ReadAt(bc, 56)
	b7 := make([]byte, 16)
	_, _ = p2.ReadAt(b7, 7*64+4)
	st, _ := rf.Stat()

	out := map[string]any{
		"page0":      string(b0),
		"cross_span": string(bc),
		"page7":      string(b7),
		"file_size":  st.Size(),
	}
	b, _ := json.Marshal(out)
	fmt.Println(string(b))
}
"""),
        run_config=bf_cfg,
        schema_description="JSON object with `page0` (string), `cross_span` (string), `page7` (string), `file_size` (int).",
        subtopic="buffer_pool_eviction_cross_page",
    ))

    # A-go-ev-02 (bugfix): Dirty page not marked dirty on write -> data lost after Flush in bfile.go
    _safe_add(eval_, errors, "w37_a_go_bfile_ev02", lambda: build_bugfix_row(
        task_id="w37_a_go_bfile_ev02",
        split="eval",
        track=TRACK_A_NAME,
        language="go",
        oss_repo=repo_ev,
        oss_files=["bfile.go"],
        clean_workspace_files=bf_ws(r"""package main

import (
	"fmt"
	"os"

	"wave37bfile/bfile"
)

func main() {
	f, err := os.OpenFile("dur.bin", os.O_CREATE|os.O_RDWR|os.O_TRUNC, 0644)
	if err != nil {
		panic(err)
	}
	p := bfile.NewPagerSize(f, 64, 256)
	for i := 0; i < 6; i++ {
		val := fmt.Sprintf("slot-%02d", i)
		if _, err := p.WriteAt([]byte(val), int64(i*64)); err != nil {
			panic(err)
		}
	}
	if err := p.Flush(); err != nil {
		panic(err)
	}
	_ = f.Close()

	raw, err := os.ReadFile("dur.bin")
	if err != nil {
		panic(err)
	}
	for i := 0; i < 6; i++ {
		want := fmt.Sprintf("slot-%02d", i)
		off := i * 64
		if off+len(want) > len(raw) || string(raw[off:off+len(want)]) != want {
			fmt.Fprintf(os.Stderr, "FAIL page %d not flushed to disk (got %q)\n", i, string(raw[off:min(len(raw), off+len(want))]))
			os.Exit(1)
		}
	}
	fmt.Println("WAVE37_PASS")
}
"""),
        bug_file="bfile/bfile.go",
        bug_old="copy(p.data[pstart:pend], b)\n\t\ts.dirty[pnum] = true",
        bug_new="copy(p.data[pstart:pend], b)\n\t\ts.dirty[pnum] = false",
        run_config=bf_cfg,
        subtopic="buffer_pool_dirty_bit_flush",
    ))


# ===========================================================================
# Rust (10 train + 2 eval):
#   Train 1: eatonphil/btree-rs (MIT) — B-Tree node split & lookup
#   Train 2: haydnv/freqache (Apache-2.0) — Frequency-ordered LFU page/entry cache
#   Eval:    TennyZhuang/ref-stable-lru (Apache-2.0) — Ref-stable LRU cache
# ===========================================================================

def _build_rust_track_a(
    train: list[dict[str, Any]],
    eval_: list[dict[str, Any]],
    errors: list[dict[str, str]],
) -> None:
    # --- Train Repo 1: eatonphil/btree-rs (MIT) ---
    repo1 = "eatonphil/btree-rs"
    btree_rs = read_repo_file("rust", repo1, "btree.rs")

    def rs_bt_ws(main_rs: str) -> dict[str, str]:
        return {"src/btree.rs": btree_rs, "src/main.rs": main_rs}

    rs_bt_cfg = {"entry": "src/main.rs", "rust_edition": "2021"}

    # A-rs-01 (exec): Multi-split BTree insertions and exact lookups
    _safe_add(train, errors, "w37_a_rs_btree_01", lambda: build_exec_row(
        task_id="w37_a_rs_btree_01",
        split="train",
        track=TRACK_A_NAME,
        language="rust",
        oss_repo=repo1,
        oss_files=["btree.rs"],
        workspace_files=rs_bt_ws(r"""#[allow(dead_code)]
mod btree_mod {
    include!("btree.rs");
    pub fn run_test() {
        let mut t = BTree::<i32, i32>::new(4);
        for &k in &[10, 20, 5, 6, 12, 30, 7, 17, 1, 25, 15, 3, 28, 9] {
            t.insert(k, k * 10);
        }
        let v12 = t.lookup(&12).unwrap_or(-1);
        let v30 = t.lookup(&30).unwrap_or(-1);
        let v1 = t.lookup(&1).unwrap_or(-1);
        let miss = t.lookup(&11).is_none();
        let root_keys = t.root.keys.len();
        let root_children = t.root.children.len();
        println!(
            "{{\"v1\":{},\"v12\":{},\"v30\":{},\"miss_11\":{},\"root_keys\":{},\"root_children\":{}}}",
            v1, v12, v30, miss, root_keys, root_children
        );
    }
}
fn main() { btree_mod::run_test(); }
"""),
        run_config=rs_bt_cfg,
        schema_description="JSON object with `v1` (int), `v12` (int), `v30` (int), `miss_11` (bool), `root_keys` (int), `root_children` (int).",
        subtopic="rust_btree_multi_split",
    ))

    # A-rs-02 (exec): BTree string keys with node_size=3
    _safe_add(train, errors, "w37_a_rs_btree_02", lambda: build_exec_row(
        task_id="w37_a_rs_btree_02",
        split="train",
        track=TRACK_A_NAME,
        language="rust",
        oss_repo=repo1,
        oss_files=["btree.rs"],
        workspace_files=rs_bt_ws(r"""#[allow(dead_code)]
mod btree_mod {
    include!("btree.rs");
    pub fn run_test() {
        let mut t = BTree::<String, i32>::new(3);
        let pairs = [
            ("delta", 4), ("alpha", 1), ("golf", 7), ("charlie", 3),
            ("echo", 5), ("bravo", 2), ("foxtrot", 6), ("hotel", 8),
        ];
        for (k, v) in pairs {
            t.insert(k.to_string(), v);
        }
        let found: Vec<i32> = ["alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf", "hotel"]
            .iter()
            .map(|k| t.lookup(&k.to_string()).unwrap_or(-1))
            .collect();
        let miss = t.lookup(&"zulu".to_string()).is_none();
        println!(
            "{{\"found\":{:?},\"miss_zulu\":{},\"root_keys\":{}}}",
            found, miss, t.root.keys.len()
        );
    }
}
fn main() { btree_mod::run_test(); }
"""),
        run_config=rs_bt_cfg,
        schema_description="JSON object with `found` (list of ints), `miss_zulu` (bool), `root_keys` (int).",
        subtopic="rust_btree_string_keys",
    ))

    # A-rs-03 (exec): Descending sequence stress with node_size=5
    _safe_add(train, errors, "w37_a_rs_btree_03", lambda: build_exec_row(
        task_id="w37_a_rs_btree_03",
        split="train",
        track=TRACK_A_NAME,
        language="rust",
        oss_repo=repo1,
        oss_files=["btree.rs"],
        workspace_files=rs_bt_ws(r"""#[allow(dead_code)]
mod btree_mod {
    include!("btree.rs");
    pub fn run_test() {
        let mut t = BTree::<i32, i32>::new(5);
        for i in (1..=30).rev() {
            t.insert(i * 2, i);
        }
        let mut hits = 0;
        let mut misses = 0;
        for i in 1..=60 {
            if i % 2 == 0 {
                if t.lookup(&i) == Some(i / 2) { hits += 1; }
            } else if t.lookup(&i).is_none() {
                misses += 1;
            }
        }
        println!("{{\"hits\":{},\"misses\":{},\"root_children\":{}}}", hits, misses, t.root.children.len());
    }
}
fn main() { btree_mod::run_test(); }
"""),
        run_config=rs_bt_cfg,
        schema_description="JSON object with `hits` (int), `misses` (int), `root_children` (int).",
        subtopic="rust_btree_reverse_insert",
    ))

    # A-rs-04 (bugfix): Corrupted split midpoint slice in btree.rs
    _safe_add(train, errors, "w37_a_rs_btree_04", lambda: build_bugfix_row(
        task_id="w37_a_rs_btree_04",
        split="train",
        track=TRACK_A_NAME,
        language="rust",
        oss_repo=repo1,
        oss_files=["btree.rs"],
        clean_workspace_files=rs_bt_ws(r"""#[allow(dead_code)]
mod btree_mod {
    include!("btree.rs");
    pub fn run_test() {
        let mut t = BTree::<i32, i32>::new(5);
        for &k in &[20, 5, 15, 1, 10, 25, 3, 12, 18, 8, 22, 2, 14] {
            t.insert(k, k * 7);
        }
        for &k in &[20, 5, 15, 1, 10, 25, 3, 12, 18, 8, 22, 2, 14] {
            if t.lookup(&k) != Some(k * 7) {
                eprintln!("FAIL k={} got={:?}", k, t.lookup(&k));
                std::process::exit(1);
            }
        }
        println!("WAVE37_PASS");
    }
}
fn main() { btree_mod::run_test(); }
"""),
        bug_file="src/btree.rs",
        bug_old="new.keys = self.keys[mid..].to_vec();",
        bug_new="new.keys = self.keys[mid + 1..].to_vec();",
        run_config=rs_bt_cfg,
        subtopic="rust_btree_split_slice_bug",
    ))

    # A-rs-05 (bugfix): Corrupted lookup equality check in btree.rs
    _safe_add(train, errors, "w37_a_rs_btree_05", lambda: build_bugfix_row(
        task_id="w37_a_rs_btree_05",
        split="train",
        track=TRACK_A_NAME,
        language="rust",
        oss_repo=repo1,
        oss_files=["btree.rs"],
        clean_workspace_files=rs_bt_ws(r"""#[allow(dead_code)]
mod btree_mod {
    include!("btree.rs");
    pub fn run_test() {
        let mut t = BTree::<i32, i32>::new(4);
        for &k in &[10, 20, 30, 40, 50, 15, 25, 35] {
            t.insert(k, k + 1);
        }
        if t.lookup(&25) != Some(26) || t.lookup(&22).is_some() {
            eprintln!("FAIL lookup25={:?} lookup22={:?}", t.lookup(&25), t.lookup(&22));
            std::process::exit(1);
        }
        println!("WAVE37_PASS");
    }
}
fn main() { btree_mod::run_test(); }
"""),
        bug_file="src/btree.rs",
        bug_old="if curnode.keys[valueindex] == *key {",
        bug_new="if curnode.keys[valueindex] != *key {",
        run_config=rs_bt_cfg,
        subtopic="rust_btree_lookup_eq_bug",
    ))

    # --- Train Repo 2: haydnv/freqache (Apache-2.0) ---
    repo2 = "haydnv/freqache"
    freq_rs = read_repo_file("rust", repo2, "src/lib.rs")

    def freq_ws(main_rs: str) -> dict[str, str]:
        return {"src/lib.rs": freq_rs, "src/main.rs": main_rs}

    freq_cfg = {
        "entry": "src/main.rs",
        "rust_lib_entry": "src/lib.rs",
        "rust_lib_name": "freqache",
        "rust_edition": "2021",
        "rust_lib_edition": "2018",
    }

    # A-rs-06 (exec): LFUCache insert, bump frequency reordering, and least-frequent pop
    _safe_add(train, errors, "w37_a_rs_freqache_01", lambda: build_exec_row(
        task_id="w37_a_rs_freqache_01",
        split="train",
        track=TRACK_A_NAME,
        language="rust",
        oss_repo=repo2,
        oss_files=["src/lib.rs"],
        workspace_files=freq_ws(r"""use freqache::LFUCache;

fn main() {
    let mut cache = LFUCache::new();
    cache.insert("a", 1);
    cache.insert("b", 2);
    cache.insert("c", 3);
    cache.insert("d", 4);
    // Bump "d" twice and "c" once so priority order shifts
    cache.bump(&"d");
    cache.bump(&"d");
    cache.bump(&"c");
    let order_before: Vec<&str> = cache.iter().map(|(k, _)| *k).collect();
    let popped = cache.pop().unwrap_or(-1);
    let order_after: Vec<&str> = cache.iter().map(|(k, _)| *k).collect();
    println!(
        "{{\"len\":{},\"order_before\":{:?},\"popped\":{},\"order_after\":{:?}}}",
        cache.len(), order_before, popped, order_after
    );
}
"""),
        run_config=freq_cfg,
        schema_description="JSON object with `len` (int), `order_before` (list of strings), `popped` (int), `order_after` (list of strings).",
        subtopic="lfu_cache_bump_and_pop",
    ))

    # A-rs-07 (exec): LFUCache overwrite, explicit remove (head/middle/tail), and empty pop
    _safe_add(train, errors, "w37_a_rs_freqache_02", lambda: build_exec_row(
        task_id="w37_a_rs_freqache_02",
        split="train",
        track=TRACK_A_NAME,
        language="rust",
        oss_repo=repo2,
        oss_files=["src/lib.rs"],
        workspace_files=freq_ws(r"""use freqache::LFUCache;

fn main() {
    let mut cache = LFUCache::new();
    cache.insert(10, 100);
    cache.insert(20, 200);
    cache.insert(30, 300);
    let replaced = cache.insert(20, 250).unwrap_or(-1);
    let rem_mid = cache.remove(&30).unwrap_or(-1);
    let rem_miss = cache.remove(&99).is_none();
    let order: Vec<i32> = cache.iter().map(|(k, _)| *k).collect();
    let p1 = cache.pop().unwrap_or(-1);
    let p2 = cache.pop().unwrap_or(-1);
    let p3_none = cache.pop().is_none();
    println!(
        "{{\"replaced\":{},\"rem_mid\":{},\"rem_miss\":{},\"order\":{:?},\"p1\":{},\"p2\":{},\"p3_none\":{},\"is_empty\":{}}}",
        replaced, rem_mid, rem_miss, order, p1, p2, p3_none, cache.is_empty()
    );
}
"""),
        run_config=freq_cfg,
        schema_description="JSON object with `replaced` (int), `rem_mid` (int), `rem_miss` (bool), `order` (list of ints), `p1` (int), `p2` (int), `p3_none` (bool), `is_empty` (bool).",
        subtopic="lfu_cache_overwrite_remove",
    ))

    # A-rs-08 (exec): LFUCache bounded capacity eviction trace across page accesses
    _safe_add(train, errors, "w37_a_rs_freqache_03", lambda: build_exec_row(
        task_id="w37_a_rs_freqache_03",
        split="train",
        track=TRACK_A_NAME,
        language="rust",
        oss_repo=repo2,
        oss_files=["src/lib.rs"],
        workspace_files=freq_ws(r"""use freqache::LFUCache;

fn main() {
    let cap = 3;
    let mut cache = LFUCache::new();
    let mut evicted = Vec::new();
    let trace = [1, 2, 3, 1, 2, 4, 1, 5, 2, 6];
    for &pg in &trace {
        if cache.contains_key(&pg) {
            cache.bump(&pg);
        } else {
            cache.insert(pg, pg * 10);
            while cache.len() > cap {
                if let Some(v) = cache.pop() {
                    evicted.push(v);
                }
            }
        }
    }
    let final_keys: Vec<i32> = cache.iter().map(|(k, _)| *k).collect();
    println!(
        "{{\"evicted\":{:?},\"final_keys\":{:?},\"has_1\":{},\"has_6\":{}}}",
        evicted, final_keys, cache.contains_key(&1), cache.contains_key(&6)
    );
}
"""),
        run_config=freq_cfg,
        schema_description="JSON object with `evicted` (list of ints), `final_keys` (list of ints), `has_1` (bool), `has_6` (bool).",
        subtopic="lfu_cache_bounded_trace",
    ))

    # A-rs-09 (bugfix): Corrupted pop evicting first (hottest) instead of last (coldest) in freqache
    _safe_add(train, errors, "w37_a_rs_freqache_04", lambda: build_bugfix_row(
        task_id="w37_a_rs_freqache_04",
        split="train",
        track=TRACK_A_NAME,
        language="rust",
        oss_repo=repo2,
        oss_files=["src/lib.rs"],
        clean_workspace_files=freq_ws(r"""use freqache::LFUCache;

fn main() {
    let mut cache = LFUCache::new();
    cache.insert("hot", 1);
    cache.insert("warm", 2);
    cache.insert("cold", 3);
    cache.bump(&"hot");
    cache.bump(&"hot");
    let evicted = cache.pop();
    if evicted != Some(3) || !cache.contains_key(&"hot") {
        eprintln!("FAIL evicted={:?} has_hot={}", evicted, cache.contains_key(&"hot"));
        std::process::exit(1);
    }
    println!("WAVE37_PASS");
}
"""),
        bug_file="src/lib.rs",
        bug_old="let last = self.last.as_ref()?;",
        bug_new="let last = self.first.as_ref()?;",
        run_config=freq_cfg,
        subtopic="lfu_cache_evict_hottest_bug",
    ))

    # A-rs-10 (bugfix): Corrupted bump early return skipping promotion in freqache
    _safe_add(train, errors, "w37_a_rs_freqache_05", lambda: build_bugfix_row(
        task_id="w37_a_rs_freqache_05",
        split="train",
        track=TRACK_A_NAME,
        language="rust",
        oss_repo=repo2,
        oss_files=["src/lib.rs"],
        clean_workspace_files=freq_ws(r"""use freqache::LFUCache;

fn main() {
    let mut cache = LFUCache::new();
    cache.insert("p1", 10);
    cache.insert("p2", 20);
    cache.insert("p3", 30);
    // p3 is currently last (lowest priority); bumping it twice promotes it past p2 and p1
    assert!(cache.bump(&"p3"));
    assert!(cache.bump(&"p3"));
    let popped = cache.pop();
    if popped == Some(30) || !cache.contains_key(&"p3") {
        eprintln!("FAIL bumped key p3 was evicted: popped={:?}", popped);
        std::process::exit(1);
    }
    println!("WAVE37_PASS");
}
"""),
        bug_file="src/lib.rs",
        bug_old="let last = if item_state.next.is_none() {\n            // can't bump the first item\n            return true;",
        bug_new="let last = if item_state.prev.is_none() {\n            // can't bump the first item\n            return true;",
        run_config=freq_cfg,
        subtopic="lfu_cache_bump_boundary_bug",
    ))

    # --- Eval Repo: TennyZhuang/ref-stable-lru (Apache-2.0) ---
    repo_ev = "TennyZhuang/ref-stable-lru"
    rslru_rs = read_repo_file("rust", repo_ev, "src/lib.rs")

    def rslru_ws(main_rs: str) -> dict[str, str]:
        return {"src/lib.rs": rslru_rs, "src/main.rs": main_rs}

    rslru_cfg = {
        "entry": "src/main.rs",
        "rust_lib_entry": "src/lib.rs",
        "rust_lib_name": "ref_stable_lru",
        "rust_edition": "2021",
        "rust_lib_edition": "2021",
    }

    # A-rs-ev-01 (exec): Ref-stable LRU eviction, recency promotion, and scoped multi-get
    _safe_add(eval_, errors, "w37_a_rs_rslru_ev01", lambda: build_exec_row(
        task_id="w37_a_rs_rslru_ev01",
        split="eval",
        track=TRACK_A_NAME,
        language="rust",
        oss_repo=repo_ev,
        oss_files=["src/lib.rs"],
        workspace_files=rslru_ws(r"""use std::num::NonZeroUsize;
use ref_stable_lru::LruCache;

fn main() {
    let mut cache = LruCache::new(NonZeroUsize::new(3).unwrap());
    cache.put("a", 10);
    cache.put("b", 20);
    cache.put("c", 30);
    let ga = cache.get(&"a").copied().unwrap_or(-1);
    let evicted = cache.put("d", 40);
    let b_present = cache.get(&"b").is_some();
    if let Some(v) = cache.peek_mut(&"c") {
        *v += 5;
    }
    let (va, vc, vd) = cache.scope(|mut handle, perm| {
        let pa = handle.get(&"a", &perm).copied().unwrap_or(-1);
        let pc = handle.get(&"c", &perm).copied().unwrap_or(-1);
        let pd = handle.get(&"d", &perm).copied().unwrap_or(-1);
        (pa, pc, pd)
    });
    println!(
        "{{\"ga\":{},\"evicted\":{},\"b_present\":{},\"va\":{},\"vc\":{},\"vd\":{}}}",
        ga, evicted.unwrap_or(-1), b_present, va, vc, vd
    );
}
"""),
        run_config=rslru_cfg,
        schema_description="JSON object with `ga` (int), `evicted` (int), `b_present` (bool), `va` (int), `vc` (int), `vd` (int).",
        subtopic="ref_stable_lru_eviction_scope",
    ))

    # A-rs-ev-02 (bugfix): Corrupted LRU tail eviction pointer in ref-stable-lru src/lib.rs
    _safe_add(eval_, errors, "w37_a_rs_rslru_ev02", lambda: build_bugfix_row(
        task_id="w37_a_rs_rslru_ev02",
        split="eval",
        track=TRACK_A_NAME,
        language="rust",
        oss_repo=repo_ev,
        oss_files=["src/lib.rs"],
        clean_workspace_files=rslru_ws(r"""use std::num::NonZeroUsize;
use ref_stable_lru::LruCache;

fn main() {
    let mut cache = LruCache::new(NonZeroUsize::new(2).unwrap());
    cache.put("k1", 100);
    cache.put("k2", 200);
    assert_eq!(cache.get(&"k1"), Some(&100));
    cache.put("k3", 300);
    let g1 = cache.get(&"k1").copied();
    let g2 = cache.get(&"k2").copied();
    let g3 = cache.get(&"k3").copied();
    if g1 != Some(100) || g2.is_some() || g3 != Some(300) {
        eprintln!("FAIL k1={:?} k2={:?} k3={:?}", g1, g2, g3);
        std::process::exit(1);
    }
    println!("WAVE37_PASS");
}
"""),
        bug_file="src/lib.rs",
        bug_old="k: unsafe { &(*(*(*self.tail).prev).key.as_ptr()) },",
        bug_new="k: unsafe { &(*(*(*self.head).next).key.as_ptr()) },",
        run_config=rslru_cfg,
        subtopic="ref_stable_lru_evict_head_instead_of_tail",
    ))


# ===========================================================================
# C (10 train + 2 eval):
#   Train 1: Stand1210/c-LRU- (MIT) — Doubly-linked-list + hash-table LRU cache
#   Train 2: marcelobarrosufu/kved (MIT) — Dual-sector flash-backed KV store
#   Eval:    YuguangLiu30038888/supersimplefiledatabase (MIT) — B-Tree disk file DB
# ===========================================================================

def _build_c_track_a(
    train: list[dict[str, Any]],
    eval_: list[dict[str, Any]],
    errors: list[dict[str, str]],
) -> None:
    # --- Train Repo 1: Stand1210/c-LRU- (MIT) ---
    repo1 = "Stand1210/c-LRU-"
    lru_h = read_repo_file("c", repo1, "LRU/lru_cache.h")
    lru_impl_h = read_repo_file("c", repo1, "LRU/lru_cache_impl.h")
    lru_impl_c = read_repo_file("c", repo1, "LRU/lru_cache_impl.c")

    def clru_ws(main_c: str) -> dict[str, str]:
        return {
            "LRU/lru_cache.h": lru_h,
            "LRU/lru_cache_impl.h": lru_impl_h,
            "LRU/lru_cache_impl.c": lru_impl_c,
            "main.c": main_c,
        }

    clru_cfg = {
        "c_sources": ["LRU/lru_cache_impl.c", "main.c"],
        "c_include_dirs": [".", "LRU"],
        "entry": "main.c",
    }

    # A-c-01 (exec): C LRU cache basic put/get/eviction ordering
    _safe_add(train, errors, "w37_a_c_lru_01", lambda: build_exec_row(
        task_id="w37_a_c_lru_01",
        split="train",
        track=TRACK_A_NAME,
        language="c",
        oss_repo=repo1,
        oss_files=["LRU/lru_cache.h", "LRU/lru_cache_impl.h", "LRU/lru_cache_impl.c"],
        workspace_files=clru_ws(r"""#include <stdio.h>
#include <string.h>
#include "LRU/lru_cache.h"

int main(void) {
    void *c = NULL;
    LRUCacheCreate(3, &c);
    LRUCacheSet(c, "k1", "v1");
    LRUCacheSet(c, "k2", "v2");
    LRUCacheSet(c, "k3", "v3");
    char *g1 = LRUCacheGet(c, "k1");
    LRUCacheSet(c, "k4", "v4");
    char *r1 = LRUCacheGet(c, "k1");
    char *r2 = LRUCacheGet(c, "k2");
    char *r3 = LRUCacheGet(c, "k3");
    char *r4 = LRUCacheGet(c, "k4");
    printf("{\"g1\":\"%s\",\"r1\":\"%s\",\"r2_null\":%s,\"r3\":\"%s\",\"r4\":\"%s\"}\n",
           g1 ? g1 : "", r1 ? r1 : "", r2 == NULL ? "true" : "false",
           r3 ? r3 : "", r4 ? r4 : "");
    LRUCacheDestory(c);
    return 0;
}
"""),
        run_config=clru_cfg,
        schema_description="JSON object with `g1` (string), `r1` (string), `r2_null` (bool), `r3` (string), `r4` (string).",
        subtopic="c_lru_promote_evict",
    ))

    # A-c-02 (exec): C LRU cache overwrite in-place + repeated evictions
    _safe_add(train, errors, "w37_a_c_lru_02", lambda: build_exec_row(
        task_id="w37_a_c_lru_02",
        split="train",
        track=TRACK_A_NAME,
        language="c",
        oss_repo=repo1,
        oss_files=["LRU/lru_cache.h", "LRU/lru_cache_impl.h", "LRU/lru_cache_impl.c"],
        workspace_files=clru_ws(r"""#include <stdio.h>
#include "LRU/lru_cache.h"

int main(void) {
    void *c = NULL;
    LRUCacheCreate(2, &c);
    LRUCacheSet(c, "aa", "100");
    LRUCacheSet(c, "bb", "200");
    LRUCacheSet(c, "aa", "101");
    LRUCacheSet(c, "cc", "300");
    char *a = LRUCacheGet(c, "aa");
    char *b = LRUCacheGet(c, "bb");
    char *cc = LRUCacheGet(c, "cc");
    printf("{\"aa\":\"%s\",\"bb_null\":%s,\"cc\":\"%s\"}\n",
           a ? a : "", b == NULL ? "true" : "false", cc ? cc : "");
    LRUCacheDestory(c);
    return 0;
}
"""),
        run_config=clru_cfg,
        schema_description="JSON object with `aa` (string), `bb_null` (bool), `cc` (string).",
        subtopic="c_lru_update_in_place",
    ))

    # A-c-03 (exec): C LRU cache capacity=4 wave of 8 keys & hit-rate count
    _safe_add(train, errors, "w37_a_c_lru_03", lambda: build_exec_row(
        task_id="w37_a_c_lru_03",
        split="train",
        track=TRACK_A_NAME,
        language="c",
        oss_repo=repo1,
        oss_files=["LRU/lru_cache.h", "LRU/lru_cache_impl.h", "LRU/lru_cache_impl.c"],
        workspace_files=clru_ws(r"""#include <stdio.h>
#include "LRU/lru_cache.h"

int main(void) {
    void *c = NULL;
    LRUCacheCreate(4, &c);
    char kbuf[16], vbuf[16];
    for (int i = 0; i < 8; i++) {
        sprintf(kbuf, "pg%d", i);
        sprintf(vbuf, "val%d", i * 10);
        LRUCacheSet(c, kbuf, vbuf);
        if (i == 3) {
            LRUCacheGet(c, "pg0");
        }
    }
    int hits = 0;
    for (int i = 0; i < 8; i++) {
        sprintf(kbuf, "pg%d", i);
        if (LRUCacheGet(c, kbuf) != NULL) hits++;
    }
    printf("{\"hits\":%d,\"pg0_null\":%s,\"pg4_val\":\"%s\",\"pg7_val\":\"%s\"}\n",
           hits,
           LRUCacheGet(c, "pg0") == NULL ? "true" : "false",
           LRUCacheGet(c, "pg4") ? LRUCacheGet(c, "pg4") : "",
           LRUCacheGet(c, "pg7") ? LRUCacheGet(c, "pg7") : "");
    LRUCacheDestory(c);
    return 0;
}
"""),
        run_config=clru_cfg,
        schema_description="JSON object with `hits` (int), `pg0_null` (bool), `pg4_val` (string), `pg7_val` (string).",
        subtopic="c_lru_wave_eviction",
    ))

    # A-c-04 (bugfix): Missing recency promotion in LRUCacheGet in lru_cache_impl.c
    _safe_add(train, errors, "w37_a_c_lru_04", lambda: build_bugfix_row(
        task_id="w37_a_c_lru_04",
        split="train",
        track=TRACK_A_NAME,
        language="c",
        oss_repo=repo1,
        oss_files=["LRU/lru_cache.h", "LRU/lru_cache_impl.h", "LRU/lru_cache_impl.c"],
        clean_workspace_files=clru_ws(r"""#include <stdio.h>
#include <string.h>
#include <stdlib.h>
#include "LRU/lru_cache.h"

int main(void) {
    void *c = NULL;
    LRUCacheCreate(2, &c);
    LRUCacheSet(c, "first", "111");
    LRUCacheSet(c, "second", "222");
    if (!LRUCacheGet(c, "first")) exit(1);
    LRUCacheSet(c, "third", "333");
    if (LRUCacheGet(c, "first") == NULL || LRUCacheGet(c, "second") != NULL) {
        fprintf(stderr, "FAIL recency order broken\n");
        exit(1);
    }
    LRUCacheDestory(c);
    printf("WAVE37_PASS\n");
    return 0;
}
"""),
        bug_file="LRU/lru_cache_impl.c",
        bug_old="    if (NULL != entry) {\n        /*缓存中存在该数据， 更新至链表表头*/\n        updateLRUList(cache, entry);\n        /*返回数据*/\n        return entry->data;\n    }",
        bug_new="    if (NULL != entry) {\n        /*返回数据*/\n        return entry->data;\n    }",
        run_config=clru_cfg,
        subtopic="c_lru_missing_get_promote",
    ))

    # A-c-05 (bugfix): Broken hash-key comparison in getValueFromHashMap in lru_cache_impl.c
    _safe_add(train, errors, "w37_a_c_lru_05", lambda: build_bugfix_row(
        task_id="w37_a_c_lru_05",
        split="train",
        track=TRACK_A_NAME,
        language="c",
        oss_repo=repo1,
        oss_files=["LRU/lru_cache.h", "LRU/lru_cache_impl.h", "LRU/lru_cache_impl.c"],
        clean_workspace_files=clru_ws(r"""#include <stdio.h>
#include <string.h>
#include <stdlib.h>
#include "LRU/lru_cache.h"

int main(void) {
    void *c = NULL;
    LRUCacheCreate(4, &c);
    LRUCacheSet(c, "alpha", "A");
    LRUCacheSet(c, "beta", "B");
    LRUCacheSet(c, "gamma", "C");
    LRUCacheSet(c, "delta", "D");
    char *va = LRUCacheGet(c, "alpha");
    char *vb = LRUCacheGet(c, "beta");
    char *vc = LRUCacheGet(c, "gamma");
    char *vd = LRUCacheGet(c, "delta");
    if (!va || strcmp(va, "A") != 0 || !vb || strcmp(vb, "B") != 0 ||
        !vc || strcmp(vc, "C") != 0 || !vd || strcmp(vd, "D") != 0 ||
        LRUCacheGet(c, "missing") != NULL) {
        fprintf(stderr, "FAIL lookup mismatch\n");
        exit(1);
    }
    LRUCacheDestory(c);
    printf("WAVE37_PASS\n");
    return 0;
}
"""),
        bug_file="LRU/lru_cache_impl.c",
        bug_old="        if (!strncmp(entry->key,key,KEY_SIZE)) {",
        bug_new="        if (strncmp(entry->key,key,KEY_SIZE) != 0) {",
        run_config=clru_cfg,
        subtopic="c_lru_hashmap_cmp_bug",
    ))

    # --- Train Repo 2: nicolasff/keystack (MIT) — On-disk mmap B-Tree ---
    repo2 = "nicolasff/keystack"
    bt_h = read_repo_file("c", repo2, "btree/bt.h")
    bt_c = read_repo_file("c", repo2, "btree/bt.c")

    def bt_ws(main_c: str) -> dict[str, str]:
        return {"bt.h": bt_h, "bt.c": bt_c, "main.c": main_c}

    bt_cfg = {
        "c_std": "gnu11",
        "c_sources": ["bt.c", "main.c"],
        "c_include_dirs": ["."],
        "entry": "main.c",
    }

    # A-c-06 (exec): On-disk B-Tree insert, split, binary save, bt_find mmap lookup
    _safe_add(train, errors, "w37_a_c_keystack_01", lambda: build_exec_row(
        task_id="w37_a_c_keystack_01",
        split="train",
        track=TRACK_A_NAME,
        language="c",
        oss_repo=repo2,
        oss_files=["btree/bt.h", "btree/bt.c"],
        workspace_files=bt_ws(r"""#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include "bt.h"

int main(void) {
    struct bt_node *root = bt_node_new(5);
    char keys[12][16];
    for (int i = 0; i < 12; i++) {
        snprintf(keys[i], sizeof(keys[i]), "k%02d", i);
        root = bt_insert(root, keys[i], strlen(keys[i]), (uint32_t)(100 + i * 10), (uint32_t)(i + 1));
    }
    int rc_save = bt_save(root, "idx.bt");
    bt_free(root);

    uint32_t off5 = 0, sz5 = 0, off99 = 0, sz99 = 0;
    int f5 = bt_find("idx.bt", "k05", 3, &off5, &sz5);
    int f99 = bt_find("idx.bt", "k99", 3, &off99, &sz99);
    int all_found = 1;
    for (int i = 0; i < 12; i++) {
        uint32_t o = 0, s = 0;
        if (bt_find("idx.bt", keys[i], (uint16_t)strlen(keys[i]), &o, &s) != 0 ||
            o != (uint32_t)(100 + i * 10) || s != (uint32_t)(i + 1)) {
            all_found = 0;
        }
    }
    printf("{\"rc_save\":%d,\"f5_ok\":%s,\"off5\":%u,\"sz5\":%u,\"f99_miss\":%s,\"all_found\":%s}\n",
           rc_save, f5 == 0 ? "true" : "false", off5, sz5,
           f99 != 0 ? "true" : "false", all_found ? "true" : "false");
    return 0;
}
"""),
        run_config=bt_cfg,
        schema_description="JSON object with `rc_save` (int), `f5_ok` (bool), `off5` (int), `sz5` (int), `f99_miss` (bool), `all_found` (bool).",
        subtopic="disk_btree_save_and_mmap_find",
    ))

    # A-c-07 (exec): B-Tree multi-level split with narrow width=3 & on-disk bt_find verification
    _safe_add(train, errors, "w37_a_c_keystack_02", lambda: build_exec_row(
        task_id="w37_a_c_keystack_02",
        split="train",
        track=TRACK_A_NAME,
        language="c",
        oss_repo=repo2,
        oss_files=["btree/bt.h", "btree/bt.c"],
        workspace_files=bt_ws(r"""#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include "bt.h"

int main(void) {
    struct bt_node *root = bt_node_new(3);
    const char *words[] = {"wal", "btree", "lsm", "sstable", "memtable", "bitcask", "page", "index", "log"};
    int n = 9;
    for (int i = 0; i < n; i++) {
        root = bt_insert(root, (char *)words[i], strlen(words[i]), (uint32_t)(i * 100), (uint32_t)strlen(words[i]));
    }
    int root_leaf = root->leaf;
    int root_n = root->n;
    bt_save(root, "w3.bt");
    bt_free(root);

    int hits = 0;
    for (int i = 0; i < n; i++) {
        uint32_t off = 0, sz = 0;
        if (bt_find("w3.bt", words[i], (uint16_t)strlen(words[i]), &off, &sz) == 0 &&
            off == (uint32_t)(i * 100) && sz == (uint32_t)strlen(words[i])) hits++;
    }
    uint32_t mo = 0, ms = 0;
    int miss = bt_find("w3.bt", "absent", 6, &mo, &ms);
    printf("{\"root_leaf\":%d,\"root_n\":%d,\"disk_hits\":%d,\"miss_nonzero\":%s}\n",
           root_leaf, root_n, hits, miss != 0 ? "true" : "false");
    return 0;
}
"""),
        run_config=bt_cfg,
        schema_description="JSON object with `root_leaf` (int), `root_n` (int), `disk_hits` (int), `miss_nonzero` (bool).",
        subtopic="disk_btree_split_and_reload",
    ))

    # A-c-08 (exec): B-Tree reverse-order inserts & variable-length key ordering
    _safe_add(train, errors, "w37_a_c_keystack_03", lambda: build_exec_row(
        task_id="w37_a_c_keystack_03",
        split="train",
        track=TRACK_A_NAME,
        language="c",
        oss_repo=repo2,
        oss_files=["btree/bt.h", "btree/bt.c"],
        workspace_files=bt_ws(r"""#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include "bt.h"

int main(void) {
    struct bt_node *root = bt_node_new(5);
    char keys[20][16];
    for (int i = 19; i >= 0; i--) {
        snprintf(keys[i], sizeof(keys[i]), "rec_%03d", i);
        root = bt_insert(root, keys[i], strlen(keys[i]), (uint32_t)(i * 7 + 1), 64);
    }
    int mem_hits = 0;
    for (int i = 0; i < 20; i++) {
        struct bt_entry *e = bt_lookup(root, keys[i], strlen(keys[i]));
        if (e && e->value_offset == (uint32_t)(i * 7 + 1) && e->value_size == 64) mem_hits++;
    }
    bt_save(root, "rev.bt");
    bt_free(root);
    uint32_t o0 = 0, s0 = 0, o19 = 0, s19 = 0;
    int f0 = bt_find("rev.bt", "rec_000", 7, &o0, &s0);
    int f19 = bt_find("rev.bt", "rec_019", 7, &o19, &s19);
    printf("{\"mem_hits\":%d,\"f0_ok\":%s,\"o0\":%u,\"f19_ok\":%s,\"o19\":%u}\n",
           mem_hits, f0 == 0 ? "true" : "false", o0, f19 == 0 ? "true" : "false", o19);
    return 0;
}
"""),
        run_config=bt_cfg,
        schema_description="JSON object with `mem_hits` (int), `f0_ok` (bool), `o0` (int), `f19_ok` (bool), `o19` (int).",
        subtopic="disk_btree_reverse_insert_lookup",
    ))

    # A-c-09 (bugfix): Corrupted safe_strcmp length comparison in bt.c
    _safe_add(train, errors, "w37_a_c_keystack_04", lambda: build_bugfix_row(
        task_id="w37_a_c_keystack_04",
        split="train",
        track=TRACK_A_NAME,
        language="c",
        oss_repo=repo2,
        oss_files=["btree/bt.h", "btree/bt.c"],
        clean_workspace_files=bt_ws(r"""#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "bt.h"

int main(void) {
    struct bt_node *root = bt_node_new(3);
    const char *ks[] = {"a", "bb", "ccc", "dddd", "eeeee", "ffffff"};
    for (int i = 0; i < 6; i++) {
        root = bt_insert(root, (char *)ks[i], strlen(ks[i]), (uint32_t)(i + 10), 1);
    }
    for (int i = 0; i < 6; i++) {
        struct bt_entry *e = bt_lookup(root, (char *)ks[i], strlen(ks[i]));
        if (!e || e->value_offset != (uint32_t)(i + 10)) {
            fprintf(stderr, "FAIL lookup %s\n", ks[i]);
            exit(1);
        }
    }
    bt_free(root);
    printf("WAVE37_PASS\n");
    return 0;
}
"""),
        bug_file="bt.c",
        bug_old="\t\tif((i == b->n || cmp < 0) && b->children[i]) { /* there is more */\n\t\t\treturn bt_lookup(b->children[i], k, sz);\n\t\t}",
        bug_new="\t\tif((i == b->n || cmp > 0) && b->children[i]) { /* there is more */\n\t\t\treturn bt_lookup(b->children[i], k, sz);\n\t\t}",
        run_config=bt_cfg,
        subtopic="disk_btree_lookup_child_cmp_bug",
    ))

    # A-c-10 (bugfix): Corrupted child-split median promotion in bt_split_child in bt.c
    _safe_add(train, errors, "w37_a_c_keystack_05", lambda: build_bugfix_row(
        task_id="w37_a_c_keystack_05",
        split="train",
        track=TRACK_A_NAME,
        language="c",
        oss_repo=repo2,
        oss_files=["btree/bt.h", "btree/bt.c"],
        clean_workspace_files=bt_ws(r"""#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "bt.h"

int main(void) {
    struct bt_node *root = bt_node_new(3);
    char ks[10][12];
    for (int i = 0; i < 10; i++) {
        snprintf(ks[i], sizeof(ks[i]), "key_%02d", i);
        root = bt_insert(root, ks[i], strlen(ks[i]), (uint32_t)(i * 10), 4);
    }
    for (int i = 0; i < 10; i++) {
        struct bt_entry *e = bt_lookup(root, ks[i], strlen(ks[i]));
        if (!e || e->value_offset != (uint32_t)(i * 10)) {
            fprintf(stderr, "FAIL missing %s after split\n", ks[i]);
            exit(1);
        }
    }
    bt_free(root);
    printf("WAVE37_PASS\n");
    return 0;
}
"""),
        bug_file="bt.c",
        bug_old="\tx->entries[i] = y->entries[t-1];\n\tx->n++;",
        bug_new="\tx->entries[i] = y->entries[0];\n\tx->n++;",
        run_config=bt_cfg,
        subtopic="disk_btree_split_median_bug",
    ))

    # --- Eval Repo: rmind/ringbuf (BSD-2-Clause) — Lock-free MPSC WAL Ring Buffer ---
    repo_ev = "rmind/ringbuf"
    rb_h = read_repo_file("c", repo_ev, "src/ringbuf.h")
    rb_u = read_repo_file("c", repo_ev, "src/utils.h")
    rb_c = read_repo_file("c", repo_ev, "src/ringbuf.c")

    def rb_ws(main_c: str) -> dict[str, str]:
        return {"ringbuf.h": rb_h, "utils.h": rb_u, "ringbuf.c": rb_c, "main.c": main_c}

    rb_cfg = {
        "c_std": "gnu11",
        "c_sources": ["ringbuf.c", "main.c"],
        "c_include_dirs": ["."],
        "entry": "main.c",
    }

    # A-c-ev-01 (exec): MPSC ring buffer wraparound, backpressure & multi-worker acquire/produce/consume
    _safe_add(eval_, errors, "w37_a_c_ringbuf_ev01", lambda: build_exec_row(
        task_id="w37_a_c_ringbuf_ev01",
        split="eval",
        track=TRACK_A_NAME,
        language="c",
        oss_repo=repo_ev,
        oss_files=["src/ringbuf.h", "src/utils.h", "src/ringbuf.c"],
        workspace_files=rb_ws(r"""#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/types.h>
#include "ringbuf.h"

int main(void) {
    size_t rb_size = 0;
    ringbuf_get_sizes(2, &rb_size, NULL);
    ringbuf_t *rb = calloc(1, rb_size);
    ringbuf_setup(rb, 2, 100);
    ringbuf_worker_t *w0 = ringbuf_register(rb, 0);
    ringbuf_worker_t *w1 = ringbuf_register(rb, 1);

    ssize_t off1 = ringbuf_acquire(rb, w0, 60);
    ringbuf_produce(rb, w0);
    ssize_t off_full = ringbuf_acquire(rb, w1, 40); // exceeds remaining 39 usable bytes -> -1
    ssize_t off2 = ringbuf_acquire(rb, w1, 30);
    ringbuf_produce(rb, w1);

    size_t woff1 = 0;
    size_t c1 = ringbuf_consume(rb, &woff1);
    ringbuf_release(rb, c1);

    // Wraparound acquire of 50 bytes (does not fit in remaining 10 bytes, wraps to 0)
    ssize_t off_wrap = ringbuf_acquire(rb, w0, 50);
    ringbuf_produce(rb, w0);
    size_t woff2 = 0;
    size_t c2 = ringbuf_consume(rb, &woff2);
    ringbuf_release(rb, c2);

    printf("{\"off1\":%zd,\"off_full\":%zd,\"off2\":%zd,\"c1\":%zu,\"woff1\":%zu,\"off_wrap\":%zd,\"c2\":%zu,\"woff2\":%zu}\n",
           off1, off_full, off2, c1, woff1, off_wrap, c2, woff2);
    ringbuf_unregister(rb, w0);
    ringbuf_unregister(rb, w1);
    free(rb);
    return 0;
}
"""),
        run_config=rb_cfg,
        schema_description="JSON object with `off1` (int), `off_full` (int), `off2` (int), `c1` (int), `woff1` (int), `off_wrap` (int), `c2` (int), `woff2` (int).",
        subtopic="c_mpsc_ringbuf_wraparound",
    ))

    # A-c-ev-02 (bugfix): Corrupted wraparound next-offset reset in ringbuf_acquire in ringbuf.c
    _safe_add(eval_, errors, "w37_a_c_ringbuf_ev02", lambda: build_bugfix_row(
        task_id="w37_a_c_ringbuf_ev02",
        split="eval",
        track=TRACK_A_NAME,
        language="c",
        oss_repo=repo_ev,
        oss_files=["src/ringbuf.h", "src/utils.h", "src/ringbuf.c"],
        clean_workspace_files=rb_ws(r"""#include <stdio.h>
#include <stdlib.h>
#include <sys/types.h>
#include "ringbuf.h"

int main(void) {
    size_t rb_size = 0;
    ringbuf_get_sizes(2, &rb_size, NULL);
    ringbuf_t *rb = calloc(1, rb_size);
    ringbuf_setup(rb, 2, 100);
    ringbuf_worker_t *w = ringbuf_register(rb, 0);

    if (ringbuf_acquire(rb, w, 60) != 0) return 1;
    ringbuf_produce(rb, w);
    size_t woff = 999;
    size_t len = ringbuf_consume(rb, &woff);
    if (len != 60 || woff != 0) return 1;
    ringbuf_release(rb, len);

    ssize_t wrap_off = ringbuf_acquire(rb, w, 50);
    if (wrap_off != 0) {
        fprintf(stderr, "FAIL wrap_off=%zd want=0\n", wrap_off);
        return 1;
    }
    ringbuf_produce(rb, w);
    len = ringbuf_consume(rb, &woff);
    if (len != 50 || woff != 0) {
        fprintf(stderr, "FAIL after wrap len=%zu woff=%zu\n", len, woff);
        return 1;
    }
    ringbuf_release(rb, len);
    ringbuf_unregister(rb, w);
    free(rb);
    printf("WAVE37_PASS\n");
    return 0;
}
"""),
        bug_file="ringbuf.c",
        bug_old="\t\trbuf->end = next;\n\t\tnext = 0;",
        bug_new="\t\trbuf->end = next;\n\t\tnext = 1;",
        run_config=rb_cfg,
        subtopic="c_mpsc_ringbuf_wrap_offset_bug",
    ))


# ===========================================================================
# C++ (10 train + 2 eval):
#   Train 1: gvinciguerra/CSS-tree (MIT) — Cache-Sensitive Search Tree
#   Train 2: baadaldev/mini-redis-cpp (MIT) — WAL + LRU StorageEngine
#   Eval:    LRodniansky/LRU8 (MIT) — 64-bit bitmatrix LRU8 cache
# ===========================================================================

def _build_cpp_track_a(
    train: list[dict[str, Any]],
    eval_: list[dict[str, Any]],
    errors: list[dict[str, str]],
) -> None:
    # --- Train Repo 1: gvinciguerra/CSS-tree (MIT) ---
    repo1 = "gvinciguerra/CSS-tree"
    csstree_hpp = read_repo_file("cpp", repo1, "include/csstree.hpp")

    def css_ws(main_cpp: str) -> dict[str, str]:
        return {"include/csstree.hpp": csstree_hpp, "main.cpp": main_cpp}

    css_cfg = {"cpp_sources": ["main.cpp"], "cpp_include_dirs": [".", "include"], "entry": "main.cpp"}

    # A-cpp-01 (exec): CSSTree<64> small-node scan lookups & misses
    _safe_add(train, errors, "w37_a_cpp_csstree_01", lambda: build_exec_row(
        task_id="w37_a_cpp_csstree_01",
        split="train",
        track=TRACK_A_NAME,
        language="cpp",
        oss_repo=repo1,
        oss_files=["include/csstree.hpp"],
        workspace_files=css_ws(r"""#include <cmath>
#include <iostream>
#include <vector>
#include "csstree.hpp"

int main() {
    std::vector<int64_t> data;
    for (int64_t i = 0; i < 60; ++i) data.push_back(i * 3 + 1);
    CSSTree<64, int64_t> tree(data);
    int hits = 0, misses = 0;
    for (int64_t q = 0; q < 185; ++q) {
        auto it = tree.find(q);
        bool expect = (q >= 1 && (q - 1) % 3 == 0 && (q - 1) / 3 < 60);
        if (expect && it != tree.end() && *it == q) hits++;
        else if (!expect && it == tree.end()) misses++;
    }
    auto p0 = tree.find(1) - tree.begin();
    auto pLast = tree.find(178) - tree.begin();
    std::cout << "{\"hits\":" << hits << ",\"misses\":" << misses
              << ",\"idx_1\":" << p0 << ",\"idx_178\":" << pLast
              << ",\"internal_bytes\":" << tree.size_in_bytes() << "}\n";
    return 0;
}
"""),
        run_config=css_cfg,
        schema_description="JSON object with `hits` (int), `misses` (int), `idx_1` (int), `idx_178` (int), `internal_bytes` (int).",
        subtopic="csstree_small_node_search",
    ))

    # A-cpp-02 (exec): CSSTree<512> large-page binary search path & edge bounds
    _safe_add(train, errors, "w37_a_cpp_csstree_02", lambda: build_exec_row(
        task_id="w37_a_cpp_csstree_02",
        split="train",
        track=TRACK_A_NAME,
        language="cpp",
        oss_repo=repo1,
        oss_files=["include/csstree.hpp"],
        workspace_files=css_ws(r"""#include <cmath>
#include <iostream>
#include <vector>
#include "csstree.hpp"

int main() {
    std::vector<int64_t> data;
    for (int64_t i = 0; i < 200; ++i) data.push_back(i * 5 - 500);
    CSSTree<512, int64_t> tree(data);
    bool all_ok = true;
    for (size_t i = 0; i < data.size(); ++i) {
        auto it = tree.find(data[i]);
        if (it == tree.end() || *it != data[i]) all_ok = false;
    }
    bool below_miss = (tree.find(-501) == tree.end());
    bool above_miss = (tree.find(500) == tree.end());
    bool mid_miss = (tree.find(-3) == tree.end());
    auto idx_zero = tree.find(0) - tree.begin();
    std::cout << "{\"all_ok\":" << (all_ok ? "true" : "false")
              << ",\"below_miss\":" << (below_miss ? "true" : "false")
              << ",\"above_miss\":" << (above_miss ? "true" : "false")
              << ",\"mid_miss\":" << (mid_miss ? "true" : "false")
              << ",\"idx_zero\":" << idx_zero
              << ",\"internal_bytes\":" << tree.size_in_bytes() << "}\n";
    return 0;
}
"""),
        run_config=css_cfg,
        schema_description="JSON object with `all_ok` (bool), `below_miss` (bool), `above_miss` (bool), `mid_miss` (bool), `idx_zero` (int), `internal_bytes` (int).",
        subtopic="csstree_large_page_binsearch",
    ))

    # A-cpp-03 (exec): CSSTree<32, int32_t> tiny dataset (0 internal nodes) + non-sorted exception
    _safe_add(train, errors, "w37_a_cpp_csstree_03", lambda: build_exec_row(
        task_id="w37_a_cpp_csstree_03",
        split="train",
        track=TRACK_A_NAME,
        language="cpp",
        oss_repo=repo1,
        oss_files=["include/csstree.hpp"],
        workspace_files=css_ws(r"""#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>
#include "csstree.hpp"

int main() {
    std::vector<int32_t> small = {2, 4, 6, 8, 10};
    CSSTree<32, int32_t> t(small);
    bool threw_unsorted = false;
    try {
        std::vector<int32_t> bad = {5, 1, 3};
        CSSTree<32, int32_t> tbad(bad);
        (void)tbad;
    } catch (const std::invalid_argument&) {
        threw_unsorted = true;
    }
    auto it6 = t.find(6);
    std::cout << "{\"found_6\":" << (it6 != t.end() && *it6 == 6 ? "true" : "false")
              << ",\"miss_7\":" << (t.find(7) == t.end() ? "true" : "false")
              << ",\"internal_bytes\":" << t.size_in_bytes()
              << ",\"threw_unsorted\":" << (threw_unsorted ? "true" : "false") << "}\n";
    return 0;
}
"""),
        run_config=css_cfg,
        schema_description="JSON object with `found_6` (bool), `miss_7` (bool), `internal_bytes` (int), `threw_unsorted` (bool).",
        subtopic="csstree_degenerate_and_validation",
    ))

    # A-cpp-04 (bugfix): Corrupted child navigation scan condition in csstree.hpp
    _safe_add(train, errors, "w37_a_cpp_csstree_04", lambda: build_bugfix_row(
        task_id="w37_a_cpp_csstree_04",
        split="train",
        track=TRACK_A_NAME,
        language="cpp",
        oss_repo=repo1,
        oss_files=["include/csstree.hpp"],
        clean_workspace_files=css_ws(r"""#include <cmath>
#include <iostream>
#include <vector>
#include "csstree.hpp"

int main() {
    std::vector<int64_t> data;
    for (int64_t i = 0; i < 40; ++i) data.push_back(i * 2);
    CSSTree<64, int64_t> tree(data);
    for (int64_t x : data) {
        auto it = tree.find(x);
        if (it == tree.end() || *it != x) {
            std::cerr << "FAIL missing " << x << "\n";
            return 1;
        }
    }
    std::cout << "WAVE37_PASS\n";
    return 0;
}
"""),
        bug_file="include/csstree.hpp",
        bug_old="for (lo = 0; lo < slots_per_node && tree[index_in_tree + lo] < key; ++lo);",
        bug_new="for (lo = 0; lo < slots_per_node && tree[index_in_tree + lo] <= key; ++lo);",
        run_config=css_cfg,
        subtopic="csstree_scan_strict_inequality",
    ))

    # A-cpp-05 (bugfix): Corrupted negative diff wraparound in csstree.hpp
    _safe_add(train, errors, "w37_a_cpp_csstree_05", lambda: build_bugfix_row(
        task_id="w37_a_cpp_csstree_05",
        split="train",
        track=TRACK_A_NAME,
        language="cpp",
        oss_repo=repo1,
        oss_files=["include/csstree.hpp"],
        clean_workspace_files=css_ws(r"""#include <cmath>
#include <iostream>
#include <vector>
#include "csstree.hpp"

int main() {
    std::vector<int64_t> data;
    for (int64_t i = 0; i < 100; ++i) data.push_back(i * 4 + 10);
    CSSTree<64, int64_t> tree(data);
    for (int64_t x : data) {
        auto it = tree.find(x);
        if (it == tree.end() || *it != x) {
            std::cerr << "FAIL missing " << x << "\n";
            return 1;
        }
    }
    std::cout << "WAVE37_PASS\n";
    return 0;
}
"""),
        bug_file="include/csstree.hpp",
        bug_old="if (diff < 0)\n            diff += leaves.size();",
        bug_new="if (diff < 0)\n            diff += 1;",
        run_config=css_cfg,
        subtopic="csstree_leaf_wraparound_offset",
    ))

    # --- Train Repo 2: baadaldev/mini-redis-cpp (MIT) ---
    repo2 = "baadaldev/mini-redis-cpp"
    entry_hpp = read_repo_file("cpp", repo2, "src/core/entry.hpp")
    sync_hpp = read_repo_file("cpp", repo2, "src/core/sync.hpp")
    se_hpp = read_repo_file("cpp", repo2, "src/core/storage_engine.hpp")
    se_cpp = read_repo_file("cpp", repo2, "src/core/storage_engine.cpp")
    resp_hpp = read_repo_file("cpp", repo2, "src/protocol/resp_parser.hpp")
    resp_cpp = read_repo_file("cpp", repo2, "src/protocol/resp_parser.cpp")
    wal_hpp = read_repo_file("cpp", repo2, "src/persistence/wal.hpp")
    wal_cpp = read_repo_file("cpp", repo2, "src/persistence/wal.cpp")

    def se_ws(main_cpp: str) -> dict[str, str]:
        return {
            "src/core/entry.hpp": entry_hpp,
            "src/core/sync.hpp": sync_hpp,
            "src/core/storage_engine.hpp": se_hpp,
            "src/core/storage_engine.cpp": se_cpp,
            "main.cpp": main_cpp,
        }

    se_cfg = {
        "cpp_sources": ["src/core/storage_engine.cpp", "main.cpp"],
        "cpp_include_dirs": [".", "src", "src/core"],
        "entry": "main.cpp",
    }

    def resp_ws(main_cpp: str) -> dict[str, str]:
        return {
            "src/protocol/resp_parser.hpp": resp_hpp,
            "src/protocol/resp_parser.cpp": resp_cpp,
            "main.cpp": main_cpp,
        }

    resp_cfg = {
        "cpp_sources": ["src/protocol/resp_parser.cpp", "main.cpp"],
        "cpp_include_dirs": [".", "src", "src/protocol"],
        "entry": "main.cpp",
    }

    # A-cpp-06 (exec): StorageEngine LRU eviction with max_keys=3 and multi-type ops
    _safe_add(train, errors, "w37_a_cpp_miniredis_01", lambda: build_exec_row(
        task_id="w37_a_cpp_miniredis_01",
        split="train",
        track=TRACK_A_NAME,
        language="cpp",
        oss_repo=repo2,
        oss_files=["src/core/entry.hpp", "src/core/sync.hpp", "src/core/storage_engine.hpp", "src/core/storage_engine.cpp"],
        workspace_files=se_ws(r"""#include <iostream>
#include "src/core/storage_engine.hpp"

int main() {
    StorageEngine eng(3);
    eng.set("k1", "v1");
    eng.set("k2", "v2");
    eng.set("k3", "v3");
    std::string tmp;
    eng.get("k1", tmp);
    eng.set("k4", "v4");
    int64_t nv = 0;
    std::string err;
    eng.set("k1", "10");
    eng.incrby("k1", 5, nv, err);
    std::cout << "{\"dbsize\":" << eng.dbsize()
              << ",\"k1_exists\":" << (eng.exists("k1") ? "true" : "false")
              << ",\"k2_exists\":" << (eng.exists("k2") ? "true" : "false")
              << ",\"k4_exists\":" << (eng.exists("k4") ? "true" : "false")
              << ",\"k1_after_incr\":" << nv << "}\n";
    return 0;
}
"""),
        run_config=se_cfg,
        schema_description="JSON object with `dbsize` (int), `k1_exists` (bool), `k2_exists` (bool), `k4_exists` (bool), `k1_after_incr` (int).",
        subtopic="miniredis_lru_eviction_incr",
    ))

    # A-cpp-07 (exec): StorageEngine lists, hashes, sets & type checking
    _safe_add(train, errors, "w37_a_cpp_miniredis_02", lambda: build_exec_row(
        task_id="w37_a_cpp_miniredis_02",
        split="train",
        track=TRACK_A_NAME,
        language="cpp",
        oss_repo=repo2,
        oss_files=["src/core/entry.hpp", "src/core/sync.hpp", "src/core/storage_engine.hpp", "src/core/storage_engine.cpp"],
        workspace_files=se_ws(r"""#include <iostream>
#include "src/core/storage_engine.hpp"

int main() {
    StorageEngine eng(0);
    size_t len = 0;
    eng.rpush("q", {"a", "b", "c"}, len);
    eng.lpush("q", {"z"}, len);
    std::string popped;
    eng.lpop("q", popped);
    std::vector<std::string> rng;
    eng.lrange("q", 0, -1, rng);

    int added = 0;
    std::string err, hv;
    bool found = false;
    eng.hset("user:1", "name", "ada", added, err);
    eng.hset("user:1", "role", "admin", added, err);
    eng.hget("user:1", "role", hv, found, err);

    int sadd_n = 0;
    size_t card = 0;
    eng.sadd("tags", {"db", "wal", "db", "lru"}, sadd_n, err);
    eng.scard("tags", card, err);

    std::cout << "{\"popped\":\"" << popped << "\",\"list_len\":" << rng.size()
              << ",\"role\":\"" << hv << "\",\"sadd_n\":" << sadd_n
              << ",\"scard\":" << card << ",\"type_q\":\"" << eng.type("q") << "\"}\n";
    return 0;
}
"""),
        run_config=se_cfg,
        schema_description="JSON object with `popped` (string), `list_len` (int), `role` (string), `sadd_n` (int), `scard` (int), `type_q` (string).",
        subtopic="miniredis_lists_hashes_sets",
    ))

    # A-cpp-08 (exec): RespParser pipelined AOF/RESP array framing, partial-buffer detection & inline commands
    _safe_add(train, errors, "w37_a_cpp_miniredis_03", lambda: build_exec_row(
        task_id="w37_a_cpp_miniredis_03",
        split="train",
        track=TRACK_A_NAME,
        language="cpp",
        oss_repo=repo2,
        oss_files=["src/protocol/resp_parser.hpp", "src/protocol/resp_parser.cpp"],
        workspace_files=resp_ws(r"""#include <iostream>
#include <string>
#include <vector>
#include "src/protocol/resp_parser.hpp"

int main() {
    std::string stream =
        RespParser::format_array({"SET", "alpha", "42"}) +
        RespParser::format_array({"DEL", "beta"}) +
        "PING hello\r\n";
    int cmd_count = 0;
    size_t pos = 0;
    std::vector<std::string> first_toks, last_toks;
    while (pos < stream.size()) {
        size_t consumed = 0;
        std::vector<std::string> toks;
        if (!RespParser::parse_command(stream.substr(pos), consumed, toks)) break;
        if (cmd_count == 0) first_toks = toks;
        last_toks = toks;
        cmd_count++;
        pos += consumed;
    }
    size_t part_c = 0;
    std::vector<std::string> part_t;
    bool partial_ok = RespParser::parse_command("*2\r\n$3\r\nSET\r\n$5\r\nab", part_c, part_t);
    std::cout << "{\"cmd_count\":" << cmd_count << ",\"bytes_left\":" << (stream.size() - pos)
              << ",\"first_cmd\":\"" << first_toks[0] << "\",\"first_val\":\"" << first_toks[2]
              << "\",\"last_cmd\":\"" << last_toks[0] << "\",\"partial_ok\":" << (partial_ok ? "true" : "false")
              << ",\"nil_wire\":\"" << RespParser::format_nil().substr(0, 3) << "\"}\n";
    return 0;
}
"""),
        run_config=resp_cfg,
        schema_description="JSON object with `cmd_count` (int), `bytes_left` (int), `first_cmd` (string), `first_val` (string), `last_cmd` (string), `partial_ok` (bool), `nil_wire` (string).",
        subtopic="miniredis_resp_aof_framing",
    ))

    # A-cpp-09 (bugfix): LRU eviction removes newest key instead of oldest in storage_engine.cpp
    _safe_add(train, errors, "w37_a_cpp_miniredis_04", lambda: build_bugfix_row(
        task_id="w37_a_cpp_miniredis_04",
        split="train",
        track=TRACK_A_NAME,
        language="cpp",
        oss_repo=repo2,
        oss_files=["src/core/entry.hpp", "src/core/sync.hpp", "src/core/storage_engine.hpp", "src/core/storage_engine.cpp"],
        clean_workspace_files=se_ws(r"""#include <iostream>
#include "src/core/storage_engine.hpp"

int main() {
    StorageEngine eng(2);
    eng.set("a", "1");
    eng.set("b", "2");
    std::string tmp;
    eng.get("a", tmp);
    eng.set("c", "3");
    if (!eng.exists("a") || eng.exists("b") || !eng.exists("c")) {
        std::cerr << "FAIL a=" << eng.exists("a") << " b=" << eng.exists("b") << " c=" << eng.exists("c") << "\n";
        return 1;
    }
    std::cout << "WAVE37_PASS\n";
    return 0;
}
"""),
        bug_file="src/core/storage_engine.cpp",
        bug_old="std::string oldest_key = lru_list_.back();",
        bug_new="std::string oldest_key = lru_list_.front();",
        run_config=se_cfg,
        subtopic="miniredis_lru_evict_front_bug",
    ))

    # A-cpp-10 (bugfix): Corrupted RESP bulk-string CRLF boundary check in resp_parser.cpp
    _safe_add(train, errors, "w37_a_cpp_miniredis_05", lambda: build_bugfix_row(
        task_id="w37_a_cpp_miniredis_05",
        split="train",
        track=TRACK_A_NAME,
        language="cpp",
        oss_repo=repo2,
        oss_files=["src/protocol/resp_parser.hpp", "src/protocol/resp_parser.cpp"],
        clean_workspace_files=resp_ws(r"""#include <iostream>
#include <string>
#include <vector>
#include "src/protocol/resp_parser.hpp"

int main() {
    std::string wire = RespParser::format_array({"SET", "wal_key", "value_123"});
    size_t consumed = 0;
    std::vector<std::string> toks;
    if (!RespParser::parse_command(wire, consumed, toks) ||
        consumed != wire.size() || toks.size() != 3 ||
        toks[0] != "SET" || toks[1] != "wal_key" || toks[2] != "value_123") {
        std::cerr << "FAIL parse_command broken\n";
        return 1;
    }
    std::cout << "WAVE37_PASS\n";
    return 0;
}
"""),
        bug_file="src/protocol/resp_parser.cpp",
        bug_old='        if (buffer.substr(pos, 2) != "\\r\\n") return false;\n        pos += 2;',
        bug_new='        if (buffer.substr(pos, 2) == "\\r\\n") return false;\n        pos += 2;',
        run_config=resp_cfg,
        subtopic="miniredis_resp_crlf_check_bug",
    ))

    # --- Eval Repo: LRodniansky/LRU8 (MIT) ---
    repo_ev = "LRodniansky/LRU8"
    lru8_h = read_repo_file("cpp", repo_ev, "lru8.h")

    def lru8_ws(main_cpp: str) -> dict[str, str]:
        return {"lru8.h": lru8_h, "main.cpp": main_cpp}

    lru8_cfg = {"cpp_sources": ["main.cpp"], "cpp_include_dirs": ["."], "entry": "main.cpp"}

    # A-cpp-ev-01 (exec): 64-bit matrix LRU8 insertion, hit promotion, and exact eviction
    _safe_add(eval_, errors, "w37_a_cpp_lru8_ev01", lambda: build_exec_row(
        task_id="w37_a_cpp_lru8_ev01",
        split="eval",
        track=TRACK_A_NAME,
        language="cpp",
        oss_repo=repo_ev,
        oss_files=["lru8.h"],
        workspace_files=lru8_ws(r"""#include <iostream>
#include "lru8.h"

int main() {
    LRDN::LRU8<int, int> cache;
    for (int i = 1; i <= 8; ++i) cache[i] = i * 100;
    int v1 = cache[1];
    int v2 = cache[2];
    cache[9] = 900;
    cache[10] = 1000;
    std::cout << "{\"size\":" << cache.size()
              << ",\"v1\":" << v1 << ",\"v2\":" << v2
              << ",\"has_1\":" << (cache.exists(1) ? "true" : "false")
              << ",\"has_3\":" << (cache.exists(3) ? "true" : "false")
              << ",\"has_4\":" << (cache.exists(4) ? "true" : "false")
              << ",\"has_5\":" << (cache.exists(5) ? "true" : "false")
              << ",\"v10\":" << cache[10] << "}\n";
    return 0;
}
"""),
        run_config=lru8_cfg,
        schema_description="JSON object with `size` (int), `v1` (int), `v2` (int), `has_1` (bool), `has_3` (bool), `has_4` (bool), `has_5` (bool), `v10` (int).",
        subtopic="lru8_bitmatrix_eviction",
    ))

    # A-cpp-ev-02 (bugfix): Corrupted bitmatrix row/col update in lru8.h
    _safe_add(eval_, errors, "w37_a_cpp_lru8_ev02", lambda: build_bugfix_row(
        task_id="w37_a_cpp_lru8_ev02",
        split="eval",
        track=TRACK_A_NAME,
        language="cpp",
        oss_repo=repo_ev,
        oss_files=["lru8.h"],
        clean_workspace_files=lru8_ws(r"""#include <iostream>
#include "lru8.h"

int main() {
    LRDN::LRU8<int, int> cache;
    for (int i = 0; i < 8; ++i) cache[i] = i * 10;
    if (cache[0] != 0) return 1;
    cache[99] = 990;
    if (!cache.exists(0) || cache.exists(1) || !cache.exists(99)) {
        std::cerr << "FAIL has0=" << cache.exists(0) << " has1=" << cache.exists(1) << " has99=" << cache.exists(99) << "\n";
        return 1;
    }
    std::cout << "WAVE37_PASS\n";
    return 0;
}
"""),
        bug_file="lru8.h",
        bug_old="        _lru_matrix |=  (0xFF00000000000000ULL >> (8 * idx));\n        _lru_matrix &= ~(0x8080808080808080ULL >> idx);",
        bug_new="        _lru_matrix &= ~(0xFF00000000000000ULL >> (8 * idx));\n        _lru_matrix |=  (0x8080808080808080ULL >> idx);",
        run_config=lru8_cfg,
        subtopic="lru8_bitmatrix_mask_inversion",
    ))


# ===========================================================================
# Python (10 train + 2 eval):
#   Train 1: krabduke/kvstore (MIT) — LSM-Tree KV store with WAL, SSTables & compaction
#   Train 2: arpitbbhayani/s4db (MIT) — Binary CRC32 offset index & file-ID namespace naming
#   Eval:    Ashwin-op/B_and_Bplus_Tree (MIT) — B+Tree split/borrow/merge/leaf scan
# ===========================================================================

def _build_python_track_a(
    train: list[dict[str, Any]],
    eval_: list[dict[str, Any]],
    errors: list[dict[str, str]],
) -> None:
    # --- Train Repo 1: krabduke/kvstore (MIT) ---
    repo1 = "krabduke/kvstore"
    lsm_py = read_repo_file("python", repo1, "lsm.py")

    def lsm_ws(driver_py: str) -> dict[str, str]:
        return {"lsm.py": lsm_py, "driver.py": driver_py}

    lsm_cfg = {"entry": "driver.py"}

    # A-py-01 (exec): LSMStore put/flush/overwrite/delete/range across MemTable + SSTables
    _safe_add(train, errors, "w37_a_py_lsm_01", lambda: build_exec_row(
        task_id="w37_a_py_lsm_01",
        split="train",
        track=TRACK_A_NAME,
        language="python",
        oss_repo=repo1,
        oss_files=["lsm.py"],
        workspace_files=lsm_ws(r"""import json
from lsm import LSMStore

with LSMStore("db_exec1", memtable_limit=16) as db:
    for k, v in [("k1", "v1"), ("k2", "v2"), ("k3", "v3"), ("k4", "v4"), ("k5", "v5")]:
        db.put(k, v)
    db.put("k2", "v2_new")
    db.delete("k3")
    db.flush()
    rng = [(k.decode(), v.decode()) for k, v in db.range("k1", "k5")]
    out = {
        "k2": db.get("k2").decode(),
        "k3_none": db.get("k3") is None,
        "range_keys": [k for k, _ in rng],
        "range_vals": [v for _, v in rng],
        "table_count": len(db.tables),
        "verify_errors": db.verify(),
    }
print(json.dumps(out))
"""),
        run_config=lsm_cfg,
        schema_description="JSON object with `k2` (string), `k3_none` (bool), `range_keys` (list of strings), `range_vals` (list of strings), `table_count` (int), `verify_errors` (list of strings).",
        subtopic="lsm_flush_tombstone_range",
    ))

    # A-py-02 (exec): LSMStore crash recovery from unflushed WAL + reopen verification
    _safe_add(train, errors, "w37_a_py_lsm_02", lambda: build_exec_row(
        task_id="w37_a_py_lsm_02",
        split="train",
        track=TRACK_A_NAME,
        language="python",
        oss_repo=repo1,
        oss_files=["lsm.py"],
        workspace_files=lsm_ws(r"""import json
from lsm import LSMStore

db1 = LSMStore("db_crash", memtable_limit=1000)
db1.put("acct:1", "100")
db1.put("acct:2", "250")
db1.flush()
db1.put("acct:1", "175")
db1.delete("acct:2")
db1.put("acct:3", "900")
db1.wal.close()

with LSMStore("db_crash", memtable_limit=1000) as db2:
    out = {
        "acct1": db2.get("acct:1").decode(),
        "acct2_none": db2.get("acct:2") is None,
        "acct3": db2.get("acct:3").decode(),
        "all_keys": [k.decode() for k in db2.keys()],
        "verify_ok": len(db2.verify()) == 0,
    }
print(json.dumps(out))
"""),
        run_config=lsm_cfg,
        schema_description="JSON object with `acct1` (string), `acct2_none` (bool), `acct3` (string), `all_keys` (list of strings), `verify_ok` (bool).",
        subtopic="lsm_wal_crash_recovery",
    ))

    # A-py-03 (exec): LSMStore multi-table compaction drops tombstones and superseded values
    _safe_add(train, errors, "w37_a_py_lsm_03", lambda: build_exec_row(
        task_id="w37_a_py_lsm_03",
        split="train",
        track=TRACK_A_NAME,
        language="python",
        oss_repo=repo1,
        oss_files=["lsm.py"],
        workspace_files=lsm_ws(r"""import json
from lsm import LSMStore

with LSMStore("db_compact", memtable_limit=1000) as db:
    db.put("a", "1")
    db.put("b", "2")
    db.put("c", "3")
    db.flush()
    db.put("a", "10")
    db.delete("b")
    db.put("d", "4")
    db.flush()
    db.delete("d")
    db.put("e", "5")
    db.flush()
    before_tables = len(db.tables)
    db.compact()
    after_tables = len(db.tables)
    items = {k.decode(): v.decode() for k, v in db.items()}
    out = {
        "before_tables": before_tables,
        "after_tables": after_tables,
        "items": items,
        "verify_ok": len(db.verify()) == 0,
    }
print(json.dumps(out))
"""),
        run_config=lsm_cfg,
        schema_description="JSON object with `before_tables` (int), `after_tables` (int), `items` (dict of string->string), `verify_ok` (bool).",
        subtopic="lsm_compaction_tombstone_gc",
    ))

    # A-py-04 (bugfix): Reversed SSTable search order returns stale value in lsm.py
    _safe_add(train, errors, "w37_a_py_lsm_04", lambda: build_bugfix_row(
        task_id="w37_a_py_lsm_04",
        split="train",
        track=TRACK_A_NAME,
        language="python",
        oss_repo=repo1,
        oss_files=["lsm.py"],
        clean_workspace_files=lsm_ws(r"""import sys
from lsm import LSMStore

with LSMStore("db_bf1", memtable_limit=1000) as db:
    db.put("cfg", "v1")
    db.flush()
    db.put("cfg", "v2")
    db.flush()
    got = db.get("cfg")
    if got != b"v2":
        print(f"FAIL expected b'v2' got {got!r}", file=sys.stderr)
        sys.exit(1)
print("WAVE37_PASS")
"""),
        bug_file="lsm.py",
        bug_old="        # Newest table first: the first answer found is the current one.\n        for table in reversed(self.tables):",
        bug_new="        # Newest table first: the first answer found is the current one.\n        for table in self.tables:",
        run_config=lsm_cfg,
        subtopic="lsm_sstable_search_order_bug",
    ))

    # A-py-05 (bugfix): Corrupted memtable tombstone check in LSMStore.get in lsm.py
    _safe_add(train, errors, "w37_a_py_lsm_05", lambda: build_bugfix_row(
        task_id="w37_a_py_lsm_05",
        split="train",
        track=TRACK_A_NAME,
        language="python",
        oss_repo=repo1,
        oss_files=["lsm.py"],
        clean_workspace_files=lsm_ws(r"""import sys
from lsm import LSMStore

with LSMStore("db_bf2", memtable_limit=1000) as db:
    db.put("x", "old")
    db.flush()
    db.delete("x")
    if db.get("x") is not None:
        print(f"FAIL deleted key still returned {db.get('x')!r}", file=sys.stderr)
        sys.exit(1)
    db.put("y", "live")
    if db.get("y") != b"live":
        print(f"FAIL live key returned {db.get('y')!r}", file=sys.stderr)
        sys.exit(1)
print("WAVE37_PASS")
"""),
        bug_file="lsm.py",
        bug_old="        entry = self.memtable.get(key)\n        if entry is not None:\n            return None if entry[1] else entry[0]",
        bug_new="        entry = self.memtable.get(key)\n        if entry is not None:\n            return entry[0] if entry[1] else None",
        run_config=lsm_cfg,
        subtopic="lsm_memtable_tombstone_inversion",
    ))

    # --- Train Repo 2: arpitbbhayani/s4db (MIT) ---
    repo2 = "arpitbbhayani/s4db"
    s4_errors_py = read_repo_file("python", repo2, "s4db/errors.py")
    s4_index_py = read_repo_file("python", repo2, "s4db/_index.py")
    s4_naming_py = read_repo_file("python", repo2, "s4db/_naming.py")

    def s4_ws(driver_py: str) -> dict[str, str]:
        return {
            "s4db/__init__.py": "",
            "s4db/errors.py": s4_errors_py,
            "s4db/_index.py": s4_index_py,
            "s4db/_naming.py": s4_naming_py,
            "driver.py": driver_py,
        }

    s4_cfg = {"entry": "driver.py"}

    # A-py-06 (exec): Index binary v2 serialization, file_id bit-packing & CRC32 corruption rejection
    _safe_add(train, errors, "w37_a_py_s4db_01", lambda: build_exec_row(
        task_id="w37_a_py_s4db_01",
        split="train",
        track=TRACK_A_NAME,
        language="python",
        oss_repo=repo2,
        oss_files=["s4db/errors.py", "s4db/_index.py", "s4db/_naming.py"],
        workspace_files=s4_ws(r"""import json
from s4db._index import Index, make_file_id, split_file_id
from s4db.errors import CorruptIndexError

idx = Index()
idx.next_file_num = 5
fid1 = make_file_id(42, 7)
fid2 = make_file_id(0, 3)
idx.put("alpha", fid1, 16, 40)
idx.put("beta", fid2, 56, 28)
idx.put("gamma", fid1, 96, 12)
idx.delete("beta")

raw = idx.to_bytes()
idx2 = Index.from_bytes(raw)
e_alpha = idx2.get("alpha")
w_id, seq = split_file_id(e_alpha.file_id)

bad = bytearray(raw)
bad[-1] ^= 0xFF
corrupt_caught = False
try:
    Index.from_bytes(bytes(bad))
except CorruptIndexError:
    corrupt_caught = True

out = {
    "blob_len": len(raw),
    "next_file_num": idx2.next_file_num,
    "alpha_writer_seq": [w_id, seq],
    "alpha_off_len": [e_alpha.offset, e_alpha.length],
    "beta_none": idx2.get("beta") is None,
    "entry_count": len(idx2.entries),
    "corrupt_caught": corrupt_caught,
}
print(json.dumps(out))
"""),
        run_config=s4_cfg,
        schema_description="JSON object with `blob_len` (int), `next_file_num` (int), `alpha_writer_seq` (list of 2 ints), `alpha_off_len` (list of 2 ints), `beta_none` (bool), `entry_count` (int), `corrupt_caught` (bool).",
        subtopic="s4db_index_crc32_serialization",
    ))

    # A-py-07 (exec): Legacy v1 Index binary deserialization & disk checkpoint roundtrip
    _safe_add(train, errors, "w37_a_py_s4db_02", lambda: build_exec_row(
        task_id="w37_a_py_s4db_02",
        split="train",
        track=TRACK_A_NAME,
        language="python",
        oss_repo=repo2,
        oss_files=["s4db/errors.py", "s4db/_index.py", "s4db/_naming.py"],
        workspace_files=s4_ws(r"""import json, struct
from pathlib import Path
from s4db._index import Index, split_file_id

# Build a legacy v1 binary index blob (version=1, next_file_num=4, 2 entries, no CRC trailer)
parts = [struct.pack("!BII", 1, 4, 2)]
for k, fnum, off, ln in [("k1", 1, 9, 32), ("k2", 3, 128, 64)]:
    kb = k.encode("utf-8")
    parts.append(struct.pack("!H", len(kb)) + kb + struct.pack("!IQI", fnum, off, ln))
v1_path = Path("index_v1.bin")
v1_path.write_bytes(b"".join(parts))

idx = Index.from_bytes(v1_path.read_bytes())
v2_path = Path("index_v2.bin")
v2_path.write_bytes(idx.to_bytes())
idx2 = Index.from_bytes(v2_path.read_bytes())

e1, e2 = idx2.get("k1"), idx2.get("k2")
out = {
    "next_file_num": idx2.next_file_num,
    "k1_ws": list(split_file_id(e1.file_id)),
    "k1_off_len": [e1.offset, e1.length],
    "k2_ws": list(split_file_id(e2.file_id)),
    "k2_off_len": [e2.offset, e2.length],
    "v2_bytes": v2_path.stat().st_size,
}
print(json.dumps(out))
"""),
        run_config=s4_cfg,
        schema_description="JSON object with `next_file_num` (int), `k1_ws` (list of 2 ints), `k1_off_len` (list of 2 ints), `k2_ws` (list of 2 ints), `k2_off_len` (list of 2 ints), `v2_bytes` (int).",
        subtopic="s4db_v1_v2_index_upgrade",
    ))

    # A-py-08 (exec): Namespaced vs legacy data-segment filename encoding & parsing
    _safe_add(train, errors, "w37_a_py_s4db_03", lambda: build_exec_row(
        task_id="w37_a_py_s4db_03",
        split="train",
        track=TRACK_A_NAME,
        language="python",
        oss_repo=repo2,
        oss_files=["s4db/errors.py", "s4db/_index.py", "s4db/_naming.py"],
        workspace_files=s4_ws(r"""import json
from s4db._index import make_file_id, split_file_id
from s4db._naming import data_filename, parse_data_filename

fid_leg = make_file_id(0, 42)
fid_ns = make_file_id(0x00ABCDEF, 123)
name_leg = data_filename(fid_leg)
name_ns = data_filename(fid_ns)
rt_leg = parse_data_filename(name_leg)
rt_ns = parse_data_filename(name_ns)
bad_none = parse_data_filename("index.s4db") is None

out = {
    "name_leg": name_leg,
    "name_ns": name_ns,
    "rt_leg_ok": rt_leg == fid_leg,
    "rt_ns_ws": list(split_file_id(rt_ns)),
    "bad_none": bad_none,
}
print(json.dumps(out))
"""),
        run_config=s4_cfg,
        schema_description="JSON object with `name_leg` (string), `name_ns` (string), `rt_leg_ok` (bool), `rt_ns_ws` (list of 2 ints), `bad_none` (bool).",
        subtopic="s4db_segment_filename_namespace",
    ))

    # A-py-09 (bugfix): Corrupted 64-bit file_id bitmask in s4db/_index.py
    _safe_add(train, errors, "w37_a_py_s4db_04", lambda: build_bugfix_row(
        task_id="w37_a_py_s4db_04",
        split="train",
        track=TRACK_A_NAME,
        language="python",
        oss_repo=repo2,
        oss_files=["s4db/errors.py", "s4db/_index.py", "s4db/_naming.py"],
        clean_workspace_files=s4_ws(r"""import sys
from s4db._index import make_file_id, split_file_id

for w, s in [(1, 0), (42, 70000), (0x12345678, 0x00ABCDEF)]:
    fid = make_file_id(w, s)
    gw, gs = split_file_id(fid)
    if (gw, gs) != (w, s):
        print(f"FAIL ({w},{s}) -> ({gw},{gs})", file=sys.stderr)
        sys.exit(1)
print("WAVE37_PASS")
"""),
        bug_file="s4db/_index.py",
        bug_old="return file_id >> 32, file_id & 0xFFFFFFFF",
        bug_new="return file_id >> 32, file_id & 0xFFFF",
        run_config=s4_cfg,
        subtopic="s4db_file_id_mask_truncation",
    ))

    # A-py-10 (bugfix): Corrupted hex base in parse_data_filename in s4db/_naming.py
    _safe_add(train, errors, "w37_a_py_s4db_05", lambda: build_bugfix_row(
        task_id="w37_a_py_s4db_05",
        split="train",
        track=TRACK_A_NAME,
        language="python",
        oss_repo=repo2,
        oss_files=["s4db/errors.py", "s4db/_index.py", "s4db/_naming.py"],
        clean_workspace_files=s4_ws(r"""import sys
from s4db._index import make_file_id
from s4db._naming import data_filename, parse_data_filename

for w, s in [(0, 1), (0x10, 5), (0x0000002a, 99)]:
    fid = make_file_id(w, s)
    nm = data_filename(fid)
    got = parse_data_filename(nm)
    if got != fid:
        print(f"FAIL {nm}: got={got} want={fid}", file=sys.stderr)
        sys.exit(1)
print("WAVE37_PASS")
"""),
        bug_file="s4db/_naming.py",
        bug_old="writer_id = int(m.group(1), 16) if m.group(1) else 0",
        bug_new="writer_id = int(m.group(1), 10) if m.group(1) else 0",
        run_config=s4_cfg,
        subtopic="s4db_writer_id_hex_parse_bug",
    ))

    # --- Eval Repo: Ashwin-op/B_and_Bplus_Tree (MIT) ---
    repo_ev = "Ashwin-op/B_and_Bplus_Tree"
    bpt_py = read_repo_file("python", repo_ev, "B-Plus-Tree.py")

    def bpt_ws(driver_py: str) -> dict[str, str]:
        return {"bplustree_mod.py": bpt_py, "driver.py": driver_py}

    bpt_cfg = {"entry": "driver.py"}

    # A-py-ev-01 (exec): B+Tree multi-split insertion, leaf-chain scan & deletion with borrow/merge
    _safe_add(eval_, errors, "w37_a_py_bpt_ev01", lambda: build_exec_row(
        task_id="w37_a_py_bpt_ev01",
        split="eval",
        track=TRACK_A_NAME,
        language="python",
        oss_repo=repo_ev,
        oss_files=["B-Plus-Tree.py"],
        workspace_files=bpt_ws(r"""import json
from bplustree_mod import BPlusTree

bt = BPlusTree(order=4)
for k in [15, 5, 25, 10, 20, 30, 1, 8, 12, 18, 22, 28, 35]:
    bt.insert(k, f"v{k}")
for d in [5, 10, 20, 35]:
    bt.delete(d)

leaf = bt.getLeftmostLeaf()
leaf_keys = []
while leaf is not None:
    leaf_keys.extend(leaf.keys)
    leaf = leaf.nextLeaf

out = {
    "leaf_keys": leaf_keys,
    "get_12": bt.retrieve(12),
    "get_28": bt.retrieve(28),
    "get_10_none": bt.retrieve(10) is None,
    "root_keys": bt.root.keys,
}
print(json.dumps(out))
"""),
        run_config=bpt_cfg,
        schema_description="JSON object with `leaf_keys` (list of ints), `get_12` (list of strings), `get_28` (list of strings), `get_10_none` (bool), `root_keys` (list of ints).",
        subtopic="bplustree_split_delete_leaf_scan",
    ))

    # A-py-ev-02 (bugfix): Broken leaf sibling link update on LeafNode.split in B-Plus-Tree.py
    _safe_add(eval_, errors, "w37_a_py_bpt_ev02", lambda: build_bugfix_row(
        task_id="w37_a_py_bpt_ev02",
        split="eval",
        track=TRACK_A_NAME,
        language="python",
        oss_repo=repo_ev,
        oss_files=["B-Plus-Tree.py"],
        clean_workspace_files=bpt_ws(r"""import sys
from bplustree_mod import BPlusTree

bt = BPlusTree(order=4)
keys = [10, 20, 30, 40, 50, 60, 70, 80, 90]
for k in keys:
    bt.insert(k, k * 2)

leaf = bt.getLeftmostLeaf()
got = []
while leaf is not None:
    got.extend(leaf.keys)
    leaf = leaf.nextLeaf

if got != keys:
    print(f"FAIL leaf chain got={got} want={keys}", file=sys.stderr)
    sys.exit(1)
print("WAVE37_PASS")
"""),
        bug_file="bplustree_mod.py",
        bug_old="        self.nextLeaf = right  # Setup pointer to next leaf",
        bug_new="        self.nextLeaf = None  # Setup pointer to next leaf",
        run_config=bpt_cfg,
        subtopic="bplustree_leaf_next_pointer_bug",
    ))


# ===========================================================================
# TypeScript (10 train + 2 eval):
#   Train 1: SupriyoP09/Grain (MIT) — Full LSM-Tree KV engine (WAL+Memtable+SSTable+Bloom+Compactor)
#   Train 2: WeCanDoBetter/btree (MIT) — Generic B-Tree with range queries
#   Eval:    atsjj/btreemap (MIT) — Map-compatible BTreeMap
# ===========================================================================

def _build_ts_track_a(
    train: list[dict[str, Any]],
    eval_: list[dict[str, Any]],
    errors: list[dict[str, str]],
) -> None:
    # --- Train Repo 1: SupriyoP09/Grain (MIT) ---
    repo1 = "SupriyoP09/Grain"
    g_engine = read_repo_file("typescript", repo1, "src/engine.ts")
    g_manifest = read_repo_file("typescript", repo1, "src/manifest/manifest.ts")
    g_memtable = read_repo_file("typescript", repo1, "src/memtable/memtable.ts")
    g_bloom = read_repo_file("typescript", repo1, "src/storage/bloomfilter.ts")
    g_compactor = read_repo_file("typescript", repo1, "src/storage/compactor.ts")
    g_reader = read_repo_file("typescript", repo1, "src/storage/sstable/reader.ts")
    g_writer = read_repo_file("typescript", repo1, "src/storage/sstable/writer.ts")
    g_wal = read_repo_file("typescript", repo1, "src/wal/wal.ts")

    grain_files = [
        "src/engine.ts",
        "src/manifest/manifest.ts",
        "src/memtable/memtable.ts",
        "src/storage/bloomfilter.ts",
        "src/storage/compactor.ts",
        "src/storage/sstable/reader.ts",
        "src/storage/sstable/writer.ts",
        "src/wal/wal.ts",
    ]

    def grain_ws(driver_ts: str) -> dict[str, str]:
        return {
            "src/engine.ts": g_engine,
            "src/manifest/manifest.ts": g_manifest,
            "src/memtable/memtable.ts": g_memtable,
            "src/storage/bloomfilter.ts": g_bloom,
            "src/storage/compactor.ts": g_compactor,
            "src/storage/sstable/reader.ts": g_reader,
            "src/storage/sstable/writer.ts": g_writer,
            "src/wal/wal.ts": g_wal,
            "driver.ts": driver_ts,
        }

    grain_cfg = {"entry": "driver.ts", "ts_no_check": True}

    # A-ts-01 (exec): Grain LSM Engine WAL append + crash recovery across restart
    _safe_add(train, errors, "w37_a_ts_grain_01", lambda: build_exec_row(
        task_id="w37_a_ts_grain_01",
        split="train",
        track=TRACK_A_NAME,
        language="typescript",
        oss_repo=repo1,
        oss_files=grain_files,
        workspace_files=grain_ws(r"""import * as fs from "fs";
import { Engine } from "./src/engine";

fs.mkdirSync("gdata1", { recursive: true });
const e1 = new Engine("gdata1");
e1.set("u:1", "alice");
e1.set("u:2", "bob");
e1.set("u:1", "alice_v2");
e1.delete("u:2");
e1.set("u:3", "carol");

const e2 = new Engine("gdata1");
console.log(JSON.stringify({
    u1: e2.get("u:1"),
    u2_is_null: e2.get("u:2") === null,
    u3: e2.get("u:3"),
    u9_is_null: e2.get("u:9") === null,
}));
"""),
        run_config=grain_cfg,
        schema_description="JSON object with `u1` (string), `u2_is_null` (bool), `u3` (string), `u9_is_null` (bool).",
        subtopic="grain_lsm_wal_recovery",
    ))

    # A-ts-02 (exec): Grain SSTable flush + BloomFilter + compaction merge
    _safe_add(train, errors, "w37_a_ts_grain_02", lambda: build_exec_row(
        task_id="w37_a_ts_grain_02",
        split="train",
        track=TRACK_A_NAME,
        language="typescript",
        oss_repo=repo1,
        oss_files=grain_files,
        workspace_files=grain_ws(r"""import * as fs from "fs";
import * as path from "path";
import { Memtable } from "./src/memtable/memtable";
import { flushToSSTable } from "./src/storage/sstable/writer";
import { readFromSSTable } from "./src/storage/sstable/reader";
import { Manifest } from "./src/manifest/manifest";
import { compact } from "./src/storage/compactor";

fs.mkdirSync("gdata2", { recursive: true });
const m = new Manifest(path.join("gdata2", "manifest.json"));

const mt1 = new Memtable();
mt1.set("a", "1");
mt1.set("b", "2");
mt1.set("c", "3");
flushToSSTable(mt1.entries(), path.join("gdata2", "sstable-1.log"));
m.addFile("sstable-1.log");

const mt2 = new Memtable();
mt2.set("a", "100");
mt2.delete("b");
mt2.set("d", "4");
flushToSSTable(mt2.entries(), path.join("gdata2", "sstable-2.log"));
m.addFile("sstable-2.log");

const filesBefore = m.listNewestFiles().length;
compact("gdata2", m);
const filesAfter = m.listNewestFiles().length;
const compactedFile = path.join("gdata2", m.listNewestFiles()[0]);

console.log(JSON.stringify({
    files_before: filesBefore,
    files_after: filesAfter,
    a: readFromSSTable(compactedFile, "a"),
    b_is_undef: readFromSSTable(compactedFile, "b") === undefined,
    c: readFromSSTable(compactedFile, "c"),
    d: readFromSSTable(compactedFile, "d"),
}));
"""),
        run_config=grain_cfg,
        schema_description="JSON object with `files_before` (int), `files_after` (int), `a` (string), `b_is_undef` (bool), `c` (string), `d` (string).",
        subtopic="grain_sstable_bloom_compaction",
    ))

    # A-ts-03 (exec): Grain Engine auto-flush threshold & cross-SSTable read precedence
    _safe_add(train, errors, "w37_a_ts_grain_03", lambda: build_exec_row(
        task_id="w37_a_ts_grain_03",
        split="train",
        track=TRACK_A_NAME,
        language="typescript",
        oss_repo=repo1,
        oss_files=grain_files,
        workspace_files=grain_ws(r"""import * as fs from "fs";
import * as path from "path";
import { Engine } from "./src/engine";

fs.mkdirSync("gdata3", { recursive: true });
const eng = new Engine("gdata3");
const pad = "x".repeat(120);
for (let i = 0; i < 10; i++) {
    eng.set(`item_${i}`, `${i}_${pad}`);
}
eng.set("item_0", "fresh_val");
eng.delete("item_1");

const manifest = JSON.parse(fs.readFileSync(path.join("gdata3", "manifest.json"), "utf-8"));
console.log(JSON.stringify({
    flushed_files: manifest.length,
    item_0: eng.get("item_0"),
    item_1_is_null: eng.get("item_1") === null,
    item_5_prefix: String(eng.get("item_5")).slice(0, 6),
    wal_exists: fs.existsSync(path.join("gdata3", "wal.log")),
}));
"""),
        run_config=grain_cfg,
        schema_description="JSON object with `flushed_files` (int), `item_0` (string), `item_1_is_null` (bool), `item_5_prefix` (string), `wal_exists` (bool).",
        subtopic="grain_auto_flush_shadowing",
    ))

    # A-ts-04 (bugfix): Memtable.delete deletes from Map instead of writing null tombstone
    _safe_add(train, errors, "w37_a_ts_grain_04", lambda: build_bugfix_row(
        task_id="w37_a_ts_grain_04",
        split="train",
        track=TRACK_A_NAME,
        language="typescript",
        oss_repo=repo1,
        oss_files=grain_files,
        clean_workspace_files=grain_ws(r"""import * as fs from "fs";
import { Engine } from "./src/engine";

fs.mkdirSync("gbf1", { recursive: true });
const eng = new Engine("gbf1");
const big = "z".repeat(120);
for (let i = 0; i < 10; i++) eng.set(`k${i}`, `${i}_${big}`);
eng.delete("k0");
if (eng.get("k0") !== null) {
    console.error("FAIL deleted key resurrected from SSTable:", eng.get("k0"));
    process.exit(1);
}
console.log("WAVE37_PASS");
"""),
        bug_file="src/memtable/memtable.ts",
        bug_old="    delete(key: string): void {\n        this.store.set(key, null);\n    }",
        bug_new="    delete(key: string): void {\n        this.store.delete(key);\n    }",
        run_config=grain_cfg,
        subtopic="grain_memtable_tombstone_bug",
    ))

    # A-ts-05 (bugfix): Manifest.addFile pushes to back instead of unshifting newest-first
    _safe_add(train, errors, "w37_a_ts_grain_05", lambda: build_bugfix_row(
        task_id="w37_a_ts_grain_05",
        split="train",
        track=TRACK_A_NAME,
        language="typescript",
        oss_repo=repo1,
        oss_files=grain_files,
        clean_workspace_files=grain_ws(r"""import * as fs from "fs";
import * as path from "path";
import { Memtable } from "./src/memtable/memtable";
import { flushToSSTable } from "./src/storage/sstable/writer";
import { Manifest } from "./src/manifest/manifest";
import { Engine } from "./src/engine";

fs.mkdirSync("gbf2", { recursive: true });
const m = new Manifest(path.join("gbf2", "manifest.json"));
const mt1 = new Memtable();
mt1.set("ver", "1");
flushToSSTable(mt1.entries(), path.join("gbf2", "s1.log"));
m.addFile("s1.log");

const mt2 = new Memtable();
mt2.set("ver", "2");
flushToSSTable(mt2.entries(), path.join("gbf2", "s2.log"));
m.addFile("s2.log");

const eng = new Engine("gbf2");
if (eng.get("ver") !== "2") {
    console.error("FAIL read stale SSTable value:", eng.get("ver"));
    process.exit(1);
}
console.log("WAVE37_PASS");
"""),
        bug_file="src/manifest/manifest.ts",
        bug_old="        this.files.unshift(filePath);",
        bug_new="        this.files.push(filePath);",
        run_config=grain_cfg,
        subtopic="grain_manifest_newest_order_bug",
    ))

    # --- Train Repo 2: WeCanDoBetter/btree (MIT) ---
    repo2 = "WeCanDoBetter/btree"
    wcb_bt = read_repo_file("typescript", repo2, "src/BTree.ts")
    wcb_node = read_repo_file("typescript", repo2, "src/BTreeNode.ts")
    wcb_enums = read_repo_file("typescript", repo2, "src/enums.ts")
    wcb_types = read_repo_file("typescript", repo2, "src/types.ts")

    wcb_files = ["src/BTree.ts", "src/BTreeNode.ts", "src/enums.ts", "src/types.ts"]

    def wcb_ws(driver_ts: str) -> dict[str, str]:
        return {
            "src/BTree.ts": wcb_bt,
            "src/BTreeNode.ts": wcb_node,
            "src/enums.ts": wcb_enums,
            "src/types.ts": wcb_types,
            "driver.ts": driver_ts,
        }

    wcb_cfg = {"entry": "driver.ts", "ts_no_check": True}

    # A-ts-06 (exec): Generic BTree insertion, splits, and full ordered scan via search
    _safe_add(train, errors, "w37_a_ts_wcb_01", lambda: build_exec_row(
        task_id="w37_a_ts_wcb_01",
        split="train",
        track=TRACK_A_NAME,
        language="typescript",
        oss_repo=repo2,
        oss_files=wcb_files,
        workspace_files=wcb_ws(r"""import { BTree } from "./src/BTree";
import { Operators } from "./src/enums";

type Rec = { id: number; tag: string };
const tree = new BTree<Rec, number>(2, (a, b) => a - b, (r) => r.id);
for (const id of [14, 3, 21, 7, 1, 18, 9, 25, 5, 11]) {
    tree.insert({ id, tag: `t${id}` });
}
const all = Array.from(tree.search(-1, Operators.GreaterThan)).map((r) => r.id);
console.log(JSON.stringify({
    ordered: all,
    root_n: tree.root ? tree.root.n : 0,
    root_leaf: tree.root ? tree.root.leaf : true,
}));
"""),
        run_config=wcb_cfg,
        schema_description="JSON object with `ordered` (list of ints), `root_n` (int), `root_leaf` (bool).",
        subtopic="ts_btree_insert_iterate",
    ))

    # A-ts-07 (exec): Generic BTree predicate search (EQ, LT, GT, miss)
    _safe_add(train, errors, "w37_a_ts_wcb_02", lambda: build_exec_row(
        task_id="w37_a_ts_wcb_02",
        split="train",
        track=TRACK_A_NAME,
        language="typescript",
        oss_repo=repo2,
        oss_files=wcb_files,
        workspace_files=wcb_ws(r"""import { BTree } from "./src/BTree";
import { Operators } from "./src/enums";

const tree = new BTree<number, number>(3, (a, b) => a - b, (x) => x);
for (const x of [10, 20, 30, 40, 50, 60, 70, 80, 90, 15, 25, 35]) {
    tree.insert(x);
}
const eq30 = Array.from(tree.search(30, Operators.Equal));
const lt30 = Array.from(tree.search(30, Operators.LessThan));
const gt60 = Array.from(tree.search(60, Operators.GreaterThan));
const miss = Array.from(tree.search(99, Operators.Equal));
console.log(JSON.stringify({ eq30, lt30, gt60, miss }));
"""),
        run_config=wcb_cfg,
        schema_description="JSON object with `eq30` (list of ints), `lt30` (list of ints), `gt60` (list of ints), `miss` (list of ints).",
        subtopic="ts_btree_range_predicates",
    ))

    # A-ts-08 (exec): String-keyed BTree with degree t=2 and multi-level splits
    _safe_add(train, errors, "w37_a_ts_wcb_03", lambda: build_exec_row(
        task_id="w37_a_ts_wcb_03",
        split="train",
        track=TRACK_A_NAME,
        language="typescript",
        oss_repo=repo2,
        oss_files=wcb_files,
        workspace_files=wcb_ws(r"""import { BTree } from "./src/BTree";
import { Operators } from "./src/enums";

const tree = new BTree<string, string>(2, (a, b) => a.localeCompare(b), (s) => s);
for (const w of ["wal", "btree", "lsm", "sstable", "memtable", "bloom", "cuckoo", "raft", "crdt"]) {
    tree.insert(w);
}
const sorted = Array.from(tree.search("", Operators.GreaterThan));
console.log(JSON.stringify({
    count: sorted.length,
    first: sorted[0],
    last: sorted[sorted.length - 1],
    has_lsm: tree.search("lsm", Operators.Equal).size === 1,
    has_none: tree.search("paxos", Operators.Equal).size === 0,
}));
"""),
        run_config=wcb_cfg,
        schema_description="JSON object with `count` (int), `first` (string), `last` (string), `has_lsm` (bool), `has_none` (bool).",
        subtopic="ts_btree_string_ordering",
    ))

    # A-ts-09 (bugfix): Corrupted binary search midpoint direction in BTreeNode.ts
    _safe_add(train, errors, "w37_a_ts_wcb_04", lambda: build_bugfix_row(
        task_id="w37_a_ts_wcb_04",
        split="train",
        track=TRACK_A_NAME,
        language="typescript",
        oss_repo=repo2,
        oss_files=wcb_files,
        clean_workspace_files=wcb_ws(r"""import { BTree } from "./src/BTree";
import { Operators } from "./src/enums";

const tree = new BTree<number, number>(3, (a, b) => a - b, (x) => x);
for (let i = 1; i <= 20; i++) tree.insert(i * 5);
const lt40 = Array.from(tree.search(40, Operators.LessThan));
const want = [5, 10, 15, 20, 25, 30, 35];
if (JSON.stringify(lt40) !== JSON.stringify(want)) {
    console.error("FAIL lt40 got=", lt40, "want=", want);
    process.exit(1);
}
console.log("WAVE37_PASS");
"""),
        bug_file="src/BTreeNode.ts",
        bug_old="      if (comparison < 0) {\n        low = mid + 1;\n      } else if (comparison > 0) {\n        high = mid - 1;\n      }",
        bug_new="      if (comparison > 0) {\n        low = mid + 1;\n      } else if (comparison < 0) {\n        high = mid - 1;\n      }",
        run_config=wcb_cfg,
        subtopic="ts_btree_binsearch_sign_bug",
    ))

    # A-ts-10 (bugfix): Corrupted splitChild median promotion index in BTreeNode.ts
    _safe_add(train, errors, "w37_a_ts_wcb_05", lambda: build_bugfix_row(
        task_id="w37_a_ts_wcb_05",
        split="train",
        track=TRACK_A_NAME,
        language="typescript",
        oss_repo=repo2,
        oss_files=wcb_files,
        clean_workspace_files=wcb_ws(r"""import { BTree } from "./src/BTree";
import { Operators } from "./src/enums";

const tree = new BTree<number, number>(2, (a, b) => a - b, (x) => x);
const nums = [12, 4, 19, 1, 8, 15, 22, 6, 10, 17, 25];
for (const x of nums) tree.insert(x);
const got = Array.from(tree.search(-1, Operators.NotEqual));
const want = [...nums].sort((a, b) => a - b);
if (JSON.stringify(got) !== JSON.stringify(want)) {
    console.error("FAIL got=", got, "want=", want);
    process.exit(1);
}
console.log("WAVE37_PASS");
"""),
        bug_file="src/BTreeNode.ts",
        bug_old="    this.keys[i] = y.keys[this.t - 1];",
        bug_new="    this.keys[i] = y.keys[this.t];",
        run_config=wcb_cfg,
        subtopic="ts_btree_split_median_bug",
    ))

    # --- Eval Repo: atsjj/btreemap (MIT) ---
    repo_ev = "atsjj/btreemap"
    bm_tree = read_repo_file("typescript", repo_ev, "tree.ts")
    bm_node = read_repo_file("typescript", repo_ev, "node.ts")

    def bm_ws(driver_ts: str) -> dict[str, str]:
        return {"tree.ts": bm_tree, "node.ts": bm_node, "driver.ts": driver_ts}

    bm_cfg = {"entry": "driver.ts", "ts_no_check": True}

    # A-ts-ev-01 (exec): BTreeMap multi-split set/get/has/entries/keys ordering
    _safe_add(eval_, errors, "w37_a_ts_btreemap_ev01", lambda: build_exec_row(
        task_id="w37_a_ts_btreemap_ev01",
        split="eval",
        track=TRACK_A_NAME,
        language="typescript",
        oss_repo=repo_ev,
        oss_files=["tree.ts", "node.ts"],
        workspace_files=bm_ws(r"""import Tree from "./tree";

const m = new Tree<number, string>(2);
for (const k of [40, 10, 70, 20, 60, 30, 50, 80, 15, 35, 55]) {
    m.set(k, `v${k}`);
}
const keys = Array.from(m.keys());
console.log(JSON.stringify({
    size: m.size,
    keys,
    get_35: m.get(35),
    has_70: m.has(70),
    has_99: m.has(99),
}));
"""),
        run_config=bm_cfg,
        schema_description="JSON object with `size` (int), `keys` (list of ints), `get_35` (string), `has_70` (bool), `has_99` (bool).",
        subtopic="ts_btreemap_splits_and_lookup",
    ))

    # A-ts-ev-02 (bugfix): Broken child descent index in Node.get in node.ts
    _safe_add(eval_, errors, "w37_a_ts_btreemap_ev02", lambda: build_bugfix_row(
        task_id="w37_a_ts_btreemap_ev02",
        split="eval",
        track=TRACK_A_NAME,
        language="typescript",
        oss_repo=repo_ev,
        oss_files=["tree.ts", "node.ts"],
        clean_workspace_files=bm_ws(r"""import Tree from "./tree";

const m = new Tree<number, number>(2);
for (const k of [10, 20, 30, 40, 50, 60, 70, 80, 90, 25, 45, 65]) {
    m.set(k, k * 3);
}
for (const k of [10, 20, 30, 40, 50, 60, 70, 80, 90, 25, 45, 65]) {
    if (m.get(k) !== k * 3) {
        console.error("FAIL k=", k, "got=", m.get(k));
        process.exit(1);
    }
}
if (m.get(999) !== undefined) {
    console.error("FAIL missing key returned", m.get(999));
    process.exit(1);
}
console.log("WAVE37_PASS");
"""),
        bug_file="node.ts",
        bug_old="      return this.childAt(i - 1).get(key);",
        bug_new="      return this.childAt(i).get(key);",
        run_config=bm_cfg,
        subtopic="ts_btreemap_child_descent_bug",
    ))


def build_track_a_rows() -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, str]]]:
    train: list[dict[str, Any]] = []
    eval_: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    for fn in (
        _build_go_track_a,
        _build_rust_track_a,
        _build_c_track_a,
        _build_cpp_track_a,
        _build_python_track_a,
        _build_ts_track_a,
    ):
        fn(train, eval_, errors)
    return train, eval_, errors
