#!/usr/bin/env python3
"""Track B specs for Wave 34 (`wave34-concurrency-actor-ipc`):
Real-OSS Deterministic Concurrency, Actor Mailboxes & Transactional State across
5 languages (Go, Erlang, Rust, Python, C++) — 54 train / 12 eval = 66 rows
across 15 strictly disjoint permissive OSS repos (10 train + 5 eval).
"""

from __future__ import annotations

from typing import Any

from wave34_systems_protocols_security import (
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
# GO (11 train + 3 eval): eapache/channels, gammazero/deque, eapache/queue (eval)
# ===========================================================================

def _build_go_track_b(train: list[dict[str, Any]], eval_: list[dict[str, Any]], errors: list[dict[str, str]]) -> None:
    # --- Train Repo 1: eapache/channels (MIT) — goroutine channel combinators (6 tasks: 3 exec, 3 bugfix) ---
    repo1 = "eapache/channels"
    ch_main = read_repo_file("go", repo1, "channels.go")
    ch_batch = read_repo_file("go", repo1, "batching_channel.go")
    ch_black = read_repo_file("go", repo1, "black_hole.go")
    ch_native = read_repo_file("go", repo1, "native_channel.go")
    ch_mod = "module wave34ch\n\ngo 1.24\n"

    def ch_ws(main_go: str) -> dict[str, str]:
        return {
            "go.mod": ch_mod,
            "channels/channels.go": ch_main,
            "channels/batching_channel.go": ch_batch,
            "channels/black_hole.go": ch_black,
            "channels/native_channel.go": ch_native,
            "cmd/main.go": main_go,
        }

    # B-go-01 (exec): BatchingChannel deterministic accumulation & flush on close
    _safe_add(train, errors, "w34_b_go_channels_01", lambda: build_exec_row(
        task_id="w34_b_go_channels_01",
        split="train",
        track=TRACK_B_NAME,
        language="go",
        oss_repo=repo1,
        oss_files=["channels.go", "batching_channel.go", "native_channel.go"],
        workspace_files=ch_ws("""package main

import (
\t"encoding/json"
\t"fmt"
\t"wave34ch/channels"
)

func main() {
\tbc := channels.NewBatchingChannel(channels.BufferCap(3))
\t// Send 3 items while no reader is listening -> guaranteed single full batch of 3
\tbc.In() <- 10
\tbc.In() <- 20
\tbc.In() <- 30
\tlenBefore := bc.Len()
\tb1 := (<-bc.Out()).([]interface{})
\t// Send 2 more items then close -> guaranteed batch of 2
\tbc.In() <- 40
\tbc.In() <- 50
\tlenMid := bc.Len()
\tbc.Close()
\tb2 := (<-bc.Out()).([]interface{})
\t_, stillOpen := <-bc.Out()
\tout := map[string]any{
\t\t"cap":        int(bc.Cap()),
\t\t"len_before": lenBefore,
\t\t"batch1":     b1,
\t\t"len_mid":    lenMid,
\t\t"batch2":     b2,
\t\t"closed_ok":  !stillOpen,
\t}
\tb, _ := json.Marshal(out)
\tfmt.Println(string(b))
}
"""),
        run_config={"go_pkg": "./cmd"},
        schema_description='JSON object with keys `cap` (int), `len_before` (int), `batch1` (list of ints), `len_mid` (int), `batch2` (list of ints), `closed_ok` (bool).',
        subtopic="go_batching_channel",
    ))

    # B-go-02 (exec): Pipe + Tee fan-out preserving strict FIFO order across branches
    _safe_add(train, errors, "w34_b_go_channels_02", lambda: build_exec_row(
        task_id="w34_b_go_channels_02",
        split="train",
        track=TRACK_B_NAME,
        language="go",
        oss_repo=repo1,
        oss_files=["channels.go", "native_channel.go"],
        workspace_files=ch_ws("""package main

import (
\t"encoding/json"
\t"fmt"
\t"wave34ch/channels"
)

func main() {
\tsrc := channels.NewNativeChannel(channels.BufferCap(8))
\tmid := channels.NewNativeChannel(channels.BufferCap(8))
\tout1 := channels.NewNativeChannel(channels.BufferCap(8))
\tout2 := channels.NewNativeChannel(channels.BufferCap(8))
\tchannels.Pipe(src, mid)
\tchannels.Tee(mid, out1, out2)

\tfor _, v := range []int{2, 4, 6, 8} {
\t\tsrc.In() <- v
\t}
\tsrc.Close()

\tvar got1, got2 []int
\tfor v := range out1.Out() {
\t\tgot1 = append(got1, v.(int))
\t}
\tfor v := range out2.Out() {
\t\tgot2 = append(got2, v.(int))
\t}
\tout := map[string]any{
\t\t"branch1": got1,
\t\t"branch2": got2,
\t\t"equal":   fmt.Sprint(got1) == fmt.Sprint(got2),
\t}
\tb, _ := json.Marshal(out)
\tfmt.Println(string(b))
}
"""),
        run_config={"go_pkg": "./cmd"},
        schema_description='JSON object with keys `branch1` (list of ints), `branch2` (list of ints), `equal` (bool).',
        subtopic="go_pipe_tee_channels",
    ))

    # B-go-03 (exec): Multiplex + BlackHole channel accounting
    _safe_add(train, errors, "w34_b_go_channels_03", lambda: build_exec_row(
        task_id="w34_b_go_channels_03",
        split="train",
        track=TRACK_B_NAME,
        language="go",
        oss_repo=repo1,
        oss_files=["channels.go", "black_hole.go", "native_channel.go"],
        workspace_files=ch_ws("""package main

import (
\t"encoding/json"
\t"fmt"
\t"sort"
\t"wave34ch/channels"
)

func main() {
\ta := channels.NewNativeChannel(channels.BufferCap(4))
\tb := channels.NewNativeChannel(channels.BufferCap(4))
\tm := channels.NewNativeChannel(channels.BufferCap(8))
\tchannels.Multiplex(m, a, b)
\ta.In() <- 10
\ta.In() <- 30
\tb.In() <- 20
\tb.In() <- 40
\ta.Close()
\tb.Close()
\tvar vals []int
\tfor v := range m.Out() {
\t\tvals = append(vals, v.(int))
\t}
\tsort.Ints(vals)
\tbh := channels.NewBlackHole()
\tbh.In() <- "drop1"
\tbh.In() <- "drop2"
\tbhLen := bh.Len()
\tbhCap := int(bh.Cap())
\tbh.Close()
\tout := map[string]any{
\t\t"merged_sorted": vals,
\t\t"merged_sum":    vals[0] + vals[1] + vals[2] + vals[3],
\t\t"bh_len":        bhLen,
\t\t"bh_cap":        bhCap,
\t}
\tjb, _ := json.Marshal(out)
\tfmt.Println(string(jb))
}
"""),
        run_config={"go_pkg": "./cmd"},
        schema_description='JSON object with keys `merged_sorted` (list of ints), `merged_sum` (int), `bh_len` (int), `bh_cap` (int).',
        subtopic="go_multiplex_blackhole",
    ))

    # B-go-04 (bugfix): BatchingChannel buffer not reset after sending batch in batching_channel.go
    _safe_add(train, errors, "w34_b_go_channels_04_bf", lambda: build_bugfix_row(
        task_id="w34_b_go_channels_04_bf",
        split="train",
        track=TRACK_B_NAME,
        language="go",
        oss_repo=repo1,
        oss_files=["channels.go", "batching_channel.go"],
        clean_workspace_files=ch_ws("""package main

import (
\t"fmt"
\t"os"
\t"wave34ch/channels"
)

func main() {
\tbc := channels.NewBatchingChannel(channels.BufferCap(2))
\tbc.In() <- 1
\tbc.In() <- 2
\tb1 := (<-bc.Out()).([]interface{})
\tbc.In() <- 3
\tbc.Close()
\tb2 := (<-bc.Out()).([]interface{})
\tif len(b1) != 2 || len(b2) != 1 || b2[0].(int) != 3 {
\t\tfmt.Printf("batch mismatch: b1=%v b2=%v\\n", b1, b2)
\t\tos.Exit(1)
\t}
\tfmt.Println("WAVE34_PASS")
}
"""),
        bug_file="channels/batching_channel.go",
        bug_old="\t\tcase output <- ch.buffer:\n\t\t\tch.buffer = nil",
        bug_new="\t\tcase output <- ch.buffer:\n\t\t\t_ = ch.buffer",
        run_config={"go_pkg": "./cmd"},
        subtopic="go_batching_reset_bugfix",
    ))

    # B-go-05 (bugfix): BatchingChannel backpressure condition (>= size) in batching_channel.go
    _safe_add(train, errors, "w34_b_go_channels_05_bf", lambda: build_bugfix_row(
        task_id="w34_b_go_channels_05_bf",
        split="train",
        track=TRACK_B_NAME,
        language="go",
        oss_repo=repo1,
        oss_files=["channels.go", "batching_channel.go"],
        clean_workspace_files=ch_ws("""package main

import (
\t"fmt"
\t"os"
\t"wave34ch/channels"
)

func main() {
\tbc := channels.NewBatchingChannel(channels.BufferCap(2))
\tbc.In() <- 1
\tbc.In() <- 2
\t// Synchronize with goroutine via Len() so both items are in buffer
\tif bc.Len() != 2 {
\t\tfmt.Printf("expected len=2, got %d\\n", bc.Len())
\t\tos.Exit(1)
\t}
\t// Third send must block because buffer reached cap=2
\tselect {
\tcase bc.In() <- 3:
\t\tfmt.Println("ERROR: BatchingChannel accepted 3rd item beyond cap=2")
\t\tos.Exit(1)
\tdefault:
\t}
\t_ = <-bc.Out()
\tbc.Close()
\tfmt.Println("WAVE34_PASS")
}
"""),
        bug_file="channels/batching_channel.go",
        bug_old="\t\t} else if ch.size != Infinity && len(ch.buffer) >= int(ch.size) {",
        bug_new="\t\t} else if ch.size != Infinity && len(ch.buffer) > int(ch.size) {",
        run_config={"go_pkg": "./cmd"},
        subtopic="go_batching_backpressure_bugfix",
    ))

    # B-go-06 (bugfix): BatchingChannel close not closing output channel
    _safe_add(train, errors, "w34_b_go_channels_06_bf", lambda: build_bugfix_row(
        task_id="w34_b_go_channels_06_bf",
        split="train",
        track=TRACK_B_NAME,
        language="go",
        oss_repo=repo1,
        oss_files=["channels.go", "batching_channel.go"],
        clean_workspace_files=ch_ws("""package main

import (
\t"fmt"
\t"os"
\t"time"
\t"wave34ch/channels"
)

func main() {
\tbc := channels.NewBatchingChannel(channels.BufferCap(4))
\tbc.In() <- 99
\tbc.Close()
\tdone := make(chan int, 1)
\tgo func() {
\t\tn := 0
\t\tfor range bc.Out() {
\t\t\tn++
\t\t}
\t\tdone <- n
\t}()
\tselect {
\tcase n := <-done:
\t\tif n != 1 {
\t\t\tfmt.Printf("expected 1 batch, got %d\\n", n)
\t\t\tos.Exit(1)
\t\t}
\tcase <-time.After(1 * time.Second):
\t\tfmt.Println("timed out waiting for Out() to close")
\t\tos.Exit(1)
\t}
\tfmt.Println("WAVE34_PASS")
}
"""),
        bug_file="channels/batching_channel.go",
        bug_old="\tclose(ch.output)\n\tclose(ch.length)",
        bug_new="\t_ = ch.output\n\tclose(ch.length)",
        run_config={"go_pkg": "./cmd", "timeout_s": 10},
        subtopic="go_batching_close_bugfix",
    ))

    # --- Train Repo 2: gammazero/deque (MIT) — ring-buffer deque (5 tasks: 3 exec, 2 bugfix) ---
    repo2 = "gammazero/deque"
    dq_go = read_repo_file("go", repo2, "deque.go")
    dq_mod = "module wave34dq\n\ngo 1.24\n"

    def dq_ws(main_go: str) -> dict[str, str]:
        return {"go.mod": dq_mod, "deque/deque.go": dq_go, "cmd/main.go": main_go}

    # B-go-07 (exec): Deque wrap-around PushFront/PushBack + Rotate + At/Set
    _safe_add(train, errors, "w34_b_go_deque_07", lambda: build_exec_row(
        task_id="w34_b_go_deque_07",
        split="train",
        track=TRACK_B_NAME,
        language="go",
        oss_repo=repo2,
        oss_files=["deque.go"],
        workspace_files=dq_ws("""package main

import (
\t"encoding/json"
\t"fmt"
\t"wave34dq/deque"
)

func main() {
\tvar q deque.Deque[int]
\tfor _, x := range []int{10, 20, 30, 40} {
\t\tq.PushBack(x)
\t}
\tq.PushFront(5)
\tq.PushFront(1)
\tq.Rotate(2)
\tq.Set(1, 99)
\tfront := q.PopFront()
\tback := q.PopBack()
\tvar rem []int
\tfor q.Len() > 0 {
\t\trem = append(rem, q.PopFront())
\t}
\tout := map[string]any{
\t\t"popped_front": front,
\t\t"popped_back":  back,
\t\t"remaining":    rem,
\t\t"final_len":    q.Len(),
\t}
\tb, _ := json.Marshal(out)
\tfmt.Println(string(b))
}
"""),
        run_config={"go_pkg": "./cmd"},
        schema_description='JSON object with keys `popped_front` (int), `popped_back` (int), `remaining` (list of ints), `final_len` (int).',
        subtopic="go_deque_rotate_wrap",
    ))

    # B-go-08 (exec): Deque dynamic growth & shrink capacity checkpoints
    _safe_add(train, errors, "w34_b_go_deque_08", lambda: build_exec_row(
        task_id="w34_b_go_deque_08",
        split="train",
        track=TRACK_B_NAME,
        language="go",
        oss_repo=repo2,
        oss_files=["deque.go"],
        workspace_files=dq_ws("""package main

import (
\t"encoding/json"
\t"fmt"
\t"wave34dq/deque"
)

func main() {
\tvar q deque.Deque[int]
\tfor i := 0; i < 40; i++ {
\t\tq.PushBack(i)
\t}
\tcapPeak := q.Cap()
\tfor i := 0; i < 35; i++ {
\t\tq.PopFront()
\t}
\tcapAfterShrink := q.Cap()
\tvar tail []int
\tfor i := 0; i < q.Len(); i++ {
\t\ttail = append(tail, q.At(i))
\t}
\tout := map[string]any{
\t\t"cap_peak":         capPeak,
\t\t"cap_after_shrink": capAfterShrink,
\t\t"len_left":         q.Len(),
\t\t"remaining":        tail,
\t}
\tb, _ := json.Marshal(out)
\tfmt.Println(string(b))
}
"""),
        run_config={"go_pkg": "./cmd"},
        schema_description='JSON object with keys `cap_peak` (int), `cap_after_shrink` (int), `len_left` (int), `remaining` (list of ints).',
        subtopic="go_deque_grow_shrink",
    ))

    # B-go-09 (exec): Deque Insert, Remove, Index, and Swap invariants
    _safe_add(train, errors, "w34_b_go_deque_09", lambda: build_exec_row(
        task_id="w34_b_go_deque_09",
        split="train",
        track=TRACK_B_NAME,
        language="go",
        oss_repo=repo2,
        oss_files=["deque.go"],
        workspace_files=dq_ws("""package main

import (
\t"encoding/json"
\t"fmt"
\t"wave34dq/deque"
)

func main() {
\tvar q deque.Deque[string]
\tfor _, s := range []string{"a", "b", "c", "d"} {
\t\tq.PushBack(s)
\t}
\tq.Insert(2, "X")
\tremoved := q.Remove(1)
\tq.Swap(0, 3)
\tidxX := q.Index(func(s string) bool { return s == "X" })
\tvar items []string
\tfor v := range q.Iter() {
\t\titems = append(items, v)
\t}
\tout := map[string]any{
\t\t"removed": removed,
\t\t"idx_X":   idxX,
\t\t"items":   items,
\t}
\tb, _ := json.Marshal(out)
\tfmt.Println(string(b))
}
"""),
        run_config={"go_pkg": "./cmd"},
        schema_description='JSON object with keys `removed` (string), `idx_X` (int), `items` (list of strings).',
        subtopic="go_deque_insert_remove_swap",
    ))

    # B-go-10 (bugfix): Deque At() wrap-around index masking bug in deque.go
    _safe_add(train, errors, "w34_b_go_deque_10_bf", lambda: build_bugfix_row(
        task_id="w34_b_go_deque_10_bf",
        split="train",
        track=TRACK_B_NAME,
        language="go",
        oss_repo=repo2,
        oss_files=["deque.go"],
        clean_workspace_files=dq_ws("""package main

import (
\t"fmt"
\t"os"
\t"wave34dq/deque"
)

func main() {
\tvar q deque.Deque[int]
\tfor i := 0; i < 20; i++ {
\t\tq.PushBack(i)
\t\tq.PopFront()
\t}
\tfor i := 100; i < 110; i++ {
\t\tq.PushBack(i)
\t}
\tfor i := 0; i < 10; i++ {
\t\tif q.At(i) != 100+i {
\t\t\tfmt.Printf("At(%d)=%d want %d\\n", i, q.At(i), 100+i)
\t\t\tos.Exit(1)
\t\t}
\t}
\tfmt.Println("WAVE34_PASS")
}
"""),
        bug_file="deque/deque.go",
        bug_old="func (q *Deque[T]) At(i int) T {\n\tq.checkRange(i)\n\t// bitwise modulus\n\treturn q.buf[(q.head+i)&(len(q.buf)-1)]",
        bug_new="func (q *Deque[T]) At(i int) T {\n\tq.checkRange(i)\n\t// bitwise modulus\n\treturn q.buf[(q.head+i+1)&(len(q.buf)-1)]",
        run_config={"go_pkg": "./cmd"},
        subtopic="go_deque_at_index_bugfix",
    ))

    # B-go-11 (bugfix): Deque PopBack count decrement bug in deque.go
    _safe_add(train, errors, "w34_b_go_deque_11_bf", lambda: build_bugfix_row(
        task_id="w34_b_go_deque_11_bf",
        split="train",
        track=TRACK_B_NAME,
        language="go",
        oss_repo=repo2,
        oss_files=["deque.go"],
        clean_workspace_files=dq_ws("""package main

import (
\t"fmt"
\t"os"
\t"wave34dq/deque"
)

func main() {
\tvar q deque.Deque[int]
\tq.PushBack(10)
\tq.PushBack(20)
\tq.PushBack(30)
\tif q.PopBack() != 30 || q.PopBack() != 20 || q.Len() != 1 || q.Front() != 10 {
\t\tfmt.Printf("PopBack invariant broken: len=%d front=%d\\n", q.Len(), q.Front())
\t\tos.Exit(1)
\t}
\tfmt.Println("WAVE34_PASS")
}
"""),
        bug_file="deque/deque.go",
        bug_old="\t// Calculate new tail position\n\tq.tail = q.prev(q.tail)\n\n\t// Remove value at tail.\n\tret := q.buf[q.tail]",
        bug_new="\t// Calculate new tail position\n\tq.tail = q.next(q.tail)\n\n\t// Remove value at tail.\n\tret := q.buf[q.tail]",
        run_config={"go_pkg": "./cmd"},
        subtopic="go_deque_popback_bugfix",
    ))

    # --- Eval Repo: eapache/queue (MIT) — ring-buffer FIFO queue v2/queue.go (3 tasks: 2 exec, 1 bugfix) ---
    repo3 = "eapache/queue"
    q_go = read_repo_file("go", repo3, "v2/queue.go")
    q_mod = "module wave34q\n\ngo 1.24\n"

    def q_ws(main_go: str) -> dict[str, str]:
        return {"go.mod": q_mod, "queue/queue.go": q_go, "cmd/main.go": main_go}

    # B-go-eval-01 (exec): Wrap-around resize & Get(negative/positive) indexing
    _safe_add(eval_, errors, "w34_b_go_queue_eval_01", lambda: build_exec_row(
        task_id="w34_b_go_queue_eval_01",
        split="eval",
        track=TRACK_B_NAME,
        language="go",
        oss_repo=repo3,
        oss_files=["v2/queue.go"],
        workspace_files=q_ws("""package main

import (
\t"encoding/json"
\t"fmt"
\t"wave34q/queue"
)

func main() {
\tq := queue.New[int]()
\tfor i := 0; i < 12; i++ {
\t\tq.Add(i)
\t}
\tvar drained []int
\tfor i := 0; i < 8; i++ {
\t\tdrained = append(drained, q.Remove())
\t}
\t// Now head=8, tail=12; push 20 more to force wrap-around resize
\tfor i := 100; i < 120; i++ {
\t\tq.Add(i)
\t}
\tout := map[string]any{
\t\t"drained_head": drained[:3],
\t\t"length":       q.Length(),
\t\t"peek":         q.Peek(),
\t\t"get_3":        q.Get(3),
\t\t"get_neg1":     q.Get(-1),
\t\t"get_neg2":     q.Get(-2),
\t}
\tb, _ := json.Marshal(out)
\tfmt.Println(string(b))
}
"""),
        run_config={"go_pkg": "./cmd"},
        schema_description='JSON object with keys `drained_head` (list of ints), `length` (int), `peek` (int), `get_3` (int), `get_neg1` (int), `get_neg2` (int).',
        subtopic="go_queue_wrap_resize",
    ))

    # B-go-eval-02 (exec): Alternating enqueue/dequeue FIFO ordering invariant across shrink cycles
    _safe_add(eval_, errors, "w34_b_go_queue_eval_02", lambda: build_exec_row(
        task_id="w34_b_go_queue_eval_02",
        split="eval",
        track=TRACK_B_NAME,
        language="go",
        oss_repo=repo3,
        oss_files=["v2/queue.go"],
        workspace_files=q_ws("""package main

import (
\t"encoding/json"
\t"fmt"
\t"wave34q/queue"
)

func main() {
\tq := queue.New[int]()
\tfor i := 1; i <= 50; i++ {
\t\tq.Add(i * 3)
\t}
\tsumRemoved := 0
\tfor i := 0; i < 45; i++ {
\t\tsumRemoved += q.Remove()
\t}
\tvar left []int
\tfor q.Length() > 0 {
\t\tleft = append(left, q.Remove())
\t}
\tout := map[string]any{
\t\t"sum_removed": sumRemoved,
\t\t"left":        left,
\t\t"final_len":   q.Length(),
\t}
\tb, _ := json.Marshal(out)
\tfmt.Println(string(b))
}
"""),
        run_config={"go_pkg": "./cmd"},
        schema_description='JSON object with keys `sum_removed` (int), `left` (list of ints), `final_len` (int).',
        subtopic="go_queue_shrink_fifo",
    ))

    # B-go-eval-03 (bugfix): Wrap-around copy order in resize() in v2/queue.go
    _safe_add(eval_, errors, "w34_b_go_queue_eval_03_bf", lambda: build_bugfix_row(
        task_id="w34_b_go_queue_eval_03_bf",
        split="eval",
        track=TRACK_B_NAME,
        language="go",
        oss_repo=repo3,
        oss_files=["v2/queue.go"],
        clean_workspace_files=q_ws("""package main

import (
\t"fmt"
\t"os"
\t"wave34q/queue"
)

func main() {
\tq := queue.New[int]()
\tfor i := 0; i < 10; i++ {
\t\tq.Add(i)
\t\tq.Remove()
\t}
\tfor i := 0; i < 20; i++ {
\t\tq.Add(i)
\t}
\tfor i := 0; i < 20; i++ {
\t\tv := q.Remove()
\t\tif v != i {
\t\t\tfmt.Printf("FIFO broken at %d: got %d\\n", i, v)
\t\t\tos.Exit(1)
\t\t}
\t}
\tfmt.Println("WAVE34_PASS")
}
"""),
        bug_file="queue/queue.go",
        bug_old="\t} else {\n\t\tn := copy(newBuf, q.buf[q.head:])\n\t\tcopy(newBuf[n:], q.buf[:q.tail])\n\t}",
        bug_new="\t} else {\n\t\tn := copy(newBuf, q.buf[:q.tail])\n\t\tcopy(newBuf[n:], q.buf[q.head:])\n\t}",
        run_config={"go_pkg": "./cmd"},
        subtopic="go_queue_resize_wrap_bugfix",
    ))


# ===========================================================================
# ERLANG (11 train + 2 eval): blt/gen_pubsub, goj/cuesport, silviucpp/erlpool (eval)
# ===========================================================================

def _build_erlang_track_b(train: list[dict[str, Any]], eval_: list[dict[str, Any]], errors: list[dict[str, str]]) -> None:
    # --- Train Repo 1: blt/gen_pubsub (MIT) — OTP pub-sub broker (6 tasks: 3 exec, 3 bugfix) ---
    repo1 = "blt/gen_pubsub"
    ps_erl = read_repo_file("erlang", repo1, "src/gen_pubsub.erl")

    broker_mod = """-module(filter_broker).
-behaviour(gen_pubsub).
-export([init/1, handle_publish/3, terminate/2]).

init(AllowTag) -> {ok, #{allow => AllowTag, accepted => 0, rejected => 0}}.

handle_publish({Tag, _Payload}, _From, #{allow := Allow, accepted := A} = St) when Tag =:= Allow ->
    {ok, St#{accepted := A + 1}};
handle_publish(_Msg, _From, #{rejected := R} = St) ->
    {reject, St#{rejected := R + 1}}.

terminate(_Reason, _State) -> ok.
"""

    ps_cfg = {"compile_erls": ["gen_pubsub.erl", "filter_broker.erl"], "entry": "driver.escript"}

    # B-erl-01 (exec): Subscribe, fan-out publish, unsubscribe, duplicate sub status
    _safe_add(train, errors, "w34_b_erl_pubsub_01", lambda: build_exec_row(
        task_id="w34_b_erl_pubsub_01",
        split="train",
        track=TRACK_B_NAME,
        language="erlang",
        oss_repo=repo1,
        oss_files=["src/gen_pubsub.erl"],
        workspace_files={
            "gen_pubsub.erl": ps_erl,
            "filter_broker.erl": broker_mod,
            "driver.escript": """#!/usr/bin/env escript
main(_) ->
    {ok, PS} = gen_pubsub:start_link(filter_broker, news, []),
    S1 = gen_pubsub:sync_subscribe(PS, self(), 1000),
    S2 = gen_pubsub:sync_subscribe(PS, self(), 1000),
    P1 = gen_pubsub:sync_publish(PS, {news, 101}, 1000),
    M1 = receive {pubsub, {news, V}} -> V after 500 -> none end,
    U1 = gen_pubsub:sync_unsubscribe(PS, self(), 1000),
    U2 = gen_pubsub:sync_unsubscribe(PS, self(), 1000),
    io:format("{\\"sub1\\":\\"~p\\",\\"sub2_dup\\":~p,\\"pub_ok\\":~p,\\"got_val\\":~p,\\"unsub1\\":\\"~p\\",\\"unsub2_miss\\":~p}~n",
              [S1, S2 =:= {error, already_subscribed}, P1 =:= ok, M1, U1, U2 =:= {error, not_subscribed}]).
""",
        },
        run_config=ps_cfg,
        schema_description='JSON object with keys `sub1` (string), `sub2_dup` (bool), `pub_ok` (bool), `got_val` (int), `unsub1` (string), `unsub2_miss` (bool).',
        subtopic="erl_pubsub_lifecycle",
    ))

    # B-erl-02 (exec): Multi-actor fan-out to 3 subscriber processes + rejection filter
    _safe_add(train, errors, "w34_b_erl_pubsub_02", lambda: build_exec_row(
        task_id="w34_b_erl_pubsub_02",
        split="train",
        track=TRACK_B_NAME,
        language="erlang",
        oss_repo=repo1,
        oss_files=["src/gen_pubsub.erl"],
        workspace_files={
            "gen_pubsub.erl": ps_erl,
            "filter_broker.erl": broker_mod,
            "driver.escript": """#!/usr/bin/env escript
collect(N, Acc) when N =:= 0 -> lists:reverse(Acc);
collect(N, Acc) ->
    receive {pubsub, {alerts, X}} -> collect(N - 1, [X | Acc]) after 500 -> lists:reverse(Acc) end.

main(_) ->
    Parent = self(),
    {ok, PS} = gen_pubsub:start_link(filter_broker, alerts, []),
    Workers = [spawn_link(fun() ->
        ok = gen_pubsub:sync_subscribe(PS, self(), 1000),
        Parent ! {ready, Id},
        Got = collect(2, []),
        Parent ! {done, Id, Got}
    end) || Id <- [1, 2, 3]],
    _ = Workers,
    [receive {ready, Id} -> ok end || Id <- [1, 2, 3]],
    ok = gen_pubsub:sync_publish(PS, {alerts, 10}, 1000),
    ok = gen_pubsub:publish(PS, {spam, 999}),
    RejGot = receive {pubsub, PS, rejected} -> true after 500 -> false end,
    ok = gen_pubsub:sync_publish(PS, {alerts, 20}, 1000),
    Res = [receive {done, Id, G} -> G end || Id <- [1, 2, 3]],
    Sums = [lists:sum(G) || G <- Res],
    io:format("{\\"worker_sums\\":~p,\\"rejected_received\\":~p,\\"all_matched\\":~p}~n",
              [Sums, RejGot, Res =:= [[10, 20], [10, 20], [10, 20]]]).
""",
        },
        run_config=ps_cfg,
        schema_description='JSON object with keys `worker_sums` (list of 3 ints), `rejected_received` (bool), `all_matched` (bool).',
        subtopic="erl_pubsub_fanout_reject",
    ))

    # B-erl-03 (exec): Subscriber process crash cleanup via monitor DOWN message
    _safe_add(train, errors, "w34_b_erl_pubsub_03", lambda: build_exec_row(
        task_id="w34_b_erl_pubsub_03",
        split="train",
        track=TRACK_B_NAME,
        language="erlang",
        oss_repo=repo1,
        oss_files=["src/gen_pubsub.erl"],
        workspace_files={
            "gen_pubsub.erl": ps_erl,
            "filter_broker.erl": broker_mod,
            "driver.escript": """#!/usr/bin/env escript
main(_) ->
    Parent = self(),
    {ok, PS} = gen_pubsub:start_link(filter_broker, evt, []),
    ok = gen_pubsub:sync_subscribe(PS, self(), 1000),
    Ephemeral = spawn(fun() ->
        ok = gen_pubsub:sync_subscribe(PS, self(), 1000),
        Parent ! sub_ok
    end),
    receive sub_ok -> ok end,
    Ref = monitor(process, Ephemeral),
    receive {'DOWN', Ref, process, Ephemeral, _} -> ok end,
    timer:sleep(20),
    ok = gen_pubsub:sync_publish(PS, {evt, 77}, 1000),
    Got = receive {pubsub, {evt, V}} -> V after 500 -> -1 end,
    Alive = is_process_alive(PS),
    io:format("{\\"broker_alive\\":~p,\\"survivor_got\\":~p}~n", [Alive, Got]).
""",
        },
        run_config=ps_cfg,
        schema_description='JSON object with keys `broker_alive` (bool), `survivor_got` (int).',
        subtopic="erl_pubsub_monitor_cleanup",
    ))

    # B-erl-04 (bugfix): Duplicate subscription guard broken in gen_pubsub.erl
    _safe_add(train, errors, "w34_b_erl_pubsub_04_bf", lambda: build_bugfix_row(
        task_id="w34_b_erl_pubsub_04_bf",
        split="train",
        track=TRACK_B_NAME,
        language="erlang",
        oss_repo=repo1,
        oss_files=["src/gen_pubsub.erl"],
        clean_workspace_files={
            "gen_pubsub.erl": ps_erl,
            "filter_broker.erl": broker_mod,
            "driver.escript": """#!/usr/bin/env escript
main(_) ->
    {ok, PS} = gen_pubsub:start_link(filter_broker, evt, []),
    ok = gen_pubsub:sync_subscribe(PS, self(), 1000),
    case gen_pubsub:sync_subscribe(PS, self(), 1000) of
        {error, already_subscribed} -> io:format("WAVE34_PASS~n");
        Other -> io:format(standard_error, "Expected already_subscribed, got ~p~n", [Other]), halt(1)
    end.
""",
        },
        bug_file="gen_pubsub.erl",
        bug_old="        MonRef when is_reference(MonRef) ->\n            _ = erlang:send(Client, {pubsub, self(), already_subscribed}),\n            {noreply, S}",
        bug_new="        MonRef when is_reference(MonRef) ->\n            _ = erlang:send(Client, {pubsub, self(), subscribed}),\n            {noreply, S}",
        run_config=ps_cfg,
        subtopic="erl_pubsub_dup_sub_bugfix",
    ))

    # B-erl-05 (bugfix): Unsubscribe fails to delete Client from linked_procs in gen_pubsub.erl
    _safe_add(train, errors, "w34_b_erl_pubsub_05_bf", lambda: build_bugfix_row(
        task_id="w34_b_erl_pubsub_05_bf",
        split="train",
        track=TRACK_B_NAME,
        language="erlang",
        oss_repo=repo1,
        oss_files=["src/gen_pubsub.erl"],
        clean_workspace_files={
            "gen_pubsub.erl": ps_erl,
            "filter_broker.erl": broker_mod,
            "driver.escript": """#!/usr/bin/env escript
main(_) ->
    {ok, PS} = gen_pubsub:start_link(filter_broker, evt, []),
    ok = gen_pubsub:sync_subscribe(PS, self(), 1000),
    ok = gen_pubsub:sync_unsubscribe(PS, self(), 1000),
    ok = gen_pubsub:sync_publish(PS, {evt, 42}, 1000),
    receive
        {pubsub, {evt, 42}} ->
            io:format(standard_error, "Unsubscribed client still received message!~n"),
            halt(1)
    after 80 ->
        io:format("WAVE34_PASS~n")
    end.
""",
        },
        bug_file="gen_pubsub.erl",
        bug_old="            LPs = proplists:delete(Client, S#state.linked_procs),\n            _ = erlang:send(Client, {pubsub, self(), unsubscribed}),\n            {noreply, S#state{linked_procs=LPs}}",
        bug_new="            _LPs = proplists:delete(Client, S#state.linked_procs),\n            _ = erlang:send(Client, {pubsub, self(), unsubscribed}),\n            {noreply, S}",
        run_config=ps_cfg,
        subtopic="erl_pubsub_unsub_delete_bugfix",
    ))

    # B-erl-06 (bugfix): Rejected publish wrongly notifies subscribers in gen_pubsub.erl
    _safe_add(train, errors, "w34_b_erl_pubsub_06_bf", lambda: build_bugfix_row(
        task_id="w34_b_erl_pubsub_06_bf",
        split="train",
        track=TRACK_B_NAME,
        language="erlang",
        oss_repo=repo1,
        oss_files=["src/gen_pubsub.erl"],
        clean_workspace_files={
            "gen_pubsub.erl": ps_erl,
            "filter_broker.erl": broker_mod,
            "driver.escript": """#!/usr/bin/env escript
main(_) ->
    {ok, PS} = gen_pubsub:start_link(filter_broker, good, []),
    ok = gen_pubsub:sync_subscribe(PS, self(), 1000),
    ok = gen_pubsub:publish(PS, {bad, 1}),
    receive
        {pubsub, PS, rejected} -> io:format("WAVE34_PASS~n");
        Other -> io:format(standard_error, "Expected rejected, got ~p~n", [Other]), halt(1)
    after 500 ->
        io:format(standard_error, "Timeout waiting for rejected~n"), halt(1)
    end.
""",
        },
        bug_file="gen_pubsub.erl",
        bug_old="        {reject, NewClientState} ->\n            _ = erlang:send(From, {pubsub, self(), rejected}),",
        bug_new="        {reject, NewClientState} ->\n            _ = erlang:send(From, {pubsub, self(), published}),",
        run_config=ps_cfg,
        subtopic="erl_pubsub_reject_reply_bugfix",
    ))

    # --- Train Repo 2: goj/cuesport (Apache-2.0) — OTP supervisor + ETS round-robin worker pool (5 tasks: 3 exec, 2 bugfix) ---
    repo2 = "goj/cuesport"
    cs_erl = read_repo_file("erlang", repo2, "src/cuesport.erl")
    worker_erl = """-module(counter_worker).
-behaviour(gen_server).
-export([start_link/0, add/2, get/1]).
-export([init/1, handle_call/3, handle_cast/2, handle_info/2, terminate/2, code_change/3]).

start_link() -> gen_server:start_link(?MODULE, 0, []).
add(Pid, N) -> gen_server:call(Pid, {add, N}).
get(Pid) -> gen_server:call(Pid, get).

init(V) -> {ok, V}.
handle_call({add, N}, _From, V) -> {reply, V + N, V + N};
handle_call(get, _From, V) -> {reply, V, V}.
handle_cast(_, V) -> {noreply, V}.
handle_info(_, V) -> {noreply, V}.
terminate(_, _) -> ok.
code_change(_, V, _) -> {ok, V}.
"""
    cs_cfg = {"compile_erls": ["cuesport.erl", "counter_worker.erl"], "entry": "driver.escript"}

    # B-erl-07 (exec): Round-robin dispatch across 3 stateful gen_server workers
    _safe_add(train, errors, "w34_b_erl_cuesport_07", lambda: build_exec_row(
        task_id="w34_b_erl_cuesport_07",
        split="train",
        track=TRACK_B_NAME,
        language="erlang",
        oss_repo=repo2,
        oss_files=["src/cuesport.erl"],
        workspace_files={
            "cuesport.erl": cs_erl,
            "counter_worker.erl": worker_erl,
            "driver.escript": """#!/usr/bin/env escript
main(_) ->
    {ok, _Sup} = cuesport:start_link(p1, 3, [counter_worker], {counter_worker, start_link, []}),
    Inputs = [1, 2, 3, 10, 20, 30, 100],
    Replies = [counter_worker:add(cuesport:get_worker(p1), X) || X <- Inputs],
    Finals = [counter_worker:get(element(2, hd(ets:lookup(p1, I)))) || I <- [1, 2, 3]],
    io:format("{\\"replies\\":~p,\\"worker_finals\\":~p}~n", [Replies, Finals]).
""",
        },
        run_config=cs_cfg,
        schema_description='JSON object with keys `replies` (list of 7 ints), `worker_finals` (list of 3 ints).',
        subtopic="erl_cuesport_roundrobin",
    ))

    # B-erl-08 (exec): Pool worker wrap-around identity check across 2 full rotations
    _safe_add(train, errors, "w34_b_erl_cuesport_08", lambda: build_exec_row(
        task_id="w34_b_erl_cuesport_08",
        split="train",
        track=TRACK_B_NAME,
        language="erlang",
        oss_repo=repo2,
        oss_files=["src/cuesport.erl"],
        workspace_files={
            "cuesport.erl": cs_erl,
            "counter_worker.erl": worker_erl,
            "driver.escript": """#!/usr/bin/env escript
main(_) ->
    {ok, _Sup} = cuesport:start_link(p2, 4, [counter_worker], {counter_worker, start_link, []}),
    Pids = [cuesport:get_worker(p2) || _ <- lists:seq(1, 8)],
    First4 = lists:sublist(Pids, 4),
    Second4 = lists:nthtail(4, Pids),
    Unique4 = length(lists:usort(First4)),
    io:format("{\\"unique_workers\\":~p,\\"exact_cycle\\":~p}~n", [Unique4, First4 =:= Second4]).
""",
        },
        run_config=cs_cfg,
        schema_description='JSON object with keys `unique_workers` (int), `exact_cycle` (bool).',
        subtopic="erl_cuesport_cycle_identity",
    ))

    # B-erl-09 (exec): Multiple independent named pools isolated via ETS tables
    _safe_add(train, errors, "w34_b_erl_cuesport_09", lambda: build_exec_row(
        task_id="w34_b_erl_cuesport_09",
        split="train",
        track=TRACK_B_NAME,
        language="erlang",
        oss_repo=repo2,
        oss_files=["src/cuesport.erl"],
        workspace_files={
            "cuesport.erl": cs_erl,
            "counter_worker.erl": worker_erl,
            "driver.escript": """#!/usr/bin/env escript
main(_) ->
    {ok, _} = cuesport:start_link(alpha_pool, 2, [counter_worker], {counter_worker, start_link, []}),
    {ok, _} = cuesport:start_link(beta_pool, 3, [counter_worker], {counter_worker, start_link, []}),
    A = [counter_worker:add(cuesport:get_worker(alpha_pool), 5) || _ <- lists:seq(1, 4)],
    B = [counter_worker:add(cuesport:get_worker(beta_pool), 7) || _ <- lists:seq(1, 6)],
    io:format("{\\"alpha_replies\\":~p,\\"beta_replies\\":~p}~n", [A, B]).
""",
        },
        run_config=cs_cfg,
        schema_description='JSON object with keys `alpha_replies` (list of 4 ints), `beta_replies` (list of 6 ints).',
        subtopic="erl_cuesport_multi_pool",
    ))

    # B-erl-10 (bugfix): ETS round-robin counter wrap threshold off-by-one in cuesport.erl
    _safe_add(train, errors, "w34_b_erl_cuesport_10_bf", lambda: build_bugfix_row(
        task_id="w34_b_erl_cuesport_10_bf",
        split="train",
        track=TRACK_B_NAME,
        language="erlang",
        oss_repo=repo2,
        oss_files=["src/cuesport.erl"],
        clean_workspace_files={
            "cuesport.erl": cs_erl,
            "counter_worker.erl": worker_erl,
            "driver.escript": """#!/usr/bin/env escript
main(_) ->
    {ok, _} = cuesport:start_link(pfix1, 3, [counter_worker], {counter_worker, start_link, []}),
    Pids = [cuesport:get_worker(pfix1) || _ <- lists:seq(1, 6)],
    case length(lists:usort(Pids)) of
        3 -> io:format("WAVE34_PASS~n");
        Other -> io:format(standard_error, "Expected 3 unique workers, got ~p~n", [Other]), halt(1)
    end.
""",
        },
        bug_file="cuesport.erl",
        bug_old="    N = ets:update_counter(PoolName, seq, {2, 1, PoolSize, 1}),",
        bug_new="    N = ets:update_counter(PoolName, seq, {2, 1, PoolSize - 1, 1}),",
        run_config=cs_cfg,
        subtopic="erl_cuesport_counter_wrap_bugfix",
    ))

    # B-erl-11 (bugfix): ETS worker registration missing in start_worker/3 in cuesport.erl
    _safe_add(train, errors, "w34_b_erl_cuesport_11_bf", lambda: build_bugfix_row(
        task_id="w34_b_erl_cuesport_11_bf",
        split="train",
        track=TRACK_B_NAME,
        language="erlang",
        oss_repo=repo2,
        oss_files=["src/cuesport.erl"],
        clean_workspace_files={
            "cuesport.erl": cs_erl,
            "counter_worker.erl": worker_erl,
            "driver.escript": """#!/usr/bin/env escript
main(_) ->
    {ok, _} = cuesport:start_link(pfix2, 2, [counter_worker], {counter_worker, start_link, []}),
    W1 = cuesport:get_worker(pfix2),
    W2 = cuesport:get_worker(pfix2),
    case {counter_worker:add(W1, 3), counter_worker:add(W2, 4)} of
        {3, 4} -> io:format("WAVE34_PASS~n");
        Other -> io:format(standard_error, "Bad worker calls: ~p~n", [Other]), halt(1)
    end.
""",
        },
        bug_file="cuesport.erl",
        bug_old="    ets:insert(PoolTable, {Id, Pid}),",
        bug_new="    ets:insert(PoolTable, {Id + 1, Pid}),",
        run_config=cs_cfg,
        subtopic="erl_cuesport_worker_id_bugfix",
    ))

    # --- Eval Repo: silviucpp/erlpool (MIT) — ETS round-robin & sticky_pid pool (2 tasks: 1 exec, 1 bugfix) ---
    repo3 = "silviucpp/erlpool"
    ep_files = {
        "include/erlpool.hrl": read_repo_file("erlang", repo3, "include/erlpool.hrl"),
        "src/erlpool.erl": read_repo_file("erlang", repo3, "src/erlpool.erl"),
        "src/erlpool_app.erl": read_repo_file("erlang", repo3, "src/erlpool_app.erl"),
        "src/erlpool_compile.erl": read_repo_file("erlang", repo3, "src/erlpool_compile.erl"),
        "src/erlpool_globals.erl": read_repo_file("erlang", repo3, "src/erlpool_globals.erl"),
        "src/erlpool_manager.erl": read_repo_file("erlang", repo3, "src/erlpool_manager.erl"),
        "src/erlpool_pool_sup.erl": read_repo_file("erlang", repo3, "src/erlpool_pool_sup.erl"),
        "src/erlpool_sup.erl": read_repo_file("erlang", repo3, "src/erlpool_sup.erl"),
        "src/erlpool_utils.erl": read_repo_file("erlang", repo3, "src/erlpool_utils.erl"),
        "src/counter_worker.erl": worker_erl,
    }
    ep_compile = [k for k in sorted(ep_files.keys()) if k.endswith(".erl")]
    ep_cfg = {"compile_erls": ep_compile, "include_dirs": ["include"], "entry": "driver.escript"}

    # B-erl-eval-01 (exec): erlpool round-robin + sticky_pid affinity + map
    _safe_add(eval_, errors, "w34_b_erl_erlpool_eval_01", lambda: build_exec_row(
        task_id="w34_b_erl_erlpool_eval_01",
        split="eval",
        track=TRACK_B_NAME,
        language="erlang",
        oss_repo=repo3,
        oss_files=[k for k in sorted(ep_files.keys()) if k != "src/counter_worker.erl"],
        workspace_files={
            **ep_files,
            "driver.escript": """#!/usr/bin/env escript
main(_) ->
    {ok, _} = erlpool_app:start(normal, []),
    ok = erlpool:start_pool(eval_pool, [{size, 3}, {start_mfa, {counter_worker, start_link, []}}]),
    RR = [counter_worker:add(erlpool:pid(eval_pool), X) || X <- [1, 2, 3, 10, 20, 30]],
    SP1 = erlpool:sticky_pid(eval_pool, <<"user-42">>),
    SP2 = erlpool:sticky_pid(eval_pool, <<"user-42">>),
    Mapped = lists:sort(erlpool:map(eval_pool, fun(P) -> counter_worker:get(P) end)),
    io:format("{\\"rr_replies\\":~p,\\"sticky_same\\":~p,\\"sorted_totals\\":~p,\\"pool_size\\":~p}~n",
              [RR, SP1 =:= SP2, Mapped, erlpool:pool_size(eval_pool)]).
""",
        },
        run_config=ep_cfg,
        schema_description='JSON object with keys `rr_replies` (list of 6 ints), `sticky_same` (bool), `sorted_totals` (list of 3 ints), `pool_size` (int).',
        subtopic="erl_erlpool_roundrobin_sticky",
    ))

    # B-erl-eval-02 (bugfix): erlpool pid/1 round-robin step off-by-one in src/erlpool.erl
    _safe_add(eval_, errors, "w34_b_erl_erlpool_eval_02_bf", lambda: build_bugfix_row(
        task_id="w34_b_erl_erlpool_eval_02_bf",
        split="eval",
        track=TRACK_B_NAME,
        language="erlang",
        oss_repo=repo3,
        oss_files=[k for k in sorted(ep_files.keys()) if k != "src/counter_worker.erl"],
        clean_workspace_files={
            **ep_files,
            "driver.escript": """#!/usr/bin/env escript
main(_) ->
    {ok, _} = erlpool_app:start(normal, []),
    ok = erlpool:start_pool(eval_fix, [{size, 3}, {start_mfa, {counter_worker, start_link, []}}]),
    Pids = [erlpool:pid(eval_fix) || _ <- lists:seq(1, 6)],
    case length(lists:usort(Pids)) of
        3 -> io:format("WAVE34_PASS~n");
        Other -> io:format(standard_error, "Expected 3 unique workers, got ~p~n", [Other]), halt(1)
    end.
""",
        },
        bug_file="src/erlpool.erl",
        bug_old="                N = ets:update_counter(PoolName, sq, {2, 1, PoolSize, 1}),",
        bug_new="                N = ets:update_counter(PoolName, sq, {2, 1, PoolSize - 1, 1}),",
        run_config=ep_cfg,
        subtopic="erl_erlpool_rr_bugfix",
    ))


# ===========================================================================
# RUST (11 train + 2 eval): whitequark/rust-log_buffer, utaal/spsc-bip-buffer,
#                           m-labs/rust-atomic_ring_buffer (eval)
# ===========================================================================

def _build_rust_track_b(train: list[dict[str, Any]], eval_: list[dict[str, Any]], errors: list[dict[str, str]]) -> None:
    # --- Train Repo 1: whitequark/rust-log_buffer (MIT) — circular ring buffer (6 tasks: 3 exec, 3 bugfix) ---
    repo1 = "whitequark/rust-log_buffer"
    lb_lib = read_repo_file("rust", repo1, "src/lib.rs")
    lb_cfg = {
        "entry": "src/main.rs",
        "rust_edition": "2021",
        "rust_lib_entry": "lib/lib.rs",
        "rust_lib_name": "log_buffer",
        "rust_lib_edition": "2018",
    }

    def lb_ws(main_rs: str) -> dict[str, str]:
        return {"lib/lib.rs": lb_lib, "src/main.rs": main_rs}

    # B-rs-01 (exec): Ring buffer wrap-around extract & extract_lines
    _safe_add(train, errors, "w34_b_rs_logbuf_01", lambda: build_exec_row(
        task_id="w34_b_rs_logbuf_01",
        split="train",
        track=TRACK_B_NAME,
        language="rust",
        oss_repo=repo1,
        oss_files=["src/lib.rs"],
        workspace_files=lb_ws("""use std::fmt::Write;
use log_buffer::LogBuffer;

fn main() {
    let mut dmesg = LogBuffer::new([0u8; 16]);
    let empty0 = dmesg.is_empty();
    write!(dmesg, "\\nfirst\\n").unwrap();
    write!(dmesg, "second\\n").unwrap();
    write!(dmesg, "third\\n").unwrap();
    let empty1 = dmesg.is_empty();
    let raw = dmesg.extract().replace('\\n', "|");
    let lines: Vec<String> = dmesg.extract_lines().map(|s| format!("\\"{}\\"", s)).collect();
    println!(
        "{{\\"empty_init\\":{},\\"empty_after\\":{},\\"extracted_pipes\\":\\"{}\\",\\"lines\\":[{}]}}",
        empty0, empty1, raw, lines.join(",")
    );
}
"""),
        run_config=lb_cfg,
        schema_description='JSON object with keys `empty_init` (bool), `empty_after` (bool), `extracted_pipes` (string), `lines` (list of strings).',
        subtopic="rs_ringbuf_log_wrap",
    ))

    # B-rs-02 (exec): Multi-byte UTF-8 overwrite recovery at wrap boundary
    _safe_add(train, errors, "w34_b_rs_logbuf_02", lambda: build_exec_row(
        task_id="w34_b_rs_logbuf_02",
        split="train",
        track=TRACK_B_NAME,
        language="rust",
        oss_repo=repo1,
        oss_files=["src/lib.rs"],
        workspace_files=lb_ws("""use std::fmt::Write;
use log_buffer::LogBuffer;

fn main() {
    // 8-byte buffer: "€" is 3 bytes (e2 82 ac), writing "€€€" (9 bytes) overwrites lead byte of first "€"
    let mut buf = LogBuffer::new([0u8; 8]);
    write!(buf, "€€€").unwrap();
    let s = buf.extract().to_string();
    let char_count = s.chars().count();
    let byte_len = s.len();
    buf.clear();
    let after_clear = buf.is_empty();
    println!(
        "{{\\"char_count\\":{},\\"byte_len\\":{},\\"valid_utf8\\":true,\\"after_clear_empty\\":{}}}",
        char_count, byte_len, after_clear
    );
}
"""),
        run_config=lb_cfg,
        schema_description='JSON object with keys `char_count` (int), `byte_len` (int), `valid_utf8` (bool), `after_clear_empty` (bool).',
        subtopic="rs_ringbuf_utf8_boundary",
    ))

    # B-rs-03 (exec): Repeated extract idempotence across multiple wrap cycles
    _safe_add(train, errors, "w34_b_rs_logbuf_03", lambda: build_exec_row(
        task_id="w34_b_rs_logbuf_03",
        split="train",
        track=TRACK_B_NAME,
        language="rust",
        oss_repo=repo1,
        oss_files=["src/lib.rs"],
        workspace_files=lb_ws("""use std::fmt::Write;
use log_buffer::LogBuffer;

fn main() {
    let mut buf = LogBuffer::new([0u8; 10]);
    write!(buf, "abcde").unwrap();
    let s1 = buf.extract().to_string();
    let s2 = buf.extract().to_string();
    write!(buf, "0123456789XY").unwrap();
    let s3 = buf.extract().to_string();
    println!(
        "{{\\"s1\\":\\"{}\\",\\"idempotent\\":{},\\"s3\\":\\"{}\\"}}",
        s1, s1 == s2, s3
    );
}
"""),
        run_config=lb_cfg,
        schema_description='JSON object with keys `s1` (string), `idempotent` (bool), `s3` (string).',
        subtopic="rs_ringbuf_extract_idempotence",
    ))

    # B-rs-04 (bugfix): Missing position reset to 0 in rotate() in lib.rs
    _safe_add(train, errors, "w34_b_rs_logbuf_04_bf", lambda: build_bugfix_row(
        task_id="w34_b_rs_logbuf_04_bf",
        split="train",
        track=TRACK_B_NAME,
        language="rust",
        oss_repo=repo1,
        oss_files=["src/lib.rs"],
        clean_workspace_files=lb_ws("""use std::fmt::Write;
use log_buffer::LogBuffer;

fn main() {
    let mut buf = LogBuffer::new([0u8; 10]);
    write!(buf, "hello").unwrap();
    assert_eq!(buf.extract(), "hello");
    assert_eq!(buf.extract(), "hello");
    write!(buf, "world!").unwrap();
    assert_eq!(buf.extract(), "elloworld!");
    println!("WAVE34_PASS");
}
"""),
        bug_file="lib/lib.rs",
        bug_old="    fn rotate(&mut self) {\n        self.buffer.as_mut().rotate_left(self.position);\n        self.position = 0;\n    }",
        bug_new="    fn rotate(&mut self) {\n        self.buffer.as_mut().rotate_left(self.position);\n    }",
        run_config=lb_cfg,
        subtopic="rs_ringbuf_rotate_reset_bugfix",
    ))

    # B-rs-05 (bugfix): UTF-8 leader check rejecting 3-byte sequences in lib.rs
    _safe_add(train, errors, "w34_b_rs_logbuf_05_bf", lambda: build_bugfix_row(
        task_id="w34_b_rs_logbuf_05_bf",
        split="train",
        track=TRACK_B_NAME,
        language="rust",
        oss_repo=repo1,
        oss_files=["src/lib.rs"],
        clean_workspace_files=lb_ws("""use std::fmt::Write;
use log_buffer::LogBuffer;

fn main() {
    let mut buf = LogBuffer::new([0u8; 8]);
    write!(buf, "€€€").unwrap();
    assert_eq!(buf.extract(), "€€");
    println!("WAVE34_PASS");
}
"""),
        bug_file="lib/lib.rs",
        bug_old="            byte & 0b11110000 == 0b11100000 ||",
        bug_new="            byte & 0b11110000 == 0b11110000 ||",
        run_config=lb_cfg,
        subtopic="rs_ringbuf_utf8_leader_bugfix",
    ))

    # B-rs-06 (bugfix): Sentinel byte in clear() set to 0x00 instead of 0xff in lib.rs
    _safe_add(train, errors, "w34_b_rs_logbuf_06_bf", lambda: build_bugfix_row(
        task_id="w34_b_rs_logbuf_06_bf",
        split="train",
        track=TRACK_B_NAME,
        language="rust",
        oss_repo=repo1,
        oss_files=["src/lib.rs"],
        clean_workspace_files=lb_ws("""use std::fmt::Write;
use log_buffer::LogBuffer;

fn main() {
    let mut buf = LogBuffer::new([0u8; 8]);
    assert!(buf.is_empty());
    write!(buf, "hi").unwrap();
    assert_eq!(buf.extract(), "hi");
    println!("WAVE34_PASS");
}
"""),
        bug_file="lib/lib.rs",
        bug_old="        for b in self.buffer.as_mut().iter_mut() {\n            // Any non-leading UTF-8 code unit would do, but 0xff looks like an obvious sentinel.\n            // Can't be 0x00 since that is a valid codepoint.\n            *b = 0xff;\n        }",
        bug_new="        for b in self.buffer.as_mut().iter_mut() {\n            // Any non-leading UTF-8 code unit would do, but 0xff looks like an obvious sentinel.\n            // Can't be 0x00 since that is a valid codepoint.\n            *b = 0x00;\n        }",
        run_config=lb_cfg,
        subtopic="rs_ringbuf_sentinel_bugfix",
    ))

    # --- Train Repo 2: reymom/rust-dag-executor (MIT) — Std-only DAG executor (5 tasks: 3 exec, 2 bugfix) ---
    repo2 = "reymom/rust-dag-executor"
    dag_files = {
        "lib/lib.rs": read_repo_file("rust", repo2, "src/lib.rs"),
        "lib/builder.rs": read_repo_file("rust", repo2, "src/builder.rs"),
        "lib/error.rs": read_repo_file("rust", repo2, "src/error.rs"),
        "lib/graph.rs": read_repo_file("rust", repo2, "src/graph.rs"),
        "lib/exec.rs": read_repo_file("rust", repo2, "src/exec.rs"),
        "lib/exec/common.rs": read_repo_file("rust", repo2, "src/exec/common.rs"),
        "lib/exec/observe.rs": read_repo_file("rust", repo2, "src/exec/observe.rs"),
        "lib/exec/parallel.rs": read_repo_file("rust", repo2, "src/exec/parallel.rs"),
        "lib/exec/sequential.rs": read_repo_file("rust", repo2, "src/exec/sequential.rs"),
        "lib/trace.rs": read_repo_file("rust", repo2, "src/trace.rs"),
    }
    dag_oss_files = [k.replace("lib/", "src/", 1) for k in sorted(dag_files.keys())]
    dag_cfg = {
        "entry": "src/main.rs",
        "rust_edition": "2024",
        "rust_lib_entry": "lib/lib.rs",
        "rust_lib_name": "dag_exec",
        "rust_lib_edition": "2024",
    }

    def dag_ws(main_rs: str) -> dict[str, str]:
        d = dict(dag_files)
        d["src/main.rs"] = main_rs
        return d

    # B-rs-07 (exec): Diamond DAG sequential vs bounded-parallel execution equality
    _safe_add(train, errors, "w34_b_rs_dagexec_07", lambda: build_exec_row(
        task_id="w34_b_rs_dagexec_07",
        split="train",
        track=TRACK_B_NAME,
        language="rust",
        oss_repo=repo2,
        oss_files=dag_oss_files,
        workspace_files=dag_ws("""use dag_exec::{DagBuilder, Executor, ExecutorConfig};

fn main() {
    let mut b = DagBuilder::<&str, i64, String>::new();
    b.add_source("x", 10).unwrap();
    b.add_source("y", 3).unwrap();
    b.add_task("sum", vec!["x", "y"], |deps| Ok(*deps[0] + *deps[1])).unwrap();
    b.add_task("prod", vec!["x", "y"], |deps| Ok(*deps[0] * *deps[1])).unwrap();
    b.add_task("final", vec!["sum", "prod"], |deps| Ok(*deps[0] * 100 + *deps[1])).unwrap();
    let dag = b.build().unwrap();
    let exec = Executor::new(ExecutorConfig { max_workers: 2, max_in_flight: 4, worker_queue_cap: 2 });
    let s = exec.run_sequential(&dag, ["final", "sum"]).unwrap();
    let p = exec.run_parallel(&dag, ["final", "sum"]).unwrap();
    println!(
        "{{\\"seq_final\\":{},\\"par_final\\":{},\\"sum\\":{},\\"equal\\":{}}}",
        *s["final"], *p["final"], *s["sum"], *s["final"] == *p["final"]
    );
}
"""),
        run_config=dag_cfg,
        schema_description='JSON object with keys `seq_final` (int), `par_final` (int), `sum` (int), `equal` (bool).',
        subtopic="rs_dag_seq_vs_parallel",
    ))

    # B-rs-08 (exec): Partial evaluation prunes unreachable branch (never executes unused task)
    _safe_add(train, errors, "w34_b_rs_dagexec_08", lambda: build_exec_row(
        task_id="w34_b_rs_dagexec_08",
        split="train",
        track=TRACK_B_NAME,
        language="rust",
        oss_repo=repo2,
        oss_files=dag_oss_files,
        workspace_files=dag_ws("""use std::sync::{Arc, atomic::{AtomicUsize, Ordering}};
use dag_exec::{DagBuilder, Executor, ExecutorConfig};

fn main() {
    let unused_runs = Arc::new(AtomicUsize::new(0));
    let used_runs = Arc::new(AtomicUsize::new(0));
    let u1 = unused_runs.clone();
    let u2 = used_runs.clone();
    let mut b = DagBuilder::<&str, i64, String>::new();
    b.add_source("seed", 7).unwrap();
    b.add_task("needed", vec!["seed"], move |d| {
        u2.fetch_add(1, Ordering::SeqCst);
        Ok(*d[0] * 6)
    }).unwrap();
    b.add_task("unused", vec!["seed"], move |d| {
        u1.fetch_add(1, Ordering::SeqCst);
        Ok(*d[0] * 999)
    }).unwrap();
    let dag = b.build().unwrap();
    let exec = Executor::new(ExecutorConfig { max_workers: 2, max_in_flight: 4, worker_queue_cap: 2 });
    let out = exec.run_parallel(&dag, ["needed"]).unwrap();
    println!(
        "{{\\"needed_val\\":{},\\"used_runs\\":{},\\"unused_runs\\":{}}}",
        *out["needed"],
        used_runs.load(Ordering::SeqCst),
        unused_runs.load(Ordering::SeqCst)
    );
}
"""),
        run_config=dag_cfg,
        schema_description='JSON object with keys `needed_val` (int), `used_runs` (int), `unused_runs` (int).',
        subtopic="rs_dag_partial_eval",
    ))

    # B-rs-09 (exec): DAG validation rejects cycle, duplicate key, missing dependency, empty graph
    _safe_add(train, errors, "w34_b_rs_dagexec_09", lambda: build_exec_row(
        task_id="w34_b_rs_dagexec_09",
        split="train",
        track=TRACK_B_NAME,
        language="rust",
        oss_repo=repo2,
        oss_files=dag_oss_files,
        workspace_files=dag_ws("""use dag_exec::{BuildError, DagBuilder, ExecError, Executor, ExecutorConfig};

fn main() {
    let empty_err = matches!(DagBuilder::<&str, i64, String>::new().build(), Err(BuildError::EmptyGraph));
    let mut b1 = DagBuilder::<&str, i64, String>::new();
    b1.add_source("a", 1).unwrap();
    let dup_err = matches!(b1.add_source("a", 2), Err(BuildError::DuplicateKey(_)));
    let mut b2 = DagBuilder::<&str, i64, String>::new();
    b2.add_task("t", vec!["ghost"], |_| Ok(0)).unwrap();
    let miss_err = matches!(b2.build(), Err(BuildError::MissingDependency { .. }));
    let mut b3 = DagBuilder::<&str, i64, String>::new();
    b3.add_task("p", vec!["q"], |_| Ok(1)).unwrap();
    b3.add_task("q", vec!["p"], |_| Ok(2)).unwrap();
    let cyc_dag = b3.build().unwrap();
    let exec = Executor::new(ExecutorConfig::default());
    let cyc_err = matches!(exec.run_sequential(&cyc_dag, ["p"]), Err(ExecError::Cycle { .. }));
    println!(
        "{{\\"empty_err\\":{},\\"dup_err\\":{},\\"miss_err\\":{},\\"cycle_err\\":{}}}",
        empty_err, dup_err, miss_err, cyc_err
    );
}
"""),
        run_config=dag_cfg,
        schema_description='JSON object with keys `empty_err` (bool), `dup_err` (bool), `miss_err` (bool), `cycle_err` (bool).',
        subtopic="rs_dag_validation_errors",
    ))

    # B-rs-10 (bugfix): DuplicateKey check missing in lib/builder.rs
    _safe_add(train, errors, "w34_b_rs_dagexec_10_bf", lambda: build_bugfix_row(
        task_id="w34_b_rs_dagexec_10_bf",
        split="train",
        track=TRACK_B_NAME,
        language="rust",
        oss_repo=repo2,
        oss_files=dag_oss_files,
        clean_workspace_files=dag_ws("""use dag_exec::{BuildError, DagBuilder};

fn main() {
    let mut b = DagBuilder::<&str, i64, String>::new();
    b.add_source("k", 1).unwrap();
    assert!(matches!(b.add_source("k", 2), Err(BuildError::DuplicateKey("k"))));
    println!("WAVE34_PASS");
}
"""),
        bug_file="lib/builder.rs",
        bug_old="        if self.index.contains_key(&key) {\n            return Err(BuildError::DuplicateKey(key));\n        }",
        bug_new="        if self.staging.len() == 999999 && self.index.contains_key(&key) {\n            return Err(BuildError::DuplicateKey(key));\n        }",
        run_config=dag_cfg,
        subtopic="rs_dag_dupkey_bugfix",
    ))

    # B-rs-11 (bugfix): EmptyGraph check missing in build() in lib/builder.rs
    _safe_add(train, errors, "w34_b_rs_dagexec_11_bf", lambda: build_bugfix_row(
        task_id="w34_b_rs_dagexec_11_bf",
        split="train",
        track=TRACK_B_NAME,
        language="rust",
        oss_repo=repo2,
        oss_files=dag_oss_files,
        clean_workspace_files=dag_ws("""use dag_exec::{BuildError, DagBuilder};

fn main() {
    let b = DagBuilder::<&str, i64, String>::new();
    assert!(matches!(b.build(), Err(BuildError::EmptyGraph)));
    let mut b2 = DagBuilder::<&str, i64, String>::new();
    b2.add_source("a", 42).unwrap();
    assert!(b2.build().is_ok());
    println!("WAVE34_PASS");
}
"""),
        bug_file="lib/builder.rs",
        bug_old="        if self.staging.is_empty() {\n            return Err(BuildError::EmptyGraph);\n        }",
        bug_new="        if self.staging.len() == 999999 {\n            return Err(BuildError::EmptyGraph);\n        }",
        run_config=dag_cfg,
        subtopic="rs_dag_empty_bugfix",
    ))

    # --- Eval Repo: m-labs/rust-atomic_ring_buffer (0BSD) — MPMC atomic ring buffer (2 tasks: 1 exec, 1 bugfix) ---
    repo3 = "m-labs/rust-atomic_ring_buffer"
    arb_lib = read_repo_file("rust", repo3, "src/lib.rs")
    arb_cfg = {
        "entry": "src/main.rs",
        "rust_edition": "2021",
        "rust_lib_entry": "lib/lib.rs",
        "rust_lib_name": "atomic_ring_buffer",
        "rust_lib_edition": "2018",
        "rust_lib_cfgs": ['feature="std"'],
    }

    def arb_ws(main_rs: str) -> dict[str, str]:
        return {"lib/lib.rs": arb_lib, "src/main.rs": main_rs}

    # B-rs-eval-01 (exec): Full/empty Exhausted backpressure & wrap-around modulo 2*cap
    _safe_add(eval_, errors, "w34_b_rs_atomicrb_eval_01", lambda: build_exec_row(
        task_id="w34_b_rs_atomicrb_eval_01",
        split="eval",
        track=TRACK_B_NAME,
        language="rust",
        oss_repo=repo3,
        oss_files=["src/lib.rs"],
        workspace_files=arb_ws("""use atomic_ring_buffer::{AtomicRingBuffer, Error};

fn main() {
    let rb = AtomicRingBuffer::new([0i32; 4]);
    let empty_err = rb.dequeue(|x| *x) == Err(Error::Exhausted);
    for v in [10, 20, 30, 40] {
        rb.enqueue(|slot| *slot = v).unwrap();
    }
    let full_err = rb.enqueue(|slot| *slot = 50) == Err(Error::Exhausted);
    let d1 = rb.dequeue(|x| *x).unwrap();
    let d2 = rb.dequeue(|x| *x).unwrap();
    rb.enqueue(|slot| *slot = 50).unwrap();
    rb.enqueue(|slot| *slot = 60).unwrap();
    let mut rest = Vec::new();
    while let Ok(v) = rb.dequeue(|x| *x) {
        rest.push(v);
    }
    println!(
        "{{\\"empty_exhausted\\":{},\\"full_exhausted\\":{},\\"first_two\\":[{},{}],\\"rest\\":{:?}}}",
        empty_err, full_err, d1, d2, rest
    );
}
"""),
        run_config=arb_cfg,
        schema_description='JSON object with keys `empty_exhausted` (bool), `full_exhausted` (bool), `first_two` (list of 2 ints), `rest` (list of 4 ints).',
        subtopic="rs_atomic_ringbuf_backpressure",
    ))

    # B-rs-eval-02 (bugfix): Modulo 2*capacity wrap-around check in enqueue() in lib.rs
    _safe_add(eval_, errors, "w34_b_rs_atomicrb_eval_02_bf", lambda: build_bugfix_row(
        task_id="w34_b_rs_atomicrb_eval_02_bf",
        split="eval",
        track=TRACK_B_NAME,
        language="rust",
        oss_repo=repo3,
        oss_files=["src/lib.rs"],
        clean_workspace_files=arb_ws("""use atomic_ring_buffer::{AtomicRingBuffer, Error};

fn main() {
    let rb = AtomicRingBuffer::new([0i32; 3]);
    for round in 0..5 {
        for i in 0..3 {
            rb.enqueue(|s| *s = round * 10 + i).unwrap();
        }
        assert_eq!(rb.enqueue(|s| *s = -1), Err(Error::Exhausted));
        for i in 0..3 {
            assert_eq!(rb.dequeue(|s| *s).unwrap(), round * 10 + i);
        }
        assert_eq!(rb.dequeue(|s| *s), Err(Error::Exhausted));
    }
    println!("WAVE34_PASS");
}
"""),
        bug_file="lib/lib.rs",
        bug_old="            let next_writer = (writer + 1) % (capacity * 2);",
        bug_new="            let next_writer = (writer + 1) % capacity;",
        run_config=arb_cfg,
        subtopic="rs_atomic_ringbuf_mod2cap_bugfix",
    ))


# ===========================================================================
# PYTHON (11 train + 3 eval): litements/litequeue, tomasbasham/ratelimit,
#                             peter-wangxu/persist-queue (eval)
# ===========================================================================

def _build_python_track_b(train: list[dict[str, Any]], eval_: list[dict[str, Any]], errors: list[dict[str, str]]) -> None:
    # --- Train Repo 1: mjpieters/aiolimiter (MIT) — asyncio leaky-bucket rate limiter (6 tasks: 3 exec, 3 bugfix) ---
    repo1 = "mjpieters/aiolimiter"
    al_lb = read_repo_file("python", repo1, "src/aiolimiter/leakybucket.py")

    def al_ws(driver_py: str) -> dict[str, str]:
        return {
            "aiolimiter/__init__.py": "from .leakybucket import AsyncLimiter\n__all__ = ('AsyncLimiter',)\n",
            "aiolimiter/leakybucket.py": al_lb,
            "driver.py": driver_py,
        }

    # B-py-01 (exec): AsyncLimiter deterministic virtual-loop burst, leak, and capacity checks
    _safe_add(train, errors, "w34_b_py_aiolimiter_01", lambda: build_exec_row(
        task_id="w34_b_py_aiolimiter_01",
        split="train",
        track=TRACK_B_NAME,
        language="python",
        oss_repo=repo1,
        oss_files=["src/aiolimiter/__init__.py", "src/aiolimiter/leakybucket.py"],
        workspace_files=al_ws("""import asyncio, json
from aiolimiter import AsyncLimiter

async def main():
    loop = asyncio.get_running_loop()
    now = [1000.0]
    orig_time = loop.time
    loop.time = lambda: now[0]
    try:
        lim = AsyncLimiter(max_rate=4, time_period=8)  # 0.5 tokens/sec
        c0 = lim.has_capacity(4)
        await lim.acquire(3)
        c1 = lim.has_capacity(2)
        c2 = lim.has_capacity(1)
        now[0] += 4.0  # leaks 2.0 -> level goes 3.0 -> 1.0
        c3 = lim.has_capacity(3)
        await lim.acquire(2)  # level -> 3.0
        level_end = round(lim._level, 4)
        print(json.dumps({
            "cap4_init": c0,
            "cap2_after_3": c1,
            "cap1_after_3": c2,
            "cap3_after_leak": c3,
            "level_end": level_end,
        }))
    finally:
        loop.time = orig_time

asyncio.run(main())
"""),
        run_config={"entry": "driver.py"},
        schema_description='JSON object with keys `cap4_init` (bool), `cap2_after_3` (bool), `cap1_after_3` (bool), `cap3_after_leak` (bool), `level_end` (float).',
        subtopic="py_aiolimiter_burst_leak",
    ))

    # B-py-02 (exec): AsyncLimiter rejects out-of-range acquire(amount) & preserves FIFO waiters
    _safe_add(train, errors, "w34_b_py_aiolimiter_02", lambda: build_exec_row(
        task_id="w34_b_py_aiolimiter_02",
        split="train",
        track=TRACK_B_NAME,
        language="python",
        oss_repo=repo1,
        oss_files=["src/aiolimiter/__init__.py", "src/aiolimiter/leakybucket.py"],
        workspace_files=al_ws("""import asyncio, json
from aiolimiter import AsyncLimiter

async def main():
    lim = AsyncLimiter(max_rate=2, time_period=0.04)
    too_big = False
    try:
        await lim.acquire(3)
    except ValueError:
        too_big = True
    neg_err = False
    try:
        await lim.acquire(-1)
    except ValueError:
        neg_err = True
    order = []
    async def worker(name):
        async with lim:
            order.append(name)
    await asyncio.gather(worker("a"), worker("b"), worker("c"))
    print(json.dumps({
        "too_big_rejected": too_big,
        "neg_rejected": neg_err,
        "completed_count": len(order),
        "completed_set": sorted(order),
    }))

asyncio.run(main())
"""),
        run_config={"entry": "driver.py"},
        schema_description='JSON object with keys `too_big_rejected` (bool), `neg_rejected` (bool), `completed_count` (int), `completed_set` (list of strings).',
        subtopic="py_aiolimiter_validation_gather",
    ))

    # B-py-03 (exec): AsyncLimiter priority ordering (smaller amount waiter wakes before larger)
    _safe_add(train, errors, "w34_b_py_aiolimiter_03", lambda: build_exec_row(
        task_id="w34_b_py_aiolimiter_03",
        split="train",
        track=TRACK_B_NAME,
        language="python",
        oss_repo=repo1,
        oss_files=["src/aiolimiter/__init__.py", "src/aiolimiter/leakybucket.py"],
        workspace_files=al_ws("""import asyncio, json
from aiolimiter import AsyncLimiter

async def main():
    lim = AsyncLimiter(max_rate=4, time_period=0.08)
    await lim.acquire(4)  # bucket full
    woke = []
    async def wait_for(tag, amt):
        await lim.acquire(amt)
        woke.append(tag)
    t_big = asyncio.create_task(wait_for("big3", 3))
    await asyncio.sleep(0)
    t_small = asyncio.create_task(wait_for("small1", 1))
    await asyncio.gather(t_big, t_small)
    print(json.dumps({"wake_order": woke, "small_first": woke[0] == "small1"}))

asyncio.run(main())
"""),
        run_config={"entry": "driver.py"},
        schema_description='JSON object with keys `wake_order` (list of 2 strings), `small_first` (bool).',
        subtopic="py_aiolimiter_heap_wakeup",
    ))

    # B-py-04 (bugfix): Leak decrement floor missing max(..., 0) in leakybucket.py
    _safe_add(train, errors, "w34_b_py_aiolimiter_04_bf", lambda: build_bugfix_row(
        task_id="w34_b_py_aiolimiter_04_bf",
        split="train",
        track=TRACK_B_NAME,
        language="python",
        oss_repo=repo1,
        oss_files=["src/aiolimiter/__init__.py", "src/aiolimiter/leakybucket.py"],
        clean_workspace_files=al_ws("""import asyncio, sys
from aiolimiter import AsyncLimiter

async def main():
    loop = asyncio.get_running_loop()
    now = [100.0]
    orig = loop.time
    loop.time = lambda: now[0]
    try:
        lim = AsyncLimiter(max_rate=2, time_period=2)
        await lim.acquire(2)
        now[0] += 100.0
        assert lim.has_capacity(2)
        if lim._level < 0:
            print(f"Level went negative: {lim._level}", file=sys.stderr)
            sys.exit(1)
        await lim.acquire(2)
        if lim.has_capacity(1):
            print("Over-acquired due to negative level!", file=sys.stderr)
            sys.exit(1)
        print("WAVE34_PASS")
    finally:
        loop.time = orig

asyncio.run(main())
"""),
        bug_file="aiolimiter/leakybucket.py",
        bug_old="            self._level = max(self._level - decrement, 0)",
        bug_new="            self._level = self._level - decrement",
        run_config={"entry": "driver.py"},
        subtopic="py_aiolimiter_floor_bugfix",
    ))

    # B-py-05 (bugfix): has_capacity boundary check (< vs <=) in leakybucket.py
    _safe_add(train, errors, "w34_b_py_aiolimiter_05_bf", lambda: build_bugfix_row(
        task_id="w34_b_py_aiolimiter_05_bf",
        split="train",
        track=TRACK_B_NAME,
        language="python",
        oss_repo=repo1,
        oss_files=["src/aiolimiter/__init__.py", "src/aiolimiter/leakybucket.py"],
        clean_workspace_files=al_ws("""import asyncio, sys
from aiolimiter import AsyncLimiter

async def main():
    lim = AsyncLimiter(max_rate=3, time_period=10)
    if not lim.has_capacity(3):
        print("has_capacity(max_rate) must be True on fresh limiter", file=sys.stderr)
        sys.exit(1)
    await lim.acquire(2)
    if not lim.has_capacity(1) or lim.has_capacity(2):
        print("boundary capacity check failed", file=sys.stderr)
        sys.exit(1)
    print("WAVE34_PASS")

asyncio.run(main())
"""),
        bug_file="aiolimiter/leakybucket.py",
        bug_old="        return self._level + amount <= self.max_rate",
        bug_new="        return self._level + amount < self.max_rate",
        run_config={"entry": "driver.py"},
        subtopic="py_aiolimiter_capacity_bugfix",
    ))

    # B-py-06 (bugfix): acquire() missing upper-bound validation (> max_rate) in leakybucket.py
    _safe_add(train, errors, "w34_b_py_aiolimiter_06_bf", lambda: build_bugfix_row(
        task_id="w34_b_py_aiolimiter_06_bf",
        split="train",
        track=TRACK_B_NAME,
        language="python",
        oss_repo=repo1,
        oss_files=["src/aiolimiter/__init__.py", "src/aiolimiter/leakybucket.py"],
        clean_workspace_files=al_ws("""import asyncio, sys
from aiolimiter import AsyncLimiter

async def main():
    lim = AsyncLimiter(max_rate=2, time_period=1)
    try:
        await asyncio.wait_for(lim.acquire(5), timeout=0.1)
        print("Expected ValueError for amount > max_rate", file=sys.stderr)
        sys.exit(1)
    except ValueError:
        pass
    print("WAVE34_PASS")

asyncio.run(main())
"""),
        bug_file="aiolimiter/leakybucket.py",
        bug_old="        if not 0 <= amount <= self.max_rate:\n            raise ValueError(",
        bug_new="        if amount < 0:\n            raise ValueError(",
        run_config={"entry": "driver.py"},
        subtopic="py_aiolimiter_bounds_bugfix",
    ))

    # --- Train Repo 2: tomasbasham/ratelimit (MIT) — deterministic clock rate limiter (5 tasks: 3 exec, 2 bugfix) ---
    repo2 = "tomasbasham/ratelimit"
    rl_init = read_repo_file("python", repo2, "ratelimit/__init__.py")
    rl_dec = read_repo_file("python", repo2, "ratelimit/decorators.py")
    rl_exc = read_repo_file("python", repo2, "ratelimit/exception.py")
    rl_utl = read_repo_file("python", repo2, "ratelimit/utils.py")

    def rl_ws(driver_py: str) -> dict[str, str]:
        return {
            "ratelimit/__init__.py": rl_init,
            "ratelimit/decorators.py": rl_dec,
            "ratelimit/exception.py": rl_exc,
            "ratelimit/utils.py": rl_utl,
            "driver.py": driver_py,
        }

    # B-py-07 (exec): Deterministic fake clock window accounting & reset
    _safe_add(train, errors, "w34_b_py_ratelimit_07", lambda: build_exec_row(
        task_id="w34_b_py_ratelimit_07",
        split="train",
        track=TRACK_B_NAME,
        language="python",
        oss_repo=repo2,
        oss_files=["ratelimit/__init__.py", "ratelimit/decorators.py", "ratelimit/exception.py", "ratelimit/utils.py"],
        workspace_files=rl_ws("""import json
from ratelimit import RateLimitException, limits

t = [100.0]
def clock():
    return t[0]

@limits(calls=3, period=10, clock=clock)
def op(x):
    return x * 2

events = []
for step, (ts, arg) in enumerate([(100.0, 1), (102.0, 2), (104.0, 3), (106.0, 4), (110.0, 5), (111.0, 6)]):
    t[0] = ts
    try:
        events.append({"ok": True, "val": op(arg), "rem": 0.0})
    except RateLimitException as e:
        events.append({"ok": False, "val": -1, "rem": round(e.period_remaining, 2)})
print(json.dumps({"events": events, "allowed": sum(1 for e in events if e["ok"])}))
"""),
        run_config={"entry": "driver.py"},
        schema_description='JSON object with keys `events` (list of dicts with `ok`, `val`, `rem`), `allowed` (int).',
        subtopic="py_ratelimit_fake_clock",
    ))

    # B-py-08 (exec): raise_on_limit=False soft-drop mode + multi-window schedule
    _safe_add(train, errors, "w34_b_py_ratelimit_08", lambda: build_exec_row(
        task_id="w34_b_py_ratelimit_08",
        split="train",
        track=TRACK_B_NAME,
        language="python",
        oss_repo=repo2,
        oss_files=["ratelimit/__init__.py", "ratelimit/decorators.py", "ratelimit/exception.py", "ratelimit/utils.py"],
        workspace_files=rl_ws("""import json
from ratelimit import limits

t = [0.0]
@limits(calls=2, period=5, clock=lambda: t[0], raise_on_limit=False)
def work(k):
    return f"ok:{k}"

out = []
for ts, k in [(0.0, "a"), (1.0, "b"), (2.0, "c"), (4.9, "d"), (5.0, "e"), (5.1, "f"), (5.2, "g")]:
    t[0] = ts
    out.append(work(k))
print(json.dumps({"results": out, "dropped": sum(1 for x in out if x is None)}))
"""),
        run_config={"entry": "driver.py"},
        schema_description='JSON object with keys `results` (list of strings or nulls), `dropped` (int).',
        subtopic="py_ratelimit_soft_drop",
    ))

    # B-py-09 (exec): Asyncio coroutines sharing deterministic virtual-clock rate limiter
    _safe_add(train, errors, "w34_b_py_ratelimit_09", lambda: build_exec_row(
        task_id="w34_b_py_ratelimit_09",
        split="train",
        track=TRACK_B_NAME,
        language="python",
        oss_repo=repo2,
        oss_files=["ratelimit/__init__.py", "ratelimit/decorators.py", "ratelimit/exception.py", "ratelimit/utils.py"],
        workspace_files=rl_ws("""import asyncio, json
from ratelimit import RateLimitException, limits

t = [0.0]
@limits(calls=2, period=4, clock=lambda: t[0])
def ticket(name):
    return f"{name}@{int(t[0])}"

async def run():
    log = []
    for name, ts in [("w1", 0.0), ("w2", 1.0), ("w3", 2.0), ("w4", 4.0), ("w5", 4.5), ("w6", 5.0)]:
        t[0] = ts
        await asyncio.sleep(0)
        try:
            log.append(ticket(name))
        except RateLimitException as exc:
            log.append(f"DENY:{name}:{int(exc.period_remaining)}")
    print(json.dumps({"log": log, "denied": sum(1 for s in log if s.startswith("DENY:"))}))

asyncio.run(run())
"""),
        run_config={"entry": "driver.py"},
        schema_description='JSON object with keys `log` (list of strings), `denied` (int).',
        subtopic="py_ratelimit_asyncio_schedule",
    ))

    # B-py-10 (bugfix): Window reset missing num_calls = 0 in ratelimit/decorators.py
    _safe_add(train, errors, "w34_b_py_ratelimit_10_bf", lambda: build_bugfix_row(
        task_id="w34_b_py_ratelimit_10_bf",
        split="train",
        track=TRACK_B_NAME,
        language="python",
        oss_repo=repo2,
        oss_files=["ratelimit/__init__.py", "ratelimit/decorators.py", "ratelimit/exception.py", "ratelimit/utils.py"],
        clean_workspace_files=rl_ws("""import sys
from ratelimit import RateLimitException, limits

t = [0.0]
@limits(calls=2, period=5, clock=lambda: t[0])
def ping():
    return "pong"

assert ping() == "pong"
assert ping() == "pong"
t[0] = 5.0
try:
    assert ping() == "pong"
    assert ping() == "pong"
except RateLimitException:
    print("Window did not reset at t=5.0", file=sys.stderr)
    sys.exit(1)
print("WAVE34_PASS")
"""),
        bug_file="ratelimit/decorators.py",
        bug_old="                if period_remaining <= 0:\n                    self.num_calls = 0\n                    self.last_reset = self.clock()",
        bug_new="                if period_remaining <= 0:\n                    self.last_reset = self.clock()",
        run_config={"entry": "driver.py"},
        subtopic="py_ratelimit_reset_bugfix",
    ))

    # B-py-11 (bugfix): Off-by-one max calls check (> vs >=) in ratelimit/decorators.py
    _safe_add(train, errors, "w34_b_py_ratelimit_11_bf", lambda: build_bugfix_row(
        task_id="w34_b_py_ratelimit_11_bf",
        split="train",
        track=TRACK_B_NAME,
        language="python",
        oss_repo=repo2,
        oss_files=["ratelimit/__init__.py", "ratelimit/decorators.py", "ratelimit/exception.py", "ratelimit/utils.py"],
        clean_workspace_files=rl_ws("""import sys
from ratelimit import RateLimitException, limits

t = [0.0]
@limits(calls=3, period=10, clock=lambda: t[0])
def ping(i):
    return i

got = [ping(1), ping(2), ping(3)]
assert got == [1, 2, 3]
try:
    ping(4)
    print("4th call should have raised RateLimitException", file=sys.stderr)
    sys.exit(1)
except RateLimitException:
    pass
print("WAVE34_PASS")
"""),
        bug_file="ratelimit/decorators.py",
        bug_old="                if self.num_calls > self.clamped_calls:",
        bug_new="                if self.num_calls >= self.clamped_calls:",
        run_config={"entry": "driver.py"},
        subtopic="py_ratelimit_offbyone_bugfix",
    ))

    # --- Eval Repo: peter-wangxu/persist-queue (BSD-3-Clause) — SQLite persistent queues (3 tasks: 2 exec, 1 bugfix) ---
    repo3 = "peter-wangxu/persist-queue"
    pq_exc = read_repo_file("python", repo3, "persistqueue/exceptions.py")
    pq_base = read_repo_file("python", repo3, "persistqueue/sqlbase.py")
    pq_sql = read_repo_file("python", repo3, "persistqueue/sqlqueue.py")
    pq_ser = read_repo_file("python", repo3, "persistqueue/serializers/json.py")
    pq_pkl = read_repo_file("python", repo3, "persistqueue/serializers/pickle.py")

    def pq_ws(driver_py: str) -> dict[str, str]:
        return {
            "persistqueue/__init__.py": "from .sqlqueue import SQLiteQueue, FILOSQLiteQueue, UniqueQ\nfrom .exceptions import Empty\n",
            "persistqueue/exceptions.py": pq_exc,
            "persistqueue/sqlbase.py": pq_base,
            "persistqueue/sqlqueue.py": pq_sql,
            "persistqueue/serializers/__init__.py": "",
            "persistqueue/serializers/json.py": pq_ser,
            "persistqueue/serializers/pickle.py": pq_pkl,
            "driver.py": driver_py,
        }

    # B-py-eval-01 (exec): FIFO vs FILO vs UniqueQ persistent SQLite queues
    _safe_add(eval_, errors, "w34_b_py_persistq_eval_01", lambda: build_exec_row(
        task_id="w34_b_py_persistq_eval_01",
        split="eval",
        track=TRACK_B_NAME,
        language="python",
        oss_repo=repo3,
        oss_files=["persistqueue/exceptions.py", "persistqueue/sqlbase.py", "persistqueue/sqlqueue.py", "persistqueue/serializers/json.py"],
        workspace_files=pq_ws("""import json
from persistqueue.sqlqueue import FILOSQLiteQueue, SQLiteQueue, UniqueQ
from persistqueue.serializers import json as pq_json

fq = SQLiteQueue("fifo_dir", auto_commit=True, serializer=pq_json)
for x in ["a", "b", "c"]:
    fq.put(x)
fifo_out = [fq.get(block=False), fq.get(block=False), fq.get(block=False)]

lq = FILOSQLiteQueue("filo_dir", auto_commit=True, serializer=pq_json)
for x in [10, 20, 30]:
    lq.put(x)
filo_out = [lq.get(block=False), lq.get(block=False), lq.get(block=False)]

uq = UniqueQ("uniq_dir", auto_commit=True, serializer=pq_json)
r1 = uq.put({"k": 1})
r2 = uq.put({"k": 1})
r3 = uq.put({"k": 2})
uniq_len = uq.qsize()
print(json.dumps({
    "fifo_out": fifo_out,
    "filo_out": filo_out,
    "dup_ignored": r2 is None and r1 is not None and r3 is not None,
    "uniq_len": uniq_len,
}))
"""),
        run_config={"entry": "driver.py"},
        schema_description='JSON object with keys `fifo_out` (list of strings), `filo_out` (list of ints), `dup_ignored` (bool), `uniq_len` (int).',
        subtopic="py_persistqueue_fifo_filo_unique",
    ))

    # B-py-eval-02 (exec): Manual task_done() commit vs crash-reopen persistence recovery
    _safe_add(eval_, errors, "w34_b_py_persistq_eval_02", lambda: build_exec_row(
        task_id="w34_b_py_persistq_eval_02",
        split="eval",
        track=TRACK_B_NAME,
        language="python",
        oss_repo=repo3,
        oss_files=["persistqueue/exceptions.py", "persistqueue/sqlbase.py", "persistqueue/sqlqueue.py", "persistqueue/serializers/json.py"],
        workspace_files=pq_ws("""import json
from persistqueue.sqlqueue import SQLiteQueue
from persistqueue.serializers import json as pq_json

q1 = SQLiteQueue("manual_dir", auto_commit=False, serializer=pq_json)
for x in ["m1", "m2", "m3"]:
    q1.put(x)
g1 = q1.get(block=False)
q1.task_done()  # commits m1 deletion
g2 = q1.get(block=False)
# Do NOT call task_done() for m2 -> simulate crash & reopen!
del q1
q2 = SQLiteQueue("manual_dir", auto_commit=False, serializer=pq_json)
recovered = [q2.get(block=False), q2.get(block=False)]
q2.task_done()
print(json.dumps({
    "committed_first": g1,
    "uncommitted_second": g2,
    "recovered_after_reopen": recovered,
    "remaining_size": q2.qsize(),
}))
"""),
        run_config={"entry": "driver.py"},
        schema_description='JSON object with keys `committed_first` (string), `uncommitted_second` (string), `recovered_after_reopen` (list of strings), `remaining_size` (int).',
        subtopic="py_persistqueue_manual_commit_reopen",
    ))

    # B-py-eval-03 (bugfix): FILOSQLiteQueue ordering ASC instead of DESC in sqlqueue.py
    _safe_add(eval_, errors, "w34_b_py_persistq_eval_03_bf", lambda: build_bugfix_row(
        task_id="w34_b_py_persistq_eval_03_bf",
        split="eval",
        track=TRACK_B_NAME,
        language="python",
        oss_repo=repo3,
        oss_files=["persistqueue/exceptions.py", "persistqueue/sqlbase.py", "persistqueue/sqlqueue.py", "persistqueue/serializers/json.py"],
        clean_workspace_files=pq_ws("""import sys
from persistqueue.sqlqueue import FILOSQLiteQueue
from persistqueue.serializers import json as pq_json

q = FILOSQLiteQueue("bf_filo", auto_commit=True, serializer=pq_json)
for v in [1, 2, 3]:
    q.put(v)
got = [q.get(block=False), q.get(block=False), q.get(block=False)]
if got != [3, 2, 1]:
    print(f"Expected FILO [3, 2, 1], got {got}", file=sys.stderr)
    sys.exit(1)
print("WAVE34_PASS")
"""),
        bug_file="persistqueue/sqlqueue.py",
        bug_old="        'ORDER BY {key_column} DESC LIMIT 1'",
        bug_new="        'ORDER BY {key_column} ASC LIMIT 1'",
        run_config={"entry": "driver.py"},
        subtopic="py_persistqueue_filo_order_bugfix",
    ))


# ===========================================================================
# C++ (10 train + 2 eval): mtrebi/thread-pool, jnk0le/Ring-Buffer,
#                          craflin/LockFreeQueue (eval)
# ===========================================================================

def _build_cpp_track_b(train: list[dict[str, Any]], eval_: list[dict[str, Any]], errors: list[dict[str, str]]) -> None:
    # --- Train Repo 1: mtrebi/thread-pool (MIT) — SafeQueue + ThreadPool (5 tasks: 3 exec, 2 bugfix) ---
    repo1 = "mtrebi/thread-pool"
    sq_h = read_repo_file("cpp", repo1, "include/SafeQueue.h")
    tp_h = read_repo_file("cpp", repo1, "include/ThreadPool.h")

    def tp_ws(main_cpp: str) -> dict[str, str]:
        return {"include/SafeQueue.h": sq_h, "include/ThreadPool.h": tp_h, "main.cpp": main_cpp}

    tp_cfg = {"cpp_sources": ["main.cpp"], "cpp_include_dirs": ["include"], "entry": "main.cpp"}

    # B-cpp-01 (exec): Deterministic parallel map-reduce via ThreadPool futures
    _safe_add(train, errors, "w34_b_cpp_tpool_01", lambda: build_exec_row(
        task_id="w34_b_cpp_tpool_01",
        split="train",
        track=TRACK_B_NAME,
        language="cpp",
        oss_repo=repo1,
        oss_files=["include/SafeQueue.h", "include/ThreadPool.h"],
        workspace_files=tp_ws(r"""#include <chrono>
#include <future>
#include <iostream>
#include <thread>
#include <vector>
#include "ThreadPool.h"

int main() {
    ThreadPool pool(1);
    std::vector<std::future<int>> futs;
    for (int i = 1; i <= 8; ++i) {
        futs.push_back(pool.submit([](int x) { return x * x + 1; }, i));
    }
    pool.init();
    int sum = 0;
    std::cout << "{\"results\":[";
    for (size_t i = 0; i < futs.size(); ++i) {
        int v = futs[i].get();
        sum += v;
        if (i) std::cout << ",";
        std::cout << v;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(25));
    pool.shutdown();
    std::cout << "],\"sum\":" << sum << "}\n";
    return 0;
}
"""),
        run_config=tp_cfg,
        schema_description='JSON object with keys `results` (list of 8 ints), `sum` (int).',
        subtopic="cpp_threadpool_futures",
    ))

    # B-cpp-02 (exec): SafeQueue FIFO ordering + empty dequeue semantics
    _safe_add(train, errors, "w34_b_cpp_tpool_02", lambda: build_exec_row(
        task_id="w34_b_cpp_tpool_02",
        split="train",
        track=TRACK_B_NAME,
        language="cpp",
        oss_repo=repo1,
        oss_files=["include/SafeQueue.h"],
        workspace_files={
            "include/SafeQueue.h": sq_h,
            "main.cpp": r"""#include <iostream>
#include <vector>
#include "SafeQueue.h"

int main() {
    SafeQueue<int> q;
    int out = -1;
    bool emptyDeq = q.dequeue(out);
    for (int v : {11, 22, 33, 44}) {
        int tmp = v;
        q.enqueue(tmp);
    }
    int sz = q.size();
    std::vector<int> popped;
    while (q.dequeue(out)) popped.push_back(out);
    std::cout << "{\"empty_deq\":" << (emptyDeq ? "true" : "false")
              << ",\"peak_size\":" << sz << ",\"popped\":[";
    for (size_t i = 0; i < popped.size(); ++i) {
        if (i) std::cout << ",";
        std::cout << popped[i];
    }
    std::cout << "],\"final_empty\":" << (q.empty() ? "true" : "false") << "}\n";
    return 0;
}
""",
        },
        run_config=tp_cfg,
        schema_description='JSON object with keys `empty_deq` (bool), `peak_size` (int), `popped` (list of ints), `final_empty` (bool).',
        subtopic="cpp_safequeue_fifo",
    ))

    # B-cpp-03 (exec): Two-stage deterministic DAG pipeline using ThreadPool futures
    _safe_add(train, errors, "w34_b_cpp_tpool_03", lambda: build_exec_row(
        task_id="w34_b_cpp_tpool_03",
        split="train",
        track=TRACK_B_NAME,
        language="cpp",
        oss_repo=repo1,
        oss_files=["include/SafeQueue.h", "include/ThreadPool.h"],
        workspace_files=tp_ws(r"""#include <chrono>
#include <future>
#include <iostream>
#include <thread>
#include "ThreadPool.h"

int main() {
    ThreadPool pool(1);
    auto a = pool.submit([](int x) { return x * 3; }, 7);
    auto b = pool.submit([](int x) { return x + 5; }, 11);
    pool.init();
    int va = a.get();
    int vb = b.get();
    std::this_thread::sleep_for(std::chrono::milliseconds(25));
    auto c = pool.submit([](int x, int y) { return x * y - 10; }, va, vb);
    int vc = c.get();
    std::this_thread::sleep_for(std::chrono::milliseconds(25));
    pool.shutdown();
    std::cout << "{\"a\":" << va << ",\"b\":" << vb << ",\"c\":" << vc << "}\n";
    return 0;
}
"""),
        run_config=tp_cfg,
        schema_description='JSON object with keys `a` (int), `b` (int), `c` (int).',
        subtopic="cpp_threadpool_dag",
    ))

    # B-cpp-04 (bugfix): SafeQueue dequeue missing pop() in SafeQueue.h
    _safe_add(train, errors, "w34_b_cpp_tpool_04_bf", lambda: build_bugfix_row(
        task_id="w34_b_cpp_tpool_04_bf",
        split="train",
        track=TRACK_B_NAME,
        language="cpp",
        oss_repo=repo1,
        oss_files=["include/SafeQueue.h"],
        clean_workspace_files={
            "include/SafeQueue.h": sq_h,
            "main.cpp": r"""#include <iostream>
#include "SafeQueue.h"

int main() {
    SafeQueue<int> q;
    int a = 1, b = 2, out = 0;
    q.enqueue(a);
    q.enqueue(b);
    if (!q.dequeue(out) || out != 1) { std::cerr << "first wrong\n"; return 1; }
    if (!q.dequeue(out) || out != 2) { std::cerr << "second wrong: " << out << "\n"; return 1; }
    if (!q.empty()) { std::cerr << "not empty\n"; return 1; }
    std::cout << "WAVE34_PASS\n";
    return 0;
}
""",
        },
        bug_file="include/SafeQueue.h",
        bug_old="    t = std::move(m_queue.front());\n    \n    m_queue.pop();\n    return true;",
        bug_new="    t = std::move(m_queue.front());\n    \n    return true;",
        run_config=tp_cfg,
        subtopic="cpp_safequeue_pop_bugfix",
    ))

    # B-cpp-05 (bugfix): ThreadPool submit missing notify_one() wakeup in ThreadPool.h
    _safe_add(train, errors, "w34_b_cpp_tpool_05_bf", lambda: build_bugfix_row(
        task_id="w34_b_cpp_tpool_05_bf",
        split="train",
        track=TRACK_B_NAME,
        language="cpp",
        oss_repo=repo1,
        oss_files=["include/SafeQueue.h", "include/ThreadPool.h"],
        clean_workspace_files=tp_ws(r"""#include <chrono>
#include <future>
#include <iostream>
#include <thread>
#include "ThreadPool.h"

int main() {
    ThreadPool pool(1);
    pool.init();
    std::this_thread::sleep_for(std::chrono::milliseconds(30));
    auto f = pool.submit([](int x) { return x + 41; }, 1);
    if (f.wait_for(std::chrono::milliseconds(400)) != std::future_status::ready) {
        std::cerr << "Worker was never notified!\n";
        pool.shutdown();
        return 1;
    }
    int v = f.get();
    std::this_thread::sleep_for(std::chrono::milliseconds(25));
    pool.shutdown();
    if (v != 42) return 1;
    std::cout << "WAVE34_PASS\n";
    return 0;
}
"""),
        bug_file="include/ThreadPool.h",
        bug_old="    // Wake up one thread if its waiting\n    m_conditional_lock.notify_one();",
        bug_new="    // Wake up one thread if its waiting\n    (void)m_conditional_lock;",
        run_config=tp_cfg,
        subtopic="cpp_threadpool_notify_bugfix",
    ))

    # --- Train Repo 2: jnk0le/Ring-Buffer (MIT) — SPSC lock-free ring buffer (5 tasks: 2 exec, 3 bugfix) ---
    repo2 = "jnk0le/Ring-Buffer"
    rb_hpp = read_repo_file("cpp", repo2, "ringbuffer.hpp")
    rb_cfg = {"cpp_sources": ["main.cpp"], "cpp_include_dirs": ["."], "entry": "main.cpp"}

    # B-cpp-06 (exec): SPSC Ringbuffer fill/backpressure, peek, wrap-around, batch remove
    _safe_add(train, errors, "w34_b_cpp_ringbuf_06", lambda: build_exec_row(
        task_id="w34_b_cpp_ringbuf_06",
        split="train",
        track=TRACK_B_NAME,
        language="cpp",
        oss_repo=repo2,
        oss_files=["ringbuffer.hpp"],
        workspace_files={
            "ringbuffer.hpp": rb_hpp,
            "main.cpp": r"""#include <iostream>
#include "ringbuffer.hpp"

int main() {
    jnk0le::Ringbuffer<int, 4> rb;
    bool i1 = rb.insert(10), i2 = rb.insert(20), i3 = rb.insert(30), i4 = rb.insert(40);
    bool overflow = rb.insert(50);
    int pk = *rb.peek();
    int r1 = 0, r2 = 0;
    rb.remove(r1);
    rb.remove(r2);
    rb.insert(50);
    rb.insert(60);
    int rem_avail = (int)rb.readAvailable();
    int arr[4];
    size_t n = rb.readBuff(arr, 4);
    std::cout << "{\"all_four\":" << ((i1&&i2&&i3&&i4)?"true":"false")
              << ",\"overflow_rejected\":" << (!overflow?"true":"false")
              << ",\"peek\":" << pk
              << ",\"first_two\":[" << r1 << "," << r2 << "]"
              << ",\"avail_after_wrap\":" << rem_avail
              << ",\"wrapped_vals\":[" << arr[0] << "," << arr[1] << "," << arr[2] << "," << arr[3] << "]"
              << ",\"read_cnt\":" << n << ",\"empty_end\":" << (rb.isEmpty()?"true":"false") << "}\n";
    return 0;
}
""",
        },
        run_config=rb_cfg,
        schema_description='JSON object with keys `all_four` (bool), `overflow_rejected` (bool), `peek` (int), `first_two` (list of 2 ints), `avail_after_wrap` (int), `wrapped_vals` (list of 4 ints), `read_cnt` (int), `empty_end` (bool).',
        subtopic="cpp_spsc_ringbuf_wrap",
    ))

    # B-cpp-07 (exec): SPSC Ringbuffer batch writeBuff/readBuff & partial drop remove(cnt)
    _safe_add(train, errors, "w34_b_cpp_ringbuf_07", lambda: build_exec_row(
        task_id="w34_b_cpp_ringbuf_07",
        split="train",
        track=TRACK_B_NAME,
        language="cpp",
        oss_repo=repo2,
        oss_files=["ringbuffer.hpp"],
        workspace_files={
            "ringbuffer.hpp": rb_hpp,
            "main.cpp": r"""#include <iostream>
#include "ringbuffer.hpp"

int main() {
    jnk0le::Ringbuffer<int, 8> rb;
    int src[10] = {1,2,3,4,5,6,7,8,9,10};
    size_t written = rb.writeBuff(src, 10);
    size_t dropped = rb.remove(3);
    int more[2] = {90, 91};
    size_t w2 = rb.writeBuff(more, 2);
    int out[8];
    size_t rd = rb.readBuff(out, 8);
    std::cout << "{\"written\":" << written << ",\"dropped\":" << dropped
              << ",\"w2\":" << w2 << ",\"read_count\":" << rd << ",\"vals\":[";
    for (size_t i = 0; i < rd; ++i) {
        if (i) std::cout << ",";
        std::cout << out[i];
    }
    std::cout << "]}\n";
    return 0;
}
""",
        },
        run_config=rb_cfg,
        schema_description='JSON object with keys `written` (int), `dropped` (int), `w2` (int), `read_count` (int), `vals` (list of ints).',
        subtopic="cpp_spsc_ringbuf_batch",
    ))

    # B-cpp-08 (bugfix): writeAvailable() formula defect in ringbuffer.hpp
    _safe_add(train, errors, "w34_b_cpp_ringbuf_08_bf", lambda: build_bugfix_row(
        task_id="w34_b_cpp_ringbuf_08_bf",
        split="train",
        track=TRACK_B_NAME,
        language="cpp",
        oss_repo=repo2,
        oss_files=["ringbuffer.hpp"],
        clean_workspace_files={
            "ringbuffer.hpp": rb_hpp,
            "main.cpp": r"""#include <iostream>
#include "ringbuffer.hpp"

int main() {
    jnk0le::Ringbuffer<int, 4> rb;
    if (rb.writeAvailable() != 4 || rb.isFull()) { std::cerr << "init wrong\n"; return 1; }
    rb.insert(1); rb.insert(2);
    if (rb.writeAvailable() != 2) { std::cerr << "mid wrong: " << rb.writeAvailable() << "\n"; return 1; }
    rb.insert(3); rb.insert(4);
    if (!rb.isFull() || rb.writeAvailable() != 0) { std::cerr << "full wrong\n"; return 1; }
    std::cout << "WAVE34_PASS\n";
    return 0;
}
""",
        },
        bug_file="ringbuffer.hpp",
        bug_old="\t\tindex_t writeAvailable(void) const {\n\t\t\treturn buffer_size - (head.load(std::memory_order_relaxed) - tail.load(index_acquire_barrier));\n\t\t}",
        bug_new="\t\tindex_t writeAvailable(void) const {\n\t\t\treturn head.load(std::memory_order_relaxed) - tail.load(index_acquire_barrier);\n\t\t}",
        run_config=rb_cfg,
        subtopic="cpp_ringbuf_writeavail_bugfix",
    ))

    # B-cpp-09 (bugfix): remove(cnt) clamp check inverted in ringbuffer.hpp
    _safe_add(train, errors, "w34_b_cpp_ringbuf_09_bf", lambda: build_bugfix_row(
        task_id="w34_b_cpp_ringbuf_09_bf",
        split="train",
        track=TRACK_B_NAME,
        language="cpp",
        oss_repo=repo2,
        oss_files=["ringbuffer.hpp"],
        clean_workspace_files={
            "ringbuffer.hpp": rb_hpp,
            "main.cpp": r"""#include <iostream>
#include "ringbuffer.hpp"

int main() {
    jnk0le::Ringbuffer<int, 8> rb;
    rb.insert(10); rb.insert(20); rb.insert(30);
    size_t r1 = rb.remove(2);
    int v = 0;
    bool ok = rb.remove(v);
    if (r1 != 2 || !ok || v != 30) {
        std::cerr << "mismatch: r1=" << r1 << " ok=" << ok << " v=" << v << "\n";
        return 1;
    }
    std::cout << "WAVE34_PASS\n";
    return 0;
}
""",
        },
        bug_file="ringbuffer.hpp",
        bug_old="\t\t\tcnt = (cnt > avail) ? avail : cnt;",
        bug_new="\t\t\tcnt = (cnt < avail) ? avail : cnt;",
        run_config=rb_cfg,
        subtopic="cpp_ringbuf_remove_clamp_bugfix",
    ))

    # B-cpp-10 (bugfix): insert() full check off-by-one in ringbuffer.hpp
    _safe_add(train, errors, "w34_b_cpp_ringbuf_10_bf", lambda: build_bugfix_row(
        task_id="w34_b_cpp_ringbuf_10_bf",
        split="train",
        track=TRACK_B_NAME,
        language="cpp",
        oss_repo=repo2,
        oss_files=["ringbuffer.hpp"],
        clean_workspace_files={
            "ringbuffer.hpp": rb_hpp,
            "main.cpp": r"""#include <iostream>
#include "ringbuffer.hpp"

int main() {
    jnk0le::Ringbuffer<int, 4> rb;
    for (int i = 1; i <= 4; ++i) {
        if (!rb.insert(i)) { std::cerr << "insert " << i << " failed\n"; return 1; }
    }
    if (rb.insert(5)) { std::cerr << "5th insert should fail\n"; return 1; }
    std::cout << "WAVE34_PASS\n";
    return 0;
}
""",
        },
        bug_file="ringbuffer.hpp",
        bug_old="\t\tbool insert(T data)\n\t\t{\n\t\t\tindex_t tmp_head = head.load(std::memory_order_relaxed);\n\n\t\t\tif((tmp_head - tail.load(index_acquire_barrier)) == buffer_size)",
        bug_new="\t\tbool insert(T data)\n\t\t{\n\t\t\tindex_t tmp_head = head.load(std::memory_order_relaxed);\n\n\t\t\tif((tmp_head - tail.load(index_acquire_barrier)) == buffer_size - 1)",
        run_config=rb_cfg,
        subtopic="cpp_ringbuf_insert_full_bugfix",
    ))

    # --- Eval Repo: craflin/LockFreeQueue (Apache-2.0) — MPMC lock-free FIFO queue (2 tasks: 1 exec, 1 bugfix) ---
    repo3 = "craflin/LockFreeQueue"
    lfq_h = read_repo_file("cpp", repo3, "LockFreeQueueCpp11.h")
    lfq_cfg = {"cpp_sources": ["main.cpp"], "cpp_include_dirs": ["."], "entry": "main.cpp"}

    # B-cpp-eval-01 (exec): Power-of-two capacity rounding, backpressure, and wrap-around FIFO
    _safe_add(eval_, errors, "w34_b_cpp_lfq_eval_01", lambda: build_exec_row(
        task_id="w34_b_cpp_lfq_eval_01",
        split="eval",
        track=TRACK_B_NAME,
        language="cpp",
        oss_repo=repo3,
        oss_files=["LockFreeQueueCpp11.h"],
        workspace_files={
            "LockFreeQueueCpp11.h": lfq_h,
            "main.cpp": r"""#include <iostream>
#include "LockFreeQueueCpp11.h"

int main() {
    LockFreeQueueCpp11<int> q(5); // rounds up to power-of-2 capacity = 8
    size_t cap = q.capacity();
    int pushed = 0;
    for (int i = 1; i <= 10; ++i) {
        if (q.push(i * 10)) pushed++;
    }
    int a = 0, b = 0, c = 0;
    q.pop(a); q.pop(b); q.pop(c);
    bool w1 = q.push(999);
    size_t mid_sz = q.size();
    int last = 0, count = 0;
    while (q.pop(last)) count++;
    std::cout << "{\"capacity\":" << cap << ",\"pushed_before_full\":" << pushed
              << ",\"first_three\":[" << a << "," << b << "," << c << "]"
              << ",\"wrap_push_ok\":" << (w1 ? "true" : "false")
              << ",\"mid_size\":" << mid_sz << ",\"drained_rest\":" << count
              << ",\"last_val\":" << last << "}\n";
    return 0;
}
""",
        },
        run_config=lfq_cfg,
        schema_description='JSON object with keys `capacity` (int), `pushed_before_full` (int), `first_three` (list of 3 ints), `wrap_push_ok` (bool), `mid_size` (int), `drained_rest` (int), `last_val` (int).',
        subtopic="cpp_lfq_mpmc_wrap",
    ))

    # B-cpp-eval-02 (bugfix): Next-lap node tail slot sequence (head + _capacity) in LockFreeQueueCpp11.h
    _safe_add(eval_, errors, "w34_b_cpp_lfq_eval_02_bf", lambda: build_bugfix_row(
        task_id="w34_b_cpp_lfq_eval_02_bf",
        split="eval",
        track=TRACK_B_NAME,
        language="cpp",
        oss_repo=repo3,
        oss_files=["LockFreeQueueCpp11.h"],
        clean_workspace_files={
            "LockFreeQueueCpp11.h": lfq_h,
            "main.cpp": r"""#include <iostream>
#include "LockFreeQueueCpp11.h"

int main() {
    LockFreeQueueCpp11<int> q(4);
    for (int round = 0; round < 3; ++round) {
        for (int i = 0; i < 4; ++i) {
            if (!q.push(round * 100 + i)) {
                std::cerr << "push failed at round " << round << " i=" << i << "\n";
                return 1;
            }
        }
        for (int i = 0; i < 4; ++i) {
            int v = -1;
            if (!q.pop(v) || v != round * 100 + i) {
                std::cerr << "pop mismatch at round " << round << " i=" << i << " v=" << v << "\n";
                return 1;
            }
        }
    }
    std::cout << "WAVE34_PASS\n";
    return 0;
}
""",
        },
        bug_file="LockFreeQueueCpp11.h",
        bug_old="    node->tail.store(head + _capacity, std::memory_order_release);",
        bug_new="    node->tail.store(head + 1, std::memory_order_release);",
        run_config=lfq_cfg,
        subtopic="cpp_lfq_tail_lap_bugfix",
    ))


def build_track_b_rows() -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, str]]]:
    train: list[dict[str, Any]] = []
    eval_: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    _build_go_track_b(train, eval_, errors)
    _build_erlang_track_b(train, eval_, errors)
    _build_rust_track_b(train, eval_, errors)
    _build_python_track_b(train, eval_, errors)
    _build_cpp_track_b(train, eval_, errors)
    return train, eval_, errors
