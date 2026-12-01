#!/usr/bin/env python3
"""Wave 31 OCaml real-OSS task specifications (~40 train + 10 eval).

Pure stdlib OCaml modules runnable directly via `ocaml` script mode (`#mod_use`)
covering data structures, Tarjan SCC graphs, bitvectors, zippers, persistent
arrays, FIFO queues, lazy lists, Base64/MAC/varint codecs, Levenshtein automata,
and real file I/O (`CCIO`, `In_channel`/`Out_channel`, `GenClone.IO`) across
11 strictly permissive OSS repos (7 train, 4 disjoint eval).
"""

from __future__ import annotations

from typing import Any

from wave31_prolog_forth_ocaml_erlang import (
    build_track_a_row,
    build_track_b_row,
    read_repo_file,
    strict_json_loads,
)


def _ml_json_extractor(watch_files: list[str] | None = None):
    def _extract(res: dict[str, Any]) -> dict[str, Any]:
        if res["returncode"] != 0:
            raise RuntimeError(
                f"OCaml exited {res['returncode']}: stdout={res['stdout'][:250]} stderr={res['stderr'][:250]}"
            )
        lines = [ln.strip() for ln in res["stdout"].splitlines() if ln.strip()]
        if not lines:
            raise RuntimeError("Empty OCaml stdout")
        parsed = strict_json_loads(lines[-1])
        out: dict[str, Any] = {
            "exit_code": int(res["returncode"]),
            "result": parsed,
        }
        if watch_files:
            out["final_files"] = {
                wf: res["final_files"].get(wf) for wf in watch_files
            }
        return out

    return _extract


def _add_exec(
    bucket: list[dict[str, Any]],
    errors: list[dict[str, str]],
    *,
    task_id: str,
    split: str,
    oss_repo: str,
    repo_files: list[tuple[str, str]],
    driver_code: str,
    schema_description: str,
    summary_note: str,
    extra_input_files: dict[str, str] | None = None,
    watch_files: list[str] | None = None,
) -> None:
    try:
        ws: dict[str, str] = {}
        oss_list: list[str] = []
        for repo_rel, ws_name in repo_files:
            ws[ws_name] = read_repo_file("ocaml", oss_repo, repo_rel)
            oss_list.append(repo_rel)
        ws["driver.ml"] = driver_code.lstrip("\n")
        init_names: list[str] = []
        if extra_input_files:
            for k, v in extra_input_files.items():
                ws[k] = v
                init_names.append(k)
        run_cfg: dict[str, Any] = {
            "mode": "ocaml",
            "entry": "driver.ml",
            "watch_files": list(watch_files or []),
            "timeout_s": 15,
        }
        row = build_track_a_row(
            task_id=task_id,
            split=split,
            language="ocaml",
            oss_repo=oss_repo,
            oss_files=oss_list,
            workspace_files=ws,
            run_config=run_cfg,
            schema_description=schema_description,
            output_extractor=_ml_json_extractor(watch_files),
            summary_note=summary_note,
            initial_input_files=init_names,
        )
        bucket.append(row)
    except Exception as exc:
        errors.append({"task_id": task_id, "error": f"{type(exc).__name__}: {exc}"})


def _add_bugfix(
    bucket: list[dict[str, Any]],
    errors: list[dict[str, str]],
    *,
    task_id: str,
    split: str,
    oss_repo: str,
    repo_files: list[tuple[str, str]],
    bug_file: str,
    bug_old: str,
    bug_new: str,
    bug_description: str,
    test_driver: str,
    extra_input_files: dict[str, str] | None = None,
    watch_files: list[str] | None = None,
) -> None:
    try:
        ws: dict[str, str] = {}
        oss_list: list[str] = []
        for repo_rel, ws_name in repo_files:
            ws[ws_name] = read_repo_file("ocaml", oss_repo, repo_rel)
            oss_list.append(repo_rel)
        ws["test_driver.ml"] = test_driver.lstrip("\n")
        init_names: list[str] = []
        if extra_input_files:
            for k, v in extra_input_files.items():
                ws[k] = v
                init_names.append(k)
        run_cfg: dict[str, Any] = {
            "mode": "ocaml",
            "entry": "test_driver.ml",
            "watch_files": list(watch_files or []),
            "timeout_s": 15,
        }
        row = build_track_b_row(
            task_id=task_id,
            split=split,
            language="ocaml",
            oss_repo=oss_repo,
            oss_files=oss_list,
            clean_workspace_files=ws,
            bug_file=bug_file,
            bug_old=bug_old,
            bug_new=bug_new,
            bug_description=bug_description,
            run_config=run_cfg,
            pass_marker="WAVE31_PASS",
            initial_input_files=init_names,
        )
        bucket.append(row)
    except Exception as exc:
        errors.append({"task_id": task_id, "error": f"{type(exc).__name__}: {exc}"})


def build_ocaml_rows() -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, str]]]:
    train: list[dict[str, Any]] = []
    ev: list[dict[str, Any]] = []
    errs: list[dict[str, str]] = []

    # =========================================================================
    # TRAIN REPO 1: c-cube/ocaml-containers (BSD-2-Clause)
    # =========================================================================
    _add_exec(
        train, errs,
        task_id="w31_ml_tr_cc_zipper_01",
        split="train",
        oss_repo="c-cube/ocaml-containers",
        repo_files=[("src/data/CCZipper.ml", "CCZipper.ml")],
        driver_code=r"""
#mod_use "CCZipper.ml";;
let () =
  let z = CCZipper.make [10; 20; 30; 40] in
  let z = z |> CCZipper.right |> CCZipper.right |> CCZipper.insert 25 |> CCZipper.left in
  let foc = CCZipper.focused_exn z in
  let z2 = CCZipper.remove z in
  let xs = CCZipper.to_list z2 in
  let rev_xs = CCZipper.to_rev_list z2 in
  let fmt l = "[" ^ String.concat "," (List.map string_of_int l) ^ "]" in
  Printf.printf "{\"focused\":%d,\"list\":%s,\"rev\":%s}\n" foc (fmt xs) (fmt rev_xs)
""",
        schema_description=(
            'JSON object with keys `"exit_code"` (int) and `"result"` (object with `"focused"` (int), '
            '`"list"` (list of ints), `"rev"` (list of ints)).'
        ),
        summary_note="Navigates, inserts into, removes from, and converts `CCZipper`.",
    )

    _add_exec(
        train, errs,
        task_id="w31_ml_tr_cc_queue_02",
        split="train",
        oss_repo="c-cube/ocaml-containers",
        repo_files=[("src/data/CCSimple_queue.ml", "CCSimple_queue.ml")],
        driver_code=r"""
#mod_use "CCSimple_queue.ml";;
let () =
  let q = CCSimple_queue.of_list [1; 2; 3] |> CCSimple_queue.push 4 |> CCSimple_queue.push 5 in
  let x1, q1 = CCSimple_queue.pop_exn q in
  let x2, q2 = CCSimple_queue.pop_exn q1 in
  let q3 = CCSimple_queue.rev q2 |> CCSimple_queue.map (fun v -> v * 10) in
  let xs = CCSimple_queue.to_list q3 in
  let fmt l = "[" ^ String.concat "," (List.map string_of_int l) ^ "]" in
  Printf.printf "{\"pop1\":%d,\"pop2\":%d,\"len\":%d,\"final\":%s}\n"
    x1 x2 (CCSimple_queue.length q3) (fmt xs)
""",
        schema_description=(
            'JSON object with keys `"exit_code"` (int) and `"result"` (object with `"pop1"`, `"pop2"`, '
            '`"len"` (ints) and `"final"` (list of ints)).'
        ),
        summary_note="Traces functional FIFO queue push/pop/rev/map operations in `CCSimple_queue`.",
    )

    _add_exec(
        train, errs,
        task_id="w31_ml_tr_cc_scc_03",
        split="train",
        oss_repo="c-cube/ocaml-containers",
        repo_files=[("src/scc/containers_scc.ml", "Containers_scc.ml")],
        driver_code=r"""
#mod_use "Containers_scc.ml";;
module IntTbl = Hashtbl.Make(struct
  type t = int
  let equal = Int.equal
  let hash = Hashtbl.hash
end)
module G = Containers_scc.Make(struct
  type t = (int * int list) list
  type node = int
  module Node_tbl = IntTbl
  let children g v k =
    match List.assoc_opt v g with
    | None -> ()
    | Some ns -> List.iter k ns
end)
let () =
  let graph = [(1, [2]); (2, [3]); (3, [1; 4]); (4, [5]); (5, [4]); (6, [5])] in
  let comps = G.scc graph [1; 2; 3; 4; 5; 6] |> List.map (List.sort Int.compare) in
  let fmt_l l = "[" ^ String.concat "," (List.map string_of_int l) ^ "]" in
  let fmt_ll ll = "[" ^ String.concat "," (List.map fmt_l ll) ^ "]" in
  Printf.printf "{\"count\":%d,\"sccs\":%s}\n" (List.length comps) (fmt_ll comps)
""",
        schema_description=(
            'JSON object with keys `"exit_code"` (int) and `"result"` (object with `"count"` (int) '
            'and `"sccs"` (list of sorted int lists in Tarjan output order)).'
        ),
        summary_note="Computes Tarjan strongly connected components on a 6-node directed graph via `Containers_scc`.",
    )

    _add_exec(
        train, errs,
        task_id="w31_ml_tr_cc_bijection_04",
        split="train",
        oss_repo="c-cube/ocaml-containers",
        repo_files=[("src/data/CCBijection.ml", "CCBijection.ml")],
        driver_code=r"""
#mod_use "CCBijection.ml";;
module B = CCBijection.Make(Int)(String)
let () =
  let b = B.of_list [(1, "a"); (2, "b"); (3, "c")] in
  let b = B.add 2 "d" b in
  let b = B.add 4 "c" b in
  let pairs = B.list_left b in
  let fmt (k, v) = Printf.sprintf "[%d,\"%s\"]" k v in
  Printf.printf "{\"cardinal\":%d,\"mem_b\":%b,\"find_c\":%d,\"pairs\":[%s]}\n"
    (B.cardinal b) (B.mem_right "b" b) (B.find_right "c" b)
    (String.concat "," (List.map fmt pairs))
""",
        schema_description=(
            'JSON object with keys `"exit_code"` (int) and `"result"` (object with `"cardinal"` (int), '
            '`"mem_b"` (bool), `"find_c"` (int), `"pairs"` (list of `[int, string]` pairs)).'
        ),
        summary_note="Traces 1-to-1 bijection overwrite semantics in `CCBijection` when keys or values collide.",
    )

    _add_exec(
        train, errs,
        task_id="w31_ml_tr_cc_bitfield_05",
        split="train",
        oss_repo="c-cube/ocaml-containers",
        repo_files=[("src/data/CCBitField.ml", "CCBitField.ml")],
        driver_code=r"""
#mod_use "CCBitField.ml";;
module F = CCBitField.Make()
let () =
  let read = F.mk_field () in
  let write = F.mk_field () in
  let exec = F.mk_field () in
  F.freeze ();
  let v = F.empty |> F.set read true |> F.set exec true |> F.set write true |> F.set write false in
  let frozen_err = try ignore (F.mk_field ()); false with CCBitField.Frozen -> true in
  Printf.printf "{\"width\":%d,\"raw\":%d,\"r\":%b,\"w\":%b,\"x\":%b,\"frozen_err\":%b}\n"
    (F.total_width ()) (v :> int) (F.get read v) (F.get write v) (F.get exec v) frozen_err
""",
        schema_description=(
            'JSON object with keys `"exit_code"` (int) and `"result"` (object with `"width"` (int), '
            '`"raw"` (int), `"r"`, `"w"`, `"x"`, `"frozen_err"` (bools)).'
        ),
        summary_note="Tests generative bitfield allocation, set/clear, freeze exception, and raw mask value.",
    )

    _add_exec(
        train, errs,
        task_id="w31_ml_tr_cc_io_files_06",
        split="train",
        oss_repo="c-cube/ocaml-containers",
        repo_files=[("src/core/CCIO.ml", "CCIO.ml")],
        extra_input_files={
            "numbers.txt": "12\n7\n25\n4\n18\n"
        },
        watch_files=["evens.txt"],
        driver_code=r"""
#mod_use "CCIO.ml";;
let () =
  let lines = CCIO.with_in "numbers.txt" CCIO.read_lines_l in
  let nums = List.map int_of_string lines in
  let evens = List.filter (fun x -> x mod 2 = 0) nums in
  let sum_all = List.fold_left ( + ) 0 nums in
  let sum_evens = List.fold_left ( + ) 0 evens in
  CCIO.with_out "evens.txt" (fun oc ->
    CCIO.write_lines_l oc (List.map string_of_int evens));
  Printf.printf "{\"count\":%d,\"sum_all\":%d,\"sum_evens\":%d}\n"
    (List.length nums) sum_all sum_evens
""",
        schema_description=(
            'JSON object with keys `"exit_code"` (int), `"result"` (object with integer keys '
            '`"count"`, `"sum_all"`, `"sum_evens"`), and `"final_files"` (object with key `"evens.txt"`).'
        ),
        summary_note="Reads `numbers.txt` via `CCIO.with_in`/`read_lines_l`, filters evens, and writes `evens.txt` via `CCIO.with_out`.",
    )

    _add_exec(
        train, errs,
        task_id="w31_ml_tr_cc_bv_07",
        split="train",
        oss_repo="c-cube/ocaml-containers",
        repo_files=[("src/data/CCBV.ml", "CCBV.ml")],
        driver_code=r"""
#mod_use "CCBV.ml";;
let () =
  let a = CCBV.of_list [1; 3; 5; 7; 9] in
  let b = CCBV.of_list [2; 3; 5; 8] in
  let inter = CCBV.inter a b in
  let union = CCBV.union a b in
  let diff = CCBV.diff a b in
  let fmt bv = "[" ^ String.concat "," (List.map string_of_int (CCBV.to_sorted_list bv)) ^ "]" in
  Printf.printf "{\"inter\":%s,\"union\":%s,\"diff\":%s,\"card_union\":%d}\n"
    (fmt inter) (fmt union) (fmt diff) (CCBV.cardinal union)
""",
        schema_description=(
            'JSON object with keys `"exit_code"` (int) and `"result"` (object with `"inter"`, `"union"`, '
            '`"diff"` (sorted lists of ints) and `"card_union"` (int)).'
        ),
        summary_note="Computes bitvector intersection, union, difference, and cardinality in `CCBV`.",
    )

    _add_exec(
        train, errs,
        task_id="w31_ml_tr_cc_deque_08",
        split="train",
        oss_repo="c-cube/ocaml-containers",
        repo_files=[("src/data/CCDeque.ml", "CCDeque.ml")],
        driver_code=r"""
#mod_use "CCDeque.ml";;
let () =
  let d = CCDeque.of_list [10; 20; 30] in
  CCDeque.push_front d 5;
  CCDeque.push_back d 40;
  let f = CCDeque.take_front d in
  let b = CCDeque.take_back d in
  let xs = CCDeque.to_list d in
  let fmt l = "[" ^ String.concat "," (List.map string_of_int l) ^ "]" in
  Printf.printf "{\"front\":%d,\"back\":%d,\"len\":%d,\"rest\":%s}\n"
    f b (CCDeque.length d) (fmt xs)
""",
        schema_description=(
            'JSON object with keys `"exit_code"` (int) and `"result"` (object with `"front"`, `"back"`, '
            '`"len"` (ints) and `"rest"` (list of ints)).'
        ),
        summary_note="Exercises mutable double-ended queue operations in `CCDeque`.",
    )

    _add_exec(
        train, errs,
        task_id="w31_ml_tr_cc_parray_09",
        split="train",
        oss_repo="c-cube/ocaml-containers",
        repo_files=[("src/data/CCPersistentArray.ml", "CCPersistentArray.ml")],
        driver_code=r"""
#mod_use "CCPersistentArray.ml";;
let () =
  let a0 = CCPersistentArray.of_list [1; 2; 3; 4] in
  let a1 = CCPersistentArray.set a0 1 20 in
  let a2 = CCPersistentArray.set a1 3 40 in
  let a3 = CCPersistentArray.set a0 0 99 in
  let fmt a = "[" ^ String.concat "," (List.map string_of_int (CCPersistentArray.to_list a)) ^ "]" in
  Printf.printf "{\"a0\":%s,\"a1\":%s,\"a2\":%s,\"a3\":%s}\n"
    (fmt a0) (fmt a1) (fmt a2) (fmt a3)
""",
        schema_description=(
            'JSON object with keys `"exit_code"` (int) and `"result"` (object with keys '
            '`"a0"`, `"a1"`, `"a2"`, `"a3"` — each a list of 4 ints).'
        ),
        summary_note="Traces persistent branching array versions (rerooting diffs) in `CCPersistentArray`.",
    )

    _add_exec(
        train, errs,
        task_id="w31_ml_tr_cc_multiset_10",
        split="train",
        oss_repo="c-cube/ocaml-containers",
        repo_files=[("src/data/CCMultiSet.ml", "CCMultiSet.ml")],
        driver_code=r"""
#mod_use "CCMultiSet.ml";;
module MS = CCMultiSet.Make(String)
let () =
  let a = MS.of_list ["x"; "y"; "x"; "z"; "x"] in
  let b = MS.of_list ["x"; "y"; "y"; "w"] in
  let u = MS.union a b in
  let i = MS.intersection a b in
  let d = MS.diff a b in
  Printf.printf "{\"ux\":%d,\"uy\":%d,\"ix\":%d,\"iy\":%d,\"dx\":%d,\"dz\":%d}\n"
    (MS.count u "x") (MS.count u "y")
    (MS.count i "x") (MS.count i "y")
    (MS.count d "x") (MS.count d "z")
""",
        schema_description=(
            'JSON object with keys `"exit_code"` (int) and `"result"` (object with integer keys '
            '`"ux"`, `"uy"`, `"ix"`, `"iy"`, `"dx"`, `"dz"`).'
        ),
        summary_note="Computes multiset union (max), intersection (min), and difference counts in `CCMultiSet`.",
    )

    _add_exec(
        train, errs,
        task_id="w31_ml_tr_cc_cache_11",
        split="train",
        oss_repo="c-cube/ocaml-containers",
        repo_files=[("src/data/CCCache.ml", "CCCache.ml")],
        driver_code=r"""
#mod_use "CCCache.ml";;
let () =
  let calls = ref 0 in
  let c = CCCache.lru ~eq:Int.equal 2 in
  let f x = incr calls; x * x in
  let r1 = CCCache.with_cache c f 3 in
  let r2 = CCCache.with_cache c f 4 in
  let r3 = CCCache.with_cache c f 3 in
  let r4 = CCCache.with_cache c f 5 in
  let r5 = CCCache.with_cache c f 4 in
  Printf.printf "{\"vals\":[%d,%d,%d,%d,%d],\"calls\":%d,\"size\":%d}\n"
    r1 r2 r3 r4 r5 !calls (CCCache.size c)
""",
        schema_description=(
            'JSON object with keys `"exit_code"` (int) and `"result"` (object with `"vals"` (list of 5 ints), '
            '`"calls"` (int), `"size"` (int)).'
        ),
        summary_note="Traces capacity-2 LRU cache hits, evictions, and underlying function call count in `CCCache`.",
    )

    _add_exec(
        train, errs,
        task_id="w31_ml_tr_cc_lazylist_12",
        split="train",
        oss_repo="c-cube/ocaml-containers",
        repo_files=[("src/data/CCLazy_list.ml", "CCLazy_list.ml")],
        driver_code=r"""
#mod_use "CCLazy_list.ml";;
let rec to_list l = match CCLazy_list.head l with
  | None -> []
  | Some (x, tl) -> x :: to_list tl
let () =
  let rec nats n = lazy (CCLazy_list.Cons (n, nats (n + 1))) in
  let xs =
    nats 1
    |> CCLazy_list.filter ~f:(fun x -> x mod 2 = 1)
    |> CCLazy_list.map ~f:(fun x -> x * x)
    |> CCLazy_list.take 5
    |> to_list
  in
  let fmt l = "[" ^ String.concat "," (List.map string_of_int l) ^ "]" in
  Printf.printf "{\"squares\":%s,\"sum\":%d}\n" (fmt xs) (List.fold_left ( + ) 0 xs)
""",
        schema_description=(
            'JSON object with keys `"exit_code"` (int) and `"result"` (object with `"squares"` '
            '(list of 5 ints) and `"sum"` (int)).'
        ),
        summary_note="Filters odd naturals, squares lazily, and takes 5 elements from an infinite `CCLazy_list`.",
    )

    _add_exec(
        train, errs,
        task_id="w31_ml_tr_cc_byteslice_13",
        split="train",
        oss_repo="c-cube/ocaml-containers",
        repo_files=[("src/core/CCByte_slice.ml", "CCByte_slice.ml")],
        driver_code=r"""
#mod_use "CCByte_slice.ml";;
let () =
  let s = CCByte_slice.of_string "hello-ocaml-world" in
  CCByte_slice.consume s 6;
  let mid = CCByte_slice.sub s 0 5 in
  CCByte_slice.set mid 0 'O';
  Printf.printf "{\"mid\":\"%s\",\"rest\":\"%s\",\"len\":%d}\n"
    (CCByte_slice.contents mid) (CCByte_slice.contents s) (CCByte_slice.len s)
""",
        schema_description=(
            'JSON object with keys `"exit_code"` (int) and `"result"` (object with `"mid"` (string), '
            '`"rest"` (string), `"len"` (int)).'
        ),
        summary_note="Demonstrates shared backing-buffer mutation through sub-slice in `CCByte_slice`.",
    )

    # Track B bugfixes on c-cube/ocaml-containers
    _add_bugfix(
        train, errs,
        task_id="w31_ml_tr_bug_cc_zipper_01",
        split="train",
        oss_repo="c-cube/ocaml-containers",
        repo_files=[("src/data/CCZipper.ml", "CCZipper.ml")],
        bug_file="CCZipper.ml",
        bug_old="let right = function\n  | l, x :: r -> x :: l, r\n  | l, [] -> l, []",
        bug_new="let right = function\n  | l, x :: r -> l, r\n  | l, [] -> l, []",
        bug_description="CCZipper.right drops the focused element x instead of pushing it onto the left stack",
        test_driver=r"""
#mod_use "CCZipper.ml";;
let () =
  let z = CCZipper.make [1; 2; 3] |> CCZipper.right |> CCZipper.right in
  assert (CCZipper.focused z = Some 3);
  assert (CCZipper.to_list z = [1; 2; 3]);
  assert (CCZipper.focused (CCZipper.left z) = Some 2);
  print_endline "WAVE31_PASS"
""",
    )

    _add_bugfix(
        train, errs,
        task_id="w31_ml_tr_bug_cc_queue_02",
        split="train",
        oss_repo="c-cube/ocaml-containers",
        repo_files=[("src/data/CCSimple_queue.ml", "CCSimple_queue.ml")],
        bug_file="CCSimple_queue.ml",
        bug_old="let make_ hd tl =\n  match hd with\n  | [] -> { hd = List.rev tl; tl = [] }\n  | _ :: _ -> { hd; tl }",
        bug_new="let make_ hd tl =\n  match hd with\n  | [] -> { hd = tl; tl = [] }\n  | _ :: _ -> { hd; tl }",
        bug_description="make_ omits List.rev when rotating tl into hd, violating FIFO ordering",
        test_driver=r"""
#mod_use "CCSimple_queue.ml";;
let () =
  let q = CCSimple_queue.of_list [10; 20; 30; 40] in
  let a, q = CCSimple_queue.pop_exn q in
  let b, q = CCSimple_queue.pop_exn q in
  let c, q = CCSimple_queue.pop_exn q in
  let d, _ = CCSimple_queue.pop_exn q in
  assert ([a; b; c; d] = [10; 20; 30; 40]);
  print_endline "WAVE31_PASS"
""",
    )

    _add_bugfix(
        train, errs,
        task_id="w31_ml_tr_bug_cc_bitfield_03",
        split="train",
        oss_repo="c-cube/ocaml-containers",
        repo_files=[("src/data/CCBitField.ml", "CCBitField.ml")],
        bug_file="CCBitField.ml",
        bug_old="  let set field b x =\n    if b then\n      x lor field\n    else\n      x land lnot field",
        bug_new="  let set field b x =\n    if b then\n      x lor field\n    else\n      x land field",
        bug_description="set with false masks with `field` instead of `lnot field`, clearing all other bits instead of clearing `field`",
        test_driver=r"""
#mod_use "CCBitField.ml";;
module F = CCBitField.Make()
let () =
  let f1 = F.mk_field () in
  let f2 = F.mk_field () in
  let v = F.empty |> F.set f1 true |> F.set f2 true |> F.set f1 false in
  assert (not (F.get f1 v));
  assert (F.get f2 v);
  print_endline "WAVE31_PASS"
""",
    )

    _add_bugfix(
        train, errs,
        task_id="w31_ml_tr_bug_cc_lazylist_04",
        split="train",
        oss_repo="c-cube/ocaml-containers",
        repo_files=[("src/data/CCLazy_list.ml", "CCLazy_list.ml")],
        bug_file="CCLazy_list.ml",
        bug_old="let rec take n l =\n  lazy\n    (match l with\n    | _ when n = 0 -> Nil\n    | (lazy Nil) -> Nil\n    | (lazy (Cons (x, tl))) -> Cons (x, take (n - 1) tl))",
        bug_new="let rec take n l =\n  lazy\n    (match l with\n    | _ when n <= 1 -> Nil\n    | (lazy Nil) -> Nil\n    | (lazy (Cons (x, tl))) -> Cons (x, take (n - 1) tl))",
        bug_description="take stops at n <= 1 instead of n = 0, returning one fewer element than requested",
        test_driver=r"""
#mod_use "CCLazy_list.ml";;
let rec to_list l = match CCLazy_list.head l with
  | None -> [] | Some (x, tl) -> x :: to_list tl
let () =
  let l = CCLazy_list.cons 1 (CCLazy_list.cons 2 (CCLazy_list.cons 3 CCLazy_list.empty)) in
  assert (to_list (CCLazy_list.take 2 l) = [1; 2]);
  assert (to_list (CCLazy_list.take 3 l) = [1; 2; 3]);
  print_endline "WAVE31_PASS"
""",
    )

    _add_bugfix(
        train, errs,
        task_id="w31_ml_tr_bug_cc_immutarray_05",
        split="train",
        oss_repo="c-cube/ocaml-containers",
        repo_files=[("src/data/CCImmutArray.ml", "CCImmutArray.ml")],
        bug_file="CCImmutArray.ml",
        bug_old="let set a n x =\n  let a' = Array.copy a in\n  a'.(n) <- x;\n  a'",
        bug_new="let set a n x =\n  a.(n) <- x;\n  a",
        bug_description="CCImmutArray.set mutates the input array in place instead of copying it",
        test_driver=r"""
#mod_use "CCImmutArray.ml";;
let () =
  let a = CCImmutArray.of_list [1; 2; 3] in
  let b = CCImmutArray.set a 1 99 in
  assert (CCImmutArray.get a 1 = 2);
  assert (CCImmutArray.get b 1 = 99);
  print_endline "WAVE31_PASS"
""",
    )

    _add_bugfix(
        train, errs,
        task_id="w31_ml_tr_bug_cc_byteslice_06",
        split="train",
        oss_repo="c-cube/ocaml-containers",
        repo_files=[("src/core/CCByte_slice.ml", "CCByte_slice.ml")],
        bug_file="CCByte_slice.ml",
        bug_old="let[@inline] consume self n : unit =\n  if n > self.len then invalid_arg \"Bslice: consuming too many bytes\";\n  self.off <- self.off + n;\n  self.len <- self.len - n",
        bug_new="let[@inline] consume self n : unit =\n  if n > self.len then invalid_arg \"Bslice: consuming too many bytes\";\n  self.off <- self.off + n",
        bug_description="consume advances self.off without decrementing self.len, causing out-of-bounds reads",
        test_driver=r"""
#mod_use "CCByte_slice.ml";;
let () =
  let s = CCByte_slice.of_string "abcdef" in
  CCByte_slice.consume s 2;
  assert (CCByte_slice.len s = 4);
  assert (CCByte_slice.contents s = "cdef");
  print_endline "WAVE31_PASS"
""",
    )

    _add_bugfix(
        train, errs,
        task_id="w31_ml_tr_bug_cc_char_07",
        split="train",
        oss_repo="c-cube/ocaml-containers",
        repo_files=[("src/core/CCChar.ml", "CCChar.ml")],
        bug_file="CCChar.ml",
        bug_old="let is_digit_ascii c = c > '\\047' && c < '\\058'",
        bug_new="let is_digit_ascii c = c > '\\048' && c < '\\058'",
        bug_description="is_digit_ascii uses > '\\048' instead of > '\\047', excluding the digit '0'",
        test_driver=r"""
#mod_use "CCChar.ml";;
let () =
  assert (CCChar.is_digit_ascii '0');
  assert (CCChar.is_digit_ascii '9');
  assert (not (CCChar.is_digit_ascii '/'));
  assert (not (CCChar.is_digit_ascii ':'));
  print_endline "WAVE31_PASS"
""",
    )

    _add_bugfix(
        train, errs,
        task_id="w31_ml_tr_bug_cc_ord_08",
        split="train",
        oss_repo="c-cube/ocaml-containers",
        repo_files=[("src/core/CCOrd.ml", "CCOrd.ml")],
        bug_file="CCOrd.ml",
        bug_old="let rec list ord l1 l2 =\n  match l1, l2 with\n  | [], [] -> 0\n  | [], _ -> -1\n  | _, [] -> 1",
        bug_new="let rec list ord l1 l2 =\n  match l1, l2 with\n  | [], [] -> 0\n  | [], _ -> 1\n  | _, [] -> -1",
        bug_description="CCOrd.list reverses empty-vs-nonempty list comparison signs",
        test_driver=r"""
#mod_use "CCOrd.ml";;
let () =
  assert (CCOrd.list CCOrd.int [1; 2] [1; 2; 3] < 0);
  assert (CCOrd.list CCOrd.int [1; 2; 3] [1; 2] > 0);
  assert (CCOrd.list CCOrd.int [1; 2] [1; 2] = 0);
  print_endline "WAVE31_PASS"
""",
    )

    _add_bugfix(
        train, errs,
        task_id="w31_ml_tr_bug_cc_scc_09",
        split="train",
        oss_repo="c-cube/ocaml-containers",
        repo_files=[("src/scc/containers_scc.ml", "Containers_scc.ml")],
        bug_file="Containers_scc.ml",
        bug_old="    if cell.id = id then (\n      assert (cell.id = cell.min_id);\n      cell.vertex :: acc (* return SCC *)\n    ) else\n      pop_down_to ~id (cell.vertex :: acc) stack",
        bug_new="    if cell.id = id then (\n      assert (cell.id = cell.min_id);\n      acc (* return SCC *)\n    ) else\n      pop_down_to ~id (cell.vertex :: acc) stack",
        bug_description="pop_down_to omits the root cell.vertex from the returned SCC",
        test_driver=r"""
#mod_use "Containers_scc.ml";;
module IntTbl = Hashtbl.Make(struct type t = int let equal = Int.equal let hash = Hashtbl.hash end)
module G = Containers_scc.Make(struct
  type t = (int * int list) list
  type node = int
  module Node_tbl = IntTbl
  let children g v k = match List.assoc_opt v g with None -> () | Some ns -> List.iter k ns
end)
let () =
  let comps = G.scc [(1,[2]);(2,[1]);(3,[])] [1;2;3] |> List.map (List.sort Int.compare) in
  assert (List.mem [1; 2] comps);
  assert (List.mem [3] comps);
  print_endline "WAVE31_PASS"
""",
    )

    _add_bugfix(
        train, errs,
        task_id="w31_ml_tr_bug_cc_bijection_10",
        split="train",
        oss_repo="c-cube/ocaml-containers",
        repo_files=[("src/data/CCBijection.ml", "CCBijection.ml")],
        bug_file="CCBijection.ml",
        bug_old="  let equal a b = MapL.equal (fun a b -> R.compare a b = 0) a.left b.left",
        bug_new="  let equal a b = MapL.equal (fun a b -> R.compare a b <> 0) a.left b.left",
        bug_description="CCBijection.equal checks R.compare <> 0 instead of = 0",
        test_driver=r"""
#mod_use "CCBijection.ml";;
module B = CCBijection.Make(Int)(String)
let () =
  let b1 = B.of_list [(1, "a"); (2, "b")] in
  let b2 = B.of_list [(2, "b"); (1, "a")] in
  let b3 = B.of_list [(1, "a"); (2, "z")] in
  assert (B.equal b1 b2);
  assert (not (B.equal b1 b3));
  print_endline "WAVE31_PASS"
""",
    )

    # =========================================================================
    # TRAIN REPO 2: c-cube/gen (BSD-2-Clause) — Clonable generators + File I/O
    # =========================================================================
    _add_exec(
        train, errs,
        task_id="w31_ml_tr_gen_clone_io_01",
        split="train",
        oss_repo="c-cube/gen",
        repo_files=[("src/genClone.ml", "GenClone.ml")],
        extra_input_files={"stream.txt": "alpha\nbeta\ngamma\n"},
        driver_code=r"""
#mod_use "GenClone.ml";;
let drain g =
  let rec loop acc = match g () with None -> List.rev acc | Some x -> loop (x :: acc) in
  loop []
let () =
  let res = GenClone.IO.with_in "stream.txt" (fun c ->
    let p = GenClone.to_prependable c in
    p#prepend '>';
    let c2 = p#clone in
    let s1 = drain p#gen |> List.to_seq |> String.of_seq in
    let s2 = drain c2#gen |> List.to_seq |> String.of_seq in
    (s1, s2))
  in
  let (s1, s2) = res in
  let esc s = String.concat "\\n" (String.split_on_char '\n' s) in
  Printf.printf "{\"s1\":\"%s\",\"s2\":\"%s\",\"len1\":%d,\"len2\":%d}\n"
    (esc s1) (esc s2) (String.length s1) (String.length s2)
""",
        schema_description=(
            'JSON object with keys `"exit_code"` (int) and `"result"` (object with `"s1"` (string), '
            '`"s2"` (string), `"len1"` (int), `"len2"` (int)).'
        ),
        summary_note="Reads `stream.txt` via `GenClone.IO.with_in`, prepends `'>'`, clones the stream, and drains both.",
    )

    _add_exec(
        train, errs,
        task_id="w31_ml_tr_gen_mlist_02",
        split="train",
        oss_repo="c-cube/gen",
        repo_files=[("src/genMList.ml", "GenMList.ml")],
        driver_code=r"""
#mod_use "GenMList.ml";;
let () =
  let i = ref 0 in
  let g () = if !i < 6 then (incr i; Some (!i * 3)) else None in
  let ml = GenMList.of_gen g in
  let g2 = GenMList.to_gen ml in
  let rec drain acc = match g2 () with None -> List.rev acc | Some x -> drain (x :: acc) in
  let xs = drain [] in
  let fmt l = "[" ^ String.concat "," (List.map string_of_int l) ^ "]" in
  Printf.printf "{\"list\":%s,\"sum\":%d}\n" (fmt xs) (List.fold_left ( + ) 0 xs)
""",
        schema_description=(
            'JSON object with keys `"exit_code"` (int) and `"result"` (object with `"list"` '
            '(list of 6 ints) and `"sum"` (int)).'
        ),
        summary_note="Materializes a generator into chunked mutable list `GenMList` and converts to list.",
    )

    _add_bugfix(
        train, errs,
        task_id="w31_ml_tr_bug_gen_clone_01",
        split="train",
        oss_repo="c-cube/gen",
        repo_files=[("src/genClone.ml", "GenClone.ml")],
        bug_file="GenClone.ml",
        bug_old="      st := match !st with\n        | `Fwd -> `Yield [x]\n        | `Yield l -> `Yield (x::l)",
        bug_new="      st := match !st with\n        | `Fwd -> `Yield [x]\n        | `Yield l -> `Yield (l @ [x])",
        bug_description="prepend appends to the end of Yield buffer instead of pushing x onto the front",
        extra_input_files={"in.txt": "cd"},
        test_driver=r"""
#mod_use "GenClone.ml";;
let drain g =
  let rec loop acc = match g () with None -> List.rev acc | Some x -> loop (x :: acc) in
  loop []
let () =
  let s = GenClone.IO.with_in "in.txt" (fun c ->
    let p = GenClone.to_prependable c in
    p#prepend 'b';
    p#prepend 'a';
    drain p#gen |> List.to_seq |> String.of_seq) in
  assert (s = "abcd");
  print_endline "WAVE31_PASS"
""",
    )

    # =========================================================================
    # TRAIN REPO 3: c-cube/oseq (BSD-2-Clause) — Persistent lazy sequences
    # =========================================================================
    _add_exec(
        train, errs,
        task_id="w31_ml_tr_oseq_01",
        split="train",
        oss_repo="c-cube/oseq",
        repo_files=[("src/OSeq.ml", "OSeq.ml")],
        driver_code=r"""
#mod_use "OSeq.ml";;
let () =
  let s = OSeq.(1 -- 10 |> filter (fun x -> x mod 2 = 0) |> map (fun x -> x * x)) in
  let xs = OSeq.to_list s in
  let zipped = OSeq.(zip (of_list [1; 2; 3]) (of_list [10; 20; 30]) |> map (fun (a, b) -> a + b) |> to_list) in
  let fmt l = "[" ^ String.concat "," (List.map string_of_int l) ^ "]" in
  Printf.printf "{\"even_sq\":%s,\"zipped\":%s,\"sum\":%d}\n"
    (fmt xs) (fmt zipped) (OSeq.fold ( + ) 0 s)
""",
        schema_description=(
            'JSON object with keys `"exit_code"` (int) and `"result"` (object with `"even_sq"` '
            '(list of 5 ints), `"zipped"` (list of 3 ints), `"sum"` (int)).'
        ),
        summary_note="Evaluates lazy ranges, filter, map, zip, and fold pipelines in `OSeq`.",
    )

    _add_exec(
        train, errs,
        task_id="w31_ml_tr_oseq_02",
        split="train",
        oss_repo="c-cube/oseq",
        repo_files=[("src/OSeq.ml", "OSeq.ml")],
        driver_code=r"""
#mod_use "OSeq.ml";;
let () =
  let grouped = OSeq.(of_list [1; 1; 2; 3; 3; 3; 1] |> group ( = ) |> map OSeq.to_list |> to_list) in
  let uniq = OSeq.(of_list [1; 1; 2; 3; 3; 3; 1] |> uniq ( = ) |> to_list) in
  let fmt l = "[" ^ String.concat "," (List.map string_of_int l) ^ "]" in
  let fmt_ll ll = "[" ^ String.concat "," (List.map fmt ll) ^ "]" in
  Printf.printf "{\"grouped\":%s,\"uniq\":%s}\n" (fmt_ll grouped) (fmt uniq)
""",
        schema_description=(
            'JSON object with keys `"exit_code"` (int) and `"result"` (object with `"grouped"` '
            '(list of lists of ints) and `"uniq"` (list of ints)).'
        ),
        summary_note="Traces consecutive run grouping (`OSeq.group`) and deduplication (`OSeq.uniq`).",
    )

    # =========================================================================
    # TRAIN REPO 4: dbuenzli/rresult (ISC) — Result combinators
    # =========================================================================
    _add_exec(
        train, errs,
        task_id="w31_ml_tr_rresult_01",
        split="train",
        oss_repo="dbuenzli/rresult",
        repo_files=[("src/rresult.ml", "Rresult.ml")],
        driver_code=r"""
#mod_use "Rresult.ml";;
open Rresult
let parse_pos s =
  match int_of_string_opt s with
  | Some n when n > 0 -> Ok n
  | _ -> R.error_msgf "bad:%s" s
let () =
  let r1 = parse_pos "15" >>= fun a -> parse_pos "27" >>| fun b -> a + b in
  let r2 = parse_pos "15" >>= fun a -> parse_pos "-3" >>| fun b -> a + b in
  let v1 = R.get_ok r1 in
  let err2 = match r2 with Ok _ -> "" | Error (`Msg m) -> m in
  Printf.printf "{\"v1\":%d,\"r1_ok\":%b,\"r2_err\":\"%s\"}\n" v1 (R.is_ok r1) err2
""",
        schema_description=(
            'JSON object with keys `"exit_code"` (int) and `"result"` (object with `"v1"` (int), '
            '`"r1_ok"` (bool), `"r2_err"` (string)).'
        ),
        summary_note="Traces `Rresult` monadic bind `>>=` and map `>>|` short-circuiting on `Error (`Msg ...)`.",
    )

    _add_exec(
        train, errs,
        task_id="w31_ml_tr_rresult_02",
        split="train",
        oss_repo="dbuenzli/rresult",
        repo_files=[("src/rresult.ml", "Rresult.ml")],
        extra_input_files={"vals.txt": "10\n20\n30\n"},
        watch_files=["out.txt"],
        driver_code=r"""
#mod_use "Rresult.ml";;
open Rresult
let read_sum path =
  let ic = open_in path in
  let rec loop acc =
    match input_line ic with
    | line ->
        (match int_of_string_opt (String.trim line) with
         | Some n -> loop (acc + n)
         | None -> close_in ic; Error (`Msg "nan"))
    | exception End_of_file -> close_in ic; Ok acc
  in
  loop 0
let () =
  let total = read_sum "vals.txt" >>| (fun x -> x * 2) |> R.get_ok in
  let oc = open_out "out.txt" in
  Printf.fprintf oc "total=%d\n" total;
  close_out oc;
  Printf.printf "{\"total\":%d}\n" total
""",
        schema_description=(
            'JSON object with keys `"exit_code"` (int), `"result"` (object with `"total"` (int)), '
            'and `"final_files"` (object with key `"out.txt"`).'
        ),
        summary_note="Reads `vals.txt`, transforms the sum via `Rresult.(>>|)`, and writes `out.txt`.",
    )

    # =========================================================================
    # TRAIN REPO 5: dbuenzli/asetmap (ISC) — Ergonomic Set & Map
    # =========================================================================
    _add_exec(
        train, errs,
        task_id="w31_ml_tr_asetmap_01",
        split="train",
        oss_repo="dbuenzli/asetmap",
        repo_files=[("src/asetmap.ml", "Asetmap.ml")],
        driver_code=r"""
#mod_use "Asetmap.ml";;
module SMap = Asetmap.Map.Make(String)
module ISet = Asetmap.Set.Make(Int)
let () =
  let m = SMap.of_list [("a", 10); ("b", 20); ("c", 30)] in
  let m = SMap.add "b" 25 m in
  let s1 = ISet.of_list [1; 2; 3; 4] in
  let s2 = ISet.of_list [3; 4; 5] in
  let inter = ISet.inter s1 s2 |> ISet.elements in
  let fmt l = "[" ^ String.concat "," (List.map string_of_int l) ^ "]" in
  Printf.printf "{\"b\":%d,\"found_d\":%b,\"inter\":%s,\"card\":%d}\n"
    (SMap.get "b" m) (Option.is_some (SMap.find "d" m)) (fmt inter) (SMap.cardinal m)
""",
        schema_description=(
            'JSON object with keys `"exit_code"` (int) and `"result"` (object with `"b"` (int), '
            '`"found_d"` (bool), `"inter"` (list of ints), `"card"` (int)).'
        ),
        summary_note="Exercises `Asetmap.Map.Make` and `Asetmap.Set.Make` lookup, update, and intersection.",
    )

    # =========================================================================
    # TRAIN REPO 6: dbuenzli/ptime (ISC) — POSIX time & RFC 3339 calendar
    # =========================================================================
    _add_exec(
        train, errs,
        task_id="w31_ml_tr_ptime_01",
        split="train",
        oss_repo="dbuenzli/ptime",
        repo_files=[("src/ptime.ml", "Ptime.ml")],
        driver_code=r"""
#mod_use "Ptime.ml";;
let () =
  let t = Option.get (Ptime.of_date_time ((2024, 2, 28), ((23, 30, 0), 0))) in
  let span = Ptime.Span.of_int_s 3600 in
  let t2 = Option.get (Ptime.add_span t span) in
  let (y, m, d), ((hh, mm, ss), _) = Ptime.to_date_time t2 in
  let rfc = Ptime.to_rfc3339 t2 in
  Printf.printf "{\"date\":[%d,%d,%d],\"time\":[%d,%d,%d],\"rfc\":\"%s\"}\n"
    y m d hh mm ss rfc
""",
        schema_description=(
            'JSON object with keys `"exit_code"` (int) and `"result"` (object with `"date"` (3 ints), '
            '`"time"` (3 ints), `"rfc"` (RFC 3339 string)).'
        ),
        summary_note="Adds 1 hour across leap-year Feb 28 -> Feb 29 midnight in `dbuenzli/ptime`.",
    )

    _add_exec(
        train, errs,
        task_id="w31_ml_tr_ptime_02",
        split="train",
        oss_repo="dbuenzli/ptime",
        repo_files=[("src/ptime.ml", "Ptime.ml")],
        driver_code=r"""
#mod_use "Ptime.ml";;
let () =
  let t1 = match Ptime.of_rfc3339 "2025-03-01T00:15:00Z" with Ok (t, _, _) -> t | Error _ -> assert false in
  let t2 = match Ptime.of_rfc3339 "2025-02-28T23:45:00Z" with Ok (t, _, _) -> t | Error _ -> assert false in
  let diff_s = Ptime.diff t1 t2 |> Ptime.Span.to_int_s |> Option.get in
  let wd = match Ptime.weekday t1 with
    | `Sun -> "sun" | `Mon -> "mon" | `Tue -> "tue" | `Wed -> "wed"
    | `Thu -> "thu" | `Fri -> "fri" | `Sat -> "sat"
  in
  Printf.printf "{\"diff_s\":%d,\"weekday\":\"%s\"}\n" diff_s wd
""",
        schema_description=(
            'JSON object with keys `"exit_code"` (int) and `"result"` (object with `"diff_s"` (int) '
            'and `"weekday"` (string)).'
        ),
        summary_note="Parses RFC 3339 timestamps across non-leap Feb 28 -> Mar 1 and computes diff and weekday.",
    )

    # =========================================================================
    # TRAIN REPO 7: mirage/ocaml-base64 (ISC) — RFC 4648 Base64 codec + File I/O
    # =========================================================================
    _add_exec(
        train, errs,
        task_id="w31_ml_tr_base64_01",
        split="train",
        oss_repo="mirage/ocaml-base64",
        repo_files=[("src/base64.ml", "Base64.ml")],
        driver_code=r"""
#mod_use "Base64.ml";;
let () =
  let e1 = Base64.encode_exn "OCaml 5.5" in
  let e2 = Base64.encode_exn ~pad:false ~alphabet:Base64.uri_safe_alphabet "\xfb\xff\xfe" in
  let d1 = Base64.decode_exn e1 in
  let d2 = Base64.decode_exn "SGVsbG8h" in
  Printf.printf "{\"e1\":\"%s\",\"e2\":\"%s\",\"d1\":\"%s\",\"d2\":\"%s\"}\n" e1 e2 d1 d2
""",
        schema_description=(
            'JSON object with keys `"exit_code"` (int) and `"result"` (object with string keys '
            '`"e1"`, `"e2"`, `"d1"`, `"d2"`).'
        ),
        summary_note="Encodes and decodes standard and URI-safe unpadded Base64 via `mirage/ocaml-base64`.",
    )

    _add_exec(
        train, errs,
        task_id="w31_ml_tr_base64_io_02",
        split="train",
        oss_repo="mirage/ocaml-base64",
        repo_files=[("src/base64.ml", "Base64.ml")],
        extra_input_files={"payload.txt": "wave31:ocaml"},
        watch_files=["encoded.b64"],
        driver_code=r"""
#mod_use "Base64.ml";;
let () =
  let ic = open_in "payload.txt" in
  let raw = really_input_string ic (in_channel_length ic) in
  close_in ic;
  let enc = Base64.encode_exn raw in
  let oc = open_out "encoded.b64" in
  output_string oc enc;
  close_out oc;
  let dec = Base64.decode_exn enc in
  Printf.printf "{\"enc\":\"%s\",\"roundtrip_ok\":%b}\n" enc (dec = raw)
""",
        schema_description=(
            'JSON object with keys `"exit_code"` (int), `"result"` (object with `"enc"` (string) '
            'and `"roundtrip_ok"` (bool)), and `"final_files"` (object with key `"encoded.b64"`).'
        ),
        summary_note="Reads `payload.txt`, Base64-encodes it with `mirage/ocaml-base64`, writes `encoded.b64`, and verifies roundtrip.",
    )

    # Extra high-signal c-cube/ocaml-containers tasks (Track A & B) to reach ~40 train
    _add_exec(
        train, errs,
        task_id="w31_ml_tr_cc_option_result_14",
        split="train",
        oss_repo="c-cube/ocaml-containers",
        repo_files=[
            ("src/core/CCOption.ml", "CCOption.ml"),
            ("src/core/CCResult.ml", "CCResult.ml"),
        ],
        driver_code=r"""
#mod_use "CCOption.ml";;
#mod_use "CCResult.ml";;
let () =
  let o1 = CCOption.(some 6 |> map (fun x -> x * 7) |> get_or ~default:0) in
  let o2 = CCOption.(filter (fun x -> x > 10) (some 5) |> get_or ~default:(-1)) in
  let r1 = CCResult.(map_l (fun x -> if x > 0 then Ok (x + 1) else Error "neg") [1; 2; 3]) in
  let r2 = CCResult.(map_l (fun x -> if x > 0 then Ok (x + 1) else Error "neg") [1; -2; 3]) in
  let fmt l = "[" ^ String.concat "," (List.map string_of_int l) ^ "]" in
  let s1 = match r1 with Ok xs -> fmt xs | Error _ -> "[]" in
  let s2 = match r2 with Ok _ -> "ok" | Error e -> e in
  Printf.printf "{\"o1\":%d,\"o2\":%d,\"r1\":%s,\"r2\":\"%s\"}\n" o1 o2 s1 s2
""",
        schema_description=(
            'JSON object with keys `"exit_code"` (int) and `"result"` (object with `"o1"`, `"o2"` (ints), '
            '`"r1"` (list of 3 ints), `"r2"` (string)).'
        ),
        summary_note="Exercises `CCOption` and `CCResult.map_l` monadic list traversal.",
    )

    _add_exec(
        train, errs,
        task_id="w31_ml_tr_cc_hashset_15",
        split="train",
        oss_repo="c-cube/ocaml-containers",
        repo_files=[("src/data/CCHashSet.ml", "CCHashSet.ml")],
        driver_code=r"""
#mod_use "CCHashSet.ml";;
module HS = CCHashSet.Make(String)
let () =
  let a = HS.of_list ["ocaml"; "prolog"; "erlang"] in
  let b = HS.of_list ["prolog"; "forth"] in
  let inter = HS.inter a b |> HS.elements |> List.sort String.compare in
  HS.insert a "forth";
  HS.remove a "erlang";
  let rem = HS.elements a |> List.sort String.compare in
  let fmt l = "[" ^ String.concat "," (List.map (Printf.sprintf "\"%s\"") l) ^ "]" in
  Printf.printf "{\"inter\":%s,\"after\":%s,\"card\":%d}\n" (fmt inter) (fmt rem) (HS.cardinal a)
""",
        schema_description=(
            'JSON object with keys `"exit_code"` (int) and `"result"` (object with `"inter"` (list of strings), '
            '`"after"` (sorted list of strings), `"card"` (int)).'
        ),
        summary_note="Traces mutable hash set intersection, insertion, and removal in `CCHashSet`.",
    )

    _add_exec(
        train, errs,
        task_id="w31_ml_tr_cc_funvec_16",
        split="train",
        oss_repo="c-cube/ocaml-containers",
        repo_files=[("src/data/CCFun_vec.ml", "CCFun_vec.ml")],
        driver_code=r"""
#mod_use "CCFun_vec.ml";;
let () =
  let v0 = CCFun_vec.of_list [10; 20; 30; 40] in
  let v1 = CCFun_vec.push 50 v0 in
  let popped, v2 = CCFun_vec.pop_exn v1 in
  let v3 = CCFun_vec.map (fun x -> x / 10) v2 in
  let fmt l = "[" ^ String.concat "," (List.map string_of_int l) ^ "]" in
  Printf.printf "{\"popped\":%d,\"len0\":%d,\"v3\":%s}\n"
    popped (CCFun_vec.length v0) (fmt (CCFun_vec.to_list v3))
""",
        schema_description=(
            'JSON object with keys `"exit_code"` (int) and `"result"` (object with `"popped"` (int), '
            '`"len0"` (int), `"v3"` (list of 4 ints)).'
        ),
        summary_note="Traces persistent functional vector push/pop/map in `CCFun_vec`.",
    )

    _add_exec(
        train, errs,
        task_id="w31_ml_tr_cc_io_csv_17",
        split="train",
        oss_repo="c-cube/ocaml-containers",
        repo_files=[("src/core/CCIO.ml", "CCIO.ml")],
        extra_input_files={"scores.csv": "alice,90\nbob,75\ncarol,95\ndave,80\n"},
        watch_files=["top.txt"],
        driver_code=r"""
#mod_use "CCIO.ml";;
let () =
  let lines = CCIO.with_in "scores.csv" CCIO.read_lines_l in
  let rows = List.map (fun l ->
    match String.split_on_char ',' l with
    | [n; s] -> (n, int_of_string s)
    | _ -> assert false) lines in
  let high = List.filter (fun (_, s) -> s >= 85) rows |> List.sort (fun (_, a) (_, b) -> compare b a) in
  CCIO.with_out "top.txt" (fun oc ->
    CCIO.write_lines_l oc (List.map (fun (n, s) -> Printf.sprintf "%s:%d" n s) high));
  let names = List.map (fun (n, _) -> Printf.sprintf "\"%s\"" n) high in
  Printf.printf "{\"top_count\":%d,\"names\":[%s]}\n" (List.length high) (String.concat "," names)
""",
        schema_description=(
            'JSON object with keys `"exit_code"` (int), `"result"` (object with `"top_count"` (int) '
            'and `"names"` (list of strings)), and `"final_files"` (object with key `"top.txt"`).'
        ),
        summary_note="Parses `scores.csv` via `CCIO`, filters scores >= 85 descending, and writes `top.txt`.",
    )

    _add_bugfix(
        train, errs,
        task_id="w31_ml_tr_bug_cc_zipper_remove_11",
        split="train",
        oss_repo="c-cube/ocaml-containers",
        repo_files=[("src/data/CCZipper.ml", "CCZipper.ml")],
        bug_file="CCZipper.ml",
        bug_old="let to_list (l, r) = List.rev_append l r",
        bug_new="let to_list (l, r) = List.append l r",
        bug_description="CCZipper.to_list uses List.append instead of List.rev_append, reversing the left half",
        test_driver=r"""
#mod_use "CCZipper.ml";;
let () =
  let z = CCZipper.make [1; 2; 3; 4] |> CCZipper.right |> CCZipper.right in
  assert (CCZipper.to_list z = [1; 2; 3; 4]);
  print_endline "WAVE31_PASS"
""",
    )

    _add_bugfix(
        train, errs,
        task_id="w31_ml_tr_bug_cc_queue_len_12",
        split="train",
        oss_repo="c-cube/ocaml-containers",
        repo_files=[("src/data/CCSimple_queue.ml", "CCSimple_queue.ml")],
        bug_file="CCSimple_queue.ml",
        bug_old="let length q = List.length q.hd + List.length q.tl",
        bug_new="let length q = List.length q.hd",
        bug_description="CCSimple_queue.length ignores the back list q.tl",
        test_driver=r"""
#mod_use "CCSimple_queue.ml";;
let () =
  let q = CCSimple_queue.empty |> CCSimple_queue.push 1 |> CCSimple_queue.push 2 |> CCSimple_queue.push 3 in
  assert (CCSimple_queue.length q = 3);
  print_endline "WAVE31_PASS"
""",
    )

    _add_bugfix(
        train, errs,
        task_id="w31_ml_tr_bug_cc_immutarray_append_13",
        split="train",
        oss_repo="c-cube/ocaml-containers",
        repo_files=[("src/data/CCImmutArray.ml", "CCImmutArray.ml")],
        bug_file="CCImmutArray.ml",
        bug_old="      if i < na then\n        a.(i)\n      else\n        b.(i - na))",
        bug_new="      if i <= na then\n        a.(i)\n      else\n        b.(i - na))",
        bug_description="append checks `i <= na` instead of `i < na`, causing an out-of-bounds index on a.(na)",
        test_driver=r"""
#mod_use "CCImmutArray.ml";;
let () =
  let c = CCImmutArray.append (CCImmutArray.of_list [1; 2]) (CCImmutArray.of_list [3; 4; 5]) in
  assert (CCImmutArray.to_list c = [1; 2; 3; 4; 5]);
  print_endline "WAVE31_PASS"
""",
    )

    _add_bugfix(
        train, errs,
        task_id="w31_ml_tr_bug_cc_ord_opp_14",
        split="train",
        oss_repo="c-cube/ocaml-containers",
        repo_files=[("src/core/CCOrd.ml", "CCOrd.ml")],
        bug_file="CCOrd.ml",
        bug_old="let opp f x y = -f x y",
        bug_new="let opp f x y = f x y",
        bug_description="CCOrd.opp fails to negate the comparison result",
        test_driver=r"""
#mod_use "CCOrd.ml";;
let () =
  let xs = List.sort (CCOrd.opp CCOrd.int) [3; 1; 4; 2] in
  assert (xs = [4; 3; 2; 1]);
  print_endline "WAVE31_PASS"
""",
    )

    _add_bugfix(
        train, errs,
        task_id="w31_ml_tr_bug_cc_lazylist_filter_15",
        split="train",
        oss_repo="c-cube/ocaml-containers",
        repo_files=[("src/data/CCLazy_list.ml", "CCLazy_list.ml")],
        bug_file="CCLazy_list.ml",
        bug_old="    | (lazy (Cons (x, tl))) when f x -> Cons (x, lazy (aux f tl))\n    | (lazy (Cons (_, tl))) -> aux f tl",
        bug_new="    | (lazy (Cons (x, tl))) when not (f x) -> Cons (x, lazy (aux f tl))\n    | (lazy (Cons (_, tl))) -> aux f tl",
        bug_description="CCLazy_list.filter keeps elements where `not (f x)` instead of `f x`",
        test_driver=r"""
#mod_use "CCLazy_list.ml";;
let rec to_list l = match CCLazy_list.head l with
  | None -> [] | Some (x, tl) -> x :: to_list tl
let () =
  let l = List.fold_right CCLazy_list.cons [1; 2; 3; 4; 5; 6] CCLazy_list.empty in
  assert (to_list (CCLazy_list.filter ~f:(fun x -> x mod 2 = 0) l) = [2; 4; 6]);
  print_endline "WAVE31_PASS"
""",
    )

    _add_bugfix(
        train, errs,
        task_id="w31_ml_tr_bug_cc_byteslice_sub_16",
        split="train",
        oss_repo="c-cube/ocaml-containers",
        repo_files=[("src/core/CCByte_slice.ml", "CCByte_slice.ml")],
        bug_file="CCByte_slice.ml",
        bug_old="let sub self off len =\n  if off + len > self.len then invalid_arg \"Bslice: invalid length\";\n  { bs = self.bs; off = self.off + off; len }",
        bug_new="let sub self off len =\n  if off + len > self.len then invalid_arg \"Bslice: invalid length\";\n  { bs = self.bs; off; len }",
        bug_description="sub drops self.off when computing the child slice offset",
        test_driver=r"""
#mod_use "CCByte_slice.ml";;
let () =
  let s = CCByte_slice.of_string "0123456789" in
  CCByte_slice.consume s 3;
  let sub = CCByte_slice.sub s 2 3 in
  assert (CCByte_slice.contents sub = "567");
  print_endline "WAVE31_PASS"
""",
    )

    _add_bugfix(
        train, errs,
        task_id="w31_ml_tr_bug_cc_char_upper_17",
        split="train",
        oss_repo="c-cube/ocaml-containers",
        repo_files=[("src/core/CCChar.ml", "CCChar.ml")],
        bug_file="CCChar.ml",
        bug_old="let is_uppercase_ascii c = c > '\\064' && c < '\\091'",
        bug_new="let is_uppercase_ascii c = c > '\\065' && c < '\\091'",
        bug_description="is_uppercase_ascii excludes 'A' by checking c > '\\065' instead of '\\064'",
        test_driver=r"""
#mod_use "CCChar.ml";;
let () =
  assert (CCChar.is_uppercase_ascii 'A');
  assert (CCChar.is_uppercase_ascii 'Z');
  assert (not (CCChar.is_uppercase_ascii 'a'));
  print_endline "WAVE31_PASS"
""",
    )

    # =========================================================================
    # EVAL REPO 1: mirage/ocaml-ipaddr (ISC) — Disjoint from ALL train repos!
    # =========================================================================
    _add_exec(
        ev, errs,
        task_id="w31_ml_ev_macaddr_io_01",
        split="eval",
        oss_repo="mirage/ocaml-ipaddr",
        repo_files=[("lib/macaddr.ml", "Macaddr.ml")],
        extra_input_files={"macs.txt": "02:1a:2b:3c:4d:5e\nff:ff:ff:ff:ff:ff\n00:16:3e:01:02:03\n"},
        watch_files=["norm.txt"],
        driver_code=r"""
#mod_use "Macaddr.ml";;
let () =
  let ic = open_in "macs.txt" in
  let lines = [input_line ic; input_line ic; input_line ic] in
  close_in ic;
  let macs = List.map Macaddr.of_string_exn lines in
  let oc = open_out "norm.txt" in
  List.iter (fun m -> Printf.fprintf oc "%s\n" (Macaddr.to_string ~sep:'-' m)) macs;
  close_out oc;
  let locals = List.map Macaddr.is_local macs in
  let unicasts = List.map Macaddr.is_unicast macs in
  let fmt_b l = "[" ^ String.concat "," (List.map string_of_bool l) ^ "]" in
  Printf.printf "{\"locals\":%s,\"unicasts\":%s,\"oui0\":%d}\n"
    (fmt_b locals) (fmt_b unicasts) (Macaddr.get_oui (List.nth macs 2))
""",
        schema_description=(
            'JSON object with keys `"exit_code"` (int), `"result"` (object with `"locals"` (list of 3 bools), '
            '`"unicasts"` (list of 3 bools), `"oui0"` (int)), and `"final_files"` (object with `"norm.txt"`).'
        ),
        summary_note="Parses MAC addresses from `macs.txt`, checks local/unicast bits and OUI, and writes hyphen-formatted `norm.txt`.",
    )

    _add_bugfix(
        ev, errs,
        task_id="w31_ml_ev_bug_macaddr_01",
        split="eval",
        oss_repo="mirage/ocaml-ipaddr",
        repo_files=[("lib/macaddr.ml", "Macaddr.ml")],
        bug_file="Macaddr.ml",
        bug_old="let hex_byte x i =\n  (hex_digit (String.get x i) lsl 4) + hex_digit (String.get x (succ i))",
        bug_new="let hex_byte x i =\n  (hex_digit (String.get x (succ i)) lsl 4) + hex_digit (String.get x i)",
        bug_description="hex_byte swaps high and low nibbles when parsing each hex octet",
        test_driver=r"""
#mod_use "Macaddr.ml";;
let () =
  let m = Macaddr.of_string_exn "01:23:45:67:89:ab" in
  assert (Macaddr.to_string m = "01:23:45:67:89:ab");
  print_endline "WAVE31_PASS"
""",
    )

    # =========================================================================
    # EVAL REPO 2: ocaml-community/biniou (BSD-3-Clause) — Disjoint!
    # =========================================================================
    _add_exec(
        ev, errs,
        task_id="w31_ml_ev_biniou_vint_02",
        split="eval",
        oss_repo="ocaml-community/biniou",
        repo_files=[
            ("src/bi_util.ml", "Bi_util.ml"),
            ("src/bi_share.ml", "Bi_share.ml"),
            ("src/bi_outbuf.ml", "Bi_outbuf.ml"),
            ("src/bi_inbuf.ml", "Bi_inbuf.ml"),
            ("src/bi_vint.ml", "Bi_vint.ml"),
        ],
        driver_code=r"""
#mod_use "Bi_util.ml";;
#mod_use "Bi_share.ml";;
#mod_use "Bi_outbuf.ml";;
#mod_use "Bi_inbuf.ml";;
#mod_use "Bi_vint.ml";;
let () =
  let zz = List.map Bi_vint.unsigned_of_signed [0; -1; 1; -2; 2; -10] in
  let buf = Bi_outbuf.create 16 in
  List.iter (Bi_vint.write_svint buf) [0; 127; -64; 300];
  let bytes_str = Bi_outbuf.contents buf in
  let ib = Bi_inbuf.from_string bytes_str in
  let dec = [Bi_vint.read_svint ib; Bi_vint.read_svint ib; Bi_vint.read_svint ib; Bi_vint.read_svint ib] in
  let fmt l = "[" ^ String.concat "," (List.map string_of_int l) ^ "]" in
  Printf.printf "{\"zigzag\":%s,\"encoded_len\":%d,\"decoded\":%s}\n"
    (fmt zz) (String.length bytes_str) (fmt dec)
""",
        schema_description=(
            'JSON object with keys `"exit_code"` (int) and `"result"` (object with `"zigzag"` (list of 6 ints), '
            '`"encoded_len"` (int), `"decoded"` (list of 4 ints)).'
        ),
        summary_note="Encodes and decodes signed ZigZag variable-length integers via `ocaml-community/biniou` `Bi_vint`.",
    )

    _add_bugfix(
        ev, errs,
        task_id="w31_ml_ev_bug_biniou_vint_02",
        split="eval",
        oss_repo="ocaml-community/biniou",
        repo_files=[
            ("src/bi_util.ml", "Bi_util.ml"),
            ("src/bi_share.ml", "Bi_share.ml"),
            ("src/bi_outbuf.ml", "Bi_outbuf.ml"),
            ("src/bi_inbuf.ml", "Bi_inbuf.ml"),
            ("src/bi_vint.ml", "Bi_vint.ml"),
        ],
        bug_file="Bi_vint.ml",
        bug_old="let signed_of_unsigned i =\n  if i land 1 = 0 then i lsr 1\n  else -1 - (i lsr 1)",
        bug_new="let signed_of_unsigned i =\n  if i land 1 = 0 then i lsr 1\n  else -(i lsr 1)",
        bug_description="signed_of_unsigned decodes odd ZigZag integers off by +1 (missing the -1 offset)",
        test_driver=r"""
#mod_use "Bi_util.ml";;
#mod_use "Bi_share.ml";;
#mod_use "Bi_outbuf.ml";;
#mod_use "Bi_inbuf.ml";;
#mod_use "Bi_vint.ml";;
let () =
  List.iter (fun x ->
    let u = Bi_vint.unsigned_of_signed x in
    assert (Bi_vint.signed_of_unsigned u = x)
  ) [0; 1; -1; 2; -2; 42; -42; -1000];
  print_endline "WAVE31_PASS"
""",
    )

    _add_bugfix(
        ev, errs,
        task_id="w31_ml_ev_bug_biniou_util_03",
        split="eval",
        oss_repo="ocaml-community/biniou",
        repo_files=[("src/bi_util.ml", "Bi_util.ml")],
        bug_file="Bi_util.ml",
        bug_old="let string4_of_int x =\n  let s = Bytes.create 4 in\n  for i = 0 to 3 do\n    Bytes.set s (3-i) (Char.chr (0xff land (x lsr (8 * i))))\n  done;\n  Bytes.to_string s",
        bug_new="let string4_of_int x =\n  let s = Bytes.create 4 in\n  for i = 0 to 3 do\n    Bytes.set s i (Char.chr (0xff land (x lsr (8 * i))))\n  done;\n  Bytes.to_string s",
        bug_description="string4_of_int writes bytes in little-endian order instead of big-endian (3 - i)",
        test_driver=r"""
#mod_use "Bi_util.ml";;
let () =
  let s = Bi_util.string4_of_int 0x01020304 in
  assert (s = "\x01\x02\x03\x04");
  print_endline "WAVE31_PASS"
""",
    )

    # =========================================================================
    # EVAL REPO 3: dbuenzli/astring (ISC) — Disjoint from ALL train repos!
    # =========================================================================
    _add_exec(
        ev, errs,
        task_id="w31_ml_ev_astring_03",
        split="eval",
        oss_repo="dbuenzli/astring",
        repo_files=[
            ("src/astring_unsafe.ml", "Astring_unsafe.ml"),
            ("src/astring_base.ml", "Astring_base.ml"),
            ("src/astring_escape.ml", "Astring_escape.ml"),
            ("src/astring_char.ml", "Astring_char.ml"),
        ],
        driver_code=r"""
#mod_use "Astring_unsafe.ml";;
#mod_use "Astring_base.ml";;
#mod_use "Astring_escape.ml";;
#mod_use "Astring_char.ml";;
let () =
  let s = "0x1aF9!" in
  let hex_ok = Astring_base.for_all Astring_char.Ascii.is_hex_digit s ~first:2 ~last:5 in
  let has_bang = Astring_base.exists (fun c -> c = '!') s ~first:0 ~last:6 in
  let upper_sum = Astring_base.fold_left (fun acc c ->
    if Astring_char.Ascii.is_upper (Astring_char.Ascii.uppercase c) then acc + 1 else acc) 0 s ~first:2 ~last:5 in
  Printf.printf "{\"hex_ok\":%b,\"has_bang\":%b,\"alpha_count\":%d}\n" hex_ok has_bang upper_sum
""",
        schema_description=(
            'JSON object with keys `"exit_code"` (int) and `"result"` (object with `"hex_ok"` (bool), '
            '`"has_bang"` (bool), `"alpha_count"` (int)).'
        ),
        summary_note="Traces `Astring_base` slice predicates/folds and `Astring_char.Ascii` classification.",
    )

    _add_bugfix(
        ev, errs,
        task_id="w31_ml_ev_bug_astring_char_04",
        split="eval",
        oss_repo="dbuenzli/astring",
        repo_files=[
            ("src/astring_unsafe.ml", "Astring_unsafe.ml"),
            ("src/astring_base.ml", "Astring_base.ml"),
            ("src/astring_escape.ml", "Astring_escape.ml"),
            ("src/astring_char.ml", "Astring_char.ml"),
        ],
        bug_file="Astring_char.ml",
        bug_old="  let is_hex_digit = function\n  | '0' .. '9' | 'A' .. 'F' | 'a' .. 'f' -> true\n  | _ -> false",
        bug_new="  let is_hex_digit = function\n  | '0' .. '9' | 'A' .. 'F' -> true\n  | _ -> false",
        bug_description="Ascii.is_hex_digit rejects lowercase hexadecimal letters 'a'..'f'",
        test_driver=r"""
#mod_use "Astring_unsafe.ml";;
#mod_use "Astring_base.ml";;
#mod_use "Astring_escape.ml";;
#mod_use "Astring_char.ml";;
let () =
  assert (Astring_char.Ascii.is_hex_digit 'a');
  assert (Astring_char.Ascii.is_hex_digit 'f');
  assert (Astring_char.Ascii.is_hex_digit 'F');
  assert (not (Astring_char.Ascii.is_hex_digit 'g'));
  print_endline "WAVE31_PASS"
""",
    )

    _add_bugfix(
        ev, errs,
        task_id="w31_ml_ev_bug_astring_base_05",
        split="eval",
        oss_repo="dbuenzli/astring",
        repo_files=[
            ("src/astring_unsafe.ml", "Astring_unsafe.ml"),
            ("src/astring_base.ml", "Astring_base.ml"),
        ],
        bug_file="Astring_base.ml",
        bug_old="let fold_right f s acc ~first ~last =\n  let rec loop i acc =\n    if i < first then acc else\n    loop (i - 1) (f (string_unsafe_get s i) acc)\n  in\n  loop last acc",
        bug_new="let fold_right f s acc ~first ~last =\n  let rec loop i acc =\n    if i <= first then acc else\n    loop (i - 1) (f (string_unsafe_get s i) acc)\n  in\n  loop last acc",
        bug_description="fold_right stops at i <= first instead of i < first, dropping the first character in the slice",
        test_driver=r"""
#mod_use "Astring_unsafe.ml";;
#mod_use "Astring_base.ml";;
let () =
  let cs = Astring_base.fold_right (fun c acc -> c :: acc) "abcdef" [] ~first:1 ~last:4 in
  assert (cs = ['b'; 'c'; 'd'; 'e']);
  print_endline "WAVE31_PASS"
""",
    )

    # =========================================================================
    # EVAL REPO 4: c-cube/spelll (ISC) — Levenshtein automaton (Disjoint!)
    # =========================================================================
    _add_exec(
        ev, errs,
        task_id="w31_ml_ev_spelll_04",
        split="eval",
        oss_repo="c-cube/spelll",
        repo_files=[("src/Spelll.ml", "Spelll.ml")],
        driver_code=r"""
#mod_use "Spelll.ml";;
let () =
  let idx = Spelll.Index.of_list [("ocaml", 1); ("camel", 2); ("scale", 3); ("prolog", 4); ("calm", 5)] in
  let aut = Spelll.of_string ~limit:2 "ocaml" in
  let hits = Spelll.Index.retrieve_l ~limit:2 idx "ocaml"
    |> List.sort Int.compare in
  let m1 = Spelll.match_with aut "camel" in
  let m2 = Spelll.match_with aut "prolog" in
  let fmt l = "[" ^ String.concat "," (List.map string_of_int l) ^ "]" in
  Printf.printf "{\"hits\":%s,\"match_camel\":%b,\"match_prolog\":%b}\n" (fmt hits) m1 m2
""",
        schema_description=(
            'JSON object with keys `"exit_code"` (int) and `"result"` (object with `"hits"` (sorted list of ints), '
            '`"match_camel"` (bool), `"match_prolog"` (bool)).'
        ),
        summary_note="Runs Levenshtein edit-distance <= 2 automaton retrieval in `c-cube/spelll`.",
    )

    _add_exec(
        ev, errs,
        task_id="w31_ml_ev_biniou_bits_05",
        split="eval",
        oss_repo="ocaml-community/biniou",
        repo_files=[("src/bi_util.ml", "Bi_util.ml")],
        driver_code=r"""
#mod_use "Bi_util.ml";;
let () =
  let b4 = Bi_util.string4_of_int 0x00010203 in
  let bytes = List.init 4 (fun i -> Char.code b4.[i]) in
  let bits = String.trim (Bi_util.print_bits "\xA5\x3C") in
  let fmt l = "[" ^ String.concat "," (List.map string_of_int l) ^ "]" in
  Printf.printf "{\"bytes\":%s,\"bits\":\"%s\"}\n" (fmt bytes) bits
""",
        schema_description=(
            'JSON object with keys `"exit_code"` (int) and `"result"` (object with `"bytes"` (list of 4 ints) '
            'and `"bits"` (string)).'
        ),
        summary_note="Formats big-endian 4-byte integer and binary bit-string via `Bi_util`.",
    )

    return train, ev, errs
