#!/usr/bin/env python3
"""Wave 38 jq real-OSS task specifications.

9 strictly disjoint permissive OSS jq repositories (30 rows total):
  - Train (6 repos x 4 tasks = 24 rows: 2 exec_json + 2 native_bugfix per repo):
      1. nichtich/jq-jsonpointer       (MIT)        — RFC 6901 JSON Pointer parsing & evaluation
      2. xPMo/jq-i3                    (MIT)        — recursive i3 window tree traversal
      3. heaths/jq                     (MIT)        — SemVer parsing/sorting & TSV table formatting
      4. gsleeman/jq-cidr              (MIT)        — IPv4 CIDR subnet & range arithmetic
      5. docker-library/meta-scripts   (Apache-2.0) — OCI platform/manifest normalization & deploy
      6. calilkhalil/jq-forensics      (Unlicense)  — WebKit/Cocoa/Unix timestamps & IOC defanging
  - Eval (3 repos x 2 tasks = 6 rows: 1 exec_json + 1 native_bugfix per repo):
      7. nichtich/jq-wikidata          (MIT)        — Wikidata item/lexeme/claim/snak reduction
      8. stanch/jq-modules             (MIT)        — CloudFormation security-group JSON Graph cata
      9. kvnsmth/jq-roam               (MIT)        — Roam Research recursive block-ref expansion
"""

from __future__ import annotations

import json
from typing import Any

from wave38_prolog_functional_rtl_jq import (
    build_bugfix_row,
    build_exec_row,
    read_repo_file,
)


def _j(obj: Any) -> str:
    return json.dumps(obj, indent=2, ensure_ascii=False) + "\n"


# ---------------------------------------------------------------------------
# Train Repo 1: nichtich/jq-jsonpointer (MIT)
# ---------------------------------------------------------------------------

def _jq_jsonpointer_rows() -> list[dict[str, Any]]:
    repo = "nichtich/jq-jsonpointer"
    jp = read_repo_file("jq", repo, "jsonpointer.jq")

    doc1 = {
        "foo": ["bar", "baz"],
        "": 0,
        "a/b": 1,
        "c%d": 2,
        "e^f": 3,
        "m~n": 8,
        "~1": "tilde_one",
        "nested": [{"x": [10, 20, 30]}, {"a/b~c": True}],
    }
    driver_exec_1 = """include "jsonpointer";
{
  root_keys: (pointer("") | keys | sort),
  foo_0: pointer("/foo/0"),
  foo_1: pointer("/foo/1"),
  empty_key: pointer("/"),
  slash_key: pointer("/a~1b"),
  tilde_key: pointer("/m~0n"),
  tilde_one_key: pointer("/~01"),
  nested_num: pointer("/nested/0/x/2"),
  nested_bool: pointer("/nested/1/a~1b~0c"),
  leading_zero_empty: ([pointer("/foo/01")] | length),
  missing_key: pointer("/does/not/exist")
}
"""
    row_exec_1 = build_exec_row(
        task_id="wave38_jq_jsonpointer_exec_1",
        split="train",
        language="jq",
        oss_repo=repo,
        oss_files=["jsonpointer.jq"],
        workspace_files={"jsonpointer.jq": jp, "driver.jq": driver_exec_1, "doc.json": _j(doc1)},
        run_config={"entry": "driver.jq", "input_file": "doc.json", "jq_lib_dirs": ["."], "jq_flags": ["-c"]},
        initial_input_files=["doc.json"],
        schema_description=(
            "Flat JSON object with keys: `root_keys` (array of strings), `foo_0` (string), "
            "`foo_1` (string), `empty_key` (int), `slash_key` (int), `tilde_key` (int), "
            "`tilde_one_key` (string), `nested_num` (int), `nested_bool` (bool), "
            "`leading_zero_empty` (int), `missing_key` (null)."
        ),
        subtopic="rfc6901_pointer_resolution",
    )

    doc2 = {
        "pointers": ["", "/", "/a/b", "/a~1b/c~0d/~01", "/arr/0/val", "no_leading_slash", "/arr/10"],
        "target": {"arr": [{"val": "zero"}, {"val": "one"}]},
    }
    driver_exec_2 = """include "jsonpointer";
{
  tokenized: [
    .pointers[] | {
      raw: .,
      ok: (try (pointer_tokens | true) catch false),
      tokens: (try pointer_tokens catch null)
    }
  ],
  val_zero: (.target | pointer_get(["arr", "0", "val"])),
  val_oob: (.target | pointer_get(["arr", "5", "val"])),
  non_array_idx: (.target | [pointer("/arr/0/val/0")] | length)
}
"""
    row_exec_2 = build_exec_row(
        task_id="wave38_jq_jsonpointer_exec_2",
        split="train",
        language="jq",
        oss_repo=repo,
        oss_files=["jsonpointer.jq"],
        workspace_files={"jsonpointer.jq": jp, "driver.jq": driver_exec_2, "input.json": _j(doc2)},
        run_config={"entry": "driver.jq", "input_file": "input.json", "jq_lib_dirs": ["."], "jq_flags": ["-c"]},
        initial_input_files=["input.json"],
        schema_description=(
            "JSON object with keys: `tokenized` (array of `{raw, ok, tokens}` objects), "
            "`val_zero` (string), `val_oob` (null), `non_array_idx` (int)."
        ),
        subtopic="rfc6901_pointer_tokens_and_errors",
    )

    # Bugfix 1: reversed ~0 / ~1 unescaping order (turns ~01 into "/" instead of "~1")
    driver_bf_1 = """include "jsonpointer";
def assert_eq($name; $got; $exp):
  if $got == $exp then . else ("FAIL " + $name + ": got=" + ($got|tojson) + " expected=" + ($exp|tojson) + "\\n" | halt_error(1)) end;

(
  assert_eq("tilde_one_tok"; ("/~01" | pointer_tokens); ["~1"]) |
  assert_eq("slash_tok"; ("/a~1b" | pointer_tokens); ["a/b"]) |
  assert_eq("mixed_tok"; ("/x~01y~10z" | pointer_tokens); ["x~1y/0z"]) |
  assert_eq("lookup_tilde1"; ({"~1": 42, "/": 99} | pointer("/~01")); 42) |
  "WAVE38_PASS"
)
"""
    row_bf_1 = build_bugfix_row(
        task_id="wave38_jq_jsonpointer_bugfix_1",
        split="train",
        language="jq",
        oss_repo=repo,
        oss_files=["jsonpointer.jq"],
        clean_workspace_files={"jsonpointer.jq": jp, "driver.jq": driver_bf_1},
        bug_file="jsonpointer.jq",
        bug_old='      .[1:] | map(gsub("~1";"/";"g")|gsub("~0";"~";"g"))',
        bug_new='      .[1:] | map(gsub("~0";"~";"g")|gsub("~1";"/";"g"))',
        run_config={"entry": "driver.jq", "jq_lib_dirs": ["."], "jq_flags": ["-rn"]},
        subtopic="rfc6901_unescape_order",
    )

    # Bugfix 2: array index regex accepts leading zeros like "01"
    driver_bf_2 = """include "jsonpointer";
def assert_eq($name; $got; $exp):
  if $got == $exp then . else ("FAIL " + $name + ": got=" + ($got|tojson) + " expected=" + ($exp|tojson) + "\\n" | halt_error(1)) end;

(
  assert_eq("idx_0"; (["a","b","c"] | pointer("/0")); "a") |
  assert_eq("idx_2"; (["a","b","c"] | pointer("/2")); "c") |
  assert_eq("leading_zero_01"; (["a","b","c"] | pointer("/01")); null) |
  assert_eq("leading_zero_00"; (["a","b","c"] | pointer("/00")); null) |
  assert_eq("dash_null"; (["a","b"] | pointer("/-")); null) |
  "WAVE38_PASS"
)
"""
    row_bf_2 = build_bugfix_row(
        task_id="wave38_jq_jsonpointer_bugfix_2",
        split="train",
        language="jq",
        oss_repo=repo,
        oss_files=["jsonpointer.jq"],
        clean_workspace_files={"jsonpointer.jq": jp, "driver.jq": driver_bf_2},
        bug_file="jsonpointer.jq",
        bug_old='    elif $token|test("^0$|^[1-9][0-9]*$") then',
        bug_new='    elif $token|test("^[0-9]+$") then',
        run_config={"entry": "driver.jq", "jq_lib_dirs": ["."], "jq_flags": ["-rn"]},
        subtopic="rfc6901_array_index_leading_zero",
    )

    return [row_exec_1, row_exec_2, row_bf_1, row_bf_2]


# ---------------------------------------------------------------------------
# Train Repo 2: xPMo/jq-i3 (MIT)
# ---------------------------------------------------------------------------

def _jq_i3_rows() -> list[dict[str, Any]]:
    repo = "xPMo/jq-i3"
    i3_jq = read_repo_file("jq", repo, "jq/i3.jq")

    tree1 = {
        "id": 1,
        "type": "root",
        "name": "root",
        "focused": False,
        "focus": [2],
        "floating_nodes": [],
        "nodes": [
            {
                "id": 2,
                "type": "output",
                "name": "DP-1",
                "focused": False,
                "focus": [3, 6],
                "floating_nodes": [],
                "nodes": [
                    {
                        "id": 3,
                        "type": "workspace",
                        "name": "dev",
                        "focused": False,
                        "focus": [5, 4],
                        "nodes": [
                            {"id": 4, "type": "con", "name": "vim", "focused": False, "focus": [], "nodes": [], "floating_nodes": []},
                            {"id": 5, "type": "con", "name": "term", "focused": True, "focus": [], "nodes": [], "floating_nodes": []},
                        ],
                        "floating_nodes": [
                            {"id": 9, "type": "floating_con", "name": "calc", "focused": False, "focus": [], "nodes": [], "floating_nodes": []},
                        ],
                    },
                    {
                        "id": 6,
                        "type": "workspace",
                        "name": "web",
                        "focused": False,
                        "focus": [7],
                        "nodes": [
                            {"id": 7, "type": "con", "name": "browser", "focused": False, "focus": [], "nodes": [], "floating_nodes": []},
                        ],
                        "floating_nodes": [],
                    },
                ],
            }
        ],
    }

    driver_exec_1 = """include "i3";
{
  all_windows: [windows | {output, workspace, name, id}],
  dev_windows: [windows(contains({name: "dev", type: "workspace"})) | .name],
  focused_stack_ids: ([stack] | map(map(.id))),
  focus_chain_ids: ([focus_stack] | map(map(.id)))
}
"""
    row_exec_1 = build_exec_row(
        task_id="wave38_jq_i3_exec_1",
        split="train",
        language="jq",
        oss_repo=repo,
        oss_files=["jq/i3.jq"],
        workspace_files={"i3.jq": i3_jq, "driver.jq": driver_exec_1, "tree.json": _j(tree1)},
        run_config={"entry": "driver.jq", "input_file": "tree.json", "jq_lib_dirs": ["."], "jq_flags": ["-c"]},
        initial_input_files=["tree.json"],
        schema_description=(
            "JSON object with keys: `all_windows` (array of `{output, workspace, name, id}`), "
            "`dev_windows` (array of strings), `focused_stack_ids` (array of int arrays), "
            "`focus_chain_ids` (array of int arrays)."
        ),
        subtopic="recursive_window_tree_walk",
    )

    tree2 = {
        "id": 10,
        "type": "root",
        "name": "root",
        "focused": False,
        "focus": [20],
        "floating_nodes": [],
        "nodes": [
            {
                "id": 20,
                "type": "output",
                "name": "HDMI-1",
                "focused": False,
                "focus": [30],
                "floating_nodes": [],
                "nodes": [
                    {
                        "id": 30,
                        "type": "workspace",
                        "name": "ops",
                        "focused": False,
                        "focus": [32, 31],
                        "nodes": [
                            {
                                "id": 31,
                                "type": "con",
                                "name": "split",
                                "focused": False,
                                "focus": [41, 40],
                                "nodes": [
                                    {"id": 40, "type": "con", "name": "logs", "focused": False, "focus": [], "nodes": [], "floating_nodes": []},
                                    {"id": 41, "type": "con", "name": "metrics", "focused": False, "focus": [], "nodes": [], "floating_nodes": []},
                                ],
                                "floating_nodes": [],
                            }
                        ],
                        "floating_nodes": [
                            {"id": 32, "type": "floating_con", "name": "alert", "focused": True, "focus": [], "nodes": [], "floating_nodes": []},
                        ],
                    }
                ],
            }
        ],
    }

    driver_exec_2 = """include "i3";
{
  focus_from_root: ([focus_stack] | map(map(.name))),
  focus_from_split: ([focus_stack(.name == "split")] | map(map(.name))),
  stack_metrics: ([stack(.name == "metrics")] | map(map(.id))),
  ops_win_count: ([windows(contains({name: "ops", type: "workspace"}))] | length),
  ops_win_names: [windows(contains({name: "ops", type: "workspace"})) | .name]
}
"""
    row_exec_2 = build_exec_row(
        task_id="wave38_jq_i3_exec_2",
        split="train",
        language="jq",
        oss_repo=repo,
        oss_files=["jq/i3.jq"],
        workspace_files={"i3.jq": i3_jq, "driver.jq": driver_exec_2, "tree2.json": _j(tree2)},
        run_config={"entry": "driver.jq", "input_file": "tree2.json", "jq_lib_dirs": ["."], "jq_flags": ["-c"]},
        initial_input_files=["tree2.json"],
        schema_description=(
            "JSON object with keys: `focus_from_root` (array of string arrays), "
            "`focus_from_split` (array of string arrays), `stack_metrics` (array of int arrays), "
            "`ops_win_count` (int), `ops_win_names` (array of strings)."
        ),
        subtopic="focus_stack_and_floating_nodes",
    )

    # Bugfix 1: windows drops floating_nodes
    driver_bf_1 = """include "i3";
def assert_eq($name; $got; $exp):
  if $got == $exp then . else ("FAIL " + $name + ": got=" + ($got|tojson) + " expected=" + ($exp|tojson) + "\\n" | halt_error(1)) end;

(
  assert_eq("all_names"; [windows | .name]; ["vim", "term", "calc", "browser"]) |
  assert_eq("dev_names"; [windows(contains({name: "dev", type: "workspace"})) | .name]; ["vim", "term", "calc"]) |
  "WAVE38_PASS"
)
"""
    row_bf_1 = build_bugfix_row(
        task_id="wave38_jq_i3_bugfix_1",
        split="train",
        language="jq",
        oss_repo=repo,
        oss_files=["jq/i3.jq"],
        clean_workspace_files={"i3.jq": i3_jq, "driver.jq": driver_bf_1, "tree.json": _j(tree1)},
        bug_file="i3.jq",
        bug_old="def windows:\n\t.nodes + .floating_nodes | .[] |",
        bug_new="def windows:\n\t.nodes | .[] |",
        run_config={"entry": "driver.jq", "input_file": "tree.json", "jq_lib_dirs": ["."], "jq_flags": ["-r"]},
        initial_input_files=["tree.json"],
        subtopic="floating_nodes_traversal",
    )

    # Bugfix 2: focus_stack swaps target match condition
    driver_bf_2 = """include "i3";
def assert_eq($name; $got; $exp):
  if $got == $exp then . else ("FAIL " + $name + ": got=" + ($got|tojson) + " expected=" + ($exp|tojson) + "\\n" | halt_error(1)) end;

(
  assert_eq("focus_ids"; ([focus_stack] | map(map(.id))); [[1, 2, 3, 5]]) |
  assert_eq("focus_web"; ([focus_stack(.name == "web")] | map(map(.id))); [[1, 2, 6, 7]]) |
  "WAVE38_PASS"
)
"""
    row_bf_2 = build_bugfix_row(
        task_id="wave38_jq_i3_bugfix_2",
        split="train",
        language="jq",
        oss_repo=repo,
        oss_files=["jq/i3.jq"],
        clean_workspace_files={"i3.jq": i3_jq, "driver.jq": driver_bf_2, "tree.json": _j(tree1)},
        bug_file="i3.jq",
        bug_old=(
            "\t\t\t\t(select(.id == $target) | focus_stack(condition; true )),\n"
            "\t\t\t\t(select(.id != $target) | focus_stack(condition; false))"
        ),
        bug_new=(
            "\t\t\t\t(select(.id == $target) | focus_stack(condition; false)),\n"
            "\t\t\t\t(select(.id != $target) | focus_stack(condition; true ))"
        ),
        run_config={"entry": "driver.jq", "input_file": "tree.json", "jq_lib_dirs": ["."], "jq_flags": ["-r"]},
        initial_input_files=["tree.json"],
        subtopic="focus_stack_target_branch",
    )

    return [row_exec_1, row_exec_2, row_bf_1, row_bf_2]


# ---------------------------------------------------------------------------
# Train Repo 3: heaths/jq (MIT)
# ---------------------------------------------------------------------------

def _jq_heaths_rows() -> list[dict[str, Any]]:
    repo = "heaths/jq"
    version_jq = read_repo_file("jq", repo, "version.jq")
    format_jq = read_repo_file("jq", repo, "format.jq")
    table_jq = read_repo_file("jq", repo, "internal/table.jq")

    # 1. exec_json: SemVer parsing, build-metadata stripping, pre-release ordering & release filtering
    vers_in = [
        "1.2.0-beta.2",
        "1.2.0",
        "1.2.0-alpha.10",
        "1.2.0-alpha.2",
        "1.10.0+build.99",
        "0.9.5-rc.1+sha.abc",
        "2.0.0",
    ]
    driver_exec_1 = """include "version";
{
  sorted: sort_by(toversion),
  parsed_sample: ("1.2.0-alpha.10+meta.1" | toversion),
  parsed_release: ("2.0.0+build.7" | toversion),
  releases_only: map(select(toversion | release)),
  all_with_pre: map(select(toversion | release(true))) | length,
  latest_release: (map(select(toversion | release)) | max_by(toversion))
}
"""
    row_exec_1 = build_exec_row(
        task_id="wave38_jq_heaths_exec_1",
        split="train",
        language="jq",
        oss_repo=repo,
        oss_files=["version.jq"],
        workspace_files={"version.jq": version_jq, "driver.jq": driver_exec_1, "versions.json": _j(vers_in)},
        run_config={"entry": "driver.jq", "input_file": "versions.json", "jq_lib_dirs": ["."], "jq_flags": ["-c"]},
        initial_input_files=["versions.json"],
        schema_description=(
            "JSON object with keys: `sorted` (array of 7 version strings), "
            "`parsed_sample` (2-element array), `parsed_release` (2-element array ending in `{}`), "
            "`releases_only` (array of 3 strings), `all_with_pre` (int), `latest_release` (string)."
        ),
        subtopic="semver_toversion_sorting_and_release_filter",
    )

    # 2. exec_json: Multi-module table formatting (format.jq + internal/table.jq)
    rows_in = [
        {"svc": "api", "port": 8080, "ok": True, "tags": ["nested", "ignored"]},
        {"svc": "db", "port": 5432, "ok": False, "tags": ["primary"]},
        {"svc": "cache", "port": 6379, "ok": True, "tags": []},
    ]
    driver_exec_2 = """include "format";
{
  full_table: [table],
  body_rows: [table_rows],
  row_count: ([table_rows] | length),
  nested_input_table: ([[.[0], .[1]], [.[2]]] | [table])
}
"""
    row_exec_2 = build_exec_row(
        task_id="wave38_jq_heaths_exec_2",
        split="train",
        language="jq",
        oss_repo=repo,
        oss_files=["format.jq", "internal/table.jq"],
        workspace_files={
            "format.jq": format_jq,
            "internal/table.jq": table_jq,
            "driver.jq": driver_exec_2,
            "rows.json": _j(rows_in),
        },
        run_config={"entry": "driver.jq", "input_file": "rows.json", "jq_lib_dirs": ["."], "jq_flags": ["-c"]},
        initial_input_files=["rows.json"],
        schema_description=(
            "JSON object with keys: `full_table` (array of 4 TSV strings), "
            "`body_rows` (array of 3 TSV strings), `row_count` (int), "
            "`nested_input_table` (array of 4 TSV strings after flatten)."
        ),
        subtopic="tsv_table_formatting_and_scalar_filtering",
    )

    # 3. native_bugfix (full_file on version.jq, 915B): pre-release sorts AFTER final release when fallback is []
    driver_bf_1 = """include "version";
def assert_eq($name; $got; $exp):
  if $got == $exp then . else ("FAIL " + $name + ": got=" + ($got|tojson) + " expected=" + ($exp|tojson) + "\\n" | halt_error(1)) end;

(
  assert_eq("pre_before_final"; (["1.0.0", "1.0.0-alpha.1", "1.0.0-beta.1"] | sort_by(toversion)); ["1.0.0-alpha.1", "1.0.0-beta.1", "1.0.0"]) |
  assert_eq("release_filter"; (["1.0.0-rc.1", "1.0.0", "2.0.0+meta"] | map(select(toversion | release))); ["1.0.0", "2.0.0+meta"]) |
  assert_eq("numeric_pre"; (["1.0.0-alpha.10", "1.0.0-alpha.2"] | sort_by(toversion)); ["1.0.0-alpha.2", "1.0.0-alpha.10"]) |
  "WAVE38_PASS"
)
"""
    row_bf_1 = build_bugfix_row(
        task_id="wave38_jq_heaths_bugfix_1",
        split="train",
        language="jq",
        oss_repo=repo,
        oss_files=["version.jq"],
        clean_workspace_files={"version.jq": version_jq, "driver.jq": driver_bf_1},
        bug_file="version.jq",
        bug_old="  | .[1] |= (. // {});",
        bug_new="  | .[1] |= (. // []);",
        run_config={"entry": "driver.jq", "jq_lib_dirs": ["."], "jq_flags": ["-rn"]},
        subtopic="semver_prerelease_sort_sentinel",
    )

    # 4. native_bugfix (full_file on format.jq, 722B): table_rows keeps header instead of slicing [1:]
    driver_bf_2 = """include "format";
def assert_eq($name; $got; $exp):
  if $got == $exp then . else ("FAIL " + $name + ": got=" + ($got|tojson) + " expected=" + ($exp|tojson) + "\\n" | halt_error(1)) end;

([{"a": "x", "b": 1}, {"a": "y", "b": 2}]) as $data |
(
  assert_eq("table_all"; ($data | [table]); ["a\\tb", "x\\t1", "y\\t2"]) |
  assert_eq("table_rows_no_hdr"; ($data | [table_rows]); ["x\\t1", "y\\t2"]) |
  "WAVE38_PASS"
)
"""
    row_bf_2 = build_bugfix_row(
        task_id="wave38_jq_heaths_bugfix_2",
        split="train",
        language="jq",
        oss_repo=repo,
        oss_files=["format.jq", "internal/table.jq"],
        clean_workspace_files={"format.jq": format_jq, "internal/table.jq": table_jq, "driver.jq": driver_bf_2},
        bug_file="format.jq",
        bug_old="def table_rows: [i::table][1:][] | @tsv;",
        bug_new="def table_rows: [i::table][0:][] | @tsv;",
        run_config={"entry": "driver.jq", "jq_lib_dirs": ["."], "jq_flags": ["-rn"]},
        subtopic="tsv_table_rows_header_skip",
    )

    return [row_exec_1, row_exec_2, row_bf_1, row_bf_2]


# ---------------------------------------------------------------------------
# Train Repo 4: gsleeman/jq-cidr (MIT)
# ---------------------------------------------------------------------------

def _jq_cidr_rows() -> list[dict[str, Any]]:
    repo = "gsleeman/jq-cidr"
    cidr_jq = read_repo_file("jq", repo, "cidr.jq")

    cidrs_in = ["192.168.10.42/24", "10.20.30.5/30", "172.16.0.1/31", "8.8.8.8/32"]
    driver_exec_1 = """include "cidr";
{
  parsed: [
    .[] | tocidr | {
      cidr,
      network,
      netmask,
      broadcast,
      minaddr,
      maxaddr,
      addresses,
      addrspace
    }
  ]
}
"""
    row_exec_1 = build_exec_row(
        task_id="wave38_jq_cidr_exec_1",
        split="train",
        language="jq",
        oss_repo=repo,
        oss_files=["cidr.jq"],
        workspace_files={"cidr.jq": cidr_jq, "driver.jq": driver_exec_1, "cidrs.json": _j(cidrs_in)},
        run_config={"entry": "driver.jq", "input_file": "cidrs.json", "jq_lib_dirs": ["."], "jq_flags": ["-c"]},
        initial_input_files=["cidrs.json"],
        schema_description=(
            "JSON object with key `parsed`: array of 4 objects, each with keys "
            "`cidr`, `network`, `netmask`, `broadcast`, `minaddr`, `maxaddr` (strings), "
            "`addresses` (int), `addrspace` (string)."
        ),
        subtopic="ipv4_cidr_network_calculation",
    )

    probes_in = {
        "supernet": "10.20.0.0/16",
        "subnets": ["10.20.5.0/24", "10.20.0.0/16", "10.21.0.0/24", "10.0.0.0/8"],
        "classify": ["127.0.0.5/32", "169.254.1.2/24", "224.0.0.1/24", "172.20.1.1/16", "1.1.1.1/32"],
    }
    driver_exec_2 = """include "cidr";
.supernet as $sup |
{
  inside_super: [.subnets[] | inside_cidr($sup)],
  super_contains: [.subnets[] | ($sup | contains_cidr(.))],
  super_12: ("10.20.5.9/24" | tocidr(12) | {cidr, netmask, addrspace}),
  classifications: [.classify[] | {ip: ., addrspace: (tocidr | .addrspace), priv: is_private, inet: is_internet, lo: is_loopback}]
}
"""
    row_exec_2 = build_exec_row(
        task_id="wave38_jq_cidr_exec_2",
        split="train",
        language="jq",
        oss_repo=repo,
        oss_files=["cidr.jq"],
        workspace_files={"cidr.jq": cidr_jq, "driver.jq": driver_exec_2, "probes.json": _j(probes_in)},
        run_config={"entry": "driver.jq", "input_file": "probes.json", "jq_lib_dirs": ["."], "jq_flags": ["-c"]},
        initial_input_files=["probes.json"],
        schema_description=(
            "JSON object with keys: `inside_super` (array of 4 bools), `super_contains` (array of 4 bools), "
            "`super_12` (`{cidr, netmask, addrspace}`), `classifications` (array of 5 objects with "
            "`ip`, `addrspace`, `priv`, `inet`, `lo`)."
        ),
        subtopic="cidr_containment_and_addrspace",
    )

    # Bugfix 1: netmask arithmetic off-by-two in _cidr_mask
    driver_bf_1 = """include "cidr";
def assert_eq($name; $got; $exp):
  if $got == $exp then . else ("FAIL " + $name + ": got=" + ($got|tojson) + " expected=" + ($exp|tojson) + "\\n" | halt_error(1)) end;

(
  assert_eq("mask24"; ("192.168.1.5/24" | tocidr | .netmask); "255.255.255.0") |
  assert_eq("mask16"; ("10.1.2.3/16" | tocidr | .netmask); "255.255.0.0") |
  assert_eq("mask30"; ("10.0.0.1/30" | tocidr | .netmask); "255.255.255.252") |
  assert_eq("mask32"; ("1.2.3.4/32" | tocidr | .netmask); "255.255.255.255") |
  "WAVE38_PASS"
)
"""
    row_bf_1 = build_bugfix_row(
        task_id="wave38_jq_cidr_bugfix_1",
        split="train",
        language="jq",
        oss_repo=repo,
        oss_files=["cidr.jq"],
        clean_workspace_files={"cidr.jq": cidr_jq, "driver.jq": driver_bf_1},
        bug_file="cidr.jq",
        bug_old="def _cidr_mask: (pow(2;32)-1)-(pow(2;32-.)-1)|_cidr_ntop;",
        bug_new="def _cidr_mask: (pow(2;32)-1)-(pow(2;32-.)+1)|_cidr_ntop;",
        run_config={"entry": "driver.jq", "jq_lib_dirs": ["."], "jq_flags": ["-rn"]},
        subtopic="cidr_netmask_bitmask_math",
    )

    # Bugfix 2: strict inequality in inside_cidr breaks boundary containment
    driver_bf_2 = """include "cidr";
def assert_eq($name; $got; $exp):
  if $got == $exp then . else ("FAIL " + $name + ": got=" + ($got|tojson) + " expected=" + ($exp|tojson) + "\\n" | halt_error(1)) end;

(
  assert_eq("exact_match"; ("10.0.0.0/8" | inside_cidr("10.0.0.0/8")); true) |
  assert_eq("left_edge"; ("10.0.0.0/24" | inside_cidr("10.0.0.0/8")); true) |
  assert_eq("right_edge"; ("10.255.255.0/24" | inside_cidr("10.0.0.0/8")); true) |
  assert_eq("outside"; ("11.0.0.0/24" | inside_cidr("10.0.0.0/8")); false) |
  assert_eq("priv_edge"; ("192.168.0.0/24" | is_private); true) |
  "WAVE38_PASS"
)
"""
    row_bf_2 = build_bugfix_row(
        task_id="wave38_jq_cidr_bugfix_2",
        split="train",
        language="jq",
        oss_repo=repo,
        oss_files=["cidr.jq"],
        clean_workspace_files={"cidr.jq": cidr_jq, "driver.jq": driver_bf_2},
        bug_file="cidr.jq",
        bug_old="\t|_tocidr|_cidr_range as $r|($r[0] >= $ir[0] and $r[1] <= $ir[1]);",
        bug_new="\t|_tocidr|_cidr_range as $r|($r[0] > $ir[0] and $r[1] < $ir[1]);",
        run_config={"entry": "driver.jq", "jq_lib_dirs": ["."], "jq_flags": ["-rn"]},
        subtopic="cidr_range_boundary_containment",
    )

    return [row_exec_1, row_exec_2, row_bf_1, row_bf_2]


# ---------------------------------------------------------------------------
# Train Repo 5: docker-library/meta-scripts (Apache-2.0)
# ---------------------------------------------------------------------------

def _jq_meta_scripts_rows() -> list[dict[str, Any]]:
    repo = "docker-library/meta-scripts"
    sort_jq = read_repo_file("jq", repo, "sort.jq")
    validate_jq = read_repo_file("jq", repo, "validate.jq")
    oci_jq = read_repo_file("jq", repo, "oci.jq")
    deploy_jq = read_repo_file("jq", repo, "deploy.jq")

    # 1. exec_json: natural sort, descending sort, preferred-order sort, OCI platform normalization & sort
    plat_in = {
        "versions": ["v1.10", "v1.2", "v1.20", "v1.3", "v2.0"],
        "items": ["d", "a", "e", "b", "c"],
        "platforms": [
            {"architecture": "arm", "os": "linux"},
            {"architecture": "arm64", "os": "linux"},
            {"architecture": "amd64", "os": "linux"},
            {"architecture": "arm", "variant": "v5", "os": "linux"},
            {"architecture": "amd64", "os": "windows", "os.version": "10.0.20348"},
        ],
    }
    driver_exec_1 = """include "sort";
include "oci";
{
  natural_asc: (.versions | sort_by(sort_split_natural)),
  natural_desc: (.versions | sort_by(sort_split_natural | sort_split_desc)),
  pref_sorted: (.items | sort_by(sort_split_pref(["c", "a"]; ["b"]))),
  norm_platforms: (.platforms | map(normalize_platform) | sort_by(sort_split_platform))
}
"""
    row_exec_1 = build_exec_row(
        task_id="wave38_jq_meta_scripts_exec_1",
        split="train",
        language="jq",
        oss_repo=repo,
        oss_files=["sort.jq", "validate.jq", "oci.jq"],
        workspace_files={
            "sort.jq": sort_jq,
            "validate.jq": validate_jq,
            "oci.jq": oci_jq,
            "driver.jq": driver_exec_1,
            "platforms.json": _j(plat_in),
        },
        run_config={"entry": "driver.jq", "input_file": "platforms.json", "jq_lib_dirs": ["."], "jq_flags": ["-c"]},
        initial_input_files=["platforms.json"],
        schema_description=(
            "JSON object with keys: `natural_asc` (array of 5 strings), `natural_desc` (array of 5 strings), "
            "`pref_sorted` (array of 5 strings), `norm_platforms` (array of 5 normalized OCI platform objects)."
        ),
        subtopic="oci_platform_normalization_and_sorting",
    )

    # 2. exec_json: tagged_manifests + arch_tagged_manifests + deploy_objects across multi-arch builds
    builds_in = [
        {
            "buildId": "b1",
            "source": {
                "arches": {
                    "amd64": {"archTags": ["amd64/app:1.0", "amd64/app:latest"], "tags": ["app:1.0"]},
                }
            },
            "build": {
                "arch": "amd64",
                "resolved": {
                    "manifests": [
                        {
                            "mediaType": "application/vnd.oci.image.manifest.v1+json",
                            "digest": "sha256:1111111111111111111111111111111111111111111111111111111111111111",
                            "size": 512,
                            "platform": {"os": "linux", "architecture": "amd64"},
                            "annotations": {
                                "com.docker.official-images.bashbrew.arch": "amd64",
                                "org.opencontainers.image.ref.name": "registry.example/stage:b1@sha256:1111111111111111111111111111111111111111111111111111111111111111",
                            },
                        },
                        {
                            "mediaType": "application/vnd.oci.image.manifest.v1+json",
                            "digest": "sha256:9999999999999999999999999999999999999999999999999999999999999999",
                            "size": 128,
                            "platform": {"os": "linux", "architecture": "arm64"},
                            "annotations": {
                                "com.docker.official-images.bashbrew.arch": "arm64",
                                "org.opencontainers.image.ref.name": "registry.example/stage:wrong@sha256:9999999999999999999999999999999999999999999999999999999999999999",
                            },
                        },
                    ]
                },
            },
        },
        {
            "buildId": "b2",
            "source": {
                "arches": {
                    "arm64v8": {"archTags": ["arm64v8/app:1.0"], "tags": ["app:1.0"]},
                }
            },
            "build": {
                "arch": "arm64v8",
                "resolved": {
                    "manifests": [
                        {
                            "mediaType": "application/vnd.oci.image.manifest.v1+json",
                            "digest": "sha256:2222222222222222222222222222222222222222222222222222222222222222",
                            "size": 640,
                            "platform": {"os": "linux", "architecture": "arm64"},
                            "annotations": {
                                "com.docker.official-images.bashbrew.arch": "arm64v8",
                                "org.opencontainers.image.ref.name": "registry.example/stage:b2@sha256:2222222222222222222222222222222222222222222222222222222222222222",
                            },
                        }
                    ]
                },
            },
        },
    ]
    driver_exec_2 = r"""include "deploy";
(arch_tagged_manifests("amd64") | deploy_objects) as $amd |
(tagged_manifests(true; .source.arches[.build.arch].tags) | deploy_objects) as $multi |
{
  amd_obj_count: ($amd | length),
  amd_refs: ($amd[0].refs | sort),
  amd_manifest_count: ($amd[0].data.manifests | length),
  multi_refs: $multi[0].refs,
  multi_arches: [$multi[0].data.manifests[].platform | "\(.architecture)/\(.variant // "-")"],
  multi_lookup_sources: ($multi[0].lookup | to_entries | map(.value) | sort)
}
"""
    row_exec_2 = build_exec_row(
        task_id="wave38_jq_meta_scripts_exec_2",
        split="train",
        language="jq",
        oss_repo=repo,
        oss_files=["sort.jq", "validate.jq", "oci.jq", "deploy.jq"],
        workspace_files={
            "sort.jq": sort_jq,
            "validate.jq": validate_jq,
            "oci.jq": oci_jq,
            "deploy.jq": deploy_jq,
            "driver.jq": driver_exec_2,
            "builds.json": _j(builds_in),
        },
        run_config={"entry": "driver.jq", "input_file": "builds.json", "jq_lib_dirs": ["."], "jq_flags": ["-c"]},
        initial_input_files=["builds.json"],
        schema_description=(
            "JSON object with keys: `amd_obj_count` (int), `amd_refs` (array of strings), "
            "`amd_manifest_count` (int), `multi_refs` (array of strings), "
            "`multi_arches` (array of strings), `multi_lookup_sources` (array of strings)."
        ),
        subtopic="oci_deploy_manifest_aggregation",
    )

    # 3. native_bugfix (full_file on sort.jq, 1832B): sort_split_pref fallback index collides with bottom[0]
    driver_bf_1 = """include "sort";
def assert_eq($name; $got; $exp):
  if $got == $exp then . else ("FAIL " + $name + ": got=" + ($got|tojson) + " expected=" + ($exp|tojson) + "\\n" | halt_error(1)) end;

(
  assert_eq("pref_nums"; ([1, 2, 3, 4, 5] | sort_by(sort_split_pref([6, 5, 3]; [4, 2]))); [5, 3, 1, 4, 2]) |
  assert_eq("pref_strs"; (["z", "a", "m", "b"] | sort_by(sort_split_pref(["m"]; ["a"]))); ["m", "b", "z", "a"]) |
  "WAVE38_PASS"
)
"""
    row_bf_1 = build_bugfix_row(
        task_id="wave38_jq_meta_scripts_bugfix_1",
        split="train",
        language="jq",
        oss_repo=repo,
        oss_files=["sort.jq"],
        clean_workspace_files={"sort.jq": sort_jq, "driver.jq": driver_bf_1},
        bug_file="sort.jq",
        bug_old="\t\t\t\t\t// -1 # items in neither get ($top | length)",
        bug_new="\t\t\t\t\t// 0 # items in neither get ($top | length)",
        run_config={"entry": "driver.jq", "jq_lib_dirs": ["."], "jq_flags": ["-rn"]},
        subtopic="sort_split_pref_middle_bucket",
    )

    # 4. native_bugfix (json_patch on oci.jq, 13236B): wrong default arm64 variant in normalize_platform
    driver_bf_2 = """include "oci";
def assert_eq($name; $got; $exp):
  if $got == $exp then . else ("FAIL " + $name + ": got=" + ($got|tojson) + " expected=" + ($exp|tojson) + "\\n" | halt_error(1)) end;

(
  assert_eq("arm64_default"; ({os: "linux", architecture: "arm64"} | normalize_platform); {os: "linux", architecture: "arm64", variant: "v8"}) |
  assert_eq("arm_default"; ({os: "linux", architecture: "arm"} | normalize_platform); {os: "linux", architecture: "arm", variant: "v7"}) |
  assert_eq("arm_v5_keep"; ({os: "linux", architecture: "arm", variant: "v5"} | normalize_platform); {os: "linux", architecture: "arm", variant: "v5"}) |
  "WAVE38_PASS"
)
"""
    row_bf_2 = build_bugfix_row(
        task_id="wave38_jq_meta_scripts_bugfix_2",
        split="train",
        language="jq",
        oss_repo=repo,
        oss_files=["sort.jq", "validate.jq", "oci.jq"],
        clean_workspace_files={
            "sort.jq": sort_jq,
            "validate.jq": validate_jq,
            "oci.jq": oci_jq,
            "driver.jq": driver_bf_2,
        },
        bug_file="oci.jq",
        bug_old='\t\t\t"arm64/": "v8", # TODO v8.0 ??',
        bug_new='\t\t\t"arm64/": "v7", # TODO v8.0 ??',
        run_config={"entry": "driver.jq", "jq_lib_dirs": ["."], "jq_flags": ["-rn"]},
        subtopic="oci_arm64_variant_normalization",
    )

    return [row_exec_1, row_exec_2, row_bf_1, row_bf_2]


# ---------------------------------------------------------------------------
# Train Repo 6: calilkhalil/jq-forensics (Unlicense)
# ---------------------------------------------------------------------------

def _jq_forensics_rows() -> list[dict[str, Any]]:
    repo = "calilkhalil/jq-forensics"
    forensics_jq = read_repo_file("jq", repo, "forensics.jq")
    src_names = [
        "src/fromwebkit.jq",
        "src/fromcocoa.jq",
        "src/fromunix.jq",
        "src/toreadable.jq",
        "src/todefang.jq",
        "src/fromdefang.jq",
    ]
    ws_base = {"forensics.jq": forensics_jq}
    for rel in src_names:
        ws_base[rel] = read_repo_file("jq", repo, rel)
    oss_files = ["forensics.jq", *src_names]

    events_in = {
        "webkit_ts": 13348540800000000,
        "webkit_zero": 0,
        "cocoa_ts": 725760000,
        "unix_sec": 1704067200,
        "unix_ms": 1704153600000,
        "iso_str": "2024-06-15T08:30:45.123Z",
    }
    driver_exec_1 = """include "src/fromwebkit";
include "src/fromcocoa";
include "src/fromunix";
include "src/toreadable";
{
  webkit_iso: (.webkit_ts | fromwebkit),
  webkit_zero: (.webkit_zero | fromwebkit),
  cocoa_iso: (.cocoa_ts | fromcocoa),
  unix_sec_iso: (.unix_sec | fromunix),
  unix_ms_iso: (.unix_ms | fromunix),
  readable_iso: (.iso_str | toreadable),
  readable_ms: (.unix_ms | toreadable)
}
"""
    row_exec_1 = build_exec_row(
        task_id="wave38_jq_forensics_exec_1",
        split="train",
        language="jq",
        oss_repo=repo,
        oss_files=oss_files,
        workspace_files={**ws_base, "driver.jq": driver_exec_1, "events.json": _j(events_in)},
        run_config={"entry": "driver.jq", "input_file": "events.json", "jq_lib_dirs": ["."], "jq_flags": ["-c"]},
        initial_input_files=["events.json"],
        schema_description=(
            "Flat JSON object with keys: `webkit_iso` (string), `webkit_zero` (null), "
            "`cocoa_iso` (string), `unix_sec_iso` (string), `unix_ms_iso` (string), "
            "`readable_iso` (string), `readable_ms` (string)."
        ),
        subtopic="forensic_timestamp_conversions",
    )

    iocs_in = {
        "raw": ["https://evil.example.org/drop", "http://192.0.2.15/a", "alert@phish.test", None],
        "defanged": ["hxxps://c2[.]bad[.]net/x", "hxxp://198[.]51[.]100[.]9", "sec[@]ops[.]io"],
    }
    driver_exec_2 = """include "src/todefang";
include "src/fromdefang";
{
  defanged_out: [.raw[] | todefang],
  refanged_out: [.defanged[] | fromdefang],
  roundtrip_ok: (([.raw[] | select(. != null) | todefang | fromdefang]) == [.raw[] | select(. != null)])
}
"""
    row_exec_2 = build_exec_row(
        task_id="wave38_jq_forensics_exec_2",
        split="train",
        language="jq",
        oss_repo=repo,
        oss_files=oss_files,
        workspace_files={**ws_base, "driver.jq": driver_exec_2, "iocs.json": _j(iocs_in)},
        run_config={"entry": "driver.jq", "input_file": "iocs.json", "jq_lib_dirs": ["."], "jq_flags": ["-c"]},
        initial_input_files=["iocs.json"],
        schema_description=(
            "JSON object with keys: `defanged_out` (array of 3 strings + null), "
            "`refanged_out` (array of 3 strings), `roundtrip_ok` (bool)."
        ),
        subtopic="ioc_defang_and_refang",
    )

    # Bugfix 1: fromwebkit adds epoch delta instead of subtracting
    driver_bf_1 = """include "src/fromwebkit";
def assert_eq($name; $got; $exp):
  if $got == $exp then . else ("FAIL " + $name + ": got=" + ($got|tojson) + " expected=" + ($exp|tojson) + "\\n" | halt_error(1)) end;

(
  assert_eq("webkit_2024"; (13348540800000000 | fromwebkit); "2024-01-01T00:00:00Z") |
  assert_eq("webkit_1970"; (11644473600000000 | fromwebkit); "1970-01-01T00:00:00Z") |
  assert_eq("webkit_zero"; (0 | fromwebkit); null) |
  "WAVE38_PASS"
)
"""
    row_bf_1 = build_bugfix_row(
        task_id="wave38_jq_forensics_bugfix_1",
        split="train",
        language="jq",
        oss_repo=repo,
        oss_files=oss_files,
        clean_workspace_files={**ws_base, "driver.jq": driver_bf_1},
        bug_file="src/fromwebkit.jq",
        bug_old="      ((. / 1000000) - 11644473600) | todateiso8601",
        bug_new="      ((. / 1000000) + 11644473600) | todateiso8601",
        run_config={"entry": "driver.jq", "jq_lib_dirs": ["."], "jq_flags": ["-rn"]},
        subtopic="webkit_epoch_offset_sign",
    )

    # Bugfix 2: fromunix millisecond threshold too high
    driver_bf_2 = """include "src/fromunix";
def assert_eq($name; $got; $exp):
  if $got == $exp then . else ("FAIL " + $name + ": got=" + ($got|tojson) + " expected=" + ($exp|tojson) + "\\n" | halt_error(1)) end;

(
  assert_eq("unix_sec"; (1704067200 | fromunix); "2024-01-01T00:00:00Z") |
  assert_eq("unix_ms"; (1704153600000 | fromunix); "2024-01-02T00:00:00Z") |
  assert_eq("unix_zero"; (0 | fromunix); null) |
  "WAVE38_PASS"
)
"""
    row_bf_2 = build_bugfix_row(
        task_id="wave38_jq_forensics_bugfix_2",
        split="train",
        language="jq",
        oss_repo=repo,
        oss_files=oss_files,
        clean_workspace_files={**ws_base, "driver.jq": driver_bf_2},
        bug_file="src/fromunix.jq",
        bug_old="      if . > 9999999999 then",
        bug_new="      if . > 99999999999999 then",
        run_config={"entry": "driver.jq", "jq_lib_dirs": ["."], "jq_flags": ["-rn"]},
        subtopic="unix_millis_threshold",
    )

    return [row_exec_1, row_exec_2, row_bf_1, row_bf_2]


# ---------------------------------------------------------------------------
# Eval Repo 1 (Repo 7): nichtich/jq-wikidata (MIT)
# ---------------------------------------------------------------------------

def _jq_wikidata_rows() -> list[dict[str, Any]]:
    repo = "nichtich/jq-wikidata"
    wd_jq = read_repo_file("jq", repo, "wikidata.jq")

    entities_in = {
        "item": {
            "pageid": 42,
            "ns": 0,
            "title": "Q42",
            "lastrevid": 999,
            "modified": "2024-01-01T00:00:00Z",
            "type": "item",
            "id": "Q42",
            "labels": {"en": {"language": "en", "value": "Douglas Adams"}},
            "descriptions": {"en": {"language": "en", "value": "English writer"}},
            "aliases": {"en": [{"language": "en", "value": "DNA"}, {"language": "en", "value": "D. N. Adams"}]},
            "sitelinks": {"enwiki": {"site": "enwiki", "title": "Douglas Adams", "badges": []}},
            "claims": {
                "P31": [
                    {
                        "id": "Q42$1",
                        "type": "statement",
                        "rank": "normal",
                        "mainsnak": {
                            "snaktype": "value",
                            "property": "P31",
                            "hash": "abc",
                            "datatype": "wikibase-item",
                            "datavalue": {"type": "wikibase-entityid", "value": {"entity-type": "item", "id": "Q5"}},
                        },
                        "qualifiers": {
                            "P580": [
                                {
                                    "snaktype": "value",
                                    "property": "P580",
                                    "hash": "q1",
                                    "datatype": "string",
                                    "datavalue": {"type": "string", "value": "1952"},
                                }
                            ]
                        },
                        "references": [
                            {
                                "hash": "r1",
                                "snaks": {
                                    "P248": [
                                        {
                                            "snaktype": "value",
                                            "property": "P248",
                                            "hash": "s1",
                                            "datatype": "wikibase-item",
                                            "datavalue": {"type": "wikibase-entityid", "value": {"id": "Q36578"}},
                                        }
                                    ]
                                },
                            }
                        ],
                    }
                ],
                "P19": [
                    {
                        "id": "Q42$2",
                        "type": "statement",
                        "rank": "normal",
                        "mainsnak": {"snaktype": "somevalue", "property": "P19", "hash": "def"},
                    }
                ],
            },
        },
        "lexeme": {
            "pageid": 100,
            "ns": 146,
            "title": "Lexeme:L1",
            "lastrevid": 10,
            "modified": "2024-01-02T00:00:00Z",
            "type": "lexeme",
            "id": "L1",
            "lemmas": {"en": {"language": "en", "value": "cat"}},
            "claims": {},
            "forms": [{"id": "L1-F1", "representations": {"en": {"language": "en", "value": "cats"}}, "claims": {}}],
            "senses": [{"id": "L1-S1", "glosses": {"en": {"language": "en", "value": "feline"}}, "claims": {}}],
        },
    }

    driver_exec = """include "wikidata";
{
  item_url: ("Q42" | entity_data_url),
  reduced_item: (.item | reduceEntity),
  reduced_lexeme: (.lexeme | reduceEntity)
}
"""
    row_exec = build_exec_row(
        task_id="wave38_jq_wikidata_exec_1",
        split="eval",
        language="jq",
        oss_repo=repo,
        oss_files=["wikidata.jq"],
        workspace_files={"wikidata.jq": wd_jq, "driver.jq": driver_exec, "entities.json": _j(entities_in)},
        run_config={"entry": "driver.jq", "input_file": "entities.json", "jq_lib_dirs": ["."], "jq_flags": ["-c"]},
        initial_input_files=["entities.json"],
        schema_description=(
            "JSON object with keys: `item_url` (string), `reduced_item` (reduced Wikidata item object), "
            "`reduced_lexeme` (reduced Wikidata lexeme object)."
        ),
        subtopic="wikidata_entity_and_lexeme_reduction",
    )

    # Bugfix: reduceValue returns whole entityid object instead of .id
    driver_bf = """include "wikidata";
def assert_eq($name; $got; $exp):
  if $got == $exp then . else ("FAIL " + $name + ": got=" + ($got|tojson) + " expected=" + ($exp|tojson) + "\\n" | halt_error(1)) end;

(.item | reduceEntity) as $it |
(
  assert_eq("p31_val"; $it.claims.P31[0].value; "Q5") |
  assert_eq("ref_val"; $it.claims.P31[0].references[0].snaks.P248[0].value; "Q36578") |
  assert_eq("qual_val"; $it.claims.P31[0].qualifiers.P580[0].value; "1952") |
  assert_eq("somevalue_type"; $it.claims.P19[0].type; "somevalue") |
  "WAVE38_PASS"
)
"""
    row_bf = build_bugfix_row(
        task_id="wave38_jq_wikidata_bugfix_1",
        split="eval",
        language="jq",
        oss_repo=repo,
        oss_files=["wikidata.jq"],
        clean_workspace_files={"wikidata.jq": wd_jq, "driver.jq": driver_bf, "entities.json": _j(entities_in)},
        bug_file="wikidata.jq",
        bug_old="  if .datavalue.type == \"wikibase-entityid\" then\n    .datavalue.value.id",
        bug_new="  if .datavalue.type == \"wikibase-entityid\" then\n    .datavalue.value",
        run_config={"entry": "driver.jq", "input_file": "entities.json", "jq_lib_dirs": ["."], "jq_flags": ["-r"]},
        initial_input_files=["entities.json"],
        subtopic="wikidata_entityid_value_extraction",
    )

    return [row_exec, row_bf]


# ---------------------------------------------------------------------------
# Eval Repo 2 (Repo 8): stanch/jq-modules (MIT)
# ---------------------------------------------------------------------------

def _jq_stanch_modules_rows() -> list[dict[str, Any]]:
    repo = "stanch/jq-modules"
    cf_jq = read_repo_file("jq", repo, "cf-sg-graph.jq")

    cf_tpl = {
        "Resources": {
            "WebSG": {"Type": "AWS::EC2::SecurityGroup", "Properties": {"GroupDescription": "Web tier"}},
            "AppSG": {"Type": "AWS::EC2::SecurityGroup", "Properties": {"GroupDescription": "App tier"}},
            "InHttp": {
                "Type": "AWS::EC2::SecurityGroupIngress",
                "Properties": {
                    "GroupId": {"Ref": "WebSG"},
                    "CidrIp": {"Fn::Sub": ["${Net}/0", {"Net": "0.0.0.0"}]},
                    "IpProtocol": "tcp",
                    "FromPort": "80",
                    "ToPort": "80",
                },
            },
            "InHttps": {
                "Type": "AWS::EC2::SecurityGroupIngress",
                "Properties": {
                    "GroupId": {"Ref": "WebSG"},
                    "CidrIp": {"Fn::Sub": ["${Net}/0", {"Net": "0.0.0.0"}]},
                    "IpProtocol": "tcp",
                    "FromPort": "443",
                    "ToPort": "443",
                },
            },
            "WebToApp": {
                "Type": "AWS::EC2::SecurityGroupEgress",
                "Properties": {
                    "GroupId": {"Ref": "WebSG"},
                    "DestinationSecurityGroupId": {"Fn::ImportValue": "AppSG"},
                    "IpProtocol": "tcp",
                    "FromPort": "8000",
                    "ToPort": "8080",
                },
            },
            "AppPing": {
                "Type": "AWS::EC2::SecurityGroupIngress",
                "Properties": {
                    "GroupId": {"Ref": "AppSG"},
                    "SourceSecurityGroupId": {"Ref": "WebSG"},
                    "IpProtocol": "icmp",
                    "FromPort": "-1",
                    "ToPort": "-1",
                },
            },
        }
    }

    driver_exec = """include "cf-sg-graph";
graph
"""
    row_exec = build_exec_row(
        task_id="wave38_jq_cf_sg_graph_exec_1",
        split="eval",
        language="jq",
        oss_repo=repo,
        oss_files=["cf-sg-graph.jq"],
        workspace_files={"cf-sg-graph.jq": cf_jq, "driver.jq": driver_exec, "cf_template.json": _j(cf_tpl)},
        run_config={"entry": "driver.jq", "input_file": "cf_template.json", "jq_lib_dirs": ["."], "jq_flags": ["-c"]},
        initial_input_files=["cf_template.json"],
        schema_description=(
            "JSON Graph object `{\"graph\": {\"directed\": true, \"nodes\": [...], \"edges\": [...]}}` "
            "produced by `cf-sg-graph::graph` after `eliminate_subs`, `eliminate_imports`, and `combine_edges`."
        ),
        subtopic="cloudformation_sg_catamorphism_graph",
    )

    # Bugfix: eliminate_subs fails to unwrap array-form Fn::Sub
    driver_bf = """include "cf-sg-graph";
def assert_eq($name; $got; $exp):
  if $got == $exp then . else ("FAIL " + $name + ": got=" + ($got|tojson) + " expected=" + ($exp|tojson) + "\\n" | halt_error(1)) end;

graph as $g |
(
  assert_eq("node_ids"; ($g.graph.nodes | map(.id)); ["${Net}/0", "AppSG", "WebSG"]) |
  assert_eq("web_in_label"; ($g.graph.edges | map(select(.source == "${Net}/0"))[0].label); "   tcp 80, tcp 443") |
  assert_eq("web_to_app"; ($g.graph.edges | map(select(.source == "WebSG" and .target == "AppSG" and .metadata.type == "AWS::EC2::SecurityGroupEgress"))[0].label); "   tcp 8000-8080") |
  assert_eq("icmp_wild"; ($g.graph.edges | map(select(.metadata.type == "AWS::EC2::SecurityGroupIngress" and .target == "AppSG"))[0].label); "   icmp * *") |
  "WAVE38_PASS"
)
"""
    row_bf = build_bugfix_row(
        task_id="wave38_jq_cf_sg_graph_bugfix_1",
        split="eval",
        language="jq",
        oss_repo=repo,
        oss_files=["cf-sg-graph.jq"],
        clean_workspace_files={"cf-sg-graph.jq": cf_jq, "driver.jq": driver_bf, "cf_template.json": _j(cf_tpl)},
        bug_file="cf-sg-graph.jq",
        bug_old='    if (.["Fn::Sub"] | type) == "array" then .["Fn::Sub"][0] else .["Fn::Sub"] end',
        bug_new='    .["Fn::Sub"]',
        run_config={"entry": "driver.jq", "input_file": "cf_template.json", "jq_lib_dirs": ["."], "jq_flags": ["-r"]},
        initial_input_files=["cf_template.json"],
        subtopic="cloudformation_fn_sub_array_unwrap",
    )

    return [row_exec, row_bf]


# ---------------------------------------------------------------------------
# Eval Repo 3 (Repo 9): kvnsmth/jq-roam (MIT)
# ---------------------------------------------------------------------------

def _jq_roam_rows() -> list[dict[str, Any]]:
    repo = "kvnsmth/jq-roam"
    roam_jq = read_repo_file("jq", repo, "jq/main.jq")

    roam_db = [
        {
            "title": "Architecture",
            "create-time": 1000,
            "edit-time": 1010,
            "children": [
                {
                    "uid": "blkC",
                    "string": "Core Engine",
                    "heading": 2,
                    "create-time": 1001,
                    "edit-time": 1002,
                    "children": [],
                },
                {
                    "uid": "blkB",
                    "string": "Uses ((blkC)) safely",
                    "heading": None,
                    "create-time": 1003,
                    "edit-time": 1004,
                    "children": [],
                },
                {
                    "uid": "blkA",
                    "string": "Summary: ((blkB))",
                    "heading": None,
                    "create-time": 1005,
                    "edit-time": 1006,
                    "children": [
                        {
                            "uid": "blkD",
                            "string": "Note #Archive",
                            "heading": None,
                            "create-time": 1007,
                            "edit-time": 1008,
                            "children": [],
                        }
                    ],
                },
            ],
        },
        {
            "title": "SecretNotes",
            "create-time": 2000,
            "edit-time": 2010,
            "children": [
                {
                    "uid": "blkP",
                    "string": "Draft #private item",
                    "heading": None,
                    "create-time": 2001,
                    "edit-time": 2002,
                    "children": [],
                }
            ],
        },
    ]

    driver_exec = """include "roam";
{
  lookup_keys: (blocksLookupTable | keys | sort),
  expanded_summary: (page("Architecture").children | map(select(.uid == "blkA"))[0].string),
  public_titles: (pages | removePages(withTag("private")) | map(.title)),
  non_archive_uids: (page("Architecture").children | removeBlocks(withTag("Archive"); true) | map(.uid)),
  pruned_children_count: (page("Architecture").children | removeBlockBlocks(withTag("Archive")) | map(select(.uid == "blkA"))[0].children | length)
}
"""
    row_exec = build_exec_row(
        task_id="wave38_jq_roam_exec_1",
        split="eval",
        language="jq",
        oss_repo=repo,
        oss_files=["jq/main.jq"],
        workspace_files={"roam.jq": roam_jq, "driver.jq": driver_exec, "roam.json": _j(roam_db)},
        run_config={"entry": "driver.jq", "input_file": "roam.json", "jq_lib_dirs": ["."], "jq_flags": ["-c"]},
        initial_input_files=["roam.json"],
        schema_description=(
            "JSON object with keys: `lookup_keys` (array of 5 strings), `expanded_summary` (string), "
            "`public_titles` (array of strings), `non_archive_uids` (array of strings), "
            "`pruned_children_count` (int)."
        ),
        subtopic="roam_transitive_block_ref_expansion",
    )

    # Bugfix (json_patch on roam.jq, 4720B > 3700B): missing recursive pass in _replaceBlockRefs
    driver_bf = """include "roam";
def assert_eq($name; $got; $exp):
  if $got == $exp then . else ("FAIL " + $name + ": got=" + ($got|tojson) + " expected=" + ($exp|tojson) + "\\n" | halt_error(1)) end;

(page("Architecture").children) as $ch |
(
  assert_eq("direct_ref"; ($ch | map(select(.uid == "blkB"))[0].string); "Uses Core Engine safely") |
  assert_eq("transitive_ref"; ($ch | map(select(.uid == "blkA"))[0].string); "Summary: Uses Core Engine safely") |
  assert_eq("public_pages"; (pages | removePages(withTag("private")) | map(.title)); ["Architecture"]) |
  "WAVE38_PASS"
)
"""
    row_bf = build_bugfix_row(
        task_id="wave38_jq_roam_bugfix_1",
        split="eval",
        language="jq",
        oss_repo=repo,
        oss_files=["jq/main.jq"],
        clean_workspace_files={"roam.jq": roam_jq, "driver.jq": driver_bf, "roam.json": _j(roam_db)},
        bug_file="roam.jq",
        bug_old="      )\n    | _replaceBlockRefs($dbBlocks)\n    else",
        bug_new="      )\n    else",
        run_config={"entry": "driver.jq", "input_file": "roam.json", "jq_lib_dirs": ["."], "jq_flags": ["-r"]},
        initial_input_files=["roam.json"],
        subtopic="roam_recursive_block_ref_pass",
    )

    return [row_exec, row_bf]


def build_jq_rows() -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, str]]]:
    train_rows: list[dict[str, Any]] = []
    eval_rows: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []

    for label, fn in (
        ("nichtich/jq-jsonpointer", _jq_jsonpointer_rows),
        ("xPMo/jq-i3", _jq_i3_rows),
        ("heaths/jq", _jq_heaths_rows),
        ("gsleeman/jq-cidr", _jq_cidr_rows),
        ("docker-library/meta-scripts", _jq_meta_scripts_rows),
        ("calilkhalil/jq-forensics", _jq_forensics_rows),
        ("nichtich/jq-wikidata", _jq_wikidata_rows),
        ("stanch/jq-modules", _jq_stanch_modules_rows),
        ("kvnsmth/jq-roam", _jq_roam_rows),
    ):
        try:
            for row in fn():
                if row["split"] == "eval":
                    eval_rows.append(row)
                else:
                    train_rows.append(row)
        except Exception as exc:
            errors.append({"task_id": f"jq::{label}", "error": f"{type(exc).__name__}: {exc}"})

    return train_rows, eval_rows, errors
