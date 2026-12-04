import json

import pytest

from tinker_js.multimodal_stage17 import load_weighted_sft_pool


def save(path, records):
    path.write_text("".join(json.dumps(record) + "\n" for record in records))
    return str(path)


def row(name, program, path, split="train"):
    return {"id": name, "program": program, "source_path": path, "language": "javascript", "split": split}


def test_paired_renderings_are_disjoint_and_preserve_minority_domains(tmp_path):
    source = save(tmp_path / "source.jsonl", [
        row("source-a", "a", "test/built-ins/Array/a.js"),
        row("source-a-again", "a", "test/built-ins/Array/a2.js"),
        row("source-b", "b", "test/built-ins/Array/b.js"),
        row("source-c", "c", "test/language/expressions/c.js"),
        row("held", "held", "test/language/expressions/private.js", "dev"),
    ])
    ir = save(tmp_path / "ir.jsonl", [
        row("ir-a", "a", "test/built-ins/Array/a.js"),
        row("ir-b", "b", "test/built-ins/Array/b.js"),
        row("ir-c", "c", "test/language/expressions/c.js"),
        row("ir-d", "d", "test/language/expressions/d.js"),
    ])
    mix = {"max_rows": 2, "balance_by": ["domain"], "dedup_group": "test", "dedup_fields": ["program"]}
    specs = [dict(mix, path=source, name="source"), dict(mix, path=ir, name="ir")]
    selected = load_weighted_sft_pool(specs, seed=17)
    assert selected == load_weighted_sft_pool(specs, seed=17)
    assert len(selected) == 4
    first = [record["program"] for record in selected if record["_source_name"] == "source"]
    assert len(first) == 2 and "c" in first
    assert {record["program"] for record in selected} == set("abcd")


def test_declared_identity_is_required(tmp_path):
    path = save(tmp_path / "rows.jsonl", [{"id": "missing", "split": "train"}])
    with pytest.raises(ValueError, match="missing a declared course deduplication field"):
        load_weighted_sft_pool([{"path": path, "dedup_group": "test", "dedup_fields": ["program"]}])


def test_required_alternative_may_be_fully_covered_by_an_earlier_view(tmp_path):
    a = row("edit-in-pieces", "same-program", "pkg/index.js")
    b = row("single-edit", "same-program", "pkg/index.js")
    spec = {"required": True, "dedup_group": "writing", "dedup_fields": ["program"]}
    first = {**spec, "path": save(tmp_path / "bounded.jsonl", [a])}
    second = {**spec, "path": save(tmp_path / "original.jsonl", [b])}
    assert [r["id"] for r in load_weighted_sft_pool([first, second])] == [a["id"]]
    save(tmp_path / "original.jsonl", [{**b, "split": "dev"}])
    with pytest.raises(ValueError, match="No eligible rows"):
        load_weighted_sft_pool([first, second])


def test_under_budget_family_sampling_has_no_alphabetic_prefix(tmp_path):
    path = save(tmp_path / "rows.jsonl", [row(str(i), str(i), f"test/built-ins/F{i}/sample.js")
                                         for i in range(30)])
    selected = load_weighted_sft_pool([{"path": path, "max_rows": 3, "balance_by": ["domain"]}], seed=17)
    assert len(selected) == 3
    assert {r["id"] for r in selected} != {"0", "1", "10"}


def test_operation_balancing_keeps_submit_turns_in_a_read_heavy_pool(tmp_path):
    records = [row(f"read-{i}", str(i), "pkg/index.js") | {"operation": "read"} for i in range(24)]
    records += [
        row("search", "search", "pkg/index.js") | {"operation": "search"},
        row("submit", "submit", "pkg/index.js") | {"operation": "submit"},
    ]
    path = save(tmp_path / "paged.jsonl", records)
    selected = load_weighted_sft_pool([{"path": path, "max_rows": 6, "balance_by": ["operation"]}], seed=17)
    assert len(selected) == 6
    assert {item["operation"] for item in selected} == {"read", "search", "submit"}
