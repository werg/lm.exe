from collections import Counter
from pathlib import Path
import runpy

SELECTOR = runpy.run_path(
    str(Path(__file__).resolve().parents[2] / "tools/build-balanced-wave52-train.py")
)


def test_balance_keeps_the_long_tail_and_limits_legacy_families():
    candidate = SELECTOR["Candidate"]
    protected = SELECTOR["PROTECTED"]

    def rows(group, count):
        return [
            candidate(
                f"{group}-{idx}",
                Path("input.jsonl"),
                idx,
                f"upstream/{group}",
                group,
                frozenset({"db.query"}),
                idx.to_bytes(4, "big"),
            )
            for idx in range(count)
        ]

    # These two groups deliberately exceed the old per-repository and family caps.
    long_tail = rows("sqlite_migration", 59) + rows("notes", 17)
    repetitive = [row for group in protected for row in rows(group, 100)]
    selected = SELECTOR["choose"](long_tail + repetitive)
    counts = Counter(item.family for item in selected)

    assert {item.uid for item in long_tail} <= {item.uid for item in selected}
    assert len({item.uid for item in selected}) == len(selected)
    assert sum(counts[group] for group in protected) <= len(long_tail)
    assert all(100 * counts[group] <= 15 * len(selected) for group in protected)
