"""Track 3: frontier_f23_dsl_compilers (10 train, 3 wholly held-out dev)."""
from __future__ import annotations

from typing import Any

from .track3_f23_a import build_track3_part_a
from .track3_f23_b import build_track3_part_b


def build_track3_tasks() -> tuple[list[tuple[dict[str, Any], dict[str, Any], dict[str, Any]]], list[tuple[dict[str, Any], dict[str, Any], dict[str, Any]]]]:
    train_a = build_track3_part_a()
    train_b, dev = build_track3_part_b()
    return [*train_a, *train_b], dev
