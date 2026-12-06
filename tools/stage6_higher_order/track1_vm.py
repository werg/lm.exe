"""Track 1: hard_multifile_vm_interp (10 train, 3 wholly held-out dev)."""
from __future__ import annotations

from typing import Any

from .track1_vm_a import build_track1_part_a
from .track1_vm_b import build_track1_part_b


def build_track1_tasks() -> tuple[list[tuple[dict[str, Any], dict[str, Any], dict[str, Any]]], list[tuple[dict[str, Any], dict[str, Any], dict[str, Any]]]]:
    train_a = build_track1_part_a()
    train_b, dev = build_track1_part_b()
    return [*train_a, *train_b], dev
