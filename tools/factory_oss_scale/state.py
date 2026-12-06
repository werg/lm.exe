"""Resumable append-only JSONL ledger and atomic state checkpointing for the OSS Factory."""
from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any


class FactoryLedger:
    """Append-only verified task ledger + atomic `state.json` resume checkpoint."""

    def __init__(self, out_dir: Path) -> None:
        self.out_dir = out_dir
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.tasks_path = out_dir / "verified_tasks.jsonl"
        self.teachers_path = out_dir / "verified_teachers_raw.jsonl"
        self.errors_path = out_dir / "skipped_errors.jsonl"
        self.state_path = out_dir / "state.json"

        self.tasks: dict[str, dict[str, Any]] = {}
        self.teacher_ids: set[str] = set()
        self.state: dict[str, Any] = {
            "attempted_repos": {"git": {}, "binary": {}, "nocrutch": {}},
            "counts": {"git": 0, "binary": 0, "nocrutch": 0, "total": 0},
            "updated_at": time.time(),
        }

    def load(self) -> None:
        """Resume from existing append-only JSONL files and state.json."""
        if self.state_path.is_file():
            try:
                loaded = json.loads(self.state_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    self.state.update(loaded)
                    for k in ("git", "binary", "nocrutch"):
                        self.state.setdefault("attempted_repos", {}).setdefault(k, {})
            except Exception:
                pass

        if self.tasks_path.is_file():
            for line in self.tasks_path.open(encoding="utf-8", errors="replace"):
                if not line.strip():
                    continue
                try:
                    rec = json.loads(line)
                except ValueError:
                    continue
                row = rec.get("row") or rec
                tid = row.get("id")
                if tid:
                    self.tasks[str(tid)] = rec

        if self.teachers_path.is_file():
            for line in self.teachers_path.open(encoding="utf-8", errors="replace"):
                if not line.strip():
                    continue
                try:
                    t = json.loads(line)
                except ValueError:
                    continue
                if t.get("task_id"):
                    self.teacher_ids.add(str(t["task_id"]))

        self._recompute_counts()

    def _recompute_counts(self) -> None:
        counts = {"git": 0, "binary": 0, "nocrutch": 0, "total": 0}
        for rec in self.tasks.values():
            line = rec.get("line") or rec.get("row", {}).get("assembly_line") or ""
            if line in counts:
                counts[line] += 1
            counts["total"] += 1
        self.state["counts"] = counts

    def count_for_line(self, line: str) -> int:
        return int(self.state["counts"].get(line, 0))

    def is_repo_attempted(self, line: str, norm_url: str) -> bool:
        return norm_url in self.state.get("attempted_repos", {}).get(line, {})

    def mark_repo_attempted(self, line: str, norm_url: str, status: str, yielded: int = 0) -> None:
        self.state.setdefault("attempted_repos", {}).setdefault(line, {})[norm_url] = {
            "status": status,
            "yielded": int(yielded),
            "ts": int(time.time()),
        }

    def append_verified_task(
        self,
        *,
        line: str,
        row: dict[str, Any],
        pos_receipt: dict[str, Any],
        neg_receipt: dict[str, Any],
        teacher_segments: list[list[dict[str, Any]]] | None = None,
        stripped_receipt: dict[str, Any] | None = None,
    ) -> bool:
        tid = str(row["id"])
        if tid in self.tasks:
            return False

        rec: dict[str, Any] = {
            "line": line,
            "row": row,
            "pos_receipt": pos_receipt,
            "neg_receipt": neg_receipt,
        }
        if stripped_receipt is not None:
            rec["stripped_receipt"] = stripped_receipt

        with self.tasks_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fh.flush()

        if teacher_segments and tid not in self.teacher_ids:
            trec = {
                "task_id": tid,
                "line": line,
                "segments": teacher_segments,
                "telemetry": pos_receipt.get("telemetry", {}),
            }
            with self.teachers_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(trec, ensure_ascii=False) + "\n")
                fh.flush()
            self.teacher_ids.add(tid)

        self.tasks[tid] = rec
        self._recompute_counts()
        return True

    def append_error(self, line: str, target: str, error: str) -> None:
        rec = {"line": line, "target": target, "error": error[:600], "ts": int(time.time())}
        with self.errors_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    def save_state(self) -> None:
        self._recompute_counts()
        self.state["updated_at"] = time.time()
        tmp = self.state_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(self.state, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        tmp.replace(self.state_path)
