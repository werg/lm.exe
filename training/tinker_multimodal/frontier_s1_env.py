"""Interactive environment wrapper for Frontier Section 1 compositional Futamura tasks.

Subclasses `TransformRepoEnv` so all workspace isolation, `scratch://`, `copy_from`,
`json_content`, and `missing_source_copy` partial credit work unchanged while final
verification enforces `FrontierS1Verifier` (compositional Bubblewrap speedup &
residual optimality, effectful specialization, self-hosting Stage 0->1->2 SHA-256
fixpoint, and dual-sandbox differential counterexamples/repairs).
"""
from __future__ import annotations

import json
from typing import Any

from . import repo_snapshot
from .repo_artifact import publish
from .transform_cli import verify
from .transform_env import TransformRepoEnv, missing_source_copy


class FrontierS1Env(TransformRepoEnv):
    """`TransformRepoEnv` with `FrontierS1Verifier` final-verification grading."""

    def _grade(self, cases, *, public_feedback=False, measure_performance=False):
        root = self._require_ws()
        if repo_snapshot.snapshot(root / "src") != self.source_digest:
            return {"passed": False, "reason": "source_changed"}
        req_copies = self.verifier.get("required_source_copies", {})
        missing_reason = missing_source_copy(root / "src", root / "dst", req_copies)
        try:
            handle = publish(root / "dst", self.store, **self.target_contract)
            s1_cfg = self.verifier.get("frontier_s1") or {}
            mode = str(s1_cfg.get("mode") or "standard")
            if measure_performance or (public_feedback and mode in ("differential_counterexample", "self_hosting_fixpoint")):
                from frontier_s1.verifiers import FrontierS1Verifier

                verifier = FrontierS1Verifier(self.row, store=self.store)
                result = verifier.verify_handle(handle, cases=cases, public_feedback=public_feedback)
            else:
                result = verify(self.store, handle, cases, public_feedback=public_feedback)
        except (OSError, ValueError, RuntimeError) as exc:
            if missing_reason:
                copy_ops = [{"file": f"dst://{d}", "copy_from": f"src://{s}"} for d, s in req_copies.items()]
                return {
                    "passed": False,
                    "reason": missing_reason,
                    "code_reason": str(exc)[:1200],
                    "hint": "Copy required upstream files verbatim via repo.edit: " + json.dumps({"edits": copy_ops}),
                }
            return {"passed": False, "reason": str(exc)[:2400]}
        if missing_reason:
            copy_ops = [{"file": f"dst://{d}", "copy_from": f"src://{s}"} for d, s in req_copies.items()]
            return {
                **result,
                "passed": False,
                "reason": missing_reason,
                "code_passed": bool(result.get("passed")),
                "code_reason": result.get("reason"),
                "hint": "Copy required upstream files verbatim via repo.edit: " + json.dumps({"edits": copy_ops}),
                "artifact": handle,
                "candidate_sha256": handle["tree_sha256"],
            }
        return {**result, "artifact": handle, "candidate_sha256": handle["tree_sha256"]}
