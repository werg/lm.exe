"""Normal repository tools with a dedicated effectful verification boundary."""
from __future__ import annotations

import copy
import json

from . import repo_snapshot
from .repo_artifact import publish
from .transform_effects import verify
from .transform_env import TransformRepoEnv

KIND = "repo_transform_effects"


class TransformEffectsEnv(TransformRepoEnv):
    def reset(self):
        self._native_build = {}
        super().reset()
        inputs = [case["input"] for case in self.public_cases[:4]]
        self.messages[0]["content"] += "\nPublic effectful CLI inputs (JSON on stdin): " + json.dumps(inputs)
        self._initial_messages = copy.deepcopy(self.messages)
        return self.messages

    def _grade(self, cases, *, public_feedback=False, measure_performance=False):
        del measure_performance
        root = self._require_ws()
        if repo_snapshot.snapshot(root / "src") != self.source_digest:
            return {"passed": False, "reason": "source_changed"}
        try:
            artifact = publish(root / "dst", self.store, **self.target_contract)
            verification = verify(self.store, artifact, cases, public_feedback=public_feedback, cache=self._native_build)
        except (OSError, ValueError, RuntimeError) as error:
            return {"passed": False, "reason": str(error)[:2400]}
        return {**verification, "artifact": artifact, "candidate_sha256": artifact["tree_sha256"]}
