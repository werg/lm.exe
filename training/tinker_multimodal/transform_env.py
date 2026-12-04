"""Model-facing source/target workspaces for verified whole-repository transformations."""
from __future__ import annotations

import copy
import json

from . import repo_snapshot
from .large_repo_env import LargeRepoExecLoopEnv, _extract_final_edits_patch, _safe_resolve_path, build_compact_repo_tree
from .repo_artifact import publish
from .transform_cli import verify

KIND = "repo_transform_cli"


def workspace_path(path):
    if isinstance(path, str) and path.startswith(("src://", "dst://")):
        return path[:3] + "/" + path[6:]
    return path


class TransformRepoEnv(LargeRepoExecLoopEnv):
    def __init__(self, row, *, repo_store=None, **kwargs):
        self.repo_store = repo_store
        super().__init__(row, **kwargs)

    def _materialize_workspace(self):
        # The existing loader checks archive paths and links while unpacking the upstream checkout.
        original = super()._materialize_workspace()
        root = original.parent / "workspace"
        root.mkdir()
        original.rename(root / "src")
        destination = root / "dst"
        destination.mkdir()
        starter = self.verifier.get("target_starter_files", {})
        if not isinstance(starter, dict) or any(
            not isinstance(name, str) or not isinstance(content, str) for name, content in starter.items()
        ):
            raise ValueError("target_starter_files must contain named UTF-8 text files")
        self._write_file_dict(destination, starter)
        self.workspace_dir = root
        paths = self.verifier.get("target_edit_files")
        if paths is None:
            self.allowed_edit_paths = ("dst/**",)
        else:
            if not isinstance(paths, list) or not paths or any(
                not isinstance(p, str) or not p or any(c in p for c in "*?[") for p in paths
            ):
                raise ValueError("target_edit_files must contain literal relative file names")
            self.allowed_edit_paths = tuple("dst/" + _safe_resolve_path(destination, p)[1] for p in paths)
        self.forbid_test_edits = False
        return root

    def reset(self):
        super().reset()
        root = self._require_ws()
        self.source_digest = repo_snapshot.snapshot(root / "src")
        self.target_contract = self.verifier["target_contract"]
        self.store = self.repo_store or (self.artifact_dir or root.parent) / "repo-artifacts"
        self.public_cases = self.verifier["public_cases"]
        self.private_cases = self.verifier["private_cases"]
        if not self.public_cases or not self.private_cases:
            raise ValueError("transform tasks require both public and private cases")
        public = []
        for case in self.public_cases[:4]:
            if self.target_contract["run_interface"]["kind"] == "pseudo_apply":
                if "fixture" in case:
                    public.append({"fixture":case["fixture"],"observable":case["observable"]})
                elif "counts" in case:
                    public.append({"counts": case["counts"][:12], "indices": case["indices"][:12]})
                elif "arguments" in case:
                    public.append({"arguments":case["arguments"], "output_json":case["expected_json"]})
                else:
                    public.append({"hex":case["hex"][:256], "value":case["value"]})
                continue
            expected = case["expected"]
            files = case.get("files", {})
            public.append({"argv": case.get("argv", []), "files": sorted(files)[:12],
                           "file_count": len(files), "exit": expected["exit"],
                           "stdin_prefix_b64": case.get("stdin", "")[:120],
                           "stdout_prefix_b64": expected["stdout"][:240],
                           "stderr_prefix_b64": expected["stderr"][:240]})

        # The trusted author supplies a public task description. Verifier cases and gold candidates
        # never enter the conversation via metadata or demonstration messages.
        tree, _ = build_compact_repo_tree(root / "src", max_files=80, max_chars=3600)
        prompt = (
            self.row["prompt"] + "\nSource tree, relative to src://\n" + tree +
            "\nTarget contract " + json.dumps(self.target_contract) +
            "\nPublic examples (CLI byte prefixes use base64) " + json.dumps(public) +
            "\nUse <tool_call> on its own line, then a JSON object with name and arguments, then </tool_call>. "
            'Use repo.atlas {"tree":"src"} for dependency-first components, or {"path":"dst://file"} for an interface. '
            "Read source with repo.read, repo.list and repo.search. Batch up to 12 related views in repo.read.requests. Use src:// and dst:// paths. "
            'Write target files with repo.edit {"edits":[{"file":"dst://' + self.target_contract["entry"] +
            '","content":"..."}]}. Preserve upstream notices or text assets with ' +
            '{"file":"dst://LICENSE","copy_from":"src://LICENSE"} in the same edits list. An edit may specify file_mode as integer POSIX permission bits. '
            "repo.run_test builds a fresh checkout and runs public cases. Use context.handover to retain "
            "progress across windows. Submit a final text response to publish and trigger private verification, "
            "or submit one final JSON edits object."
        )
        if self.target_contract["language"] == "lm.pseudo/1" or self.row.get("source_entry", "").endswith(".ir.json"):
            from .pseudo_notation import module_reference
            prompt += ("\nExplore a shared IR module with repo.read mode ir, node [] and view symbols or outline. "
                       "Append field names or list indices to node to descend. View text returns lossless instruction text. "
                       "Replace a subtree with repo.edit edits [{file,ir_replace:{node,nodeSha256,text}}] "
                       "using its last read digest.\n" + module_reference())
        if self.verifier.get("target_starter_files"):
            tree, _ = build_compact_repo_tree(root / "dst", max_files=80, max_chars=3600)
            prompt += "\nSupplied target files, relative to dst://\n" + tree
        if self.verifier.get("target_edit_files"):
            prompt += "\nImplement these target files: " + json.dumps(self.verifier["target_edit_files"])
        self.messages = [{"role": "user", "content": prompt}]
        self._initial_messages = copy.deepcopy(self.messages)
        return self.messages

    def _atlas_location(self, args):
        path = args.get("path")
        tree = args.get("tree", "src")
        if isinstance(path, str) and path.startswith(("src://", "dst://")):
            tree, path = path.split("://", 1)
        if tree not in ("src", "dst"):
            raise ValueError("atlas tree must be src or dst")
        recipe = self.row.get("source_cmd") if tree == "src" else self.target_contract
        flags = recipe.get("build_cmd", []) if isinstance(recipe, dict) else []
        includes = tuple(flag[2:] for flag in flags if flag.startswith("-I") and len(flag) > 2)
        return self._require_ws() / tree, tree, path, includes

    def _workspace_state(self):
        state = super()._workspace_state()
        _, _, (revision, atlas) = self._atlas({"tree":"dst"})
        # The durable checkpoint still holds full files. Only a bounded set of
        # exact declaration signatures travels into the next model window.
        state["target_revision"] = revision
        interfaces = []
        size = 0
        for card in atlas["cards"].values():
            if not card.get("signatures"):
                continue
            entry = {"path":card["path"], "signatures":card["signatures"][:4]}
            size += len(json.dumps(entry).encode())
            if size > 2000:
                break
            interfaces.append(entry)
        state["target_interfaces"] = interfaces
        return state

    def _read_one(self, args, budget):
        return super()._read_one({**args, "path": workspace_path(args.get("path") or args.get("file"))}, budget)

    def _tool_list(self, args):
        return super()._tool_list({**args, "glob": workspace_path(args.get("glob") or args.get("pattern"))})

    def _tool_search(self, args):
        return super()._tool_search({**args, "glob": workspace_path(args.get("glob"))})

    def _tool_artifact_slice(self, args):
        return super()._tool_artifact_slice({**args, "path": workspace_path(args.get("path") or args.get("file"))})

    def _tool_artifact_inspect(self, args):
        return super()._tool_artifact_inspect({**args, "path": workspace_path(args.get("path") or args.get("file"))})

    def _tool_build_graph(self, args):
        return super()._tool_build_graph({**args, "manifest": workspace_path(args.get("manifest", "src/build.ninja"))})

    def _normalize_edit_requests(self, args):
        if isinstance(args.get("edits"), list):
            converted = []
            for item in args["edits"]:
                if not isinstance(item, dict) or "copy_from" not in item:
                    converted.append(item)
                    continue
                try:
                    origin = item["copy_from"]
                    if not isinstance(origin, str) or not origin.startswith("src://"):
                        raise ValueError("copy_from requires a src:// text file")
                    path, _ = _safe_resolve_path(self._require_ws() / "src", origin[6:])
                    if not path.is_file() or path.stat().st_size > 4 * 1024 * 1024:
                        raise ValueError("copy_from requires a regular text file up to 4 MiB")
                    content = path.read_bytes().decode("utf-8")
                except (ValueError, OSError) as exc:
                    return [{"mode": "invalid", "error": str(exc)}]
                converted.append({"file": item.get("file"), "content": content,
                                  **({"file_mode": item["file_mode"]} if "file_mode" in item else {})})
            args = {**args, "edits": converted}
        ops = super()._normalize_edit_requests(args)
        for op in ops:
            if "file" in op:
                op["file"] = workspace_path(op["file"])
        return ops

    def _grade(self, cases, *, public_feedback=False, measure_performance=False):
        root = self._require_ws()
        if repo_snapshot.snapshot(root / "src") != self.source_digest:
            return {"passed": False, "reason": "source_changed"}
        try:
            handle = publish(root / "dst", self.store, **self.target_contract)
            specification = self.verifier.get("performance") if measure_performance else None
            performance = None if specification is None else (root / "src", self.row["source_cmd"], specification)
            if self.target_contract["language"] == "lm.pseudo/free":
                evaluator = getattr(self, "free_evaluator", None)
                result = (evaluator.grade(self.store, handle, cases) if evaluator is not None
                          else {"passed": False, "reason": "requires_frozen_neural_executors"})
            else:
                result = verify(self.store, handle, cases, public_feedback=public_feedback, performance=performance)
        except (OSError, ValueError, RuntimeError) as exc:
            return {"passed": False, "reason": str(exc)[:2400]}
        return {**result, "artifact": handle, "candidate_sha256": handle["tree_sha256"]}

    def _tool_run_test(self, args):
        if args:
            return {"ok": False, "error": "public verification takes no arguments"}
        result = self._grade(self.public_cases, public_feedback=True)
        self._last_test = {k: result[k] for k in ("passed", "reason")}
        self._last_test["target_revision"] = repo_snapshot.snapshot(self._require_ws() / "dst")
        return {"ok": True, **result, "score": float(result["passed"])}

    def _run_final_verification(self, assistant_text):
        patch = _extract_final_edits_patch(assistant_text)
        if patch is not None:
            edit = self._apply_edits_atomic({"edits": patch})
            if not edit["ok"]:
                return {"passed": False, "score": 0.0, "reason": edit["error"]}
        # Public success must still hold on the exact artifact submitted for the private cases.
        result = self._grade([*self.public_cases, *self.private_cases], measure_performance=True)
        bonus = result.get("performance", {}).get("bonus", 0.0)
        return {**result, "score": 1.0 + bonus if result["passed"] else 0.0, "submitted_final": True,
                "source_sha256": self.source_digest, **self.navigation_metrics()}
