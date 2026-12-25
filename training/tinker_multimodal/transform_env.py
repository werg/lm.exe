"""Model-facing source/target workspaces for verified whole-repository transformations."""
from __future__ import annotations

import base64
import copy
import json
import os
from pathlib import Path
import tempfile

from . import repo_snapshot
from .large_repo_env import (
    LargeRepoExecLoopEnv, _check_edit_allowed, _extract_final_edits_patch, _normalize_rel_path,
    _resolve_repo_or_abs, _safe_extract_tar_gz, _safe_resolve_path, build_compact_repo_tree,
)
from .repo_artifact import publish
from .transform_cli import verify

KIND = "repo_transform_cli"
STRUCTURAL_FIELDS = {"remove", "directory", "symlink", "hardlink", "content_base64"}
STRUCTURAL_GUIDE = (
    " Structural edits use one of remove:true (regular file, link, or empty directory), "
    "directory:true, symlink:<relative target>, hardlink:<dst://regular file>, or content_base64:<base64 bytes>. "
    'copy_from accepts a source asset. json_content writes small JSON objects directly; for .ir.json or large JSON files, prefer <write_file path="dst://..."> with raw valid JSON. '
    "Batches follow list order and commit together."
)


def workspace_path(path):
    if isinstance(path, str) and path.startswith(("src://", "dst://", "public://", "scratch://")):
        return path.replace("://", "/", 1)
    return path


def missing_source_copy(source_root, target_root, required):
    for target_name, source_name in required.items():
        source, _ = _safe_resolve_path(source_root, source_name)
        target, _ = _safe_resolve_path(target_root, target_name)
        if not target.is_file() or source.read_bytes() != target.read_bytes():
            return f"dst://{target_name} must contain the exact bytes of src://{source_name}"
    return None


def _preview_b64_stream(raw_b64: str, max_chars: int = 320) -> tuple[str, str]:
    """Decode base64 CLI stream into readable UTF-8 text when printable, else keep base64."""
    if not raw_b64:
        return "text", ""
    try:
        raw = base64.b64decode(raw_b64, validate=True)
    except Exception:
        return "b64", raw_b64[:max_chars]
    if b"\x00" not in raw:
        try:
            decoded = raw.decode("utf-8")
            return "text", decoded[:max_chars]
        except UnicodeDecodeError:
            pass
    return "b64", raw_b64[:max_chars]


def _format_ir_param(param) -> str:
    if isinstance(param, str):
        return param
    if isinstance(param, dict):
        name = param.get("name")
        if isinstance(name, str) and name:
            return name
        props = param.get("properties")
        if isinstance(props, list) and props:
            keys = [str(pr.get("key", "")) for pr in props if isinstance(pr, dict) and pr.get("key")]
            if keys:
                return "{" + ", ".join(keys[:4]) + (", …" if len(keys) > 4 else "") + "}"
        return "{…}"
    return "?"


def _extract_ir_top_level_define_signatures(raw_text: str, *, max_sigs: int = 40) -> list[str]:
    """Safely extract top-level `define` signatures from object or positional lm.pseudo/1 IR."""
    try:
        doc = json.loads(raw_text)
    except (ValueError, TypeError):
        return []
    if not isinstance(doc, dict) or doc.get("format") != "lm.pseudo/1" or not isinstance(doc.get("body"), list):
        return []
    body = doc["body"]
    try:
        from .pseudo_notation import restore_module
        body = restore_module(doc)["body"]
    except (ValueError, TypeError, RecursionError):
        pass
    sigs: list[str] = []
    total = 0
    for stmt in body:
        name = None
        params = None
        if isinstance(stmt, dict) and stmt.get("op") == "define":
            name = stmt.get("name")
            params = stmt.get("params")
        elif isinstance(stmt, list) and len(stmt) >= 4 and stmt[0] == "define":
            name = stmt[1]
            params = stmt[3]
        else:
            continue
        total += 1
        if len(sigs) < max_sigs:
            fn_name = str(name) if isinstance(name, str) and name else "(anonymous)"
            param_list = [_format_ir_param(p) for p in params] if isinstance(params, list) else []
            sigs.append(f"{fn_name}({', '.join(param_list)})")
    if total > max_sigs:
        sigs.append(f"... (+{total - max_sigs} more)")
    return sigs


def _validate_dst_json_content(rel_file: str, raw_json: str) -> str | None:
    """Validate JSON syntax for `dst/*.json` and lm.pseudo/1 envelope/arity for `dst/*.ir.json`."""
    rel_dst = rel_file.removeprefix("dst/")
    try:
        parsed = json.loads(raw_json)
    except json.JSONDecodeError as jexc:
        pos = max(0, int(jexc.pos))
        snippet = raw_json[max(0, pos - 40) : pos + 40]
        return (
            f"invalid_json_in_dst://{rel_dst}: {jexc.msg} at line {jexc.lineno} "
            f"col {jexc.colno} near {snippet!r}. Tip: write raw valid JSON directly "
            f'using <write_file path="dst://{rel_dst}">\n...\n</write_file> instead of '
            f"giant inline json_content inside <tool_call>."
        )
    if rel_file.endswith(".ir.json"):
        from .pseudo_notation import restore_module
        try:
            restored = restore_module(parsed)
        except (ValueError, TypeError, RecursionError) as irexc:
            return (
                f"invalid_ir_in_dst://{rel_dst}: {irexc}. "
                'Ensure the file is a valid lm.pseudo/1 module '
                '({"format":"lm.pseudo/1","notation":"positional","body":[...]} '
                'or {"format":"lm.pseudo/1","body":[...]}) with exact opcode operand counts.'
            )
        # Validate any jsonData node payloads are parseable JSON strings (core.mjs calls JSON.parse(node.json))
        stack = [restored.get("body")]
        while stack:
            cur = stack.pop()
            if isinstance(cur, dict):
                if cur.get("op") == "jsonData":
                    jpayload = cur.get("json")
                    if not isinstance(jpayload, str):
                        return (
                            f"invalid_ir_in_dst://{rel_dst}: jsonData operand must be a JSON-encoded string "
                            '(e.g. ["jsonData","[1,2,3]"]).'
                        )
                    try:
                        json.loads(jpayload)
                    except json.JSONDecodeError as jerr:
                        return (
                            f"invalid_ir_in_dst://{rel_dst}: invalid JSON inside jsonData string: {jerr.msg}."
                        )
                else:
                    stack.extend(cur.values())
            elif isinstance(cur, list):
                stack.extend(cur)
    return None


class TransformRepoEnv(LargeRepoExecLoopEnv):
    AUTO_GRADE_ON_TURN_LIMIT = True

    def __init__(self, row, *, repo_store=None, **kwargs):
        self.repo_store = repo_store
        super().__init__(row, **kwargs)

    def _materialize_workspace(self):
        # The existing loader checks archive paths and links while unpacking the upstream checkout.
        original = super()._materialize_workspace()
        root = original.parent / "workspace"
        root.mkdir()
        original.rename(root / "src")
        if self.verifier.get("expose_public_cli_worlds"):
            from .public_cli import materialize
            materialize(root / "public", self.verifier["public_cases"])
        destination = root / "dst"
        destination.mkdir()
        (root / "scratch").mkdir(exist_ok=True)
        if archive := self.verifier.get("target_starter_tar_gz"):
            _safe_extract_tar_gz(_resolve_repo_or_abs(archive), destination)
            for p in destination.rglob("*"):
                if p.is_symlink():
                    continue
                try:
                    mode = p.stat().st_mode & 0o777
                    if p.is_dir():
                        p.chmod(mode | 0o700)
                    elif p.is_file():
                        p.chmod(mode | 0o200)
                except OSError:
                    pass
        starter = self.verifier.get("target_starter_files", {})
        if not isinstance(starter, dict) or any(
            not isinstance(name, str) or not isinstance(content, str) for name, content in starter.items()
        ):
            raise ValueError("target_starter_files must contain named UTF-8 text files")
        self._write_file_dict(destination, starter)
        self.workspace_dir = root
        paths = self.verifier.get("target_edit_files")
        if paths is None:
            self.allowed_edit_paths = ("dst/**", "scratch/**")
        else:
            if not isinstance(paths, list) or not paths or any(
                not isinstance(p, str) or not p or any(c in p for c in "*?[") for p in paths
            ):
                raise ValueError("target_edit_files must contain literal relative file names")
            self.allowed_edit_paths = tuple("dst/" + _safe_resolve_path(destination, p)[1] for p in paths) + ("scratch/**",)
        self.forbid_test_edits = False
        return root

    def reset(self):
        super().reset()
        self._scratch_writes = 0
        self._scratch_reads = 0
        root = self._require_ws()
        (root / "scratch").mkdir(exist_ok=True)
        # Auto-stage required upstream notice copies into dst:// so RL focuses on
        # real code transformation instead of boilerplate byte-copying. Integrity
        # is still enforced in `_grade` via `missing_source_copy` if altered/removed.
        if req_copies := self.verifier.get("required_source_copies"):
            for dst_rel, src_rel in req_copies.items():
                src_p = root / "src" / src_rel
                dst_p = root / "dst" / dst_rel
                if src_p.is_file() and not src_p.is_symlink() and not dst_p.exists():
                    dst_p.parent.mkdir(parents=True, exist_ok=True)
                    dst_p.write_bytes(src_p.read_bytes())
                    dst_p.chmod(src_p.stat().st_mode & 0o777)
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
            in_k, in_v = _preview_b64_stream(case.get("stdin", ""), 240)
            out_k, out_v = _preview_b64_stream(expected["stdout"], 320)
            err_k, err_v = _preview_b64_stream(expected["stderr"], 240)
            pub_item = {
                "argv": case.get("argv", []),
                "files": sorted(files)[:12],
                "file_count": len(files),
                "exit": expected["exit"],
                ("stdin" if in_k == "text" else "stdin_b64"): in_v,
                ("stdout" if out_k == "text" else "stdout_b64"): out_v,
            }
            if err_v:
                pub_item["stderr" if err_k == "text" else "stderr_b64"] = err_v
            public.append(pub_item)

        # The trusted author supplies a public task description. Verifier cases and gold candidates
        # never enter the conversation via metadata or demonstration messages.
        tree, _ = build_compact_repo_tree(root / "src", max_files=80, max_chars=3600)
        req_targets = self._required_write_targets()
        primary_target = req_targets[0] if req_targets else self.target_contract["entry"]
        prompt = (
            self.row["prompt"] + "\nSource tree, relative to src://\n" + tree +
            "\nTarget contract " + json.dumps(self.target_contract) +
            "\nPublic examples " + json.dumps(public, ensure_ascii=False) +
            "\nUse <tool_call> on its own line, then a JSON object with name and arguments, then </tool_call>. "
            'Use repo.atlas {"tree":"src"} for dependency-first components, or {"path":"dst://file"} for an interface. '
            "Read source with repo.read, repo.list and repo.search. Batch up to 12 related views in repo.read.requests. Use src:// and dst:// paths. "
            'Write target files directly with ZERO JSON escaping using one or more <write_file path="dst://' + primary_target +
            '">\n...raw file contents...\n</write_file> blocks in a single turn (or use repo.edit {"edits":[...]}). '
            "repo.run_test builds a fresh checkout and runs public cases. Use context.handover to retain "
            "progress across windows. Submit a final text response to publish and trigger private verification, "
            "or submit one final JSON edits object."
        )
        dst_ir_files = sorted(
            p for p in (root / "dst").rglob("*.ir.json")
            if p.is_file() and not p.is_symlink()
        )
        if self.verifier.get("structural_edits"):
            prompt += STRUCTURAL_GUIDE
        if self.target_contract["language"] == "lm.pseudo/1" or self.row.get("source_entry", "").endswith(".ir.json"):
            from .pseudo_notation import module_reference
            ir_guide = (
                "\nExplore a shared IR module with repo.read mode ir, node [] and view symbols or outline. "
                "Append field names or list indices to node to descend. View text returns lossless instruction text."
            )
            if dst_ir_files:
                ir_guide += (
                    " Replace a subtree with repo.edit edits [{file,ir_replace:{node,nodeSha256,text}}] "
                    "using its last read digest."
                )
            ir_guide += (
                '\nFor large constant arrays or tables in lm.pseudo/1, use ["jsonData","[...]"] '
                "(compact serialized JSON literal) rather than verbose element-by-element literal nodes.\n"
                + module_reference(compact_data=True)
            )
            prompt += ir_guide
        if self.verifier.get("target_starter_files") or self.verifier.get("target_starter_tar_gz"):
            tree, _ = build_compact_repo_tree(root / "dst", max_files=80, max_chars=3600)
            prompt += "\nSupplied target files, relative to dst://\n" + tree
        ir_sig_lines = []
        for p in dst_ir_files:
            try:
                if p.stat().st_size > 10_240:
                    sigs = _extract_ir_top_level_define_signatures(p.read_text(encoding="utf-8", errors="replace"))
                    if sigs:
                        rel_dst = p.relative_to(root / "dst").as_posix()
                        line = f"  dst://{rel_dst}: " + ", ".join(sigs)
                        if len(line) > 1200:
                            line = line[:1197] + "..."
                        ir_sig_lines.append(line)
            except OSError:
                continue
        if ir_sig_lines:
            prompt += "\nStarter IR top-level define signatures:\n" + "\n".join(ir_sig_lines[:8])
        if self.verifier.get("target_edit_files"):
            prompt += "\nImplement these target files: " + json.dumps(self.verifier["target_edit_files"])
        if req_copies := self.verifier.get("required_source_copies"):
            staged = [f"dst://{dst} (from src://{src})" for dst, src in req_copies.items()]
            prompt += (
                "\nPre-staged upstream notice copies (already copied into dst:// — keep unmodified): "
                + ", ".join(staged)
            )
        if self.verifier.get("expose_public_cli_worlds"):
            prompt += ("\nRead the public fixtures with repo.read or repo.list under public://0/, public://1/, etc. "
                       "Each has stdin, stdout, stderr, case.json and the original files in world/.")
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
        scratch_root = self._require_ws() / "scratch"
        if scratch_root.is_dir():
            sfiles = []
            for p in sorted(scratch_root.rglob("*")):
                if p.is_file() and not p.is_symlink():
                    sfiles.append({"path": "scratch://" + p.relative_to(scratch_root).as_posix(), "bytes": p.stat().st_size})
                    if len(sfiles) >= 32:
                        break
            if sfiles:
                state["scratch_files"] = sfiles
        return state

    def _read_one(self, args, budget):
        wpath = workspace_path(args.get("path") or args.get("file"))
        out = super()._read_one({**args, "path": wpath}, budget)
        if isinstance(wpath, str) and wpath.startswith("scratch/") and out.get("ok"):
            self._scratch_reads = int(getattr(self, "_scratch_reads", 0)) + 1
        return out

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

    def _target_rel(self, raw):
        rel = _normalize_rel_path(workspace_path(raw))
        if rel.startswith("scratch/"):
            return rel
        if not rel.startswith("dst/"):
            raise ValueError(
                f"target edit outside dst or scratch: {rel}. "
                f'Use path=\'dst://{rel}\' (e.g. <write_file path="dst://{rel}">).'
            )
        allowed, reason = _check_edit_allowed(
            rel, allowed_edit_paths=self.allowed_edit_paths,
            forbidden_edit_paths=self.forbidden_edit_paths, forbid_test_edits=self.forbid_test_edits,
        )
        if not allowed:
            raise ValueError(reason)
        return rel

    def _structural_path(self, destination, rel, *, allow_leaf_link=False):
        if rel.startswith("scratch/"):
            base = self._require_ws() / "scratch"
            path = base / rel.removeprefix("scratch/")
        else:
            base = destination
            path = destination / rel.removeprefix("dst/")
        for ancestor in path.parents:
            if ancestor == base:
                break
            if ancestor.is_symlink():
                raise ValueError(f"edit through symlink: {rel}")
        if path.is_symlink() and not allow_leaf_link:
            raise ValueError(f"edit through symlink: {rel}")
        return path

    def _normalize_edit_requests(self, args):
        items = args.get("edits")
        if not isinstance(items, list):
            if isinstance(args, dict) and ("json_content" in args or "copy_from" in args):
                items = [args]
                ops = []
            else:
                ops = super()._normalize_edit_requests(args)
        else:
            ops = super()._normalize_edit_requests({k: v for k, v in args.items() if k != "edits"})
        if isinstance(items, list):
            for item in items:
                if isinstance(item, dict):
                    item = dict(item)
                    # Normalize intuitive copy shorthands: {"op": "copy", "src": "src://...", "dst": "dst://..."}
                    raw_op = str(item.get("op") or item.get("action") or item.get("type") or "").strip().lower()
                    if raw_op in ("copy", "copy_from", "cp") and "copy_from" not in item:
                        src_val = item.pop("src", None) or item.pop("from", None) or item.pop("source", None)
                        dst_val = item.get("file") or item.get("path") or item.pop("dst", None) or item.pop("to", None) or item.pop("target", None)
                        if src_val is not None:
                            item["copy_from"] = src_val
                        if dst_val is not None and not item.get("file") and not item.get("path"):
                            item["file"] = dst_val
                special = item.keys() & (STRUCTURAL_FIELDS | {"copy_from", "json_content"}) if isinstance(item, dict) else set()
                if not special:
                    ops.extend(super()._normalize_edit_requests({"edits": [item]}))
                    continue
                try:
                    _benign_extras = {"file", "path", "target_file", "filepath", "dst", "file_mode", "create", "overwrite", "encoding"}
                    cleaned_item = dict(item)
                    if len(special) == 1:
                        # Ignore harmless empty/None `old` or redundant `mode`/`op`/`action`/`type` alongside a single structural op
                        if cleaned_item.get("old") in ("", None) and "old" in cleaned_item:
                            cleaned_item.pop("old", None)
                        if isinstance(cleaned_item.get("mode"), str) and cleaned_item["mode"].strip().lower() in ("write", "create", "overwrite", "replace", "set", "copy", "copy_from"):
                            cleaned_item.pop("mode", None)
                        for _op_key in ("op", "action", "type"):
                            if isinstance(cleaned_item.get(_op_key), str) and cleaned_item[_op_key].strip().lower() in (
                                "write", "write_file", "create", "overwrite", "replace", "set", "json_content", "copy", "copy_from", "cp"
                            ):
                                cleaned_item.pop(_op_key, None)
                    if len(special) != 1 or cleaned_item.keys() - (special | _benign_extras):
                        raise ValueError(
                            'structural edit requires exactly one operation (use `<write_file path="dst://...">...</write_file>` '
                            'for full-file writes, or pass exactly one edit op per `repo.edit` item)'
                        )
                    field = next(iter(special))
                    mode = item.get("file_mode")
                    if "file_mode" in item and (type(mode) is not int or not 0 <= mode <= 0o777
                                                or field in {"symlink", "hardlink", "remove"}):
                        raise ValueError("invalid mode for structural edit")
                    value = item[field]
                    op = {"mode": field, "file": item.get("file") or item.get("path") or item.get("target_file") or item.get("filepath") or item.get("dst"), "value": value}
                    if mode is not None:
                        op["file_mode"] = mode
                    if field == "copy_from":
                        if not isinstance(value, str) or not value.startswith("src://"):
                            raise ValueError("copy_from requires a src:// regular file")
                        source, _ = _safe_resolve_path(self._require_ws() / "src", value[6:])
                        if not source.is_file() or source.stat().st_size > 4 * 1024 * 1024:
                            raise ValueError("copy_from requires a regular file up to 4 MiB")
                        raw = source.read_bytes()
                        try:
                            op.update(mode="write", content=raw.decode("utf-8"))
                        except UnicodeDecodeError:
                            op.update(mode="binary", value=raw)
                    elif field == "json_content":
                        if isinstance(value, str):
                            raise ValueError(
                                "json_content requires a JSON object/array, not a string; "
                                "pass an object or use <write_file>"
                            )
                        op.update(mode="write", content=json.dumps(value, ensure_ascii=False) + "\n")
                    ops.append(op)
                except (ValueError, OSError, RuntimeError) as exc:
                    ops.append({"mode": "invalid", "error": str(exc)})
        for op in ops:
            if op["mode"] == "invalid":
                continue
            try:
                op["file"] = self._target_rel(op["file"])
            except (ValueError, KeyError) as exc:
                op.update(mode="invalid", error=str(exc))
        return ops

    def _validate_staged_contents(self, staged_contents):
        errs = []
        for rel, content in staged_contents.items():
            if str(rel).startswith("dst/") and str(rel).endswith(".json"):
                jerr = _validate_dst_json_content(str(rel), content)
                if jerr is not None:
                    errs.append(jerr)
        return errs

    def _apply_edits_atomic(self, args):
        ops = self._normalize_edit_requests(args)
        destination = self._require_ws() / "dst"
        has_dst = any(op["mode"] != "invalid" and str(op.get("file", "")).startswith("dst/") for op in ops)
        scratch_ops = [op for op in ops if op["mode"] != "invalid" and str(op.get("file", "")).startswith("scratch/")]
        if not any(op["mode"] in STRUCTURAL_FIELDS | {"binary"} for op in ops):
            # Preserve the standard text/IR path. Validate lexical paths before it
            # resolves them, so an alias cannot bypass the target file allowlist.
            # Resulting `.json`/`.ir.json` content across ALL edit modes (`write`,
            # `replace`, `ir_replace`) is validated atomically in `_validate_staged_contents`.
            try:
                for op in ops:
                    if op["mode"] != "invalid":
                        self._structural_path(destination, op["file"])
            except (ValueError, OSError) as exc:
                return {"ok": False, "error": str(exc), "edits_applied": 0}
            prev_applied = bool(getattr(self, "_applied_valid_edit", False))
            prev_tested = bool(getattr(self, "_tested_since_last_edit", False))
            res = super()._apply_edits_atomic(args)
            if res.get("ok"):
                if scratch_ops:
                    self._scratch_writes = int(getattr(self, "_scratch_writes", 0)) + len(scratch_ops)
                if not has_dst:
                    # Scratch-only edits are untracked and never grant dst:// progress credit.
                    self._applied_valid_edit = prev_applied
                    self._tested_since_last_edit = prev_tested
                elif self._last_test_tree_sha is not None and repo_snapshot.snapshot(destination) != self._last_test_tree_sha:
                    self._consecutive_unchanged_run_tests = 0
            return res
        if scratch_ops and has_dst:
            return {"ok": False, "error": "cannot mix structural dst:// edits with scratch:// edits in one batch", "edits_applied": 0}
        if scratch_ops and not has_dst:
            scratch_root = self._require_ws() / "scratch"
            scratch_root.mkdir(exist_ok=True)
            edited_s = set()
            try:
                for op in ops:
                    if op["mode"] == "invalid":
                        raise ValueError(op["error"])
                    self._stage_structural_edit(scratch_root, op)
                    edited_s.add(op["file"])
            except (ValueError, OSError, RuntimeError, TypeError, KeyError) as exc:
                return {"ok": False, "error": f"scratch_edit_failed:{exc}", "edits_applied": 0}
            self._scratch_writes = int(getattr(self, "_scratch_writes", 0)) + len(scratch_ops)
            return {"ok": True, "edited_files": sorted(edited_s), "edits_applied": len(ops)}
        edited = set()
        try:
            with tempfile.TemporaryDirectory(dir=destination.parent, ignore_cleanup_errors=True) as tmp:
                temporary = Path(tmp)
                store, shadow = temporary / "blobs", temporary / "staged"
                repo_snapshot.restore(shadow, store, repo_snapshot.snapshot(destination, store))
                for op in ops:
                    if op["mode"] == "invalid":
                        raise ValueError(op["error"])
                    self._stage_structural_edit(shadow, op)
                    edited.add(op["file"])
                # Validate resulting `.json`/`.ir.json` files across ALL staged edit modes
                # (`write`, `replace`, `ir_replace`, `content_base64`, `binary`, `copy_from`).
                for rel_f in sorted(edited):
                    if str(rel_f).startswith("dst/") and str(rel_f).endswith(".json"):
                        staged_p = shadow / str(rel_f).removeprefix("dst/")
                        if staged_p.is_file() and not staged_p.is_symlink():
                            try:
                                raw_txt = staged_p.read_bytes().decode("utf-8")
                            except UnicodeDecodeError:
                                rel_dst = str(rel_f).removeprefix("dst/")
                                return {
                                    "ok": False,
                                    "error": f"invalid_json_in_dst://{rel_dst}: file is not valid UTF-8",
                                    "edits_applied": 0,
                                }
                            jerr = _validate_dst_json_content(str(rel_f), raw_txt)
                            if jerr is not None:
                                return {"ok": False, "error": jerr, "edits_applied": 0}
                for directory, folders, files in os.walk(shadow, followlinks=False):
                    for name in (*folders, *files):
                        link = Path(directory) / name
                        if link.is_symlink():
                            self._check_symlink(shadow, link, os.readlink(link))
                repo_snapshot.snapshot(shadow, store)
                # Single-owner episode: keep the original until the replacement
                # is installed. No source path is ever part of this swap.
                previous = temporary / "previous"
                destination.rename(previous)
                try:
                    shadow.rename(destination)
                except OSError:
                    previous.rename(destination)
                    raise
        except (ValueError, OSError, RuntimeError, TypeError, KeyError) as exc:
            return {"ok": False, "error": f"edit_failed:{exc}", "edits_applied": 0}
        self._edited_files.update(edited)
        self._applied_valid_edit = True
        self._tested_since_last_edit = False
        if self._last_test_tree_sha is not None and repo_snapshot.snapshot(destination) != self._last_test_tree_sha:
            self._consecutive_unchanged_run_tests = 0
        return {"ok": True, "edited_files": sorted(edited), "edits_applied": len(ops)}

    @staticmethod
    def _check_symlink(root, path, value):
        if not isinstance(value, str) or not value or "\0" in value or Path(value).is_absolute():
            raise ValueError(f"symlink target must be relative: {path.name}")
        depth = len(path.parent.relative_to(root).parts)
        for part in Path(value).parts:
            depth += -1 if part == ".." else 1
            if depth < 0:
                raise ValueError(f"symlink target must stay inside dst: {path.name}")
        target = path.parent / value
        try:
            resolved = target.resolve(strict=True)
        except FileNotFoundError:
            resolved = target.resolve()
        if not resolved.is_relative_to(root.resolve()):
            raise ValueError(f"symlink target must stay inside dst: {path.name}")


    def _stage_structural_edit(self, root, op):
        kind = op["mode"]
        path = self._structural_path(root, op["file"], allow_leaf_link=kind == "remove")
        value = op.get("value")
        mode = op.get("file_mode")
        if kind == "remove":
            if value is not True:
                raise ValueError("remove must be true")
            if path.is_symlink() or path.is_file():
                path.unlink()
            elif path.is_dir():
                path.rmdir()
            else:
                raise ValueError(f"missing regular file, link or empty directory: {op['file']}")
        elif kind == "directory":
            if value is not True:
                raise ValueError("directory must be true")
            if mode is not None and mode & 0o500 != 0o500:
                raise ValueError("directory mode must allow owner read and search for checkpoints")
            path.mkdir(parents=True, exist_ok=True)
            if mode is not None:
                path.chmod(mode)
        elif kind == "symlink":
            self._check_symlink(root, path, value)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.symlink_to(value)
        elif kind == "hardlink":
            origin = self._structural_path(root, self._target_rel(value))
            if not origin.is_file():
                raise ValueError("hardlink requires a regular dst file")
            path.parent.mkdir(parents=True, exist_ok=True)
            os.link(origin, path)
        else:
            if path.exists() and not path.is_file():
                raise ValueError(f"target is not a regular file: {op['file']}")
            if kind == "binary":
                raw = value
            elif kind == "content_base64":
                if not isinstance(value, str) or len(value) > 4 * ((4 * 1024 * 1024 + 2) // 3):
                    raise ValueError("content_base64 requires at most 4 MiB of data")
                raw = base64.b64decode(value, validate=True)
                if len(raw) > 4 * 1024 * 1024:
                    raise ValueError("content_base64 requires at most 4 MiB of data")
            elif kind == "write":
                if not isinstance(op.get("content"), str):
                    raise ValueError("write content must be text")
                raw = op["content"].encode()
            else:
                current = path.read_text(encoding="utf-8")
                if kind == "ir_replace":
                    from . import pseudo_workspace
                    raw = pseudo_workspace.replace(current, op["edit"]).encode()
                elif kind == "replace":
                    old, new = op.get("old"), op.get("new")
                    if not isinstance(old, str) or not old or not isinstance(new, str):
                        raise ValueError("replace requires nonempty old text and new text")
                    count = current.count(old)
                    if count == 0 or (count > 1 and not op.get("replace_all")):
                        raise ValueError("replace requires an unambiguous old match")
                    raw = current.replace(old, new, -1 if op.get("replace_all") else 1).encode()
                else:
                    raise ValueError(f"unsupported staged edit: {kind}")
            path.parent.mkdir(parents=True, exist_ok=True)
            if mode is None and path.exists():
                mode = path.stat().st_mode & 0o777
            # Replacing rather than truncating prevents a write from modifying
            # any other hardlinks to this file.
            with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
                temporary = Path(tmp) / "replacement"
                temporary.write_bytes(raw)
                if mode is not None:
                    temporary.chmod(mode)
                temporary.replace(path)

    def _grade(self, cases, *, public_feedback=False, measure_performance=False):
        root = self._require_ws()
        if repo_snapshot.snapshot(root / "src") != self.source_digest:
            return {"passed": False, "reason": "source_changed"}
        req_copies = self.verifier.get("required_source_copies", {})
        missing_reason = missing_source_copy(root / "src", root / "dst", req_copies)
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

    @staticmethod
    def _grade_progress_score(
        result,
        total_cases: int,
        *,
        applied_valid_edit: bool = False,
        public_count: int = 0,
    ) -> float:
        """Dense, strictly monotone progress score in [0.0, 1.0 + bonus].

        Preserves binary `passed` semantics (`score >= 1.0` iff `passed=True`), while giving GRPO
        clean partial gradient without rewarding public-case hardcoding:
        - valid target write: 0.05
        - clean build/IR load (even if failing public cases): 0.10
        - private case progress (only cases beyond `public_count`): up to 0.70
        - code passing all public+private checks while only missing a notice: 0.85
        """
        if result.get("passed"):
            bonus = float(result.get("performance", {}).get("bonus", 0.0))
            return 1.0 + bonus
        if result.get("code_passed"):
            return 0.85
        reason = str(result.get("code_reason") or result.get("reason") or "")
        if reason in (
            "semantic_mismatch",
            "apply_mismatch",
            "performance_repetition_mismatch",
            "package_semantic_mismatch",
            "advance_mismatch",
        ):
            try:
                ci = max(0, int(result.get("case_index", 0) or 0))
            except (TypeError, ValueError):
                ci = 0
            if public_count > 0 and total_cases > public_count:
                # Final grading: only award progress past the visible public cases!
                priv_passed = max(0, ci - public_count)
                priv_total = max(1, int(total_cases) - int(public_count))
                frac = min(1.0, float(priv_passed) / float(priv_total))
                return round(0.10 + 0.60 * frac, 5)
            frac = min(1.0, float(ci) / float(max(1, int(total_cases))))
            return round(0.10 + 0.50 * frac, 5)
        if applied_valid_edit:
            return 0.05
        return 0.0

    def _test_tree_sha(self) -> str:
        return repo_snapshot.snapshot(self._require_ws() / "dst")

    def _tool_run_test(self, args):
        if isinstance(args, dict) and any(
            args.get(k) for k in ("cmd", "command", "script", "shell", "argv", "args")
        ):
            return {"ok": False, "error": "public verification takes no arguments; call repo.run_test with {}"}
        dst_sha = self._test_tree_sha()
        if self._last_test_tree_sha is not None and dst_sha == self._last_test_tree_sha:
            self._consecutive_unchanged_run_tests += 1
            if self._consecutive_unchanged_run_tests >= 2:
                self.loop_detected = True
            return {
                "ok": False,
                "error": "duplicate_run_test_no_edits_since_last_test",
                "message": (
                    "dst:// has NOT changed since your previous repo.run_test. "
                    'Write your fix to dst:// using <write_file path="dst://..."> or repo.edit before testing again.'
                ),
            }
        self._consecutive_unchanged_run_tests = 0
        result = self._grade(self.public_cases, public_feedback=True)
        self._last_test = {k: result[k] for k in ("passed", "reason")}
        self._tested_since_last_edit = True
        target_rev = repo_snapshot.snapshot(self._require_ws() / "dst")
        self._last_test["target_revision"] = target_rev
        self._last_test_tree_sha = target_rev
        score = self._grade_progress_score(
            result,
            len(self.public_cases),
            applied_valid_edit=bool(getattr(self, "_applied_valid_edit", False)),
        )
        return {"ok": True, **result, "score": score}

    def _run_final_verification(self, assistant_text):
        patch = _extract_final_edits_patch(assistant_text)
        if patch is not None:
            edit = self._apply_edits_atomic({"edits": patch})
            if not edit["ok"]:
                return {"passed": False, "score": 0.0, "reason": edit["error"]}
        # Public success must still hold on the exact artifact submitted for the private cases.
        all_cases = [*self.public_cases, *self.private_cases]
        result = self._grade(all_cases, measure_performance=True)
        score = self._grade_progress_score(
            result,
            len(all_cases),
            applied_valid_edit=bool(getattr(self, "_applied_valid_edit", False)),
            public_count=len(self.public_cases),
        )
        return {**result, "score": score, "submitted_final": True,
                "source_sha256": self.source_digest,
                "scratch_writes": int(getattr(self, "_scratch_writes", 0)),
                "scratch_reads": int(getattr(self, "_scratch_reads", 0)),
                **self.navigation_metrics()}
