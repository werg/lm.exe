"""Publish a target tree and its execution contract as one immutable repository value."""
from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path, PurePosixPath
import tempfile

from . import repo_snapshot


def _contract(language, entry, build_cmd, run_interface):
    if not isinstance(language, str) or not language.strip():
        raise ValueError("language must be a nonempty string")
    if not isinstance(entry, str) or not entry or "\0" in entry:
        raise ValueError("entry must be a repository-relative path")
    path = PurePosixPath(entry)
    if path.is_absolute() or path.as_posix() != entry or path == PurePosixPath(".") or ".." in path.parts:
        raise ValueError("entry must be a normalized repository-relative path")
    if not isinstance(build_cmd, list) or not all(isinstance(s, str) and "\0" not in s for s in build_cmd):
        raise ValueError("build_cmd must be a JSON argument array")
    if build_cmd and not build_cmd[0]:
        raise ValueError("build_cmd must name an executable")
    if not isinstance(run_interface, dict) or set(run_interface) != {"kind", "exports"}:
        raise ValueError("run_interface requires kind and exports")
    if run_interface["kind"] not in ("cli", "library", "http_service", "wasm_abi", "pseudo_apply"):
        raise ValueError("unknown run interface")
    exports = run_interface["exports"]
    if not isinstance(exports, list) or not all(isinstance(s, str) and s for s in exports):
        raise ValueError("exports must be an array of names")
    return {"language": language, "entry": entry, "build_cmd": build_cmd,
            "run_interface": {"kind": run_interface["kind"], "exports": exports}}


def _entry(root, entry):
    path = (root / entry).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError("entry must identify a file in the submitted tree")


def publish(root: Path, store: Path, *, language, entry, build_cmd, run_interface) -> dict:
    root = root.resolve(strict=True)
    store = store.resolve()
    if not root.is_dir() or store.is_relative_to(root):
        raise ValueError("the artifact store must be outside the submitted directory")
    contract = _contract(language, entry, build_cmd, run_interface)
    _entry(root, entry)
    tree = repo_snapshot.snapshot(root, store)
    # Verify materializability before issuing a handle. This also catches
    # dangling blob references, corrupt prior cache entries and escaping links.
    with tempfile.TemporaryDirectory() as tmp:
        restored = Path(tmp) / "tree"
        repo_snapshot.restore(restored, store, tree)
        _entry(restored, entry)
    descriptor = {"kind": "runnable_repo", "tree_sha256": tree, **contract}
    key = repo_snapshot.store_json(store, descriptor)
    return {**descriptor, "artifact_id": "sha256:" + key}


@contextmanager
def checkout(store: Path, artifact_id: str):
    """Yield the verified descriptor and a private writable checkout for one consumer."""
    if not isinstance(artifact_id, str) or not artifact_id.startswith("sha256:"):
        raise ValueError("expected a sha256 artifact_id")
    descriptor = repo_snapshot.load_json(store, artifact_id.removeprefix("sha256:"))
    fields = {"kind", "tree_sha256", "language", "entry", "build_cmd", "run_interface"}
    if not isinstance(descriptor, dict) or set(descriptor) != fields or descriptor["kind"] != "runnable_repo":
        raise ValueError("digest does not identify a runnable repository descriptor")
    _contract(**{k: descriptor[k] for k in ("language", "entry", "build_cmd", "run_interface")})
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "target"
        repo_snapshot.restore(root, store, descriptor["tree_sha256"])
        _entry(root, descriptor["entry"])
        yield {**descriptor, "artifact_id": artifact_id}, root
