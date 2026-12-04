"""Content-addressed episode files outside the guest workspace."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import stat
import tempfile


def _bytes(value):
    return json.dumps(value, separators=(",", ":"), ensure_ascii=True).encode()


def store_json(store: Path, value) -> str:
    raw = _bytes(value)
    key = hashlib.sha256(raw).hexdigest()
    store.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=store, delete=False) as out:
        path = Path(out.name)
        try:
            out.write(raw)
            out.flush()
            path.replace(store / key)
        finally:
            path.unlink(missing_ok=True)
    return key


def load_json(store: Path, key: str):
    if len(key) != 64 or any(c not in "0123456789abcdef" for c in key):
        raise ValueError("invalid checkpoint digest")
    raw = (store / key).read_bytes()
    if hashlib.sha256(raw).hexdigest() != key:
        raise ValueError("checkpoint content mismatch")
    return json.loads(raw)


def snapshot(root: Path, store: Path | None = None, *, semantic_digests=None, manifest_out=None) -> str:
    if store and semantic_digests:
        raise ValueError("restorable snapshots require exact file bytes")
    manifest = []
    if store:
        store.mkdir(parents=True, exist_ok=True)
    inodes = {}
    for parent, directories, filenames in os.walk(root, followlinks=False):
        directories.sort()
        for name in sorted([*directories, *filenames]):
            path = Path(parent) / name
            info = path.lstat()
            rel = path.relative_to(root).as_posix()
            mode = info.st_mode
            if stat.S_ISREG(mode):
                inode = info.st_dev, info.st_ino
                if info.st_nlink > 1 and inode in inodes:
                    manifest.append([rel, mode, "hardlink", inodes[inode]])
                    continue
                if info.st_nlink > 1:
                    inodes[inode] = rel
                with path.open("rb") as src:
                    value = (semantic_digests or {}).get(rel) or hashlib.file_digest(src, "sha256").hexdigest()
                    if store and not (store / value).exists():
                        src.seek(0)
                        with tempfile.NamedTemporaryFile(dir=store, delete=False) as out:
                            tmp = Path(out.name)
                            try:
                                shutil.copyfileobj(src, out)
                                out.flush()
                                tmp.replace(store / value)
                            finally:
                                tmp.unlink(missing_ok=True)
                kind = "file"
            elif stat.S_ISLNK(mode):
                kind, value = "symlink", os.readlink(path)
            elif stat.S_ISDIR(mode):
                kind, value = "directory", None
            else:
                if store:
                    raise ValueError(f"cannot checkpoint live special file: {rel}")
                kind, value = "special", None
            manifest.append([rel, mode, kind, value])
    if manifest_out is not None:
        manifest_out.extend(manifest)
    return store_json(store, manifest) if store else manifest_digest(manifest)


def manifest_digest(manifest):
    return hashlib.sha256(_bytes(manifest)).hexdigest()


def restore(root: Path, store: Path, key: str) -> None:
    """Materialize into a new directory. The caller adopts it only on successful verification."""
    root.mkdir()
    dirs = []
    for rel, mode, kind, value in load_json(store, key):
        path = root / rel
        if not path.resolve().is_relative_to(root) or path.is_symlink():
            raise ValueError("invalid snapshot path")
        if kind == "directory":
            path.mkdir()
            dirs.append((path, mode))
        elif kind == "file":
            if len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
                raise ValueError("invalid blob digest")
            shutil.copyfile(store / value, path)
            path.chmod(mode & 0o777)
        elif kind == "hardlink":
            source = (root / value).resolve()
            if not source.is_relative_to(root) or not source.is_file():
                raise ValueError("invalid hard link")
            os.link(source, path)
        elif kind == "symlink":
            if Path(value).is_absolute() or not (path.parent / value).resolve().is_relative_to(root):
                raise ValueError("invalid symbolic link")
            path.symlink_to(value)
        else:
            raise ValueError("unknown snapshot entry")
    for path, mode in reversed(dirs):
        path.chmod(mode & 0o777)
    if snapshot(root) != key:
        raise ValueError("restored tree digest mismatch")
