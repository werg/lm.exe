"""Sparse filesystem changes over snapshots captured from a native workspace."""
from pathlib import PurePosixPath
import re


def _world(snapshot):
    if not isinstance(snapshot, dict):
        raise ValueError("filesystem snapshot must be an object")
    for path, node in snapshot.items():
        name = PurePosixPath(path)
        if not name.parts or name.is_absolute() or '..' in name.parts or name.as_posix() != path or '\0' in path:
            raise ValueError("filesystem paths must be normalized and relative")
        if not isinstance(node, dict):
            raise ValueError("filesystem node must be an object")
        kind, mode = node.get('kind'), node.get('mode')
        if not isinstance(mode, str) or not re.fullmatch(r'[0-7]{4}', mode):
            raise ValueError("invalid filesystem mode")
        if kind == 'file' and set(node) == {'kind', 'mode', 'content'} and isinstance(node['content'], str):
            node['content'].encode('utf-8')
        elif kind != 'directory' or set(node) != {'kind', 'mode'}:
            raise ValueError("invalid filesystem node")
        if len(name.parts) > 1:
            parent = snapshot.get(name.parent.as_posix())
            if not isinstance(parent, dict) or parent.get('kind') != 'directory':
                raise ValueError("filesystem node has no parent directory")


def world_delta(initial, final):
    """Describe exactly the added, removed and modified nodes."""
    _world(initial)
    _world(final)
    return {path: final.get(path) for path in sorted(initial.keys() | final.keys())
            if initial.get(path) != final.get(path)}


def apply_delta(initial, changes):
    """Apply simultaneous path changes and validate the resulting tree."""
    _world(initial)
    if not isinstance(changes, dict):
        raise ValueError("filesystem changes must be an object")
    final = dict(initial)
    for path, node in changes.items():
        if node == initial.get(path):
            raise ValueError("filesystem delta includes a path with no change")
        if node is None:
            del final[path]
        else:
            final[path] = node
    _world(final)
    return final
