"""Supply the same pinned upstream library bytes to shell and repository-edit continuations."""
from hashlib import sha256
import json
from pathlib import Path, PurePosixPath
import re
import subprocess
import tempfile

from tinker_multimodal import repo_snapshot


def amendment(pin, location):
    return (f"In this dependency-supplied continuation you may also use {pin['repository']} "
            f"at {pin['revision']}, available read-only at {location}. This explicitly permits the supplied library "
            "in addition to the original dependencies. Include its upstream notices if you vendor it.")


def attach(session, spec_path, state):
    from record import save
    spec = json.loads(spec_path.read_bytes())
    name, commit = spec["name"], spec["revision"]
    if not re.fullmatch(r"[a-z0-9][a-z0-9_.-]*", name) or not re.fullmatch(r"[a-f0-9]{40}", commit):
        raise ValueError("invalid pinned dependency name or revision")
    if (not (session / "student-prefix.json").exists() or "sealed" in state
            or any(e["after"] != state["initial"] for e in state["events"])):
        raise ValueError("declare dependency on the restored student state before teacher writes")
    repo = Path(spec["checkout"]).resolve()
    git = ["git", "-C", str(repo)]
    canonical = lambda url: url.rstrip("/").removesuffix(".git").lower()
    url = subprocess.check_output(git + ["remote", "get-url", "origin"], text=True).strip()
    if canonical(url) != canonical(spec["repository"]):
        raise ValueError("pinned repository differs from the checkout origin")
    names = sorted(set(spec["files"]))
    if not spec["notices"] or not set(spec["notices"]) <= set(names):
        raise ValueError("upstream notices are missing from the supplied source files")
    with tempfile.TemporaryDirectory(dir=session) as staging:
        tree = Path(staging)
        for rel in names:
            clean = PurePosixPath(rel)
            if clean.is_absolute() or ".." in clean.parts or clean.as_posix() != rel or not clean.parts:
                raise ValueError("invalid dependency path")
            listed = subprocess.check_output(git + ["ls-tree", "-z", commit, "--", rel]).split(b"\t", 1)
            if len(listed) != 2 or listed[1] != rel.encode() + b"\0" or not listed[0].startswith((b"100644 blob ", b"100755 blob ")):
                raise ValueError(f"{rel}: expected a regular file in the pinned source tree")
            data = subprocess.check_output(git + ["cat-file", "blob", commit + ":" + rel])
            if rel in spec["notices"] and sha256(data).hexdigest() != spec["notices"][rel]:
                raise ValueError(f"{rel}: notice content differs from pin")
            path = tree / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
            path.chmod(0o755 if listed[0].startswith(b"100755") else 0o644)
        key = repo_snapshot.snapshot(tree, session / "trees")
    pin = {k: spec[k] for k in ("name", "repository", "revision", "license", "notices")}
    pin.update(tree=key, files=names)
    previous = state.get("teacher_dependency")
    if previous and previous != pin:
        raise ValueError("session already fixed to a different dependency")
    # A previous invocation may have installed the verified tree immediately before
    # a crash. Accept precisely that tree or the last committed source snapshot.
    with tempfile.TemporaryDirectory(dir=session) as staging:
        expected = Path(staging) / "src"
        repo_snapshot.restore(expected, session / "trees", state["source"])
        install(session, expected, pin)
        new_source = repo_snapshot.snapshot(expected, session / "trees")
    actual = repo_snapshot.snapshot(session / "src")
    if actual not in {state["source"], new_source}:
        raise ValueError("protected source changed outside the recorded dependency addition")
    install(session, session / "src", pin)
    if repo_snapshot.snapshot(session / "src") != new_source:
        raise ValueError("installed dependency differs from the verified source view")
    state["teacher_dependency"] = pin
    state["source"] = new_source
    save(session / "state.json", state)


def install(session, source, pin):
    rel = "_teacher_deps/" + pin["name"]
    dest = source / rel
    if source.is_symlink() or dest.parent.is_symlink() or dest.is_symlink():
        raise ValueError("dependency path overlaps a symlink")
    if dest.exists():
        if repo_snapshot.snapshot(dest) != pin["tree"]:
            raise ValueError("dependency path already has different source files")
    else:
        dest.parent.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=dest.parent) as temp:
            built = Path(temp) / "tree"
            repo_snapshot.restore(built, session / "trees", pin["tree"])
            built.rename(dest)
    return rel
