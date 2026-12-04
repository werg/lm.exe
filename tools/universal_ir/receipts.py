"""Resume completed native qualification when inputs, execution protocol and artifacts still match."""
import hashlib
import json
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]


def digest_file(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def key(value):
    raw = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()


def protocol(files, commands):
    code = {str(name): digest_file(ROOT / name) for name in files}
    tools = {}
    for command in commands:
        binary = shutil.which(command[0])
        if binary is None:
            raise FileNotFoundError(command[0])
        version = subprocess.check_output([binary, *command[1:]], stderr=subprocess.STDOUT).decode().strip()
        tools[command[0]] = [str(Path(binary).resolve()), digest_file(binary), version]
    return key([code, tools, sys.version, platform.platform(), platform.libc_ver()])


def read(path, identity, validate):
    try:
        receipt = json.loads(path.read_text())
        result = receipt["result"]
        if receipt["protocol_input"] != identity or receipt["sha256"] != key(result):
            return None
        validate(result)
        return result
    except (OSError, KeyError, TypeError, ValueError):
        return None


def write(path, identity, result):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, mode="w", delete=False) as pending:
        json.dump({"protocol_input": identity, "sha256": key(result), "result": result}, pending)
    Path(pending.name).replace(path)


def validate_handles(store, handles):
    from tinker_multimodal.repo_artifact import checkout
    for handle in handles:
        with checkout(store, handle["artifact_id"]) as (metadata, _):
            if metadata != handle:
                raise ValueError("archive descriptor differs from the verified receipt")


REPO_PROTOCOL = tuple("training/tinker_multimodal/" + name + ".py" for name in (
    "transform_env", "repo_artifact", "repo_snapshot", "transform_cli", "semantic_json", "large_repo_env",
    "repo_source_pages", "pseudo_notation", "pseudo_runner", "pseudo_package", "multi_env",
)) + ("training/tinker_py/codebase.py", "tools/lm_pseudo/core.mjs", "tools/lm_pseudo/worker.mjs",
      "tools/universal_ir/plural.mjs", "tools/universal_ir/receipts.py", "tools/universal_ir/build.py",
      "node_modules/acorn/dist/acorn.mjs")
