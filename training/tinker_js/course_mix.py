"""Opt-in balancing keys for the Stage17 source loader and course audit."""
from pathlib import PurePosixPath


COURSE_OPTIONS = ("max_rows", "balance_by", "dedup_group", "dedup_fields", "training_row_ids")
AXES = {"language", "track", "domain", "feature", "family", "complexity", "workspace_scale", "operation", "form"}


def source_options(source):
    options = {key: source[key] for key in COURSE_OPTIONS if key in source}
    if "training_row_ids" in options:
        identifiers = options["training_row_ids"]
        if (not isinstance(identifiers, list) or not identifiers
                or any(not isinstance(value, str) or not value.strip() for value in identifiers)
                or len(set(identifiers)) != len(identifiers)):
            raise ValueError("course training_row_ids must list distinct row IDs")
        if any(key in source for key in ("max_rows", "dedup_group", "dedup_fields")):
            raise ValueError("course training_row_ids cannot be downsampled or deduplicated")
    cap = options.get("max_rows")
    if "max_rows" in options and (type(cap) is not int or cap <= 0):
        raise ValueError("course max_rows must be a positive integer")
    axes = options.get("balance_by", [])
    if (not isinstance(axes, list) or any(not isinstance(axis, str) or axis not in AXES for axis in axes)
            or len(set(axes)) != len(axes)):
        raise ValueError("course balance_by must contain distinct supported axes")
    fields = options.get("dedup_fields", [])
    group = options.get("dedup_group")
    if (bool(group) != bool(fields) or (group and not isinstance(group, str))
            or not isinstance(fields, list) or any(not isinstance(field, str) or not field for field in fields)
            or len(set(fields)) != len(fields)):
        raise ValueError("course deduplication requires a group and nonempty source identity fields")
    return options


def axes_for_row(row):
    task = row.get("task") if isinstance(row.get("task"), dict) else {}
    language = row.get("language") or row.get("lang") or task.get("language") or "unknown"
    track = row.get("track") or row.get("task_mode") or task.get("track") or "unknown"
    path = row.get("source_path") or row.get("font_path") or row.get("source")
    if isinstance(path, str) and path:
        parts = PurePosixPath(path).parts[:-1]
        count = 3 if parts[:1] in (("test",), ("ext",), ("Zend",)) else 2
        domain = "/".join(parts[:count]) or str(track)
        feature = PurePosixPath(path).stem
    else:
        domain = feature = str(track)
    text = row.get("prompt") or task.get("prompt")
    if not text:
        text = next((msg.get("content") for msg in row.get("messages", []) if msg["role"] == "user"), "")
    if isinstance(text, list):
        text = "".join(str(part.get("text", "")) for part in text if isinstance(part, dict))
    size = len(str(text).encode("utf-8", errors="surrogatepass"))
    verifier = row.get("verifier") or {}
    private = verifier.get("private_cases") or []
    glyphs = private[0].get("glyph_count") if isinstance(private, list) and private and isinstance(private[0], dict) else None
    files = verifier.get("workspace_files")
    if type(glyphs) is int:
        scale = ("glyphs_lt_256" if glyphs < 256 else "glyphs_256_1023" if glyphs < 1024
                 else "glyphs_1024_4095" if glyphs < 4096 else "glyphs_ge_4096")
    elif isinstance(files, dict):
        count = len(files)
        scale = "files_1" if count <= 1 else "files_2_8" if count <= 8 else "files_9_32" if count <= 32 else "files_ge_33"
    else:
        scale = "inline"
    return {"language": str(language).casefold(), "track": str(track), "domain": domain, "feature": feature,
            "family": str(row.get("family") or row.get("rule_family") or row.get("oss_repo") or "unknown"), "workspace_scale": scale,
            "operation": str(row.get("operation") or "unknown"), "form": str(row.get("form") or "unknown"),
            "complexity": "small" if size <= 512 else "medium" if size <= 2048 else "large" if size <= 8192 else "extra_large"}


def dedup_identity(row, fields):
    identity = tuple(row.get(field) for field in fields)
    if any(not isinstance(value, str) or not value for value in identity):
        raise ValueError(f"{row.get('id')}: missing a declared course deduplication field")
    return identity
