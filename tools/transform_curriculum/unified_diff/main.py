"""Apply ordered Git-style text patches to existing files."""
from pathlib import PurePosixPath
import sys
import patch_ng


def relative(raw):
    name = raw.decode("utf-8").removeprefix("a/").removeprefix("b/")
    path = PurePosixPath(name)
    if path.is_absolute() or path.as_posix() != name or name == "." or ".." in path.parts:
        raise ValueError("invalid patch path")
    return name


def main():
    for filename in sys.argv[1:]:
        patch = patch_ng.fromfile(filename)
        if not patch or any(relative(item.source) != relative(item.target) for item in patch.items):
            return 1
        if not patch.apply(fuzz=False):
            return 1
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError):
        raise SystemExit(1)
