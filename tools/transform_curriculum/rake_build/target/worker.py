"""Same-runtime subprocess actions used by the Rake regression Rakefiles."""
from pathlib import Path
import sys

file, operation, *operands = sys.argv[1:]
if operation == "concat":
    prefix = Path(operands[0]).read_bytes() if operands[0] else b""
    Path(file).write_bytes(prefix + operands[1].encode())
elif operation == "copy":
    Path(file).write_bytes(Path(operands[0]).read_bytes())
elif operation == "exit":
    if operands[1]:
        print(operands[1], file=sys.stderr)
    sys.exit(int(operands[0]))
