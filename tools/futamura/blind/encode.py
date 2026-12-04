"""Sample a Scheme interpreter through the shared encoder client, then substitute it into F3."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "interpreter_encoder"))
from evaluate import sample_jobs

PROMPT = """Write an executable interpreter for this first-order subset of Scheme.
Return only a file of top-level procedure definitions in Scheme accepted by Similix 5.0.

Export (run defs name args). defs is a proper list of source datums, each
(define (function formal ...) expression). name is the entry symbol and args
is the list of argument values. Use lexical parameter binding and allow
self-recursion and mutual recursion through global definitions. Expressions
are integer and Boolean literals, variables, (quote datum), (if test then
else) with normal Scheme truth (only #f is false), and applications with a
symbol in operator position. Calls evaluate their operands in the caller's
environment. The primitives include binary +, -, *, =, <, <=, >, >=, eqv?,
cons, append, and unary car, cdr, null?, pair?, not, zero?, odd?, and even?.
Return the resulting integer, Boolean, symbol, or proper list.

The interpreter's first two arguments are static at specialization time and
args is dynamic. Use explicit dispatch with a conditional per primitive
and direct calls to the primitives. Avoid eval, apply, I/O, reflection,
mutation, rest parameters, external files, macros, and nonstandard libraries.
Use portable fixed-arity Scheme procedures and a single body expression for
each definition. The source passed to your interpreter has no let, cond, and,
or, lambda, or nested definitions. Your interpreter must implement the
described language, independent of any particular guest program.
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gate", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    sampling = args.out / "encoder.private.jsonl"
    model = json.loads(args.gate.read_bytes())
    if model["passed"] is not True:
        raise ValueError("the encoder requires a passing checkpoint gate")
    job = "encode/futamura-scheme"
    if args.replay:
        [sample] = map(json.loads, sampling.read_text().splitlines())
        if sample["job"] != job or sample["prompt_sha256"] != hashlib.sha256(PROMPT.encode()).hexdigest():
            raise ValueError("archived encoder prompt has changed")
    else:
        from tinker_js.spec_to_exec import _read_tinker_api_key
        key = _read_tinker_api_key()
        if key:
            os.environ["TINKER_API_KEY"] = key
        sample = sample_jobs(model, [(job, PROMPT, 6144)], sampling, 0.1, visible_channel=True)[job]
    if not sample.get("text"):
        raise ValueError("the encoder supplied no visible Scheme file")
    interpreter = args.out / "interpreter.private.scm"
    interpreter.write_text(sample["text"])
    return subprocess.run([sys.executable, str(HERE / "verify.py"), "--interpreter", str(interpreter),
                           "--out", str(args.out / "projection")], check=False).returncode


if __name__ == "__main__":
    raise SystemExit(main())
