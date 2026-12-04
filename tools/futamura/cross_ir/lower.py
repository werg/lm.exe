"""Lower the closed Similix residual subset to the shared lm.pseudo/1 tree."""
import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess

from tinker_multimodal.pseudo_runner import apply_arguments, run
from tinker_multimodal.pseudo_text import parse, render
from tinker_multimodal.semantic_json import observation

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
MAX_BYTES = 192_000
SYMBOL = re.compile(r"[A-Za-z0-9_+*?&=<>!%:/.$~-]{1,64}")
SCOPES = {"kmp": 2, "power": 2, "factor": 1}
PRIMITIVES = {
    "car": ("car", 1), "cdr": ("cdr", 1), "cons": ("cons", 2), "append": ("append", 2),
    "null?": ("isNull", 1), "eqv?": ("eqv", 2), "memv": ("memv", 2),
    "not": ("not", 1), "quotient": ("quotient", 2),
    "remainder": ("remainder", 2), "modulo": ("modulo", 2), "expt": ("expt", 2),
    "=": ("numEqual", 2), "<": ("less", 2), "<=": ("lessEqual", 2), ">": ("greater", 2),
    ">=": ("greaterEqual", 2), "zero?": ("isZero", 1), "even?": ("isEven", 1),
    "odd?": ("isOdd", 1), "abs": ("abs", 1), "list": ("array", None),
}
SPECIAL_FORMS = {"define", "if", "quote", "let", "let*", "and", "or", "begin"}
FOLDS = {"+": ("add", 0), "*": ("mul", 1), "-": ("sub", None), "/": ("exactDivide", None)}


def obj(op, **fields):
    return {"op": op, **fields}


def get(name):
    return obj("get", name=name)


def literal(value):
    return obj("literal", value=value)


def expression(value):
    return obj("expression", value=value)


def call(name, *args):
    return obj("call", callee=get(name), args=list(args))


def closure(names, body, *, name=None):
    return obj("define" if name is not None else "function", name=name, arrow=name is None,
               params=[{"name": n} for n in names], body=obj("block", body=body))


def iife(names, values, body):
    return obj("call", callee=closure(names, body), args=values)


def emit(value):
    return obj("return", value=value)


def symbol(value):
    if isinstance(value, dict) and set(value) == {"symbol"} and isinstance(value["symbol"], str):
        if len(value["symbol"]) <= 128:
            return value["symbol"]
    raise ValueError(f"expected a bounded identifier, got {value!r}")


def head(form):
    return symbol(form[0]) if isinstance(form, list) and form else None


def truth(value):
    return obj("binary", operator="!==", left=value, right=literal(False))


def runtime_closure(runtime, body):
    """Keep the statically referenced primitive functions and their dependencies."""
    def references(value):
        if isinstance(value, dict):
            if value.get("op") == "get":
                yield value["name"]
            for child in value.values():
                yield from references(child)
        elif isinstance(value, list):
            for child in value:
                yield from references(child)

    definitions = {node["name"]: node for node in runtime["body"] if node["op"] == "define"}
    used = set()
    pending = list(references(body))
    while pending:
        name = pending.pop()
        if name in definitions and name not in used:
            used.add(name)
            pending.extend(references(definitions[name]))
    return [node for node in runtime["body"] if node["op"] != "define" or node["name"] in used]


@dataclass(frozen=True)
class Binding:
    name: str
    arity: int | None = None


def calls_procedure(node, name):
    if isinstance(node, dict):
        if node.get("op") == "call" and node.get("callee") == get(name):
            return True
        return any(calls_procedure(v, name) for v in node.values())
    return isinstance(node, list) and any(calls_procedure(v, name) for v in node)


class Lower:
    def __init__(self, *, memoize_local_recursion=False):
        self.counter = 0
        self.memoize_local_recursion = memoize_local_recursion

    def unique(self):
        self.counter += 1
        return f"s{self.counter}"

    def argument_scope(self, params, env):
        names = [symbol(param) for param in params]
        if len(set(names)) != len(names) or set(names) & SPECIAL_FORMS:
            raise ValueError("duplicate or reserved parameters and bindings")
        slots = [self.unique() for _ in names]
        return slots, {**env, **dict(zip(names, map(Binding, slots), strict=True))}

    def declarations(self, forms, env):
        local = {}
        for form in forms:
            if len(form) < 3 or not isinstance(form[1], list) or not form[1]:
                raise ValueError("only proper fixed-arity procedure definitions are supported")
            name = symbol(form[1][0])
            if name in local or name in SPECIAL_FORMS:
                raise ValueError("duplicate or reserved procedure name")
            local[name] = Binding(self.unique(), len(form[1]) - 1)
        scope = {**env, **local}
        out = []
        for form in forms:
            fn = local[symbol(form[1][0])]
            names, inner = self.argument_scope(form[1][1:], scope)
            body = self.block(form[2:], inner)
            if self.memoize_local_recursion and env and calls_procedure(body, fn.name):
                table = self.unique()
                out.append(obj("declare", kind="const", bindings=[
                    {"binding": {"name": table}, "value": call("memoTable")}]))
                arguments = obj("array", elements=[get(name) for name in names])
                body = [emit(call("memoCall", get(table), arguments, closure([], body)))]
            out.append(closure(names, [expression(call("tick")), *body], name=fn.name))
        return out, scope

    def block(self, forms, env):
        count = 0
        while count < len(forms) and head(forms[count]) == "define":
            count += 1
        decls, scope = self.declarations(forms[:count], env)
        body = forms[count:]
        if not body:
            raise ValueError("empty Scheme procedure or let body")
        return [*decls, *(expression(self.lower(v, scope)) for v in body[:-1]), emit(self.lower(body[-1], scope))]

    def quote(self, value):
        if type(value) in (bool, int):
            return literal(value)
        if isinstance(value, list):
            return obj("array", elements=[self.quote(v) for v in value])
        name = symbol(value)
        if not SYMBOL.fullmatch(name):
            raise ValueError("quoted symbol outside JSON ABI")
        return literal(name)

    def bindings(self, key, pieces, env):
        if len(pieces) < 2 or not isinstance(pieces[0], list):
            raise ValueError("only unnamed let and let* are supported")
        pairs, body = pieces[0], pieces[1:]
        if any(not isinstance(p, list) or len(p) != 2 for p in pairs):
            raise ValueError("malformed let binding")
        if key == "let":
            names, inner = self.argument_scope([p[0] for p in pairs], env)
            return iife(names, [self.lower(p[1], env) for p in pairs], self.block(body, inner))
        declarations = []
        inner = env
        for parameter, form in pairs:
            names, following = self.argument_scope([parameter], inner)
            declarations.append(obj("declare", kind="const", bindings=[
                {"binding": {"name": names[0]}, "value": self.lower(form, inner)}
            ]))
            inner = following
        return iife([], [], [*declarations, *self.block(body, inner)])

    def logic(self, key, forms, env):
        if not forms:
            return literal(key == "and")
        first = self.lower(forms[0], env)
        if len(forms) == 1:
            return first
        rest = self.logic(key, forms[1:], env)
        if key == "and":
            return obj("conditional", test=truth(first), yes=rest, no=literal(False))
        name = self.unique()
        return iife([name], [first], [emit(obj("conditional", test=truth(get(name)), yes=get(name), no=rest))])

    def lower(self, form, env):
        if type(form) in (bool, int):
            return literal(form)
        if isinstance(form, dict):
            name = symbol(form)
            binding = env.get(name)
            if binding is None or binding.arity is not None:
                raise ValueError(f"unbound or first-class procedure reference {name}")
            return get(binding.name)
        key = head(form)
        if key is None:
            raise ValueError("invalid Scheme expression")
        pieces = form[1:]
        if key == "if" and len(pieces) == 3:
            return obj("conditional", test=truth(self.lower(pieces[0], env)),
                       yes=self.lower(pieces[1], env), no=self.lower(pieces[2], env))
        if key == "quote" and len(pieces) == 1:
            return self.quote(pieces[0])
        if key in ("let", "let*"):
            return self.bindings(key, pieces, env)
        if key in ("and", "or"):
            return self.logic(key, pieces, env)
        if key == "begin":
            return iife([], [], self.block(pieces, env))
        binding = env.get(key)
        args = [self.lower(item, env) for item in pieces]
        if binding:
            if len(args) != binding.arity:
                raise ValueError(f"wrong arity for bound procedure {key}")
            return call(binding.name, *args)
        if re.fullmatch(r"c[ad]{2,4}r", key) and len(args) == 1:
            value = args[0]
            for part in reversed(key[1:-1]):
                value = call("car" if part == "a" else "cdr", value)
            return value
        if key in PRIMITIVES:
            name, arity = PRIMITIVES[key]
            if arity is not None and arity != len(args):
                raise ValueError(f"wrong primitive arity for {key}")
            return obj("array", elements=args) if name == "array" else call(name, *args)
        if key in FOLDS:
            name, identity = FOLDS[key]
            if not args:
                if identity is None:
                    raise ValueError(f"missing operands for {key}")
                return literal(identity)
            if len(args) == 1:
                if key == "-":
                    return call(name, literal(0), args[0])
                if key == "/":
                    return call(name, literal(1), args[0])
                return call("add", literal(0), args[0])
            value, *rest = args
            for item in rest:
                value = call(name, value, item)
            return value
        raise ValueError(f"unsupported operator {key}")

    def module(self, runtime, forms, arity):
        valid_preamble = [{"symbol": "loadt"}, {"string": "extra.adt"}]
        if forms and forms[0] == valid_preamble:
            forms = forms[1:]
        if not forms or any(head(item) != "define" for item in forms):
            raise ValueError("only residual procedures and the recognized Similix preamble are accepted")
        entries, scope = self.declarations(forms, {})
        main = scope.get("compiled-entry")
        if main is None or main.arity != 1:
            raise ValueError("expected unary packed compiled-entry")
        # Bridge the CommonJS argument object to the JSON proper-list representation.
        packed = obj("call", callee=obj("member", object=get("Array"), property=literal("from")),
                     args=[get("arguments")])
        checked = call("checkArity", packed, literal(arity))
        wrapper = obj("function", name=None, arrow=False, params=[], body=obj("block", body=[
            emit(call("output", call(main.name, checked))),
        ]))
        assignment = obj("assign", operator="=", target=obj("member", object=get("module"), property=literal("exports")),
                         value=wrapper, prefix=False)
        body = [*entries, expression(assignment)]
        return {"format": "lm.pseudo/1", "body": runtime_closure(runtime, body) + body}


def dumps(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def read(path, racket):
    raw = path.read_bytes()
    if not raw or len(raw) > MAX_BYTES:
        raise ValueError("residual outside byte bounds")
    result = subprocess.run([racket, str(HERE / "read-residual.rkt")], input=raw,
                            capture_output=True, timeout=15, check=False)
    if result.returncode:
        raise ValueError(result.stderr[:300].decode(errors="replace"))
    return json.loads(result.stdout)


def compile_file(path, racket, arity, runtime, *, memoize=False):
    return Lower(memoize_local_recursion=memoize).module(runtime, read(path, racket), arity)


def check_cases(path, arity):
    def item(value, depth=0):
        if depth > 12:
            return False
        if type(value) is bool:
            return True
        if type(value) is int:
            return abs(value) < 2**53
        if type(value) is str:
            return bool(SYMBOL.fullmatch(value))
        if isinstance(value, list):
            return len(value) <= 128 and all(item(child, depth + 1) for child in value)
        return False

    rows = json.loads(path.read_text())
    if not isinstance(rows, list) or not rows or len(rows) > 400:
        raise ValueError("invalid case list")
    for row in rows:
        if (not isinstance(row, dict) or set(row) != {"args", "expected"} or not isinstance(row["args"], list)
                or len(row["args"]) != arity or not item(row["args"])
                or type(row["expected"]) not in (int, bool) or not item(row["expected"])):
            raise ValueError("case outside the strict positional JSON ABI")
    return rows


def replay(ir, cases):
    results = apply_arguments(ir, [case["args"] for case in cases])
    flags = []
    for case, record in zip(cases, results, strict=True):
        expected = case["expected"]
        value = record.get("value")
        flags.append(type(value) is type(expected)
                     and observation(dumps(value).encode()) == observation(dumps(expected).encode()))
    return {"passed": sum(flags), "total": len(flags), "runner_errors": sum("value" not in r for r in results),
            "failed_indices": [i for i, ok in enumerate(flags) if not ok]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "runs/futamura-cross-cogen")
    parser.add_argument("--out", type=Path, default=ROOT / "runs/futamura-cross-ir")
    parser.add_argument("--racket", default=shutil.which("racket") or str(Path.home() / ".local/bin/racket"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    runtime_src = (HERE / "runtime.js").read_text()
    runtime = run("compile", source=runtime_src)
    matrix = {}
    upstream_path = args.input / "report.json"
    upstream = json.loads(upstream_path.read_text())
    for family, arity in SCOPES.items():
        cohort = args.input / family
        if not cohort.is_dir():
            raise ValueError(f"missing native residual family {family}")
        cases_path = cohort / "cases.json"
        cases = check_cases(cases_path, arity)
        native = upstream["subjects"][family]
        if native["status"] != "verified" or native["cases"] != len(cases):
            raise ValueError(f"{family}: expected a verified native projection and consistent case count")
        for projection in ("f1", "f2", "f3"):
            path = cohort / f"{projection}.sim"
            native_digest = native["residuals"][projection]["sha256"]
            if native_digest != sha(path.read_bytes()):
                raise ValueError(f"{family}/{projection}: SHA differs from the native execution receipt")
            ir = compile_file(path, args.racket, arity, runtime)
            compact = render(ir)
            if dumps(parse(compact)) != dumps(ir):
                raise ValueError("shared text codec changed the executable tree")
            (args.out / f"{family}-{projection}.ir.json").write_text(dumps(ir) + "\n")
            (args.out / f"{family}-{projection}.ir.txt").write_text(compact + "\n")
            result = replay(ir, cases)
            matrix[f"{family}/{projection}"] = {
                **result, "residual_sha256": sha(path.read_bytes()), "native_cases_sha256": sha(cases_path.read_bytes()),
                "ir_sha256": sha(dumps(ir).encode()), "compact_text_sha256": sha(compact.encode()),
                "ir_bytes": len(dumps(ir).encode()), "compact_text_bytes": len(compact.encode()),
            }
            print(f"{family}/{projection} {result}", flush=True)
    (args.out / "report.json").write_text(json.dumps({
        "reader": subprocess.check_output([args.racket, "--version"], text=True).strip(),
        "runtime_sha256": sha(runtime_src.encode()), "native_receipt_sha256": sha(upstream_path.read_bytes()),
        "native_interpreter": {"repo": upstream["interpreter"], "commit": upstream["commit"]},
        "native_specializer": {"repo": upstream["specializer"], "commit": upstream["specializer_commit"]},
        "matrix": matrix,
    }, indent=2) + "\n")
    if any(row["passed"] != row["total"] for row in matrix.values()):
        raise SystemExit("shared IR disagreed with native outcomes")


if __name__ == "__main__":
    main()
