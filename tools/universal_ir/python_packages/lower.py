"""Lower a validated Python subset to lm.pseudo's existing module and instruction ABI."""

import ast
import json
from pathlib import PurePosixPath

from tinker_multimodal.pseudo_runner import run


PYTHON_BUILTINS = {
    "len": """
function _py_len(value) {
  if (typeof value === "string") return Array.from(value).length;
  if (Array.isArray(value)) return value.length;
  throw new TypeError("object has no len()");
}
""",
    "ord": """
function _py_ord(value) {
  if (typeof value !== "string") {
    const kind = value === null ? "NoneType" :
      (typeof value === "boolean" ? "bool" :
       (typeof value === "number" ? (Number.isInteger(value) ? "int" : "float") :
        (Array.isArray(value) ? "list" : "dict")));
    throw new TypeError("ord() expected string of length 1, but " + kind + " found");
  }
  const length = Array.from(value).length;
  if (length !== 1) {
    throw new TypeError("ord() expected a character, but string of length " + length + " found");
  }
  return value.codePointAt(0);
}
""",
    "slice": """
function _py_slice(start, stop) { return {start, stop}; }
function _py_sliced(value, span) {
  if (span.stop !== null && typeof span.stop !== "boolean" && !Number.isInteger(span.stop)) {
    throw new TypeError("slice indices must be integers or None or have an __index__ method");
  }
  const isText = typeof value === "string";
  const sequence = isText ? Array.from(value) : value;
  const result = sequence.slice(span.start === null ? 0 : span.start,
                                span.stop === null ? sequence.length : span.stop);
  return isText ? result.join("") : result;
}
""",
}

BIN = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.Div: "/", ast.Mod: "%"}
CMP = {ast.Eq: "===", ast.NotEq: "!==", ast.Is: "===", ast.IsNot: "!==",
       ast.Lt: "<", ast.LtE: "<=", ast.Gt: ">", ast.GtE: ">="}
UNARY = {ast.Not: "!", ast.USub: "-", ast.UAdd: "+"}


def syntax(message, node):
    raise ValueError(f"{message} at source line {node.lineno}")


class Lower:
    def __init__(self, path, source, paths):
        self.path = PurePosixPath(path)
        self.tree = ast.parse(source, filename=path)
        self.paths = paths
        self.builtins = set()
        self.slices = set()
        if any(isinstance(node, ast.Name) and node.id.startswith("_py_") for node in ast.walk(self.tree)):
            raise ValueError("the module uses a reserved lowering name")

    def expression(self, node):
        if isinstance(node, ast.Constant):
            if isinstance(node.value, int) and not -(2**53) < node.value < 2**53:
                syntax("integer outside the exact shared numeric range", node)
            return json.dumps(node.value, ensure_ascii=True, allow_nan=False)
        if isinstance(node, ast.Name):
            return node.id
        if isinstance(node, (ast.List, ast.Tuple)):
            return "[" + ",".join(self.expression(item) for item in node.elts) + "]"
        if isinstance(node, ast.UnaryOp):
            return f"({UNARY[type(node.op)]}{self.expression(node.operand)})"
        if isinstance(node, ast.BinOp):
            left, right = self.expression(node.left), self.expression(node.right)
            if isinstance(node.op, ast.FloorDiv):
                return f"Math.floor({left}/{right})"
            return f"({left}{BIN[type(node.op)]}{right})"
        if isinstance(node, ast.Compare):
            values = [node.left, *node.comparators]
            if len(values) > 2 and not all(isinstance(item, (ast.Name, ast.Constant)) for item in values):
                syntax("chained comparison requires simple operands", node)
            operands = [self.expression(value) for value in values]
            comparisons = [f"({a}{CMP[type(cmp)]}{b})"
                           for a, cmp, b in zip(operands, node.ops, operands[1:])]
            return "(" + "&&".join(comparisons) + ")"
        if isinstance(node, ast.BoolOp):
            op = "&&" if isinstance(node.op, ast.And) else "||"
            return "(" + op.join(self.expression(value) for value in node.values) + ")"
        if isinstance(node, ast.IfExp):
            return f"({self.expression(node.test)}?{self.expression(node.body)}:{self.expression(node.orelse)})"
        if isinstance(node, ast.Subscript):
            collection = self.expression(node.value)
            index = node.slice
            if isinstance(index, ast.Slice):
                if index.step is not None:
                    syntax("slice steps are outside the subset", node)
                self.builtins.add("slice")
                start = self.expression(index.lower) if index.lower else "null"
                stop = self.expression(index.upper) if index.upper else "null"
                return f"_py_sliced({collection}, _py_slice({start}, {stop}))"
            if isinstance(index, ast.Name) and index.id in self.slices:
                return f"_py_sliced({collection}, {index.id})"
            if isinstance(index, ast.UnaryOp):
                syntax("negative indices are outside the subset", node)
            return f"{collection}[{self.expression(index)}]"
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords:
            name = node.func.id
            if name in PYTHON_BUILTINS:
                self.builtins.add(name)
                name = "_py_" + name
            return name + "(" + ",".join(self.expression(arg) for arg in node.args) + ")"
        syntax(f"unsupported expression {type(node).__name__}", node)

    def statements(self, nodes):
        output = []
        for node in nodes:
            if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
                continue
            if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                name = node.targets[0].id
                if isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Name) and node.value.func.id == "slice":
                    self.slices.add(name)
                output.append(f"{name}={self.expression(node.value)};")
            elif isinstance(node, ast.AugAssign) and isinstance(node.target, ast.Name):
                op = BIN[type(node.op)]
                output.append(f"{node.target.id}{op}={self.expression(node.value)};")
            elif isinstance(node, ast.Return):
                output.append("return " + (self.expression(node.value) if node.value else "null") + ";")
            elif isinstance(node, (ast.If, ast.While)):
                keyword = "if" if isinstance(node, ast.If) else "while"
                output.append(f"{keyword}({self.expression(node.test)}){{{self.statements(node.body)}}}")
                if node.orelse:
                    if keyword != "if":
                        syntax("loop-else is outside the subset", node)
                    output.append(f"else{{{self.statements(node.orelse)}}}")
            elif isinstance(node, ast.For) and isinstance(node.target, ast.Name) and not node.orelse:
                output.append(f"for(const _py_item of {self.expression(node.iter)})"
                              f"{{{node.target.id}=_py_item;{self.statements(node.body)}}}")
            elif isinstance(node, ast.FunctionDef):
                if node.decorator_list or node.args.posonlyargs or node.args.kwonlyargs or node.args.vararg or node.args.kwarg:
                    syntax("unsupported function signature", node)
                params = [arg.arg for arg in node.args.args]
                nplain = len(params) - len(node.args.defaults)
                bindings = params[:nplain] + [f"{param}={self.expression(default)}"
                                               for param, default in zip(params[nplain:], node.args.defaults, strict=True)]
                if any(isinstance(item, ast.FunctionDef) for branch in node.body for item in ast.walk(branch)):
                    syntax("nested functions are outside the subset", node)
                stores = sorted({item.id for item in ast.walk(node)
                                 if isinstance(item, ast.Name) and isinstance(item.ctx, ast.Store)} - set(params))
                local = "let " + ",".join(stores) + ";" if stores else ""
                prior_slices = self.slices.copy()
                body = self.statements(node.body)
                self.slices = prior_slices
                output.append(f"function {node.name}({','.join(bindings)}){{{local}{body}}}")
            else:
                syntax(f"unsupported statement {type(node).__name__}", node)
        return "\n".join(output)

    def imports(self, node):
        if node.module == "__future__" and node.level == 0 and [a.name for a in node.names] == ["division"]:
            return []
        if node.level != 1 or not node.module or "." in node.module or any(alias.name == "*" for alias in node.names):
            syntax("only named sibling imports are supported", node)
        path = self.path.with_name(node.module + ".py")
        if path.as_posix() not in self.paths:
            syntax("import is outside the supplied package", node)
        return [(alias.asname or alias.name, f'require("./{node.module}.py").{alias.name}') for alias in node.names]

    def emit(self):
        bindings = {}
        body = []
        for node in self.tree.body:
            if isinstance(node, ast.ImportFrom):
                for name, value in self.imports(node):
                    bindings[name] = "const"
                    body.append(f"const {name}={value};")
            elif isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                name = node.targets[0].id
                if name in bindings:
                    syntax("ambiguous module declaration", node)
                bindings[name] = "const"
                body.append(f"const {name}={self.expression(node.value)};")
            else:
                if isinstance(node, ast.FunctionDef):
                    bindings[node.name] = "function"
                body.append(self.statements([node]))
        exports = ",".join(name for name in bindings if not name.startswith("_"))
        helpers = [PYTHON_BUILTINS[name] for name in sorted(self.builtins)]
        return "\n".join([*helpers, *body, "module.exports={" + exports + "};"])


def lower_package(sources):
    """Compile each sibling module independently while preserving its logical path."""
    return {
        path: run(
            "compile", source=Lower(path, source, sources).emit(), compactData=True
        )
        for path, source in sources.items()
    }
